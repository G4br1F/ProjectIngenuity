"""Bounded, proportional control for continuous-rotation servos.

Only fresh observations authorize short movement pulses. All commands, including
selection and STOP, are serialized with the control loop.
"""
from collections import deque
from statistics import median
import logging
import math
import os
import threading
import time
from ingenuity.hardware.motion_feedback import DirectionReversal, MotionFeedback
from ingenuity.vision.tracking import TrackingManager, same_frame_edge

log = logging.getLogger(__name__)


class PanTracker:
    PERIOD = 0.005
    ENTER_DEADBAND = 0.06
    EXIT_DEADBAND = 0.09
    PAN_HOLD_EXIT = 0.14
    PAN_HOLD_SECONDS = 0.16
    DETAIL_FRESH_SECONDS = 0.12
    MAX_PULSE_SECONDS = 0.035
    MIN_PULSE_SECONDS = 0.020
    SETTLE_SECONDS = 0.060
    TILT_FINE_SECONDS = 0.020
    TILT_FAR_SECONDS = 0.040
    PAN_EDGE = 0.60
    FACE_DEADBAND = 0.12
    FACE_SETTLE_SECONDS = 0.120
    OBSERVATION_MAX_AGE = 0.45
    FACE_MAX_PAN_SECONDS = 0.026
    EDGE_RETRY_SECONDS = 0.040
    FACE_TILT_DEADBAND = 0.10
    FACE_TILT_SETTLE_SECONDS = 0.180
    COAST_MAX_AGE = 0.50
    MOTION_MAX_AGE = 0.16

    def __init__(self, camera, gimbal, tracker, *, autostart=True, clock=time.monotonic,
                 pan_direction=None, tilt_direction=None, tilt_enabled=None):
        self.camera, self.gimbal, self.tracker = camera, gimbal, tracker
        self.clock = clock
        self.pan_direction = int(os.getenv('PAN_DIRECTION', '-1')) if pan_direction is None else pan_direction
        self.tilt_direction = int(os.getenv('TILT_DIRECTION', '-1')) if tilt_direction is None else tilt_direction
        self.tilt_enabled = os.getenv('TRACK_TILT_ENABLED', '1') == '1' if tilt_enabled is None else tilt_enabled
        if self.pan_direction not in (-1, 1) or self.tilt_direction not in (-1, 1):
            raise ValueError('PAN_DIRECTION e TILT_DIRECTION devono essere -1 o 1')
        # Tune negative offsets independently of positive commands and neutral.
        # Keep direction separate from magnitude, including on reversed mounts.
        pan_pct = int(os.getenv('PAN_NEGATIVE_PERCENT', '56'))
        tilt_pct = int(os.getenv('TILT_NEGATIVE_PERCENT', '38'))
        if not (20 <= pan_pct <= 60 and 20 <= tilt_pct <= 40):
            raise ValueError('PAN_NEGATIVE_PERCENT deve essere 20..60 e TILT_NEGATIVE_PERCENT 20..40')
        self._negative = (-pan_pct/100, -tilt_pct/100)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._correction_id = 0
        self._last_correction = None
        self._thread = None
        self._last_stamp = float('-inf')
        self._batch_cache = None
        self._observation_data = None
        self._samples = deque(maxlen=64)
        self._pan_hold = False
        self._release_since = None
        self._release_sign = 0
        self._tilt_until = 0.0
        self._pulse_until = 0.0
        self._observe_after = float("-inf")
        self._manual_until = None
        self._manual_direction = None
        self._tilt_trial = None
        self._pulse_active = False
        self._settle = self.SETTLE_SECONDS
        self._needs_stop = False
        self._last_pan_sign = 0
        self._last_face_axis = None
        self._motion = MotionFeedback()
        self._reversals = self._face_reversals()
        self._coast_until = None
        self._edge_trial = None
        self._edge_hint = self._edge_version = None
        self._coasted = False
        self._centered = [True, True]
        self._speed = [0.0, 0.0]
        self._error = None
        self._aim_kind = None
        self._control_reason = None
        self._tilt_samples = deque(maxlen=3)
        self._tilt_evidence_sign = 0
        self._tilt_evidence_count = 0
        self._pan_samples = deque(maxlen=3)
        self._evidence_sign = 0
        self._evidence_count = 0
        if autostart:
            self._thread = threading.Thread(target=self._loop, name='gimbal-tracking', daemon=True)
            self._thread.start()

    def _halt(self):
        self._observation_data = None
        self._samples.clear()
        self._manual_until = None
        self._manual_direction = None
        self._tilt_trial = None
        self._needs_stop = True
        self.gimbal.stop()
        self._needs_stop = False
        self._speed = [0.0, 0.0]
        self._pulse_active = False
        self._coast_until = None
        self._edge_trial = None
        self._edge_hint = self._edge_version = None
        self._motion.reset()

    def select(self, index, version):
        with self._lock:
            current = self.camera.get_detection_snapshot()
            now = self.clock()
            resolver = getattr(self.camera, 'get_selection_snapshot', None)
            selected = resolver(version) if resolver else current
            # Validate and associate on a temporary tracker; rejected clicks leave
            # the existing target and pulse untouched.
            candidate = TrackingManager(self.tracker.max_distance,
                                        self.tracker.stale_after, self.tracker.reacquire_for)
            candidate.select(selected, index, version, now)
            state = candidate.update(current, now)
            if state['mode'] != 'TRACKING':
                self._control_reason = None
                raise ValueError('Bersaglio assente, ambiguo o scaduto: seleziona di nuovo')
            index_now = next(i for i, item in enumerate(current['objects'])
                             if item == state['target'])
            self._halt()
            self._last_correction = None
            self.tracker.select(current, index_now, current['version'], now)
            self._error = None
            self._pulse_active = False
            self._pulse_until = 0.0
            self._observe_after = now + self.SETTLE_SECONDS
            self._batch_cache = current
            self._last_stamp = current['captured_at']
            self._clear_detail()
            self._pan_hold = False
            self._last_pan_sign = 0
            self._last_face_axis = None
            self._reversals = self._face_reversals()
            self._coasted = False
            self._centered = [True, True]
            self._reset_pan_filter()
            self._reset_tilt_filter()
            width, height = current['size']
            target = state['target']
            self._aim_kind = target.get('aim_kind', 'box')
            self._remember_face(current, target)
            self._control_reason = None
            point = self._aim_point(target)
            if point is None:
                self._control_reason = self._aim_kind
                return self.snapshot()
            error = (point[0]-width/2)/(width/2)
            tilt_error = (point[1]-height/2)/(height/2)
            if now - self._last_stamp <= self.OBSERVATION_MAX_AGE:
                # The first eligible observation can already be moving inwards.
                if self._aim_kind == 'face':
                    self._motion.update(self._last_stamp, (error, tilt_error),
                                        confirmed=False)
                self._stable_pan_error(error)
                if self.tilt_enabled:
                    self._stable_tilt_error(tilt_error)
            return self.snapshot()

    def jog(self, direction):
        with self._lock:
            if self._stop_event.is_set() or self.tracker.snapshot()['mode'] != 'IDLE':
                raise ValueError('Ferma il tracking per usare la gimbal manuale')
            self._halt()
            self._last_correction = None
            axis, sign = {'left': (0, -1), 'right': (0, 1),
                          'up': (1, -1), 'down': (1, 1)}[direction]
            polarity = self.pan_direction if axis == 0 else self.tilt_direction
            # Keep the effective signal for the whole hold. Renewals only
            # extend the lease and must never weaken or restart the motor.
            speed = self._negative[axis] if sign * polarity < 0 else .20
            if direction == 'up' and speed > 0:
                speed = .28
            self._needs_stop = True
            (self.gimbal.pan if axis == 0 else self.gimbal.tilt)(speed)
            self._manual_direction = direction
            self._speed[axis] = speed
            self._manual_until = self.clock() + (0.035 if axis == 0 else 0.10)
            self._needs_stop = False

    def hold_manual(self, direction, deadline, *, first):
        with self._lock:
            now = self.clock()
            if now >= deadline:
                raise ValueError('Comando scaduto')
            if first:
                self.jog(direction)
            elif self._manual_until is None or now >= self._manual_until:
                # A late heartbeat cannot restart a halted axis.
                raise ValueError('Pressione interrotta')
            self._manual_until = deadline

    def release_manual(self):
        with self._lock:
            if self._manual_until is not None:
                self._halt()

    def stop_tracking(self):
        with self._lock:
            self.tracker.stop()
            self._last_correction = None
            self._batch_cache = None
            self._clear_detail()
            self._control_reason = None
            self._aim_kind = None
            self._pulse_until = 0.0
            self._pulse_active = False
            self._reset_pan_filter()
            self._reset_tilt_filter()
            self._halt()
            return self.snapshot()

    @staticmethod
    def _aim_point(target):
        if target.get('class') == 'person' and 'aim_kind' in target:
            return target.get('aim_center') if target['aim_kind'] == 'face' else None
        return target['center']

    def _clear_detail(self):
        clear = getattr(self.camera, 'clear_detail', None)
        if clear:
            clear()

    def _observation(self, batch, target, point, now):
        detail = getattr(self.camera, 'get_detail_observation', None)
        box = target.get('face_box') if self._aim_kind == 'face' else target.get('box')
        if detail and box:
            result = detail(batch['version'], box, point)
            if result is not None:
                stamp, refined = result
                if batch['captured_at'] < stamp and 0 <= now-stamp <= self.DETAIL_FRESH_SECONDS:
                    return stamp, refined
        return batch['captured_at'], point

    def _reset_pan_filter(self):
        self._release_since = None
        self._release_sign = 0
        self._pan_samples.clear()
        self._evidence_sign = 0
        self._evidence_count = 0

    def _stable_pan_error(self, raw, stamp=None):
        """Called once per eligible detection batch, never per control tick."""
        if abs(raw) <= self.ENTER_DEADBAND:
            self._pan_hold = True
            self._centered[0] = True
            self._reset_pan_filter()
            self._pan_samples.append(raw)
            return None
        if self._pan_hold and stamp is not None:
            # Use elapsed capture time: several fast camera frames can share
            # the same small jitter without proving that the subject departed.
            if abs(raw) <= self.PAN_HOLD_EXIT:
                self._reset_pan_filter()
                return None
            side = 1 if raw > 0 else -1
            if side != self._release_sign:
                self._reset_pan_filter()
                self._release_sign, self._release_since = side, stamp
        self._pan_samples.append(raw)
        filtered = median(self._pan_samples)
        threshold = self.EXIT_DEADBAND if self._centered[0] else self.ENTER_DEADBAND
        if abs(raw) <= threshold or abs(filtered) <= threshold or raw*filtered <= 0:
            self._evidence_sign = 0
            self._evidence_count = 0
            return None
        sign = 1 if raw > 0 else -1
        if sign != self._evidence_sign:
            self._evidence_sign, self._evidence_count = sign, 1
        else:
            self._evidence_count += 1
        # Near the centre require three consistent observations; farther away two.
        needed = 3 if abs(filtered) < 0.25 else 2
        if self._evidence_count < needed:
            return None
        if (self._pan_hold and stamp is not None and abs(raw) < 0.25
                and stamp - self._release_since < self.PAN_HOLD_SECONDS):
            return None
        self._pan_hold = False
        return filtered

    def _reset_tilt_filter(self):
        self._tilt_samples.clear()
        self._tilt_evidence_sign = 0
        self._tilt_evidence_count = 0

    def _stable_tilt_error(self, raw, rate=0.0):
        """Called once per eligible detection batch, never per control tick."""
        if abs(raw) <= self.ENTER_DEADBAND:
            self._centered[1] = True
            self._reset_tilt_filter()
            self._tilt_samples.append(raw)
            return None
        self._tilt_samples.append(raw)
        filtered = median(self._tilt_samples)
        threshold = self.EXIT_DEADBAND if self._centered[1] else self.ENTER_DEADBAND
        if abs(raw) <= threshold or abs(filtered) <= threshold or raw*filtered <= 0:
            self._tilt_evidence_sign = 0
            self._tilt_evidence_count = 0
            return None
        sign = 1 if raw > 0 else -1
        if sign != self._tilt_evidence_sign:
            self._tilt_evidence_sign, self._tilt_evidence_count = sign, 1
        else:
            self._tilt_evidence_count += 1
        # Near the centre require three consistent observations; farther away two.
        moving_away = sign*rate > 0.45
        needed = 3 if abs(filtered) < 0.25 and not moving_away else 2
        return filtered if self._tilt_evidence_count >= needed else None

    def _command(self, error, axis, rate=0.0, gentle=False):
        threshold = self.EXIT_DEADBAND if self._centered[axis] else self.ENTER_DEADBAND
        if abs(error) <= threshold:
            self._centered[axis] = True
            return 0.0
        self._centered[axis] = False
        direction = self.pan_direction if axis == 0 else self.tilt_direction
        desired = error * direction
        previous = self._speed[axis]
        # Cross through neutral rather than abruptly reversing.
        if desired * previous < 0:
            return 0.0
        # Modulate the travel time rather than crossing the negative dead zone.
        if desired < 0:
            # Reserve the higher continuous drive for large horizontal errors.
            if axis == 0 and abs(error) < self.PAN_EDGE:
                return max(-.40, self._negative[axis])
            return self._negative[axis]
        if axis == 1:
            return .20
        outward = math.copysign(1, error)*rate
        if gentle:
            gain = max(0.0, min(1.0, outward))
            return .20*(.78+.22*gain)
        return .20*(1.0+.14*max(-1.0, min(1.0, outward)))

    def _tilt_duration(self, error, now, reversing, visual):
        # Start small. An unchanged error can justify one more 50 Hz period
        # on the NEXT independently confirmed pulse, never an extension.
        short = self.TILT_FINE_SECONDS
        if reversing or visual:
            return short
        budget = self.TILT_FAR_SECONDS if abs(error) >= .55 else short
        if self._tilt_trial is not None:
            started, previous, duration = self._tilt_trial
            if (0 < now-started <= 1.2 and previous*error > 0
                    and abs(error) >= .90*abs(previous)):
                budget = min(.060, max(budget, duration+.020))
        return budget

    @staticmethod
    def _limit_error(filtered, raw):
        if filtered is None:
            return None
        return math.copysign(min(abs(filtered), abs(raw)), raw)

    @staticmethod
    def _approaching_center(error, rate, deadband, age):
        # Account for image age and servo response. A forecast may only veto
        # a pulse, never command one or reverse its direction.
        horizon = min(0.30, 0.15 + max(0.0, age))
        return error * rate < 0 and abs(error) - horizon * abs(rate) <= deadband

    def _axis_feedback(self, axis, raw, filtered, rate, stamp, now, face, deadband):
        """Apply one axis' noise, approach and reversal gates before scheduling."""
        if axis == 1 and not self.tilt_enabled:
            return None, rate, False
        reversal = self._reversals[axis]
        reversing = face and reversal.last * raw < 0
        # Never extrapolate a command. Even a coherent trajectory must
        # already be outside the centre, with extra margin on reversal.
        threshold = .22 if reversing else (.125 if axis == 0 else .11)
        moving = abs(raw) >= threshold and self._motion.outward(axis, reversing=reversing)
        # Pulse freshness is checked again against the entire planned duration.
        at_edge = (axis == 0 and abs(raw) >= self.PAN_EDGE
                   and 0 <= now-stamp <= self.OBSERVATION_MAX_AGE-self.FACE_MAX_PAN_SECONDS)
        if face and not reversal.observe(raw, stamp, at_edge=at_edge) and not moving:
            return None, rate, False
        if self._approaching_center(raw, rate, deadband, now-stamp):
            return None, rate, False
        stable = raw if moving else self._limit_error(filtered, raw)
        if stable is None:
            return None, rate, False
        if moving and axis == 0:
            self._pan_hold = False
        if face:
            # After a recent correction, two fresh post-settle observations
            # can adjust pacing but cannot bypass confirmation or reversal.
            if self._last_face_axis is not None and stamp-self._observe_after < .35 and not reversing:
                moving = moving or self._motion.continuing(axis)
            if at_edge and abs(stable) >= self.PAN_EDGE and raw*rate >= -.02:
                # The clipped box may stop growing. At the side the gentle
                # centre correction can be below the servo's breakaway PWM.
                rate = math.copysign(1.0, raw)
                moving = True
            elif axis == 0 and moving and not reversing:
                # Restore calibrated drive gradually as the offset grows.
                gain = min(1.0, abs(raw)/.30)
                rate = math.copysign(max(abs(rate), gain), raw)
        return stable, rate, moving

    def _face_reversals(self):
        return (DirectionReversal(self.FACE_DEADBAND, 0.19),
                DirectionReversal(self.FACE_TILT_DEADBAND, 0.20))

    def _reset_reversal_evidence(self):
        for reversal in self._reversals:
            reversal.reset_evidence()

    def _face_axis(self, pan_error, tilt_error):
        pan, tilt = abs(pan_error), abs(tilt_error)
        if self._last_face_axis is not None:
            return 1 - self._last_face_axis
        return 1 if tilt >= pan else 0

    def _remember_face(self, batch, target, x=None):
        self._edge_hint = None
        if (target.get('face_source') == 'detected' and target.get('aim_center')
                and target.get('box') and target.get('class') == 'person'
                and sum(o.get('class') == 'person' for o in batch['objects']) == 1):
            error = 2*target['aim_center'][0]/batch['size'][0]-1
            # A more recent video detail can already be back in the centre.
            latest = error if x is None else 2*x/batch['size'][0]-1
            if abs(error) >= self.PAN_EDGE and latest*error > 0 and abs(latest) >= self.PAN_EDGE:
                self._edge_hint = (batch['captured_at'], error, target['box'])

    def _recover_edge(self, batch, target, now):
        """One short pan step using a still-visible body, never its height."""
        hint, self._edge_hint = self._edge_hint, None
        if hint is None or target.get('aim_kind') != 'face_missing' or not target.get('box'):
            return
        seen, previous, old_box = hint
        stamp, width = batch['captured_at'], batch['size'][0]
        horizontal = 2*target['center'][0]/width-1
        if (stamp < self._observe_after or stamp <= seen or now+self.MIN_PULSE_SECONDS-seen > .55
                or not 0 <= now-stamp <= .35 or abs(horizontal) < .60
                or previous*horizontal <= 0 or self._reversals[0].last*horizontal < 0
                or not same_frame_edge(old_box, target['box'], width, margin_fraction=.10)
                or sum(o.get('class') == 'person' for o in batch['objects']) != 1):
            return
        self._edge_version = batch['version']
        self._control_reason = 'face_edge'
        self._start_pan_step(horizontal, now, gentle=False)

    def _record_correction(self, pan, pan_time, tilt=0., tilt_time=0.):
        # A status poll often falls between pulses. Retain the requested
        # command separately from the live output, never replay it.
        self._correction_id += 1
        self._last_correction = {
            'id': self._correction_id,
            'pan_pct': round(pan*100), 'pan_ms': round(pan_time*1000) if pan else 0,
            'tilt_pct': round(tilt*100), 'tilt_ms': round(tilt_time*1000) if tilt else 0,
        }

    def _start_pan_step(self, error, now, *, gentle):
        # Without a current face keep the recovery step at the old limit.
        speed = max(-.40, self._command(error, 0, gentle=gentle))
        if not speed:
            return
        self.gimbal.pan(speed)
        self._speed[0] = speed
        self._record_correction(speed, self.MIN_PULSE_SECONDS)
        self._coast_until = now+self.MIN_PULSE_SECONDS
        self._coasted = True
        self.tracker.camera_moved(self._coast_until)
        self._reversals[0].commanded(error)

    def _coast(self, state, size, now):
        prediction = state.get('prediction')
        if (self._coasted or not prediction or state['reason'] != 'target_missing'
                or now < self._observe_after
                or now-prediction['observed_at'] > self.COAST_MAX_AGE):
            return
        target = state['target']
        aim = self._aim_point(target)
        if aim is None or target.get('face_source') == 'visual':
            return
        center = prediction['center']
        velocity = prediction['velocity']
        point = [a+p-c for a, p, c in zip(aim, center, target['center'])]
        error = [(value-limit/2)/(limit/2) for value, limit in zip(point, size)]
        # No vertical motion on a lost target. The last body velocity
        # cannot tell us whether the face is still above or below centre.
        if (not .28 <= abs(error[0]) <= .86 or max(map(abs, error)) >= .95
                or math.copysign(1, error[0])*velocity[0]/size[0] < .12
                or self._reversals[0].last*error[0] < 0
                or now+self.MIN_PULSE_SECONDS-prediction['observed_at'] > self.COAST_MAX_AGE):
            return
        self._start_pan_step(error[0], now, gentle=True)

    def _finish_coast(self, now):
        settle = self.FACE_TILT_SETTLE_SECONDS if self._speed[1] else self.FACE_SETTLE_SECONDS
        self._halt()
        self._observe_after = now + settle
        self.tracker.camera_moved(self._observe_after)

    def step(self, now=None):
        with self._lock:
            live_clock = now is None
            if live_clock:
                now = self.clock()
            if self._stop_event.is_set() or self._needs_stop:
                self._halt()
                return
            # Stop expired outputs before taking a potentially slow camera lock.
            if self._coast_until is not None and now >= self._coast_until:
                self._finish_coast(now)
            if self._pulse_active:
                for axis, deadline in enumerate((self._pulse_until, self._tilt_until)):
                    if self._speed[axis] and now >= deadline:
                        (self.gimbal.pan if axis == 0 else self.gimbal.tilt)(0.0)
                        self._speed[axis] = 0.0
            if self._manual_until is not None:
                if now >= self._manual_until:
                    self._halt()
                return
            if self.camera is None:
                return
            if not self._pulse_active and self._coast_until is None and not self.tracker.active:
                return
            # At 200 control ticks/s the same detection batch is reused many
            # times. Detail frames and expiry checks still run on every tick.
            version = getattr(self.camera, 'get_detection_version', None)
            batch = self._batch_cache
            if batch is None or version is None or version() != batch['version']:
                batch = self._batch_cache = self.camera.get_detection_snapshot()
            if live_clock:
                now = self.clock()
            state = self.tracker.update(batch, now)
            width, height = batch['size']
            settle = self._settle
            if self._coast_until is not None:
                if now < self._coast_until:
                    if self._edge_version is not None:
                        if state['mode'] == 'TRACKING' and batch['version'] == self._edge_version:
                            return
                    elif state['mode'] == 'LOST' and state['reason'] == 'target_missing':
                        return
                self._finish_coast(now)
            if state['mode'] != 'TRACKING':
                self._edge_trial = self._tilt_trial = None
                self._edge_hint = None
                self._observation_data = None
                self._samples.clear()
                if self._pulse_active:
                    self._observe_after = now + settle
                    self.tracker.camera_moved(self._observe_after)
                    self._halt()
                else:
                    self._coast(state, batch['size'], now)
                self._motion.reset()
                self._reset_reversal_evidence()
                if self._aim_kind is not None:
                    self._clear_detail()
                    self._aim_kind = None
                self._reset_pan_filter()
                self._reset_tilt_filter()
                return
            self._coasted = False
            target = state['target']
            kind = target.get('aim_kind', 'box')
            point = self._aim_point(target)
            face_deadline = target.get('face_valid_until', math.inf)
            if now >= face_deadline:
                kind, point = 'face_missing', None
            if point is None or kind != self._aim_kind:
                self._edge_trial = self._tilt_trial = None
                self._observation_data = None
                self._samples.clear()
                if self._pulse_active:
                    self._observe_after = now + settle
                    self.tracker.camera_moved(self._observe_after)
                    self._halt()
                self._motion.reset()
                self._reset_reversal_evidence()
                if kind != self._aim_kind:
                    self._clear_detail()
                self._reset_pan_filter()
                self._reset_tilt_filter()
                self._centered = [True, True]
                self._aim_kind = kind
                self._control_reason = kind if point is None else None
                if point is None:
                    self._last_stamp = max(self._last_stamp, batch['captured_at'])
                    if kind == 'face_missing':
                        self._recover_edge(batch, target, now)
                    else:
                        self._edge_hint = None
                return
            self._control_reason = None
            face = kind == 'face'
            pan_deadband = self.FACE_DEADBAND if face else self.ENTER_DEADBAND
            tilt_deadband = self.FACE_TILT_DEADBAND if face else self.ENTER_DEADBAND
            stamp, (x, y) = self._observation(batch, target, point, now)
            if (stamp > self._last_stamp and stamp >= self._observe_after
                    and 0 <= now-stamp <= self.OBSERVATION_MAX_AGE):
                self._remember_face(batch, target, x)
                self._samples.append((now, stamp > batch['captured_at']))
                self._observation_data = (stamp, round(x-width/2), round(y-height/2))
            error = (x-width/2)/(width/2)
            tilt_error = (y-height/2)/(height/2)
            if self._pulse_active:
                # Stop each axis against its own error and deadline. New images
                # can stop a pulse early but never extend or restart it.
                for axis, raw, initial, until, deadband in (
                    (0, error, self._pulse_error, self._pulse_until, pan_deadband),
                    (1, tilt_error, self._tilt_error, self._tilt_until, tilt_deadband),
                ):
                    if not self._speed[axis]:
                        continue
                    crossed = stamp >= self._last_stamp and raw * initial < 0
                    centered = stamp >= self._last_stamp and abs(raw) <= deadband
                    # Brake while there is still room to coast mechanically.
                    # Only a genuinely new frame taken during this pulse counts.
                    closing = (axis == 1 and stamp > max(self._pulse_started, self._last_stamp)
                               and abs(raw) < min(.30, .50*abs(initial)))
                    if now >= until or centered or crossed or closing:
                        command = self.gimbal.pan if axis == 0 else self.gimbal.tilt
                        command(0.0)
                        self._speed[axis] = 0.0
                        if axis == 1 and (centered or crossed or closing):
                            self._tilt_trial = None
                        if centered or crossed:
                            self._centered[axis] = True
                            if axis == 0:
                                self._pan_hold = True
                self._last_stamp = max(stamp, self._last_stamp)
                if not any(self._speed):
                    self._pulse_active = False
                    # Camera movement by either axis invalidates pre-stop images.
                    self._observe_after = now + settle
                    self.tracker.camera_moved(self._observe_after)
                    self._motion.reset()
                    self._reset_pan_filter()
                    self._reset_tilt_filter()
                return
            if stamp <= self._last_stamp or stamp < self._observe_after:
                return
            self._last_stamp = stamp
            confirmed = now-stamp <= self.MOTION_MAX_AGE and target.get('face_source') != 'visual'
            pan_rate, tilt_rate = self._motion.update(stamp, (error, tilt_error), confirmed=confirmed)
            pan_sample = 0.0 if face and abs(error) <= pan_deadband else error
            tilt_sample = 0.0 if face and abs(tilt_error) <= tilt_deadband else tilt_error
            if abs(tilt_sample) <= tilt_deadband:
                self._tilt_trial = None
            stable_error = self._stable_pan_error(pan_sample, stamp)
            stable_tilt = self._stable_tilt_error(tilt_sample, tilt_rate if face else 0.0) if self.tilt_enabled else None
            stable_error, pan_rate, moving_pan = self._axis_feedback(
                0, error, stable_error, pan_rate, stamp, now, face, pan_deadband)
            stable_tilt, tilt_rate, moving_tilt = self._axis_feedback(
                1, tilt_error, stable_tilt, tilt_rate, stamp, now, face, tilt_deadband)
            # Give pan the first correction near a side, then alternate.
            # A persistent side offset must not lock out the vertical axis.
            if (abs(error) < self.PAN_EDGE or target.get('face_source') != 'detected'
                    or (self._edge_trial and self._edge_trial[1]*error <= 0)):
                self._edge_trial = None
            just_panned_here = self._edge_trial is not None and now-self._edge_trial[0] <= 1.2
            if (face and stable_error is not None and abs(error) >= self.PAN_EDGE
                    and abs(tilt_error) < .60 and not just_panned_here):
                stable_tilt = None
            if (face and stable_error is not None and stable_tilt is not None
                    and not (moving_pan and moving_tilt)):
                if self._face_axis(stable_error, stable_tilt) == 0:
                    stable_tilt = None
                else:
                    stable_error = None
            pan = 0.0 if stable_error is None else self._command(stable_error, 0, pan_rate, face)
            tilt = 0.0 if stable_tilt is None else self._command(stable_tilt, 1, tilt_rate)
            if stable_error is not None:
                error = stable_error
            if stable_tilt is not None:
                tilt_error = stable_tilt
            if pan == 0 and tilt == 0:
                return
            # Effective servo commands with proportional duration instead of a
            # ramp trapped inside the servo's dead zone.
            scale = min(1.0, max(0.0, (abs(error)-pan_deadband)/0.60))
            pan_max = self.FACE_MAX_PAN_SECONDS if face else self.MAX_PULSE_SECONDS
            duration = self.MIN_PULSE_SECONDS + scale*(pan_max-self.MIN_PULSE_SECONDS)
            if face and pan < 0 and abs(error) < .55 and not moving_pan and error*pan_rate < .12:
                duration = self.MIN_PULSE_SECONDS
            # After a successful correction, use a single servo frame for fine adjustment.
            if pan and abs(error) < 0.32 and error * pan_rate < -0.02:
                duration = self.MIN_PULSE_SECONDS
            if (pan and self._last_pan_sign == (1 if pan > 0 else -1)
                    and abs(error) < 0.25 and abs(error) < 0.7 * abs(self._pulse_error)):
                duration = self.MIN_PULSE_SECONDS
            reversing_tilt = face and self._reversals[1].last*tilt_error < 0
            tilt_duration = self._tilt_duration(
                tilt_error, now, reversing_tilt, target.get('face_source') == 'visual')
            sign = 1 if pan > 0 else -1 if pan < 0 else 0
            if sign and self._last_pan_sign and sign != self._last_pan_sign:
                duration = self.MIN_PULSE_SECONDS
            # Clockwise (1550 us) produces more travel on this gimbal.
            # Keep at least one nominal 50 Hz PWM period.
            if pan > 0:
                duration = max(0.020, duration * 0.75)
            # At the edge, allow two PWM periods on a confirmed outward
            # trajectory or after a fresh measurement of little progress.
            if (pan and face and abs(error) >= self.PAN_EDGE and
                    target.get('face_source') == 'detected' and
                    self._motion.outward(0) and self._reversals[0].last*error >= 0):
                duration = self.EDGE_RETRY_SECONDS
            if (pan and just_panned_here and abs(error) >= .90*abs(self._edge_trial[1])
                    and error*pan_rate >= -.02):
                duration = self.EDGE_RETRY_SECONDS
            deadline = min(batch['captured_at'] + self.tracker.stale_after, face_deadline)
            deadline = min(deadline, stamp + self.OBSERVATION_MAX_AGE)
            required = max(duration if pan else 0.0, tilt_duration if tilt else 0.0)
            if deadline-now < required:
                self._halt()
                return
            if sign:
                self._last_pan_sign = sign
            settle = self.SETTLE_SECONDS
            if face:
                self._last_face_axis = 1 if tilt else 0
                # An orthogonal correction must not restart the opposite-side
                # timer indefinitely. Velocity and sample filters are still
                # invalidated for both axes at every stop.
                for axis, speed in enumerate((pan, tilt)):
                    if not speed:
                        self._reversals[axis].other_axis_moved()
                if pan:
                    self._reversals[0].commanded(error)
                    if not moving_pan:
                        settle = self.FACE_SETTLE_SECONDS
                if tilt:
                    self._reversals[1].commanded(tilt_error)
                    settle = self.FACE_TILT_SETTLE_SECONDS
            self._settle = settle
            self.tracker.camera_moved(now+required+settle)
            self._pulse_started = now
            self._pulse_until = now + duration
            self._tilt_until = now + tilt_duration
            self._tilt_error = tilt_error
            self._pulse_error = error
            self._pulse_active = True
            self._edge_trial = None
            if (pan and face and abs(error) >= self.PAN_EDGE
                    and target.get('face_source') == 'detected'):
                self._edge_trial = (now, error)
            if pan:
                self._tilt_trial = None
                self.gimbal.pan(pan)
            if tilt:
                self.gimbal.tilt(tilt)
                self._tilt_trial = None if target.get('face_source') == 'visual' else (now, tilt_error, tilt_duration)
            self._speed = [pan, tilt]
            self._record_correction(pan, duration, tilt, tilt_duration)
            self._error = None

    def _next_wait(self):
        """Do not add another full poll interval just before a pulse ends."""
        with self._lock:
            if self._manual_until is not None:
                return min(self.PERIOD, max(0.0, self._manual_until-self.clock()))
            if self._coast_until is not None:
                return min(self.PERIOD, max(0.0, self._coast_until-self.clock()))
            if not self._pulse_active:
                return self.PERIOD
            deadline = min(self._pulse_until if self._speed[0] else math.inf,
                           self._tilt_until if self._speed[1] else math.inf)
            return min(self.PERIOD, max(0.0, deadline - self.clock()))

    def _loop(self):
        try:
            while not self._stop_event.is_set():
                try:
                    self.step()
                except Exception as exc:
                    with self._lock:
                        self._error = str(exc)
                        self.tracker.stop()
                        try:
                            self._halt()
                        except Exception:
                            log.exception('Impossibile inviare il neutro al gimbal')
                    log.exception('Tracking arrestato per errore')
                self._stop_event.wait(self._next_wait())
        finally:
            try:
                self._halt()
            except Exception:
                log.exception('Arresto finale gimbal fallito')

    def snapshot(self):
        with self._lock:
            observation = None
            now = self.clock()
            recent = [detail for received, detail in self._samples if 0 <= now-received < 1]
            if self._observation_data is not None:
                stamp, dx, dy = self._observation_data
                age = now - stamp
                if 0 <= age <= self.OBSERVATION_MAX_AGE:
                    observation = {'dx_px': dx, 'dy_px': dy, 'age_ms': round(age * 1000)}
            return {**self.tracker.snapshot(), 'actuation': 'enabled', 'observation': observation,
                    'samples_1s': len(recent), 'detail_samples_1s': sum(recent),
                    'manual_direction': self._manual_direction,
                    'last_correction': self._last_correction.copy() if self._last_correction else None,
                    'pan_speed': self._speed[0], 'tilt_speed': self._speed[1],
                    'tilt_enabled': self.tilt_enabled, 'error': self._error,
                    'aim_kind': self._aim_kind, 'control_reason': self._control_reason}

    def stop(self):
        self._stop_event.set()
        try:
            self.stop_tracking()
        finally:
            if self._thread and self._thread is not threading.current_thread():
                self._thread.join(timeout=2)
                if self._thread.is_alive():
                    raise RuntimeError('Il thread gimbal non si è arrestato')
