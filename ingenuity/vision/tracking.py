"""Versioned target selection and conservative association of detections."""
from copy import deepcopy
import math
import threading
import time


def same_frame_edge(a, b, extent, *, vertical=False, margin_fraction=.03):
    """Two overlapping body boxes near the same side of the image."""
    if vertical:
        a = a[1], a[0], a[3], a[2]
        b = b[1], b[0], b[3], b[2]
    margin = margin_fraction*extent
    if not (max(a[0], b[0]) <= margin or min(a[2], b[2]) >= extent-1-margin):
        return False
    overlap_x = min(a[2], b[2])-max(a[0], b[0])
    overlap_y = min(a[3], b[3])-max(a[1], b[1])
    widths = a[2]-a[0], b[2]-b[0]
    heights = a[3]-a[1], b[3]-b[1]
    return (min(widths) >= .20*max(widths) and overlap_x >= .75*min(widths)
            and overlap_y >= .70*max(heights))


class TrackingManager:
    def __init__(self, max_match_distance=180, stale_after=1.5, reacquire_for=3.0):
        self._lock = threading.RLock()
        self.max_distance = max_match_distance
        self.stale_after = stale_after
        self.reacquire_for = reacquire_for
        self._mode = 'IDLE'
        self._target = None
        self._last_seen = None
        self._version = -1
        self._reason = None
        self._lost_at = None
        self._ambiguous_loss = False
        self._velocity = None
        self._motion_samples = 0
        self._camera_settled_at = -math.inf
        self._prediction = None

    @property
    def active(self):
        with self._lock:
            return self._mode != 'IDLE'

    def _fresh(self, batch, now):
        stamp = batch.get('captured_at')
        return stamp is not None and 0 <= now - stamp <= self.stale_after

    def select(self, batch, index, version, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if version != batch['version']:
                raise ValueError('Lista aggiornata: seleziona nuovamente il bersaglio')
            if not self._fresh(batch, now):
                raise ValueError('Detection troppo vecchia: attendi una nuova osservazione')
            if type(index) is not int or not 0 <= index < len(batch['objects']):
                raise ValueError('Indice target non valido')
            target = batch['objects'][index]
            if 'class' not in target or len(target.get('center', [])) != 2:
                raise ValueError('Detection priva di classe o centro')
            self._target = deepcopy(target)
            self._mode = 'TRACKING'
            self._version = version
            self._last_seen = batch['captured_at']
            self._reset_motion()
            self._camera_settled_at = -math.inf
            self._reason = None
            self._lost_at = None
            self._ambiguous_loss = False
            return self.snapshot()

    def stop(self):
        with self._lock:
            self._mode, self._target, self._last_seen = 'IDLE', None, None
            self._reset_motion()
            self._camera_settled_at = -math.inf
            self._reason = None
            self._lost_at = None
            self._ambiguous_loss = False
            return self.snapshot()

    def update(self, batch, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            if self._mode == 'IDLE' or self._target is None:
                return self.snapshot()
            if not self._fresh(batch, now):
                self._reset_motion()
                if self._lost_at is None:
                    self._lost_at = now
                self._mode, self._reason = 'LOST', 'stale_detection'
                return self.snapshot()
            if batch['version'] == self._version:
                return self.snapshot()
            self._version = batch['version']
            if self._mode == 'LOST' and self._lost_at is not None and now - self._lost_at > self.reacquire_for:
                self._reason = 'reselect_required'
                self._reset_motion()
                return self.snapshot()
            x, y = self._target['center']
            elapsed = batch['captured_at'] - self._last_seen
            recovering = self._mode == 'LOST'
            forecast = self._forecast(batch['captured_at'], batch['size'])
            predicted = forecast['center'] if forecast and (recovering or elapsed <= 0.5) else None
            candidates = []
            for item in batch['objects']:
                if item.get('class') != self._target['class']:
                    continue
                cx, cy = item['center']
                distance = math.hypot(cx - x, cy - y)
                # Gate large changes in size as well as position.
                old_box, box = self._target.get('box'), item.get('box')
                overlap_match = False
                motion_match = False
                if old_box and box:
                    old_area = max(1, (old_box[2]-old_box[0]) * (old_box[3]-old_box[1]))
                    area = max(1, (box[2]-box[0]) * (box[3]-box[1]))
                    if not 0.4 <= area / old_area <= 2.5:
                        # Only a single, recently observed person can pass the
                        # size gate by clipping at the same image boundary.
                        if (item['class'] != 'person' or recovering or not 0 < elapsed <= .50
                                or distance > self.max_distance
                                or sum(o.get('class') == 'person' for o in batch['objects']) != 1):
                            continue
                        width, height = batch['size']
                        if not (same_frame_edge(old_box, box, width)
                                or same_frame_edge(old_box, box, height, vertical=True)):
                            continue
                    intersection = (max(0, min(old_box[2], box[2])-max(old_box[0], box[0])) *
                                    max(0, min(old_box[3], box[3])-max(old_box[1], box[1])))
                    iou = intersection / max(1, old_area + area - intersection)
                    # Large visible targets can shift their box centre by more
                    # than 180 px while still substantially overlapping.
                    diagonal = math.hypot(old_box[2]-old_box[0], old_box[3]-old_box[1])
                    overlap_match = iou >= 0.25 and distance <= 0.60 * diagonal
                    if predicted is not None:
                        residual = math.hypot(cx-predicted[0], cy-predicted[1])
                        if recovering:
                            tolerance = min(0.65*self.max_distance, max(0.65*diagonal, 36+26*elapsed))
                            motion_match = self._motion_samples >= 2 and residual <= tolerance
                        elif distance <= 1.5 * self.max_distance:
                            motion_match = residual <= min(0.25*self.max_distance, 0.35*diagonal)
                if distance <= self.max_distance or overlap_match or motion_match:
                    candidates.append((distance, item))
            candidates.sort(key=lambda pair: pair[0])
            # Do not guess between two similarly plausible objects of the same class.
            ambiguous = len(candidates) > 1 and (
                candidates[1][0] - candidates[0][0] < 25 or
                any(distance > self.max_distance for distance, _ in candidates))
            if (not ambiguous and len(candidates) > 1 and predicted is not None
                    and self._motion_samples >= 2):
                # If two consecutive displacements support a different match
                # than nearest-neighbour association, wait for a clearer frame.
                residuals = [math.dist(item['center'], predicted) for _, item in candidates]
                ambiguous = min(residuals[1:]) < residuals[0] + 25
            if not candidates or ambiguous:
                if self._lost_at is None:
                    self._lost_at = now
                self._mode = 'LOST'
                self._reason = 'ambiguous_target' if ambiguous else 'target_missing'
                # Keep the association hint for reacquisition, but never move
                # blindly after an ambiguous frame, even if the next is empty.
                self._ambiguous_loss |= ambiguous
                self._prediction = forecast if not self._ambiguous_loss and self._motion_samples >= 2 else None
            else:
                self._target = deepcopy(candidates[0][1])
                cx, cy = self._target['center']
                if not recovering and self._last_seen >= self._camera_settled_at and 0.03 <= elapsed <= 0.5:
                    rate = ((cx-x)/elapsed, (cy-y)/elapsed)
                    if self._velocity is not None:
                        rate = tuple(0.70*new+0.30*old for new, old in zip(rate, self._velocity))
                    self._velocity = rate
                    self._motion_samples += 1
                else:
                    self._reset_motion()
                self._prediction = None
                self._last_seen = batch['captured_at']
                self._mode, self._reason = 'TRACKING', None
                self._lost_at = None
                self._ambiguous_loss = False
            return self.snapshot()

    def _reset_motion(self):
        self._velocity = None
        self._motion_samples = 0
        self._prediction = None

    def camera_moved(self, settled_at):
        """Discard image velocity measured across a commanded camera movement."""
        with self._lock:
            self._camera_settled_at = settled_at
            self._reset_motion()

    def _forecast(self, stamp, size):
        if self._velocity is None:
            return None
        age = stamp-self._last_seen
        if not 0 < age <= self.reacquire_for:
            return None
        x, y = self._target['center']
        width, height = size
        vx, vy = self._velocity
        speed = math.hypot(vx/width, vy/height)
        if speed < 0.06:
            return None
        travel = min(age, 1.5, 0.7/speed)
        center = [x+vx*travel, y+vy*travel]
        return {'center': center, 'velocity': [vx, vy], 'observed_at': self._last_seen}

    def snapshot(self):
        with self._lock:
            return {'mode': self._mode, 'target': deepcopy(self._target),
                    'version': self._version, 'reason': self._reason,
                    'prediction': deepcopy(self._prediction)}
