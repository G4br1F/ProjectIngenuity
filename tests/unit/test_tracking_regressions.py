"""Replays of delayed frames, direction changes and competing detections."""
import time
import threading
from collections import deque
from unittest.mock import Mock

import pytest

from ingenuity.hardware.pan_tracker import PanTracker
from ingenuity.navigation.drive import approach
from ingenuity.vision.camera import Camera
from ingenuity.vision.tracking import TrackingManager
from test_faces import face_target
from test_tracking import Gimbal, batch, obj, setup


@pytest.mark.parametrize('axis,sign', [(0, 1), (0, -1), (1, 1), (1, -1)])
def test_inward_motion_with_inference_latency_defers_servo_until_subject_stops(axis, sign):
    cam, gimbal, _, control = setup(tilt_enabled=True)

    def publish(version, stamp, offset):
        target = face_target(270)
        target['aim_center'][axis] += sign * offset
        cam.batch = batch(version, stamp, [target])

    # The next image is already 150 ms old when processed. Extrapolation
    # reaches centre before another full correction could take effect.
    publish(2, 10, [300, 160][axis])
    control.select(0, 2)
    for version, stamp, offset in [(3, 10.1, [170, 90][axis]), (4, 10.2, [100, 52][axis])]:
        publish(version, stamp, offset)
        control.step(stamp + .15)
        assert gimbal.speed == [0, 0]
    # A subject that stops outside the deadband must still be followed.
    for version in range(5, 11):
        stamp = 10.2 + (version-4)*.1
        publish(version, stamp, [100, 52][axis])
        control.step(stamp+.15)
        if gimbal.speed[axis]:
            break
    assert gimbal.speed[axis] * sign < 0


def moving_tracker():
    manager = TrackingManager()
    manager.select(batch(1, 10, [obj(200)]), 0, 1, 10)
    for version, stamp, x in [(2, 10.2, 280), (3, 10.4, 360)]:
        manager.update(batch(version, stamp, [obj(x)]), stamp)
    return manager


def test_crossing_nearest_candidate_disagrees_with_motion():
    manager = moving_tracker()
    state = manager.update(batch(4, 10.6, [obj(365), obj(440)]), 10.6)
    assert state['mode'] == 'LOST' and state['reason'] == 'ambiguous_target'
    assert state['prediction'] is None
    # An empty subsequent frame must not resurrect the ambiguous trajectory.
    state = manager.update(batch(5, 10.7, []), 10.7)
    assert state['prediction'] is None


def test_ambiguity_does_not_authorize_blind_motion_later():
    manager = moving_tracker()
    assert manager.update(batch(4, 10.5, [obj(390), obj(395)]), 10.5)['reason'] == 'ambiguous_target'
    assert manager.update(batch(5, 10.6, []), 10.6)['prediction'] is None


def test_prediction_discarded_after_camera_moves_during_loss():
    cam, gimbal, tracker, control = setup()
    cam.batch = batch(2, 10, [obj(440, 270, 'cup')])
    control.select(0, 2)
    for version, stamp, x in [(3, 10.1, 480), (4, 10.2, 530), (5, 10.4, None)]:
        cam.batch = batch(version, stamp, [] if x is None else [obj(x, 270, 'cup')])
        control.step(stamp+.001)
    assert gimbal.speed[0] != 0
    control.step(10.43)
    assert gimbal.speed == [0, 0] and tracker.snapshot()['prediction'] is None
    cam.batch = batch(6, 11, [obj(900, 270, 'cup')])
    control.step(11.01)
    assert tracker.snapshot()['mode'] == 'LOST'


@pytest.mark.parametrize('kind', ['face_pending', 'face_missing', 'face_ambiguous', 'face_rejected'])
def test_approach_waits_for_confirmed_face(kind):
    target = face_target(kind=kind)
    state = dict(mode='TRACKING', version=1, target=target)
    assert approach(state, batch(), dict(pan_deg=0, range_cm=90), 10.1)[0] == 'stop'


def test_approach_checks_face_expiry_even_if_body_is_fresh():
    target = dict(face_target(270), face_valid_until=10.2)
    state = dict(mode='TRACKING', version=1, target=target)
    sensors = dict(pan_deg=0, range_cm=90)
    assert approach(state, batch(), sensors, 10.1)[0] == 'forward'
    assert approach(state, batch(), sensors, 10.2)[0] == 'stop'


def test_idle_does_not_poll_camera_and_active_cache_still_expires():
    camera = Camera.__new__(Camera)
    camera._condition = threading.Condition()
    camera._anchor_frame = None
    camera._selection_history = deque(maxlen=32)
    camera.get_detection_snapshot = Mock(wraps=camera.get_detection_snapshot)
    now = time.monotonic()
    camera._batch = batch(1, now, [obj(480)])
    control = PanTracker(camera, Gimbal(), TrackingManager(), autostart=False, clock=lambda: now)
    for _ in range(25):
        control.step(now)
    assert not camera.get_detection_snapshot.called
    control.select(0, 1)
    camera._batch = batch(2, now+.10, [obj(480)])
    for i in range(50):
        control.step(now+.11+.005*i)
    assert camera.get_detection_snapshot.call_count <= 2
    control.step(now+2)
    assert control.snapshot()['mode'] == 'LOST'


def test_observation_uses_fresh_detail_then_disappears_on_loss_and_stop():
    cam, gimbal, _, control = setup()
    target = dict(face_target(270), face_box=[440, 230, 520, 310])
    cam.batch = batch(2, 10, [target])
    control.select(0, 2)
    cam.get_detection_version = lambda: cam.batch['version']
    cam.get_detail_observation = lambda *args: (10.08, (465, 280))
    control.clock = lambda: 10.1
    control.step()
    assert control.snapshot()['observation'] == {'dx_px': -15, 'dy_px': 10, 'age_ms': 20}
    control.clock = lambda: 10.6
    assert control.snapshot()['observation'] is None
    cam.batch = batch(3, 10.6, [])
    control.step()
    assert control.snapshot()['observation'] is None
    assert control.stop_tracking()['observation'] is None


def test_expired_coast_is_stopped_before_polling_camera():
    cam, gimbal, tracker, control = setup()
    control._coast_until = 10.1
    control._coasted = True
    control._speed[1] = .2
    gimbal.tilt(.2)
    old = cam.get_detection_snapshot

    def snapshot():
        assert gimbal.speed == [0, 0]
        return old()

    cam.get_detection_snapshot = snapshot
    control.step(10.101)
    assert control._observe_after == pytest.approx(10.281)
