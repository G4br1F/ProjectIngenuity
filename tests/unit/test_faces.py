from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import cv2
import pytest
from ingenuity.vision.faces import FaceLocator
from ingenuity.vision.tracking import TrackingManager
from test_tracking import setup, batch, obj


def test_installed_opencv_loads_frontal_face_cascade(monkeypatch):
    monkeypatch.setenv('FACE_DETECTOR', 'haar')
    monkeypatch.setenv('TRACK_FACE_ENABLED', '1')
    monkeypatch.delenv('FACE_CASCADE_PATH', raising=False)
    locator = FaceLocator(cv2)
    assert locator.error is None, locator.error
    assert locator.detector is not None
    assert not locator.detector.empty()


def test_association_preserves_body_center_and_ignores_nonpeople():
    people = [obj(480, 270), obj(480, 270, 'tv')]
    body = deepcopy(people[0])
    FaceLocator.associate(people, [[450, 235, 470, 255]])
    assert people[0]['center'] == body['center']
    assert people[0]['box'] == body['box']
    assert people[0]['aim_center'] == [460, 245]
    assert 'aim_kind' not in people[1]


def test_overlapping_people_and_multiple_faces_are_rejected():
    people = [obj(480), obj(485)]
    FaceLocator.associate(people, [[460, 250, 480, 270]])
    assert all('aim_center' not in p for p in people)
    people = [obj(480)]
    FaceLocator.associate(people, [[450, 240, 465, 255], [480, 250, 495, 265]])
    assert people[0]['aim_kind'] == 'face_ambiguous'
    assert 'aim_center' not in people[0]


def test_missing_face_clears_previous_reference():
    people = [obj(480)]
    FaceLocator.associate(people, [[460, 250, 480, 270]])
    FaceLocator.associate(people, [])
    assert people[0]['aim_kind'] == 'face_missing'
    assert 'face_box' not in people[0] and 'aim_center' not in people[0]


def face_target(y=100, kind='face'):
    target = obj(480, 270)
    target['box'] = [350, 40, 610, 530]
    target['aim_kind'] = kind
    if kind == 'face':
        target['aim_center'] = [480, y]
    return target


def test_person_body_association_not_affected_by_face_position():
    tracker = TrackingManager()
    tracker.select(batch(1, 10, [face_target(100)]), 0, 1, 10)
    assert tracker.update(batch(2, 10.1, [face_target(400)]), 10.1)['mode'] == 'TRACKING'


def test_face_controls_tilt_when_body_centered_and_loss_stops():
    cam, g, tracker, c = setup(tilt_enabled=True)
    cam.batch = batch(2, 10, [face_target()])
    c.select(0, 2)
    cam.batch = batch(3, 10.07, [face_target()])
    c.step(10.08)
    assert g.speed == [0, .2]
    cam.batch = batch(4, 10.09, [face_target(kind='face_missing')])
    c.step(10.10)
    assert g.speed == [0, 0]
    assert tracker.snapshot()['mode'] == 'TRACKING'
    assert c.snapshot()['control_reason'] == 'face_missing'
    # Face returns: require fresh evidence, do not reuse old face or body centre.
    for version in (5, 6):
        stamp = 10 + version*.1
        cam.batch = batch(version, stamp, [face_target()])
        c.step(stamp+.01)
        assert g.speed == [0, 0]
    cam.batch = batch(7, 10.7, [face_target()])
    c.step(10.71)
    assert g.speed == [0, .2]
    c.stop_tracking()
    assert g.speed == [0, 0]


def test_missing_cascade_is_explicit_and_does_not_authorize_person_motion(monkeypatch):
    monkeypatch.setenv('FACE_DETECTOR', 'haar')
    monkeypatch.setenv('TRACK_FACE_ENABLED', '1')
    monkeypatch.setenv('FACE_CASCADE_PATH', '/nonexistent/cascade.xml')
    locator = FaceLocator(cv2)
    targets = [obj()]
    locator.enrich(np.zeros((60, 100, 3), dtype=np.uint8), targets)
    assert locator.error
    assert targets[0]['aim_kind'] == 'face_missing'


def test_coordinates_rescaled_to_original_frame(monkeypatch):
    monkeypatch.setenv('FACE_DETECTOR', 'haar')
    monkeypatch.setenv('TRACK_FACE_ENABLED', '0')
    locator = FaceLocator(cv2)
    locator.enabled = True
    def detect(gray, **kwargs):
        assert gray.shape == (360, 640)
        return [(200, 100, 40, 40)]
    locator.detector = SimpleNamespace(detectMultiScale=detect)
    targets = [obj()]
    targets[0]['box'] = [200, 100, 500, 500]
    locator.enrich(np.zeros((540, 960, 3), dtype=np.uint8), targets)
    assert targets[0]['face_box'] == [300, 150, 360, 210]
    assert targets[0]['aim_center'] == [330, 180]


def test_detector_failure_keeps_yolo_objects(monkeypatch):
    monkeypatch.setenv('FACE_DETECTOR', 'haar')
    monkeypatch.setenv('TRACK_FACE_ENABLED', '0')
    locator = FaceLocator(cv2)
    locator.enabled = True
    def fail(*args, **kwargs):
        raise RuntimeError('test face failure')
    locator.detector = SimpleNamespace(detectMultiScale=fail)
    targets = [obj()]
    locator.enrich(np.zeros((60, 100, 3), dtype=np.uint8), targets)
    assert targets[0]['class'] == 'person'
    assert targets[0]['aim_kind'] == 'face_missing'
    assert locator.error == 'test face failure'


@pytest.mark.parametrize('point, expected', [
    ([700, 270], [-.40, 0]),
    ([480, 70], [0, .20]),
])
def test_face_uses_shorter_pan_and_calibrated_tilt_pulse(point, expected):
    cam, gimbal, _, control = setup(tilt_enabled=True)
    target = face_target()
    target['aim_center'] = point
    cam.batch = batch(2, 10, [target])
    control.select(0, 2)
    cam.batch = batch(3, 10.07, [target])
    control.step(10.08)
    assert gimbal.speed == expected
    if expected[0]:
        assert control._pulse_until == pytest.approx(10.100)
    else:
        assert control._tilt_until-10.08 == pytest.approx(.060)


def test_face_brakes_inside_wider_center_and_waits_for_post_motion_frame():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    cam.batch = batch(2, 10, [face_target()])
    control.select(0, 2)
    cam.batch = batch(3, 10.07, [face_target()])
    control.step(10.08)
    assert gimbal.speed == [0, .2]
    # The face is still above geometric center; braking already applies.
    cam.batch = batch(4, 10.10, [face_target(250)])
    control.step(10.11)
    assert gimbal.speed == [0, 0]
    assert control._observe_after == pytest.approx(10.29)
    for version, stamp in enumerate((10.13, 10.24, 10.28, 10.30, 10.40, 10.50, 10.60), 5):
        cam.batch = batch(version, stamp, [face_target(410)])
        control.step(stamp+.001)
        assert gimbal.speed == [0, 0]
    cam.batch = batch(version+1, 10.65, [face_target(410)])
    control.step(10.651)
    assert gimbal.speed == [0, -.38]


def test_face_will_not_act_on_delayed_inference():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    cam.batch = batch(2, 10, [face_target()])
    control.select(0, 2)
    cam.batch = batch(3, 10.07, [face_target()])
    control.step(10.6)
    assert gimbal.speed == [0, 0]


def test_stationary_pan_overshoot_does_not_repeat_after_reversal():
    cam, gimbal, _, control = setup(tilt_enabled=True)

    def publish(version, stamp, x):
        target = face_target(270)
        target['aim_center'] = [x, 270]
        cam.batch = batch(version, stamp, [target])
        control.step(stamp+.005)

    publish(2, 10, 700)
    control.select(0, 2)
    publish(3, 10.07, 700)
    assert gimbal.speed[0] < 0
    control.step(10.11)
    for version, stamp in enumerate((10.24, 10.34, 10.44, 10.54, 10.64), 4):
        publish(version, stamp, 300)
    assert gimbal.speed[0] > 0
    control.step(10.68)

    # A stationary face on the other side must not cause another reversal.
    for version, stamp in enumerate((10.81, 10.91, 11.01, 11.11, 11.21), 9):
        publish(version, stamp, 700)
        assert gimbal.speed == [0, 0]
    publish(14, 11.31, 780)
    assert gimbal.speed[0] < 0


def test_tilt_tracks_rising_face_without_extra_boost():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    cam.batch = batch(2, 10, [face_target(270)])
    control.select(0, 2)
    cam.batch = batch(3, 10.10, [face_target(215)])
    control.step(10.11)
    assert gimbal.speed == [0, 0]
    cam.batch = batch(4, 10.20, [face_target(185)])
    control.step(10.21)
    assert gimbal.speed[0] == 0
    assert gimbal.speed[1] == .20
    assert control._tilt_until == pytest.approx(10.25)


def test_horizontal_pulse_grows_at_constant_drive_when_face_moves_away():
    def command(next_x):
        cam, gimbal, _, control = setup()
        target = face_target(270)
        cam.batch = batch(2, 10, [target])
        control.select(0, 2)
        target['aim_center'] = [620, 270]
        cam.batch = batch(3, 10.10, [target])
        control.step(10.11)
        target['aim_center'] = [next_x, 270]
        cam.batch = batch(4, 10.20, [target])
        control.step(10.21)
        assert gimbal.speed == [-.40, 0]
        return control._pulse_until - 10.21

    assert .0199 < command(620) < command(720) <= .026


def test_stationary_tilt_overshoot_does_not_repeat_after_reversal_and_dropouts():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    cam.batch = batch(2, 10, [face_target(110)])
    control.select(0, 2)

    def publish(version, stamp, y):
        target = face_target(y) if y is not None else face_target(kind='face_missing')
        cam.batch = batch(version, stamp, [target])
        control.step(stamp + .005)

    publish(3, 10.07, 110)
    assert gimbal.speed == [0, .20]
    control.step(10.18)

    # A small overshoot does not justify another correction.
    for version, stamp in enumerate((10.37, 10.47, 10.57, 10.67, 10.77), 4):
        publish(version, stamp, 310)
        assert gimbal.speed == [0, 0]

    # A dropout breaks the confirmation window for a reversal.
    for version, (stamp, y) in enumerate([(10.87, 425), (10.97, None),
                                           (11.07, 425), (11.17, 425),
                                           (11.27, 425), (11.37, 425)], 9):
        publish(version, stamp, y)
        assert gimbal.speed == [0, 0]
    publish(15, 11.52, 425)
    assert gimbal.speed == [0, -.38]
    control.step(11.64)

    for version, stamp in enumerate((11.84, 11.94, 12.04, 12.14, 12.24), 16):
        publish(version, stamp, 110)
        assert gimbal.speed == [0, 0]
    publish(21, 12.34, 72)
    assert gimbal.speed == [0, .20]


def test_tilt_follows_a_real_descent_soon_after_rising():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    cam.batch = batch(2, 10, [face_target(110)])
    control.select(0, 2)
    cam.batch = batch(3, 10.1, [face_target(110)])
    control.step(10.105)
    assert gimbal.speed[1] > 0
    control.step(10.21)
    # Once the camera settles, the face crosses centre and keeps moving down.
    for version, y in enumerate((270, 317, 376), 4):
        stamp = 10.42 + (version-4)*.1
        cam.batch = batch(version, stamp, [face_target(y)])
        control.step(stamp+.005)
        if version < 6:
            assert gimbal.speed == [0, 0]
    assert gimbal.speed == [0, -.38]
    control.step(10.73)
    assert gimbal.speed == [0, 0]


def test_tilt_does_not_reverse_on_a_single_jump_after_center():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    cam.batch = batch(2, 10, [face_target(110)])
    control.select(0, 2)
    cam.batch = batch(3, 10.1, [face_target(110)])
    control.step(10.105)
    control.step(10.21)
    for version, y in enumerate((270, 380, 380, 380), 4):
        stamp = 10.42 + (version-4)*.1
        cam.batch = batch(version, stamp, [face_target(y)])
        control.step(stamp+.005)
        assert gimbal.speed == [0, 0]
