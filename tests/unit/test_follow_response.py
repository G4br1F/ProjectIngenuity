"""Camera-coordinate replays. No assumption about servo angle or inertia."""
import math
from pathlib import Path
from random import Random

import cv2
import numpy as np
import pytest

from ingenuity.vision.detail import DetailMatch
from test_faces import face_target
from test_tracking import batch, obj, setup


def selected(*, face=True, source='detected', tilt=True):
    camera, gimbal, _, control = setup(tilt_enabled=tilt)
    target = obj(480, 270, 'cup')
    if face:
        target = dict(face_target(270), face_box=[440, 230, 520, 310], face_source=source)
    camera.batch = batch(2, 10, [target])
    control.select(0, 2)
    camera.get_detail_observation = lambda *args: camera.sample
    return camera, gimbal, control


@pytest.mark.parametrize('face', [True, False])
@pytest.mark.parametrize('axis,rate', [(0, 240), (1, 135)])
@pytest.mark.parametrize('sign', [1, -1])
def test_onset_after_steady_departure_from_centre(face, axis, rate, sign):
    camera, gimbal, control = selected(face=face)
    # 20 Hz video. Pass through centre, then move for 250 ms. Updating the
    # measurement at the control loop rate would incorrectly count repeats.
    for i in range(-2, 6):
        stamp = 10.25+i*.05
        point = [480, 270]
        point[axis] += sign * round(rate*max(0, i)*.05)
        camera.sample = stamp, point
        control.step(stamp+.005)
        control.step(stamp+.01)
        if i < 5:
            assert not any(gimbal.speed)
    assert gimbal.speed[axis]*sign < 0
    assert gimbal.speed[1-axis] == 0


@pytest.mark.parametrize('source', ['visual', 'detected'])
def test_fast_path_requires_live_evidence_and_respects_disabled_tilt(source):
    camera, gimbal, control = selected(source=source, tilt=False)
    for i in range(6):
        stamp = 10.1+i*.05
        camera.sample = stamp, [480+i*12, 270+i*10]
        control.step(stamp+.005)
    assert (gimbal.speed[0] < 0) == (source == 'detected')
    assert gimbal.speed[1] == 0


def test_diagonal_motion_has_distinct_deadlines_and_rejects_pre_settle_frames():
    camera, gimbal, control = selected()
    for i in range(6):
        stamp = 10.1+i*.05
        camera.sample = stamp, [480+i*12, 270+i*7]
        control.step(stamp+.005)
    assert all(v < 0 for v in gimbal.speed)
    pan_end, tilt_end = control._pulse_until, control._tilt_until
    assert tilt_end < pan_end
    control.clock = lambda: tilt_end-.001
    assert control._next_wait() == pytest.approx(.001)
    control.step((tilt_end+pan_end)/2)
    assert gimbal.speed[0] < 0 and gimbal.speed[1] == 0
    assert control._pulse_until == pan_end
    control.step(pan_end+.001)
    assert gimbal.speed == [0, 0]
    assert control._observe_after == pytest.approx(pan_end+.181)
    for i in range(1, 5):
        camera.sample = tilt_end+i*.02, [720, 440]
        control.step(tilt_end+i*.02+.005)
        assert not any(gimbal.speed)


def test_tilt_does_not_starve_pan_when_pan_needs_to_reverse():
    camera, gimbal, _, control = setup(tilt_enabled=True)

    def publish(version, stamp, x, y):
        target = dict(face_target(y), aim_center=[x, y])
        camera.batch = batch(version, stamp, [target])
        control.step(stamp+.005)

    publish(2, 10, 700, 270)
    control.select(0, 2)
    publish(3, 10.07, 700, 270)
    assert gimbal.speed[0] < 0
    control.step(10.11)
    publish(4, 10.25, 300, 160)
    publish(5, 10.30, 300, 160)
    assert gimbal.speed == [0, .20]
    control.step(10.41)
    publish(6, 10.61, 300, 160)
    assert gimbal.speed == [0, 0]
    publish(7, 10.66, 300, 160)
    assert gimbal.speed[0] > 0 and gimbal.speed[1] == 0


def test_still_face_near_centre_does_not_trigger_with_pixel_jitter():
    camera, gimbal, control = selected()
    rng = Random(42)
    for i in range(300):
        stamp = 10.1 + i*.05
        target = dict(face_target(289), aim_center=[round(530+rng.gauss(0,8)), round(289+rng.gauss(0,4.8))])
        camera.batch = batch(3+i, stamp, [target])
        camera.sample = None
        control.step(stamp+.005)
        assert not any(gimbal.speed)


def test_dashboard_counts_distinct_samples_and_resets_on_stop():
    camera, _, control = selected()
    camera.sample = 10.10, [480, 270]
    for i in range(10):
        control.step(10.11+i*.005)
    camera.sample = None
    camera.batch = batch(3, 10.20, [face_target(270)])
    control.step(10.21)
    control.clock = lambda: 10.22
    state = control.snapshot()
    assert state['samples_1s'] == 2 and state['detail_samples_1s'] == 1
    control.clock = lambda: 11.18
    assert control.snapshot()['samples_1s'] == 1
    assert control.stop_tracking()['samples_1s'] == 0


@pytest.mark.parametrize('scale', [.87, 1.13])
def test_translated_and_resized_detail_must_still_be_unique(scale):
    image = cv2.imread(str(Path(__file__).parent / 'data/grace_hopper.jpg'))
    frame = np.zeros((400, 640, 3), dtype=np.uint8)
    frame[60:340, 200:440] = cv2.resize(image, (240, 280))
    point, box = (326, 162), (276, 102, 376, 222)

    def move(dx):
        matrix = cv2.getRotationMatrix2D(point, 0, scale)
        matrix[:, 2] += (dx, 0)
        return cv2.warpAffine(frame, matrix, (640, 400))

    matcher = DetailMatch(frame, box, point, allow_scale=True)
    shifted = move(82)
    assert math.dist(matcher.locate(shifted, .26), (408, 162)) <= 3
    shifted[:, :320] = move(-82)[:, :320]
    assert matcher.locate(shifted, .26) is None
    assert matcher.locate(move(82), .61) is None


def test_display_moves_only_the_matching_box_without_changing_the_detection():
    from ingenuity.vision.camera import Camera
    face = [440, 230, 520, 310]
    body = [320, 100, 640, 440]
    point = [480, 270]
    request = (None, None, 10.1, tuple(face), tuple(point))
    update = (518, 252)
    assert Camera._overlay_position(face, point, request, update) == ((478, 212, 558, 292), update)
    assert Camera._overlay_position(body, point, request, update) == (body, tuple(point))
    assert Camera._overlay_position(face, point, request, None) == (face, tuple(point))
    assert face == [440, 230, 520, 310] and point == [480, 270]
