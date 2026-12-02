import threading

import numpy as np
import pytest

from ingenuity.vision.camera import Camera
from ingenuity.vision.detail import DetailMatch
from test_camera import Picam, wait_until
from test_tracking import batch, obj, setup


BOX = [80, 60, 128, 108]
POINT = (104, 84)
PATCH = np.random.default_rng(42).integers(0, 256, (48, 48, 3), dtype=np.uint8)


def frame(*offsets):
    image = np.zeros((180, 320, 3), dtype=np.uint8)
    for dx, dy in offsets:
        image[60+dy:108+dy, 80+dx:128+dx] = PATCH
    return image


def test_motion_match_requires_recent_distinctive_pixels():
    matcher = DetailMatch(frame((0, 0)), BOX, POINT)
    assert matcher.locate(frame((64, -18)), .20) == (168, 66)
    assert matcher.locate(frame((64, -18)), .61) is None
    assert matcher.locate(frame((-52, 0), (52, 0)), .20) is None
    assert matcher.locate(frame(), .20) is None
    assert DetailMatch(frame(), BOX, POINT).locate(frame(), .1) is None


def test_camera_publishes_refinement_from_clean_frame(monkeypatch):
    from types import SimpleNamespace
    moved = threading.Event()
    monkeypatch.setenv('INFERENCE_INTERVAL', '2')
    picam = Picam()
    picam.capture_array = lambda *_: frame((16, -8) if moved.is_set() else (0, 0))
    box = SimpleNamespace(xyxy=[BOX], conf=[.95], cls=[0])
    model = lambda *a, **kw: [SimpleNamespace(boxes=[box], names={0: 'cup'})]
    camera = Camera(picam_factory=lambda: picam, model_factory=lambda: model)
    try:
        wait_until(lambda: camera.get_status()['ai_online'])
        version = camera.get_detection_version()
        def result():
            return camera.get_detail_observation(version, BOX, POINT)
        result()
        moved.set()
        wait_until(lambda: (result() or (None, None))[1] == (120, 76))
        assert camera.get_detection_version() == version
        camera.clear_detail()
        assert result() is None
    finally:
        camera.stop()


def test_distinct_frames_can_start_a_face_correction_before_next_yolo_batch():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    target = obj(480, 270)
    target.update(aim_kind='face', face_box=[440, 230, 520, 310], aim_center=[480, 270])
    cam.batch = batch(2, 10, [target])
    control.select(0, 2)
    sample = (10.08, (620, 150))
    def observe(version, box, point):
        assert version == 2 and box == target['face_box'] and point == [480, 270]
        return sample
    cam.get_detail_observation = observe
    control.step(10.09)
    control.step(10.10)
    assert gimbal.speed == [0, 0]
    sample = (10.14, (660, 130))
    control.step(10.15)
    assert gimbal.speed[0] == 0 and .20 < gimbal.speed[1] <= .25
    sample = (10.16, (480, 270))
    control.step(10.17)
    assert gimbal.speed == [0, 0]
    cam.batch = batch(3, 10.18, [])
    control.step(10.19)
    assert control.snapshot()['mode'] == 'LOST' and gimbal.speed == [0, 0]


def test_center_hold_ignores_alternating_runs_then_releases():
    cam, gimbal, _, control = setup()
    cam.batch = batch(1, 10, [obj(480)])
    control.select(0, 1)
    positions = [480] + ([540]*5 + [420]*5 + [560]*3 + [400]*3) * 2
    for version, x in enumerate(positions, 2):
        stamp = 10 + version*.05
        cam.batch = batch(version, stamp, [obj(x)])
        control.step(stamp+.001)
        assert gimbal.speed == [0, 0]
    for i in range(5):
        stamp += .05
        cam.batch = batch(version+i+1, stamp, [obj(565)])
        control.step(stamp+.001)
        if i < 4:
            assert gimbal.speed == [0, 0]
    assert gimbal.speed[0] < 0


@pytest.mark.parametrize('distractor', [False, True])
def test_fast_object_association_requires_one_plausible_candidate(distractor):
    from ingenuity.vision.tracking import TrackingManager
    tracker = TrackingManager()
    tracker.select(batch(1, 10, [obj(200)]), 0, 1, 10)
    tracker.update(batch(2, 10.15, [obj(350)]), 10.15)
    targets = [obj(570), obj(355)] if distractor else [obj(570)]
    state = tracker.update(batch(3, 10.37, targets), 10.37)
    if distractor:
        assert state['reason'] == 'ambiguous_target'
    else:
        assert state['mode'] == 'TRACKING' and state['target']['center'][0] == 570
