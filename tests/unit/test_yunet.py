from pathlib import Path

import cv2
import numpy as np
import pytest

from ingenuity.vision.faces import FaceLocator
from test_tracking import batch, obj, setup


@pytest.fixture
def locator(monkeypatch):
    monkeypatch.setenv('TRACK_FACE_ENABLED', '1')
    monkeypatch.setenv('FACE_DETECTOR', 'yunet')
    instance = FaceLocator(cv2)
    assert instance.error is None, instance.error
    return instance


def person(image):
    h, w = image.shape[:2]
    return dict(obj(w//2, h//2), box=[0, 0, w-1, h-1])


def test_packaged_detector_and_moving_portrait(locator):
    # US Navy portrait distributed in Matplotlib's sample data:
    # https://github.com/matplotlib/matplotlib/blob/main/lib/matplotlib/mpl-data/sample_data/grace_hopper.jpg
    frame = cv2.imread(str(Path(__file__).parent / 'data/grace_hopper.jpg'))
    assert frame is not None
    h, w = frame.shape[:2]
    target = person(frame)
    locator.enrich(frame, [target], 10)
    assert target['aim_kind'] == 'face_pending' and 'aim_center' not in target

    def moved(offset):
        transform = np.float32([[1, 0, offset], [0, 1, 0]])
        return cv2.warpAffine(frame, transform, (w, h))

    locator.enrich(moved(10), [target], 10.25)
    assert target['face_source'] == 'detected'
    first = target['aim_center'].copy()
    locator.enrich(moved(40), [target], 10.50)
    assert target['face_source'] == 'detected'
    assert target['aim_center'][0]-first[0] == pytest.approx(30, abs=10)
    blank = np.zeros_like(frame)
    for stamp in (10.75, 11.0):
        locator.enrich(blank, [target], stamp)
        assert target['aim_kind'] == 'face_missing' and 'face_box' not in target


def test_single_miss_requires_live_visual_evidence(locator, monkeypatch):
    frame = np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8)
    target = person(frame)
    boxes = [(120, 40, 60, 70)]
    monkeypatch.setattr(locator, '_yunet_faces', lambda image: boxes)
    locator.enrich(frame, [target], 10)
    locator.enrich(frame, [target], 10.24)
    assert target['face_source'] == 'detected'
    boxes.clear()
    frame = np.roll(frame, 12, axis=1)
    locator.enrich(frame, [target], 10.50)
    assert target['face_source'] == 'visual'
    assert target['aim_center'] == [162, 75]
    assert target['face_valid_until'] == pytest.approx(10.79)
    locator.enrich(frame, [target], 10.72)
    assert target['face_source'] == 'visual'
    locator.enrich(frame, [target], 10.77)
    assert target['aim_kind'] == 'face_missing'
    assert 'aim_center' not in target


def test_inconsistent_candidates_never_get_a_face_box(locator, monkeypatch):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    target = person(frame)
    boxes = []
    monkeypatch.setattr(locator, '_yunet_faces', lambda image: boxes)
    for i, x in enumerate([10, 210, 10, 210]):
        boxes[:] = [(x, 30, 40, 50)]
        locator.enrich(frame, [target], 10+i*.2)
        assert target['aim_kind'] == 'face_pending' and 'face_box' not in target
    boxes[:] = [(100, 177, 40, 50)]
    locator.enrich(frame, [target], 11)
    assert target['aim_kind'] == 'face_rejected' and 'aim_center' not in target
    boxes[:] = [(100, 35, 40, 50)]
    two_people = [target, person(frame)]
    for stamp in (11.2, 11.4):
        locator.enrich(frame, two_people, stamp)
        assert all(p['aim_kind'] == 'face_ambiguous' for p in two_people)


def test_visual_face_expires_even_without_new_yolo_batch():
    cam, gimbal, _, control = setup(tilt_enabled=True)
    target = obj(650, 200)
    target.update(aim_kind='face', face_source='visual', aim_center=[660, 140],
                  face_box=[620, 100, 700, 180], face_valid_until=10.22)
    cam.batch = batch(2, 10, [target])
    control.select(0, 2)
    cam.batch = batch(3, 10.07, [target])
    control.step(10.08)
    assert any(gimbal.speed)
    control.step(10.23)
    assert gimbal.speed == [0, 0]
    assert control.snapshot()['control_reason'] == 'face_missing'


def test_single_person_crop_preserves_detail_and_reprojects_face(locator, monkeypatch):
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    target = dict(obj(750, 250), box=[650, 100, 850, 400])

    def detect(image):
        # The detector receives a crop of the person, not a 384x216 full frame.
        assert image.shape[:2] == (384, 256)
        return [(50, 70, 45, 50)]

    monkeypatch.setattr(locator, '_yunet_faces', detect)
    locator.enrich(frame, [target], 10)
    locator.enrich(frame, [target], 10.24)
    assert target['face_source'] == 'detected'
    assert target['face_box'] == [671, 126, 717, 177]


def test_weak_face_detection_only_retains_a_confirmed_face(locator, monkeypatch):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    target = person(frame)
    boxes = [(120, 40, 60, 70, .81)]
    monkeypatch.setattr(locator, '_yunet_faces', lambda image: boxes)
    for stamp in (10, 10.2):
        locator.enrich(frame, [target], stamp)
        assert target['aim_kind'] == 'face_pending' and 'aim_center' not in target
    boxes[:] = [(120, 40, 60, 70, .94)]
    for stamp in (10.4, 10.6):
        locator.enrich(frame, [target], stamp)
    assert target['face_source'] == 'detected'
    boxes[:] = [(123, 42, 60, 70, .81)]
    locator.enrich(frame, [target], 10.8)
    assert target['face_source'] == 'detected'
    assert target['aim_center'] == [153, 77]
    boxes[:] = [(126, 40, 60, 70, .92), (225, 40, 50, 60, .81)]
    locator.enrich(frame, [target], 11)
    assert target['aim_center'] == [156, 75]


@pytest.mark.parametrize('matching_pixels', [True, False])
def test_lowered_face_needs_agreement_between_detector_and_image(locator, monkeypatch, matching_pixels):
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    target = person(frame)
    boxes = [(120, 100, 60, 60, .95)]
    monkeypatch.setattr(locator, '_yunet_faces', lambda image: boxes)
    for stamp in (10, 10.20):
        locator.enrich(frame, [target], stamp)
    assert target['face_source'] == 'detected'
    boxes[:] = [(120, 164, 60, 60, .95)]
    moved = np.roll(frame, 64, axis=0) if matching_pixels else frame
    locator.enrich(moved, [target], 10.45)
    if matching_pixels:
        assert target['face_source'] == 'detected'
        assert target['aim_center'] == [150, 194]
    else:
        assert target['aim_kind'] == 'face_rejected'
        assert 'aim_center' not in target


def test_packaged_yunet_keeps_a_face_during_descent_and_return(locator):
    # Reuse the portrait fixture with a fixed body box to simulate YOLO lag.
    portrait = cv2.imread(str(Path(__file__).parent / 'data/grace_hopper.jpg'))
    portrait = cv2.resize(portrait, (300, 350))
    target = person(np.zeros((384, 384, 3), dtype=np.uint8))
    offsets = [0, 0, 40, 80, 120, 160, 180, 150, 100, 50, 0]
    for i, offset in enumerate(offsets):
        transform = np.float32([[1, 0, 42], [0, 1, offset]])
        frame = cv2.warpAffine(portrait, transform, (384, 384))
        locator.enrich(frame, [target], 10+i*.18)
        if i == 0:
            assert target['aim_kind'] == 'face_pending'
            continue
        assert target['aim_kind'] == 'face'
        assert target['aim_center'][1] == pytest.approx(128+offset, abs=15)
