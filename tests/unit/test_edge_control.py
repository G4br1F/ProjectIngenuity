"""Replays of partial faces, disappearing targets and tilt overshoot."""
import numpy as np
import pytest

from ingenuity.navigation.drive import approach
from ingenuity.vision.face_history import FaceHistory
from ingenuity.vision.tracking import TrackingManager
from test_faces import face_target
from test_tracking import batch, obj, setup


def person(x, y=270, *, missing=False):
    item = obj(x, y)
    item['box'] = [max(0, x-140), 30, min(x+140, 959), 530]
    item['center'] = [(item['box'][0]+item['box'][2])//2, 280]
    if missing:
        item['aim_kind'] = 'face_missing'
    else:
        item.update(aim_kind='face', face_source='detected', aim_center=[x,y],
                    face_box=[max(0,x-40), y-40, min(959,x+40), y+40])
    return item


@pytest.mark.parametrize('side', [-1, 1])
def test_face_partly_outside_frame_keeps_only_the_visible_box(side):
    frame = np.random.default_rng(42).integers(0, 256, (540,960,3), dtype=np.uint8)
    history = FaceHistory()
    x = 480+side*410
    for stamp in [10, 10.2]:
        history.update(frame, [dict(person(x), _face_score=.96)], stamp)
    lost = person(x+side*44, missing=True)
    history.update(np.roll(frame, side*44, axis=1), [lost], 10.4)
    assert lost['face_source'] == 'visual'
    assert lost['aim_center'] == [x+side*44, 270]
    assert 0 <= lost['face_box'][0] < lost['face_box'][2] < 960
    assert lost['face_valid_until'] == pytest.approx(10.75)


@pytest.mark.parametrize('side', [-1, 1])
def test_confirmed_face_near_edge_prioritizes_pan_over_small_tilt(side):
    cam, g, _, c = setup()
    target = person(480+side*390, 175)
    cam.batch = batch(2, 10, [target])
    c.select(0, 2)
    c._last_face_axis = 0  # ordinary alternation would pick tilt
    cam.batch = batch(3, 10.1, [target])
    c.step(10.105)
    assert g.speed == ([.20, 0] if side < 0 else [-.34, 0])


def test_clipping_is_not_a_change_of_person_or_permission_to_match_any_box():
    m = TrackingManager()
    start = person(855)
    m.select(batch(1,10,[start]),0,1,10)
    narrow = person(926)
    narrow.update(box=[889,30,959,530], center=[924,280])
    assert m.update(batch(2,10.2,[narrow]),10.2)['mode'] == 'TRACKING'
    assert m.update(batch(3,10.4,[start]),10.4)['mode'] == 'TRACKING'
    other = dict(narrow, box=[760,30,830,530], center=[795,280])
    assert m.update(batch(4,10.6,[other]),10.6)['mode'] == 'LOST'


@pytest.mark.parametrize('side', [-1, 1])
def test_one_pan_only_nudge_with_a_recent_face_and_a_visible_clipped_body(side):
    cam, g, _, c = setup()
    x = 480+side*390
    cam.batch = batch(2, 10, [person(x)])
    c.select(0, 2)
    cam.batch = batch(3, 10.20, [person(x+side*40, missing=True)])
    c.step(10.21)
    assert g.speed[0]*side < 0 and g.speed[1] == 0
    assert approach(c.snapshot(), cam.batch, dict(pan_deg=0, range_cm=90), 10.21)[0] == 'stop'
    c.step(10.22)
    assert g.speed[0]*side < 0
    c.step(10.231)
    assert not any(g.speed)
    for version in range(4,8):
        stamp = 10.2 + (version-3)*.10
        cam.batch = batch(version, stamp, [person(x, missing=True)])
        c.step(stamp+.005)
        assert not any(g.speed)


@pytest.mark.parametrize('case', ['lost','ambiguous','multiple','stale','center','rejected'])
def test_edge_recovery_requires_matching_live_body(case):
    cam, g, _, c = setup()
    cam.batch = batch(2, 10, [person(860)])
    c.select(0, 2)
    target = person(890, missing=True)
    if case == 'ambiguous':
        target['aim_kind'] = 'face_ambiguous'
    if case == 'rejected':
        target['aim_kind'] = 'face_rejected'
    if case == 'center':
        target = person(720, missing=True)
    items = [] if case == 'lost' else [target]
    if case == 'multiple':
        items.append(person(100))
    cam.batch = batch(3, 10.20, items)
    c.step(10.75 if case == 'stale' else 10.21)
    assert not any(g.speed)


@pytest.mark.parametrize('y,seconds', [(210,.060),(330,.060),(75,.080),(465,.080)])
def test_tilt_travel_budget_depends_on_error(y, seconds):
    cam, g, _, c = setup()
    cam.batch = batch(2, 10, [face_target(y)])
    c.select(0, 2)
    for version in (3, 4):
        stamp = 10+(version-2)*.07
        cam.batch = batch(version, stamp, [face_target(y)])
        c.step(stamp+.005)
        if g.speed[1]:
            break
    assert g.speed[1] == (.20 if y<270 else -.30)
    assert c._tilt_until == pytest.approx(stamp+.005+seconds)
    c.step(c._tilt_until+.001)
    assert not any(g.speed)


def test_tilt_brakes_before_reaching_center_on_a_fast_return():
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[face_target(75)])
    c.select(0,2)
    cam.batch = batch(3,10.1,[face_target(75)])
    c.step(10.105)
    assert g.speed[1] > 0
    cam.batch = batch(4,10.15,[face_target(215)])
    c.step(10.155)
    assert not any(g.speed)


def test_tilt_does_not_move_on_prediction_during_dropout():
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[obj(480,240,'cup')])
    c.select(0,2)
    for version, stamp, y in [(3,10.1,270),(4,10.2,308),(5,10.4,None)]:
        cam.batch = batch(version,stamp,[obj(480,y,'cup')] if y else [])
        c.step(stamp+.005)
        assert not any(g.speed)


@pytest.mark.parametrize('polarity,initial,steady', [(-1,-.40,-.34),(1,.26,.20)])
def test_right_hold_gets_only_one_short_startup_step(polarity, initial, steady):
    _,g,_,c = setup(pan_direction=polarity)
    c.stop_tracking()
    c.hold_manual('right',10.3,first=True)
    assert c.snapshot()['manual_direction'] == 'right'
    assert g.speed == pytest.approx([initial,0])
    c.step(10.055)
    assert g.speed[0] == pytest.approx(initial)
    c.step(10.061)
    assert g.speed[0] == steady
    c.clock = lambda: 10.1
    c.hold_manual('right',10.4,first=False)
    c.step(10.31)
    assert g.speed[0] == steady
    c.release_manual()
    assert c.snapshot()['manual_direction'] is None
    assert g.speed == [0,0]


def test_short_right_press_cannot_restart_after_release_or_stop():
    _,g,_,c = setup()
    c.stop_tracking()
    for stop in (c.release_manual, c.stop_tracking):
        c.hold_manual('right',10.3,first=True)
        stop()
        c.step(10.12)
        assert not any(g.speed)
    c.jog('left')
    assert g.speed == [.20,0]


def test_vertical_clipping_requires_an_unambiguous_body_on_the_same_boundary():
    m = TrackingManager()
    start = dict(person(480), box=[340,0,620,400], center=[480,200])
    clipped = dict(person(480,60), box=[340,0,620,120], center=[480,60])
    m.select(batch(1,10,[start]),0,1,10)
    assert m.update(batch(2,10.2,[clipped]),10.2)['mode'] == 'TRACKING'
    m.select(batch(1,10,[start]),0,1,10)
    assert m.update(batch(2,10.2,[clipped,person(920)]),10.2)['mode'] == 'LOST'


@pytest.mark.parametrize('stop', [True,False])
def test_stop_or_new_loss_interrupts_edge_recovery(stop):
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(870)])
    c.select(0,2)
    cam.batch = batch(3,10.20,[person(900,missing=True)])
    c.step(10.21)
    assert g.speed[0] < 0
    if stop:
        c.stop_tracking()
    else:
        cam.batch = batch(4,10.215,[])
    c.step(10.216)
    assert not any(g.speed)


def test_tilt_reversal_stays_short_even_far_from_center():
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[face_target(75)])
    c.select(0,2)
    cam.batch = batch(3,10.10,[face_target(75)])
    c.step(10.105)
    c.step(10.19)
    for version,t in enumerate((10.4,10.5,10.6,10.7,10.8),4):
        cam.batch = batch(version,t,[face_target(470)])
        c.step(t+.005)
    assert g.speed[1] == -.30
    assert c._tilt_until == pytest.approx(10.865)


def test_static_face_near_edge_can_recover_after_a_previous_reversal():
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(875)])
    c.select(0,2)
    c._reversals[0].commanded(.6)
    c._reversals[0].commanded(-.6)
    for version,t in enumerate((10.1,10.2,10.3,10.4,10.5),3):
        cam.batch = batch(version,t,[person(875)])
        c.step(t+.005)
        if t < 10.5:
            assert not any(g.speed)
    assert g.speed == [-.34,0]
