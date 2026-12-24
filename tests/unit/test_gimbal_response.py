"""Regression cases for the two weak directions and feedback after a pulse."""
import pytest

from ingenuity.hardware.pan_tracker import PanTracker
from ingenuity.vision.tracking import TrackingManager
from test_edge_control import person
from test_gimbal import driver
from test_tracking import batch, setup


@pytest.mark.parametrize("direction,axis,percent,pulse_us", [
    ("right", 0, -56, 1360), ("down", 1, -38, 1405),
    ("left", 0, 20, 1550), ("up", 1, 28, 1570),
])
def test_held_command_reaches_pwm_and_never_drops_after_start(direction, axis, percent, pulse_us):
    g = driver()
    c = PanTracker(None, g, TrackingManager(), autostart=False, clock=lambda: 10)
    outputs = [g.pan_servo, g.tilt_servo]
    c.hold_manual(direction, 10.3, first=True)
    for t in (10, 10.061, 10.11, 10.25, 10.44):
        c.clock = lambda: t
        c.step(t)
        assert outputs[axis].duty_cycle == round(pulse_us*g.pca.frequency*65535/1_000_000)
        assert outputs[1-axis].duty_cycle == 0
        assert c.snapshot()[('pan_speed', 'tilt_speed')[axis]] == pytest.approx(percent/100)
        c.hold_manual(direction, t+.3, first=False)
    c.release_manual()
    c.step(10.49)
    assert all(o.duty_cycle == 0 for o in outputs)


@pytest.mark.parametrize('direction', ['down', 'right'])
def test_timed_out_hold_stays_stopped_on_late_packet(direction):
    _,g,_,c = setup()
    c.stop_tracking()
    c.hold_manual(direction, 10.3, first=True)
    c.step(10.301)
    c.clock = lambda: 10.31
    with pytest.raises(ValueError):
        c.hold_manual(direction, 10.6, first=False)
    assert not any(g.speed)


@pytest.mark.parametrize('x,expected', [(60, .2), (900, -.56)])
def test_delayed_inference_near_side_uses_effective_command(x, expected):
    cam,g,_,c = setup()
    cam.batch = batch(2, 10, [person(x)])
    c.select(0, 2)
    cam.batch = batch(3, 10.30, [person(x)])
    c.step(10.59)
    assert g.speed == [expected,0]
    c.step(10.62)
    assert not any(g.speed)


def test_persistent_side_does_not_starve_vertical_axis():
    cam,g,_,c = setup()
    cam.batch = batch(2, 10, [person(860,380)])
    c.select(0,2)
    cam.batch = batch(3,10.10,[person(860,380)])
    c.step(10.105)
    assert g.speed[0] < 0 and not g.speed[1]
    c.step(10.14)
    for version,t in enumerate((10.32,10.45),4):
        cam.batch = batch(version,t,[person(860,380)])
        c.step(t+.005)
    assert g.speed == [0,-.38]


@pytest.mark.parametrize("next_y,expected_ms", [(355,40),(325,20),(280,0)])
def test_tilt_uses_fresh_post_settle_feedback(next_y, expected_ms):
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(480,355)])
    c.select(0,2)
    cam.batch = batch(3,10.1,[person(480,355)])
    c.step(10.105)
    assert g.speed == [0,-.38]
    assert c._tilt_until == pytest.approx(10.125)
    c.step(10.15)
    for version,stamp in enumerate((10.31,10.38,10.48,10.58),4):
        cam.batch = batch(version,stamp,[person(480,next_y)])
        c.step(stamp+.005)
        if g.speed[1]:
            break
    if expected_ms:
        assert g.speed == [0,-.38]
        assert c._tilt_until == pytest.approx(stamp+.005+expected_ms/1000)
    else:
        assert not any(g.speed)


@pytest.mark.parametrize('x', [60,900])
def test_second_edge_pulse_requires_fresh_frames_and_stops_at_two_cycles(x):
    cam,g,_,c = setup()
    cam.batch = batch(2, 10, [person(x)])
    c.select(0,2)
    cam.batch = batch(3,10.10,[person(x)])
    c.step(10.105)
    assert 0 < c._pulse_until-10.105 <= .0261
    c.step(10.14)
    c.step(10.35)
    assert not any(g.speed)
    cam.batch = batch(4,10.36,[person(x)])
    c.step(10.37)
    assert not any(g.speed)
    cam.batch = batch(5,10.46,[person(x)])
    c.step(10.47)
    assert c._pulse_until == pytest.approx(10.51)
    c.step(10.505)
    assert g.speed[0] and not g.speed[1]
    c.step(10.511)
    assert not any(g.speed)


@pytest.mark.parametrize('key', ['PAN_NEGATIVE_PERCENT','TILT_NEGATIVE_PERCENT'])
@pytest.mark.parametrize('setting', ['-40','0','61','nan'])
def test_invalid_pwm_overrides_fail_before_motion(monkeypatch, key, setting):
    g = driver()
    monkeypatch.setenv(key,setting)
    with pytest.raises(ValueError):
        PanTracker(None,g,TrackingManager(),autostart=False)
    assert not g.pan_servo.duty_cycle and not g.tilt_servo.duty_cycle


def test_overrides_affect_only_the_requested_direction_and_apply_to_tracking(monkeypatch):
    monkeypatch.setenv('PAN_NEGATIVE_PERCENT','35')
    monkeypatch.setenv('TILT_NEGATIVE_PERCENT','33')
    _,g,_,c = setup()
    c.stop_tracking()
    for key,expected in [('left',[.20,0]),('right',[-.35,0]),('up',[0,.28]),('down',[0,-.33])]:
        c.jog(key)
        assert g.speed == expected
        c.release_manual()
    assert c._command(.50,0) == -.35 and c._command(.50,1) == -.33


def test_diagnostics_keep_requested_pulse_after_braking_without_restarting_it():
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(480,460)])
    c.select(0,2)
    cam.batch = batch(3,10.1,[person(480,460)])
    c.step(10.105)
    expected = dict(id=1, pan_pct=0, pan_ms=0, tilt_pct=-38, tilt_ms=40)
    assert c.snapshot()['last_correction'] == expected
    cam.batch = batch(4,10.125,[person(480,270)])
    c.step(10.13)
    assert not any(g.speed)
    c.snapshot()['last_correction']['tilt_ms'] = 999
    c.step(10.22)
    assert c.snapshot()['last_correction'] == expected
    assert not any(g.speed)
    assert c.stop_tracking()['last_correction'] is None


def test_far_tilt_can_add_one_period_only_and_never_extends_a_live_pulse():
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(480,460)])
    c.select(0,2)
    for version,t in enumerate((10.1,10.13,10.4,10.5,10.53,10.81,10.91),3):
        cam.batch = batch(version,t,[person(480,460)])
        c.step(t+.005)
        if version in (3,4,6,7,9):
            assert g.speed == [0,-.38]
            assert c._tilt_until == pytest.approx({3:10.145,4:10.145,6:10.565,7:10.565,9:10.975}[version])
        else:
            assert not any(g.speed)
        if version in (4,7,9):
            c.step(c._tilt_until+.001)
            assert not any(g.speed)


@pytest.mark.parametrize('outcome', ['center','visual','lost','stop'])
def test_edge_retry_cancelled_when_evidence_changes(outcome):
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(900)])
    c.select(0,2)
    cam.batch = batch(3,10.1,[person(900)])
    c.step(10.105)
    c.step(10.14)
    if outcome == 'stop':
        c.stop_tracking()
    else:
        items = {'center':[person(480)], 'visual':[dict(person(900),face_source='visual')], 'lost':[]}
        cam.batch = batch(4,10.35,items[outcome])
        c.step(10.36)
    assert c._edge_trial is None and not any(g.speed)


@pytest.mark.parametrize('side', [-1,1])
def test_face_disappears_before_body_touches_side(side):
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(480+side*300)])
    c.select(0,2)
    cam.batch = batch(3,10.20,[person(480+side*315,missing=True)])
    c.step(10.51)
    assert g.speed[0]*side < 0 and not g.speed[1]
    assert abs(g.speed[0]) <= .40
    c.step(10.531)
    assert not any(g.speed)


def test_tilt_retries_only_after_new_evidence_and_caps_travel():
    cam,g,_,c = setup()
    cam.batch = batch(2,10,[person(480,355)])
    c.select(0,2)
    for i,ms in enumerate((20,40,60,60)):
        stamp = 10.1+i*.5
        for j in range(2):
            cam.batch = batch(3+2*i+j,stamp+j*.08,[person(480,355)])
            c.step(stamp+j*.08+.005)
            if g.speed[1]:
                break
        assert c.snapshot()['last_correction']['tilt_ms'] == ms
        c.step(c._tilt_until+.001)
        assert not any(g.speed)


def test_tilt_maximum_does_not_increase_with_pan(monkeypatch):
    monkeypatch.setenv('TILT_NEGATIVE_PERCENT','41')
    with pytest.raises(ValueError):
        setup()
