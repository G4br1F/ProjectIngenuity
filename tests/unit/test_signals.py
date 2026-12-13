import sys
import time
from unittest.mock import Mock, call

import pytest

from ingenuity.hardware.signals import Signals
from test_web import client, login


@pytest.fixture
def gpio(monkeypatch):
    io = Mock()
    io.gpiochip_open.return_value = 7
    monkeypatch.setitem(sys.modules, 'lgpio', io)
    monkeypatch.setenv('SIGNALS_ENABLED', '1')
    return io


def test_disabled(monkeypatch):
    monkeypatch.delenv('SIGNALS_ENABLED', raising=False)
    signals = Signals()
    signals.start()
    assert not signals.apply('beep')
    assert not signals.snapshot()['ready']
    signals.close()


def test_gpio_conflict(gpio):
    gpio.gpio_claim_output.side_effect = [0, OSError()]
    signals = Signals()
    signals.start()
    assert not signals.snapshot()['ready']
    gpio.gpio_write.assert_called_once_with(7, 16, 0)
    gpio.gpiochip_close.assert_called_once_with(7)


def test_lights_and_horn(gpio, client):
    url = '/api/signals'
    def send(action, **kwargs):
        return client.post(url, json={'action': action}, **kwargs)

    time.sleep(0.5)  # let the two startup pulses finish
    gpio.gpio_write.reset_mock()
    assert send('front_on').status_code == 401
    login(client)
    assert send('front_on', headers={'origin': 'https://other.invalid'}).status_code == 403
    assert send('beep_on').status_code == 422
    assert send('front_on').json()['front']
    assert send('rear_on').json()['rear']
    state = send('front_off').json()
    assert not state['front'] and state['rear']
    assert send('beep').json()['beep']
    time.sleep(0.35)
    gpio.gpio_write.assert_has_calls([call(7, 16, 1), call(7, 20, 1), call(7, 16, 0),
                                      call(7, 21, 1), call(7, 21, 0)])
    assert client.get('/api/status').json()['signals']['rear']


def test_release(gpio):
    signals = Signals()
    signals.start()
    assert signals.apply('front_on')
    signals.close()
    gpio.gpio_write.assert_has_calls([call(7, pin, 0) for pin in (16, 20, 21)])
    gpio.gpiochip_close.assert_called_once_with(7)


@pytest.fixture
def lights(gpio):
    obj = Signals()
    obj.start()
    yield obj
    obj.close()


def test_start_reverse_and_range(lights):
    lights.boot(10)
    for t, expected in [(0, True), (.2, False), (.3, True), (.5, False)]:
        lights.tick(10+t, {})
        assert lights.state['beep'] is expected
    for t, cm, on in [(11, 90, True), (11.26, 90, False), (11.27, 35, True)]:
        lights.tick(t, {'range_cm': cm})
        assert lights.state['beep'] is on
    for t, on in [(12, True), (12.52, False), (13.05, True)]:
        lights.tick(t, {'action': 'reverse', 'range_cm': 20})
        assert lights.state['beep'] is on
        assert lights.state['rear']
    lights.tick(14, {})
    assert not lights.state['beep']


def test_rear_braking_and_battery(lights):
    lights.tick(10, {'action': 'forward', 'charge_pct': 15})
    assert lights.state['rear'] and lights.low
    lights.tick(11, {})
    assert lights.rear_mode == 'Frenata'
    lights.tick(11.25, {})
    assert lights.state['rear']
    lights.tick(12.3, {})
    assert not lights.state['rear']
    for now, expected in [(14, True), (15, False)]:
        lights.tick(now, {'charge_pct': 20})
        assert lights.state['rear'] is expected and lights.low
    lights.tick(16, {})
    assert not lights.low


def test_auto_lux_and_ldr(lights):
    lights.threshold = 40
    for t in (10, 11, 12):
        lights.tick(t, {}, (t, 25))
    assert lights.state['front'] and lights.state['rear']
    lights.tick(13, {}, (13, 50))
    lights.tick(16, {}, (16, 50))
    assert lights.state['front']
    for t in (17, 18, 19):
        lights.tick(t, {'light_pct': 80}, (t, 10))
    assert not lights.state['front']
    lights.apply('front_on')
    assert lights.state['rear']
    lights.apply('auto')
    assert not lights.state['front']


def test_camera_meter():
    from ingenuity.vision.camera import Camera
    camera = Camera.__new__(Camera)
    camera.light_sample = None
    request = Mock()
    request.get_metadata.return_value = {'Lux': 14.5}
    camera._meter(request)
    assert camera.light_sample[1] == 14.5
