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
