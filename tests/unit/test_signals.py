import sys
import time
from unittest.mock import Mock, call

import pytest

from ingenuity.hardware.signals import Signals
from test_web import client, login


class GpioError(Exception):
    def __init__(self, value):
        super().__init__(value)
        self.value = value


@pytest.fixture
def gpio(monkeypatch):
    io = Mock()
    io.gpiochip_open.return_value = 7
    io.TX_PWM = 0
    io.tx_busy.return_value = 1
    io.tx_pwm.return_value = io.tx_room.return_value = 9
    io.BAD_PWM_MICROS = -86
    io.error_text.return_value = 'bad PWM micros'
    io.error = GpioError
    monkeypatch.setitem(sys.modules, 'lgpio', io)
    monkeypatch.setenv('SIGNALS_ENABLED', '1')
    monkeypatch.setenv('LIGHTS_ENABLED', '1')
    monkeypatch.setenv('BUZZER_TYPE', 'active')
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

    time.sleep(0.8)  # let the startup melody finish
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
    for t, expected in [(0, True), (.15, False), (.3, True), (.6, False)]:
        lights.tick(10+t, {})
        assert lights.state['beep'] is expected
    for t, cm, on in [(11, 90, False), (11.26, 40, False), (11.27, 35, True)]:
        lights.tick(t, {'range_cm': cm})
        assert lights.state['beep'] is on
    for t, on in [(12, True), (12.52, False), (13.05, True)]:
        lights.tick(t, {'action': 'reverse', 'range_cm': 55})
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


@pytest.fixture
def passive(gpio, monkeypatch):
    monkeypatch.delenv('LIGHTS_ENABLED')
    monkeypatch.delenv('BUZZER_TYPE')
    obj = Signals()
    obj.start()
    yield obj
    obj.close()


def test_passive_only(passive, gpio):
    gpio.gpio_claim_output.assert_called_once_with(7, 21, 0)
    assert not passive.apply('front_on')
    assert passive.apply('beep')
    assert passive.snapshot()['tone_hz'] == 2500
    gpio.tx_pwm.assert_called_once_with(7, 21, 2500, 50, 0, 500)
    passive.tick(passive.horn_until + .01, {})
    gpio.tx_pwm.assert_called_with(7, 21, 0, 0)
    gpio.gpio_write.assert_called_once_with(7, 21, 0)


def test_tone_sequence(passive, gpio):
    passive.boot(10)
    for offset, hz in [(0, 1300), (.15, 0), (.2, 1700), (.4, 2200), (.6, 0)]:
        passive.tick(10 + offset, {})
        assert passive.frequency == hz
    passive.tick(11, {'action': 'reverse'})
    assert passive.frequency == 1200
    passive.tick(12, {'range_cm': 85})
    assert passive.frequency == 0
    passive.tick(12.05, {'range_cm': 35})
    assert passive.frequency == 2500
    passive.off()
    gpio.tx_pwm.assert_called_with(7, 21, 0, 0)
    assert not passive.state['beep']


def test_pwm_failure_releases_pin(passive, gpio):
    gpio.tx_pwm.side_effect = OSError()
    assert not passive.apply('beep')
    gpio.gpio_write.assert_called_with(7, 21, 0)
    gpio.gpiochip_close.assert_called_once_with(7)
    assert not passive.snapshot()['ready']


def test_repeated_beeps_after_finite_pwm_expires(passive, gpio, monkeypatch):
    clock = Mock()
    monkeypatch.setattr('ingenuity.hardware.signals.time', clock)
    gpio.tx_busy.return_value = 0
    for start in (10, 11, 12):
        clock.monotonic.return_value = start
        assert passive.apply('beep')
        passive.tick(start + .22, {})
        assert passive.snapshot()['ready']
        assert not passive.state['beep']
    assert gpio.tx_pwm.call_args_list == [call(7, 21, 2500, 50, 0, 500)] * 3
    assert gpio.gpio_write.call_args_list == [call(7, 21, 0)] * 3


def test_pwm_expires_between_check_and_stop(passive, gpio):
    gpio.tx_busy.side_effect = [1, 0, 0]
    gpio.tx_pwm.side_effect = [0, GpioError('bad PWM micros'), 0]
    passive._tone(1600, .15)
    passive.tick(10, {})
    assert passive.snapshot()['ready']
    gpio.gpio_write.assert_called_with(7, 21, 0)
    assert passive.apply('beep')


@pytest.mark.parametrize('message,busy', [('bad PWM micros', 1), ('bad handle', 0)])
def test_real_stop_errors_still_disable_accessory(passive, gpio, message, busy):
    gpio.tx_busy.side_effect = [1, busy]
    gpio.tx_pwm.side_effect = [0, GpioError(message)]
    passive._tone(2000, .2)
    passive.tick(10, {})
    assert not passive.snapshot()['ready']
    gpio.gpiochip_close.assert_called_once_with(7)


def test_alert_is_strict_and_repeating(passive):
    for t, cm, hz in [(0, 40.1, 0), (.1, 40, 0), (.2, 39.9, 2500),
                      (.35, 38, 2500), (.4, 38, 0), (.5, 38, 2500),
                      (.65, 30, 2500), (.7, 30, 0),
                      (1.1, 25, 2500), (1.15, 40, 0), (1.2, 10, 2500),
                      (1.25, None, 0), (1.3, 0, 0)]:
        passive.tick(t, {'range_cm': cm})
        assert passive.frequency == hz


def test_battery_chime_rearms_only_after_recovery(passive):
    for now, charge, hz in [(0, 20, 900), (.15, 19, 0), (.2, 19, 900),
                            (.5, 18, 0), (1, None, 0), (2, 19, 0),
                            (3, 25, 0), (4, 20, 900)]:
        passive.tick(now, {'charge_pct': charge})
        assert passive.frequency == hz


def test_drive_error_once_per_failure(passive):
    for now, hz in [(0, 2200), (.2, 1000), (.4, 2200), (.65, 0), (2, 0)]:
        passive.tick(now, {'mode': 'errore'})
        assert passive.frequency == hz
    passive.tick(3, {'mode': 'seriale'})
    passive.tick(4, {'mode': 'errore'})
    assert passive.frequency == 2200


def test_shutdown_chime(passive, gpio):
    import asyncio
    asyncio.run(passive.shutdown_chime())
    assert [c.args[2] for c in gpio.tx_pwm.call_args_list if c.args[2]] == [2200, 1700, 1300]
    assert not passive.frequency
    gpio.gpio_write.assert_called_with(7, 21, 0)


def test_failed_shutdown_chime_still_releases_output(passive, gpio):
    import asyncio
    gpio.tx_pwm.side_effect = OSError()
    asyncio.run(passive.shutdown_chime())
    gpio.gpio_write.assert_called_with(7, 21, 0)


def test_held_passive_horn_renews_and_restores_alert(passive, gpio, monkeypatch):
    clock = Mock()
    monkeypatch.setattr('ingenuity.hardware.signals.time', clock)
    for i in range(8):
        clock.monotonic.return_value = 10 + i * .08
        assert passive.apply('hold', until=10 + i * .08 + .3)
        passive.tick(10 + i * .08, {'range_cm': 35})
        assert passive.frequency == 2500
    assert len(gpio.tx_pwm.call_args_list) >= 3
    assert all(c.args[2] == 2500 and c.args[-1] > 0 for c in gpio.tx_pwm.call_args_list)
    gpio.gpio_write.assert_not_called()
    assert passive.apply('release')
    assert passive.frequency == 2500
    gpio.tx_pwm.assert_called_with(7, 21, 2500, 50, 0, 450)


@pytest.mark.parametrize('option,hz', [('2000', 2000), ('bad', 2500), ('0', 2500), ('5000', 2500)])
def test_obstacle_tuning(monkeypatch, option, hz):
    monkeypatch.setenv('OBSTACLE_TONE_HZ', option)
    signals = Signals()
    signals.drive = {'range_cm': 25}
    assert signals._audio(10, 'stop') == (hz, .18)


def test_obstacle_tuning_requires_passive_buzzer_and_login(gpio, monkeypatch, client):
    url = '/api/signals/obstacle-tone'
    assert client.post(url, json={'hz': 2000}).status_code == 401
    login(client)
    assert client.post(url, json={'hz': 2000}).status_code == 409
    client.app.state.runtime.signals.passive = True
    for invalid in [True, 999, 4001, '2000']:
        assert client.post(url, json={'hz': invalid}).status_code == 422
    assert client.post(url, json={'hz': 2000}).status_code == 200
    assert client.get('/api/status').json()['signals']['alert_hz'] == 2000


@pytest.mark.parametrize('hz', [1000, 4000])
def test_selected_frequency_reaches_horn_and_obstacle_pwm(passive, gpio, hz):
    passive.alert_hz = hz
    assert passive.apply('hold', until=time.monotonic() + .30)
    gpio.tx_pwm.assert_called_with(7, 21, hz, 50, 0, round(hz * .2))
    assert passive.apply('release')
    gpio.tx_pwm.assert_called_with(7, 21, 0, 0)
    passive.tick(time.monotonic(), {'range_cm': 22})
    gpio.tx_pwm.assert_called_with(7, 21, hz, 50, 0, round(hz * .18))


def test_horn_never_builds_a_queue_or_uses_infinite_pwm(passive, gpio, monkeypatch):
    clock = Mock()
    monkeypatch.setattr('ingenuity.hardware.signals.time', clock)
    clock.monotonic.return_value = 10
    passive.apply('hold', until=10.30)
    gpio.tx_room.return_value = 8
    for t in (10.12, 10.21, 10.31):
        clock.monotonic.return_value = t
        passive.apply('hold', until=t+.30)
    assert gpio.tx_pwm.call_count == 1
    gpio.tx_busy.return_value = 0
    passive.tick(10.36, {})
    gpio.tx_pwm.assert_called_with(7, 21, 2500, 50, 0, 250)
    passive.tick(10.62, {})
    assert not passive.frequency
