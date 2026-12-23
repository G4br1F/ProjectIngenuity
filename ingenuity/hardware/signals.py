"""Automatic lights and passive or active buzzer. All calls run on the ASGI event loop."""
import asyncio
import time
import logging
import os

log = logging.getLogger(__name__)


class Signals:
    pins = {'front': 16, 'rear': 20, 'beep': 21}

    # Each note occupies a 200 ms slot, including a short silence.
    notes = {'Avvio': (1300, 1700, 2200), 'Spegnimento': (2200, 1700, 1300),
             'Batteria bassa': (900, 900), 'Errore': (2200, 1000, 2200)}

    def __init__(self):
        self.enabled = os.getenv('SIGNALS_ENABLED', '0') == '1'
        self.passive = os.getenv('BUZZER_TYPE', 'passive') != 'active'
        self.lights = os.getenv('LIGHTS_ENABLED', '0') == '1'
        self.frequency = 0
        self._pwm_end = 0
        self._single_room = 0
        try:
            self.alert_hz = int(os.getenv('OBSTACLE_TONE_HZ', '2500'))
            if not 1000 <= self.alert_hz <= 4000:
                raise ValueError
        except ValueError:
            self.alert_hz = 2500
        self.chip = None
        self.manual = {'front': None, 'rear': False}
        self.drive = {}
        self.light = None
        self.unit = None
        self.dark = self.low = self.moving = False
        self.pending = None
        self.notices = []
        self.boot_until = 0
        self.battery_reported = self.drive_error = False
        self.brake_until = self.horn_until = 0
        self.sound = self.rear_mode = ''
        self.sound_start = 0
        try:
            self.threshold = int(os.getenv('LIGHT_ON_LUX', '40'))
            if not 1 <= self.threshold <= 10000:
                raise ValueError
        except ValueError:
            self.threshold = 40
        self.claimed = []
        self.state = dict.fromkeys(self.pins, False)

    def start(self):
        if not self.enabled:
            return
        try:
            import lgpio
            self.io = lgpio
            self.chip = lgpio.gpiochip_open(0)
            for name, pin in self.pins.items():
                if name != 'beep' and not self.lights:
                    continue
                lgpio.gpio_claim_output(self.chip, pin, 0)
                self.claimed.append(pin)
        except Exception:
            log.exception('GPIO luci e buzzer non disponibili')
            self.close()

    def boot(self, now):
        self.boot_until = now + 0.65
        self.notices.append('Avvio')

    def report_error(self):
        if 'Errore' not in self.notices:
            self.notices.insert(0, 'Errore')

    async def shutdown_chime(self):
        if self.chip is None:
            return
        self.off()
        try:
            self.sound = 'Spegnimento'
            for hz in self.notes[self.sound]:
                if self.passive:
                    self._tone(hz, 0.12)
                else:
                    self.io.gpio_write(self.chip, self.pins['beep'], 1)
                    await asyncio.sleep(0.12)
                    self.io.gpio_write(self.chip, self.pins['beep'], 0)
                await asyncio.sleep(0.2 if self.passive else 0.08)
        except Exception:
            log.exception('Suono di spegnimento non disponibile')
        finally:
            self.off()

    def snapshot(self):
        return {'enabled': self.enabled, 'ready': self.chip is not None, **self.state,
                'lights_enabled': self.lights, 'buzzer_type': 'passive' if self.passive else 'active',
                'alert_hz': self.alert_hz, 'tone_hz': self.frequency, 'manual': self.manual.copy(), 'light': self.light, 'unit': self.unit,
                'rear_mode': self.rear_mode, 'low': self.low, 'sound': self.sound}

    def _ambient(self, now, sample):
        level = self.drive.get('light_pct')
        unit = '%'
        if level is None:
            unit = 'lx'
            if sample and 0 <= now - sample[0] <= 1.5:
                level = sample[1]
        if self.unit != unit:
            self.pending = None
        self.light, self.unit = level, unit
        # Hold the last decision on missing readings. Require stable light for 2 s.
        threshold = 30 if unit == '%' else self.threshold
        if level is None or (level < threshold * (1.5 if self.dark else 1)) == self.dark:
            self.pending = None
        elif self.pending is None:
            self.pending = now
        elif now - self.pending >= 2:
            self.dark = not self.dark
            self.pending = None

    def _audio(self, now, action):
        if now >= self.boot_until and 'Avvio' in self.notices:
            self.notices.remove('Avvio')
        cm = self.drive.get('range_cm')
        if now < self.horn_until:
            mode = 'Manuale'
        elif cm is not None and 0 < cm < 40:
            mode = 'Ostacolo'
        elif action == 'reverse':
            mode = 'Retromarcia'
        elif self.notices:
            mode = self.notices[0]
        else:
            mode = ''
        if mode != self.sound:
            self.sound, self.sound_start = mode, now
        elapsed = now - self.sound_start + 1e-8
        if mode == 'Manuale':
            return self.alert_hz, 0.2
        if mode == 'Retromarcia' and elapsed % 1 < 0.25:
            return 1200, 0.25
        if mode == 'Ostacolo':
            phase = elapsed % 0.9
            if phase < 0.18 or 0.28 <= phase < 0.46:
                return self.alert_hz, 0.18
        if mode in self.notes:
            slot = int(elapsed / 0.2)
            if slot >= len(self.notes[mode]):
                self.notices.pop(0)
                self.sound = ''
            elif elapsed - slot * 0.2 < 0.12:
                return self.notes[mode][slot], 0.12
        return 0, 0

    def _tone(self, hz, duration):
        pin = self.pins['beep']
        if self.frequency:
            # A finite burst may already have expired before the next 50 ms tick.
            self.frequency = 0
            try:
                if self.io.tx_busy(self.chip, pin, self.io.TX_PWM):
                    try:
                        self.io.tx_pwm(self.chip, pin, 0, 0)
                    except self.io.error as exc:
                        # The last cycle can finish between tx_busy and tx_pwm.
                        if (exc.value != self.io.error_text(self.io.BAD_PWM_MICROS)
                                or self.io.tx_busy(self.chip, pin, self.io.TX_PWM)):
                            raise
            finally:
                self.io.gpio_write(self.chip, pin, 0)
        if hz:
            # Finite bursts also stop if the event loop stalls.
            self._single_room = self.io.tx_pwm(self.chip, pin, hz, 50, 0, round(hz * duration))
            self.frequency = hz
        self.state['beep'] = bool(hz)

    def _extend_horn(self, now, hz):
        # Queue at most one continuation behind the active finite burst.
        # Avoid stopping PWM and pulling the pin low on every heartbeat.
        pin = self.pins['beep']
        end = max(now, self._pwm_end) + .10
        if end > self.horn_until:
            return
        if not self.io.tx_busy(self.chip, pin, self.io.TX_PWM):
            self._pwm_end = now
            self._single_room = self.io.tx_pwm(self.chip, pin, hz, 50, 0, round(hz * .10))
        elif self.io.tx_room(self.chip, pin, self.io.TX_PWM) >= self._single_room:
            self.io.tx_pwm(self.chip, pin, hz, 50, 0, round(hz * .10))
        else:
            return
        self._pwm_end = max(now, self._pwm_end) + .10

    def _render(self, now):
        action = self.drive.get('action', 'stop')
        moving = action != 'stop'
        if self.moving and not moving:
            self.brake_until = now + 1.2
        if moving:
            self.brake_until = 0
        self.moving = moving
        front = self.manual['front']
        if front is None:
            front = self.dark
        rear = moving or front or self.manual['rear']
        self.rear_mode = 'Fisse' if rear else 'Spente'
        if now < self.brake_until:
            self.rear_mode = 'Frenata'
            rear = int((now - (self.brake_until - 1.2) + 1e-6) / 0.2) % 2 == 1
        elif self.low and not moving:
            self.rear_mode = 'Batteria bassa'
            rear = now % 2 < 1
        outputs = {}
        if self.lights:
            outputs.update(front=front, rear=rear)
        else:
            self.rear_mode = 'Disattivate'
        previous_sound = self.sound
        hz, duration = self._audio(now, action)
        if self.passive:
            if hz != self.frequency or (hz and self.sound != previous_sound):
                self._tone(hz, duration)
                self._pwm_end = now + duration
            elif self.sound == 'Manuale' and self._pwm_end - now <= .10:
                self._extend_horn(now, hz)
        else:
            outputs['beep'] = bool(hz)
        for name, on in outputs.items():
            if self.state[name] != on:
                self.io.gpio_write(self.chip, self.pins[name], int(on))
                self.state[name] = on

    def tick(self, now, drive, sample=None):
        if self.chip is None:
            return
        try:
            self.drive = drive
            charge = drive.get('charge_pct')
            self.low = charge is not None and charge <= (24 if self.low else 20)
            if not self.low and 'Batteria bassa' in self.notices:
                self.notices.remove('Batteria bassa')
            if charge is not None and charge >= 25:
                self.battery_reported = False
            if self.low and not self.battery_reported:
                self.notices.append('Batteria bassa')
                self.battery_reported = True
            failed = drive.get('mode') == 'errore'
            if failed and not self.drive_error:
                self.report_error()
            self.drive_error = failed
            self._ambient(now, sample)
            self._render(now)
        except Exception:
            # Never interrupt the drive watchdog for an accessory failure.
            log.exception('Errore luci o buzzer')
            self.close()

    def apply(self, action, *, until=0):
        if self.chip is None or (not self.lights and action not in ('beep', 'hold', 'release')):
            return False
        now = time.monotonic()
        if action == 'hold':
            self.horn_until = until
        elif action == 'release':
            self.horn_until = 0
        elif action == 'beep':
            if now >= self.horn_until:
                self.horn_until = now + 0.2
        elif action == 'auto':
            self.manual = {'front': None, 'rear': False}
        else:
            name, value = action.split('_')
            self.manual[name] = value == 'on'
        try:
            self._render(now)
            return True
        except Exception:
            log.exception('Errore comando luci o buzzer')
            self.close()
            return False

    def off(self):
        self.manual = {'front': None, 'rear': False}
        self.horn_until = self.brake_until = 0
        self.notices.clear()
        if self.frequency:
            try:
                self._tone(0, 0)
            except Exception:
                log.exception('Errore arresto PWM')
                self.frequency = 0
        self.sound = ''
        for pin in self.claimed:
            try:
                self.io.gpio_write(self.chip, pin, 0)
            except Exception:
                log.exception('Errore spegnimento GPIO %s', pin)
        self.state = dict.fromkeys(self.pins, False)

    def close(self):
        self.off()
        if self.chip is not None:
            try:
                self.io.gpiochip_close(self.chip)
            except Exception:
                log.exception('Errore rilascio GPIO')
            self.chip = None
            self.claimed.clear()


def test_tones():
    """Standalone bench check, without starting camera, drive, lights or sonar."""
    signals = Signals()
    signals.enabled = signals.passive = True
    signals.lights = False
    signals.start()
    if signals.chip is None:
        raise SystemExit('GPIO21 non disponibile. Ferma il servizio e verifica lgpio e permessi.')
    try:
        for hz in (1600, 2000, 2500):
            print(f'GPIO21: {hz} Hz, 200 ms', flush=True)
            signals._tone(hz, 0.2)
            time.sleep(0.2)
            signals._tone(0, 0)
            time.sleep(0.35)
    finally:
        signals.close()


if __name__ == '__main__':
    test_tones()
