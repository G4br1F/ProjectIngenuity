"""Manual lighting and active buzzer. All calls run on the ASGI event loop."""
import asyncio
import logging
import os

log = logging.getLogger(__name__)


class Signals:
    pins = {'front': 16, 'rear': 20, 'beep': 21}

    def __init__(self):
        self.enabled = os.getenv('SIGNALS_ENABLED', '0') == '1'
        self.chip = None
        self.timer = None
        self.claimed = []
        self.state = dict.fromkeys(self.pins, False)

    def start(self):
        if not self.enabled:
            return
        try:
            import lgpio
            self.io = lgpio
            self.chip = lgpio.gpiochip_open(0)
            for pin in self.pins.values():
                lgpio.gpio_claim_output(self.chip, pin, 0)
                self.claimed.append(pin)
        except Exception:
            log.exception('GPIO luci e buzzer non disponibili')
            self.close()

    def snapshot(self):
        return {'enabled': self.enabled, 'ready': self.chip is not None, **self.state}

    def _write(self, name, on):
        self.io.gpio_write(self.chip, self.pins[name], int(on))
        self.state[name] = on

    def apply(self, action):
        if self.chip is None:
            return False
        try:
            if action == 'beep':
                if self.timer is None:
                    self._write('beep', True)
                    self.timer = asyncio.get_running_loop().call_later(0.2, self._silence)
            else:
                name, value = action.split('_')
                self._write(name, value == 'on')
            return True
        except Exception:
            log.exception('Errore comando luci o buzzer')
            self.close()
            return False

    def _silence(self):
        self.timer = None
        try:
            self._write('beep', False)
        except Exception:
            log.exception('Errore arresto buzzer')
            self.close()

    def off(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer = None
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
