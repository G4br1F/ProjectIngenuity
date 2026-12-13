"""HC-SR04 on Pi 4. Capture both edges using kernel timestamps."""
import logging
import os
import threading
import time
from statistics import median
from collections import deque

log = logging.getLogger(__name__)


class Sonar:
    TRIG = 17
    ECHO = 27

    def __init__(self):
        self.enabled = os.getenv('SONAR_ENABLED', '0') == '1'
        self._stop = threading.Event()
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._thread = None
        self._recent = deque(maxlen=3)
        self._rise = None
        self._armed = False
        self._reading = (0, None)

    def start(self):
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True, name='hc-sr04')
            self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)

    def distance(self, now):
        stamp, cm = self._reading
        return cm if 0 <= now-stamp <= 0.25 else None

    def _edge(self, chip, pin, level, timestamp):
        with self._lock:
            if not self._armed:
                return
            if level == 1:
                self._rise = timestamp
            elif level == 0 and self._rise is not None:
                cm = (timestamp - self._rise) * 34300 / 2e9
                self._armed = False
                if 2 <= cm <= 400:
                    self._recent.append(cm)
                    # React to the nearest new echo immediately. Filter isolated long echoes.
                    value = min(cm, median(self._recent))
                    self._reading = (time.monotonic(), round(value, 1))
                else:
                    self._reading = (0, None)
                    self._recent.clear()
                self._done.set()

    def _run(self):
        chip = callback = None
        try:
            import lgpio
            chip = lgpio.gpiochip_open(0)
            lgpio.gpio_claim_output(chip, self.TRIG, 0)
            lgpio.gpio_claim_alert(chip, self.ECHO, lgpio.BOTH_EDGES)
            callback = lgpio.callback(chip, self.ECHO, lgpio.BOTH_EDGES, self._edge)
            while not self._stop.is_set():
                with self._lock:
                    self._rise = None
                    self._done.clear()
                    self._armed = True
                lgpio.gpio_write(chip, self.TRIG, 1)
                time.sleep(0.000015)
                lgpio.gpio_write(chip, self.TRIG, 0)
                if not self._done.wait(0.035):
                    with self._lock:
                        self._armed = False
                        self._reading = (0, None)
                        self._recent.clear()
                self._stop.wait(0.065)
        except Exception:
            log.exception('HC-SR04 indisponibile su GPIO 17/27')
        finally:
            self._reading = (0, None)
            if callback is not None:
                callback.cancel()
            if chip is not None:
                lgpio.gpiochip_close(chip)
