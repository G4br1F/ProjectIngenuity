"""Estimate chassis tilt from filtered gravity, independently of camera capture."""
import logging
import math
import os
import threading
import time


class Inclinometer:
    def __init__(self):
        self._mount = os.getenv('IMU_X_DIRECTION', 'forward').strip().lower()
        if self._mount not in ('forward', 'right', 'left'):
            logging.getLogger(__name__).warning('IMU_X_DIRECTION non valida, uso forward')
            self._mount = 'forward'
        self._swap_axes = os.getenv('IMU_SWAP_AXES', '1').strip() == '1'
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._gravity = None
        self._stamp = -math.inf
        self._roll_zero = self._pitch_zero = 0.0

    def start(self):
        self._thread = threading.Thread(target=self._run, name='inclinometer', daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def update(self, acceleration, now):
        # Chassis coordinates: X forward, Y left, Z up.
        x, y, z = acceleration
        if self._mount == 'right':
            acceleration = (y, -x, z)
        elif self._mount == 'left':
            acceleration = (-y, x, z)
        magnitude = math.hypot(*acceleration)
        if not 7.5 <= magnitude <= 12.0:
            return
        with self._lock:
            dt = now - self._stamp
            if dt > 0.6 or self._gravity is None:
                self._gravity = tuple(acceleration)
            else:
                gain = -math.expm1(-max(0, dt) / 0.16)
                self._gravity = tuple(old + gain * (new-old)
                                      for old, new in zip(self._gravity, acceleration))
            self._stamp = now

    def _angles(self):
        x, y, z = self._gravity
        return math.degrees(math.atan2(y, z)), math.degrees(math.atan2(x, math.hypot(y, z)))

    def zero(self):
        with self._lock:
            if time.monotonic() - self._stamp > 0.6:
                raise ValueError('Attendi una lettura valida del GY-521')
            self._roll_zero, self._pitch_zero = self._angles()

    def snapshot(self):
        with self._lock:
            if time.monotonic() - self._stamp > 0.6:
                return {'online': False, 'roll': None, 'pitch': None}
            roll, pitch = self._angles()
            roll = (roll - self._roll_zero + 180) % 360 - 180
            pitch -= self._pitch_zero
            # Map the two readings once, after mount compensation and zeroing.
            # The dashboard and API both use this mapping, with no sign flip.
            if self._swap_axes:
                roll, pitch = pitch, roll
            return {'online': True, 'roll': round(roll, 1), 'pitch': round(pitch, 1)}

    def _run(self):
        try:
            from adafruit_extended_bus import ExtendedI2C
            import adafruit_mpu6050
        except (ImportError, NotImplementedError):
            return
        while not self._stop.is_set():
            bus = None
            try:
                bus = ExtendedI2C(6)
                sensor = adafruit_mpu6050.MPU6050(bus, address=0x68)
                while not self._stop.is_set():
                    self.update(sensor.acceleration, time.monotonic())
                    self._stop.wait(0.05)
            except (OSError, ValueError, RuntimeError):
                with self._lock:
                    self._stamp = -math.inf
            finally:
                if bus is not None:
                    bus.deinit()
            self._stop.wait(4)
