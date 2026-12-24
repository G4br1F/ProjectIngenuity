import math
import os
import unittest
from unittest.mock import patch

from ingenuity.hardware.inclinometer import Inclinometer
from ingenuity.hardware.pan_tracker import PanTracker
from ingenuity.vision.tracking import TrackingManager


class Camera:
    def __init__(self):
        self.publish(1, 10.0, 320)

    def publish(self, version, stamp, x):
        self.batch = {'version': version, 'captured_at': stamp, 'size': [640, 360],
                      'objects': [{'class': 'bottle', 'center': [x, 180]}]}

    def get_detection_snapshot(self):
        return self.batch


class Servos:
    def pan(self, speed):
        self.pan_speed = speed

    def tilt(self, speed):
        self.tilt_speed = speed

    def stop(self):
        self.pan(0)
        self.tilt(0)


class Tests(unittest.TestCase):
    def test_inclination_default_swap_zero_sign_and_stale(self):
        with patch.dict(os.environ, {'IMU_X_DIRECTION': 'forward'}):
            os.environ.pop('IMU_SWAP_AXES', None)
            imu = Inclinometer()
        with patch('ingenuity.hardware.inclinometer.time.monotonic', return_value=10):
            imu.update((0, 4.9, 4.9*math.sqrt(3)), 10)
            self.assertEqual(imu.snapshot(), {'online': True, 'roll': 0, 'pitch': 30})
            imu.zero()
            self.assertEqual(imu.snapshot(), {'online': True, 'roll': 0, 'pitch': 0})
        with patch('ingenuity.hardware.inclinometer.time.monotonic', return_value=12):
            self.assertFalse(imu.snapshot()['online'])
            with self.assertRaises(ValueError):
                imu.zero()
            imu.update((4.9, 0, 4.9*math.sqrt(3)), 12)
            self.assertEqual(imu.snapshot(), {'online': True, 'roll': 30, 'pitch': -30})

    def setUp(self):
        self.camera, self.servos = Camera(), Servos()
        self.control = PanTracker(self.camera, self.servos, TrackingManager(),
                                  autostart=False, clock=lambda: 10)

    def test_manual_tilt_uses_calibrated_drive_in_both_polarities(self):
        for polarity, up, down in [(-1, 0.28, -0.38), (1, -0.38, 0.20)]:
            self.control.tilt_direction = polarity
            self.control.jog('up')
            self.assertAlmostEqual(self.servos.tilt_speed, up)
            self.control.step(10.101)
            self.assertEqual(self.servos.tilt_speed, 0)
            self.control.jog('down')
            self.assertAlmostEqual(self.servos.tilt_speed, down)

    def test_manual_pulse_expires_and_tracking_preempts(self):
        self.control.jog('up')
        self.assertNotEqual(self.servos.tilt_speed, 0)
        self.control.step(10.11)
        self.assertEqual(self.servos.tilt_speed, 0)
        self.control.jog('left')
        self.control.select(0, 1)
        self.assertEqual(self.servos.pan_speed, 0)
        with self.assertRaises(ValueError):
            self.control.jog('right')
        self.camera.batch = dict(self.camera.batch, version=2, objects=[])
        self.control.step(10.1)
        self.assertEqual(self.control.snapshot()['mode'], 'LOST')
        with self.assertRaises(ValueError):
            self.control.jog('up')
        self.control.stop_tracking()
        self.control.jog('down')
        self.assertNotEqual(self.servos.tilt_speed, 0)

    def test_pan_waits_when_target_is_already_approaching_center(self):
        self.camera.publish(1, 10, 395)
        self.control.select(0, 1)
        for version, x in enumerate([386, 354], 2):
            stamp = 10.08 + (version-2)*0.07
            self.camera.publish(version, stamp, x)
            self.control.step(stamp)
        self.assertEqual(self.servos.pan_speed, 0)
        # A stationary off-centre target must eventually receive a correction.
        for version in range(5, 12):
            stamp = 10.30 + (version-5)*0.07
            self.camera.publish(version, stamp, 365)
            self.control.step(stamp)
            if self.servos.pan_speed:
                break
        self.assertNotEqual(self.servos.pan_speed, 0)
