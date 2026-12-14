import math
import os
import unittest
from unittest.mock import patch

from ingenuity.hardware.inclinometer import Inclinometer


class MountTests(unittest.TestCase):
    def check_mount(self, direction, forward, left):
        with patch.dict(os.environ, {'IMU_X_DIRECTION': direction}):
            imu = Inclinometer()
        z = 4.9 * math.sqrt(3)
        with patch('ingenuity.hardware.inclinometer.time.monotonic', return_value=10):
            imu.update((*forward, z), 10)
            self.assertEqual(imu.snapshot(), {'online': True, 'roll': 0, 'pitch': 30})
            imu.zero()
            self.assertEqual(imu.snapshot()['pitch'], 0)
        with patch('ingenuity.hardware.inclinometer.time.monotonic', return_value=11):
            imu.update((*left, z), 11)
            self.assertEqual(imu.snapshot(), {'online': True, 'roll': 30, 'pitch': -30})

    def test_right(self):
        self.check_mount('right', (0, 4.9), (-4.9, 0))

    def test_left(self):
        self.check_mount('left', (0, -4.9), (4.9, 0))

    def test_invalid_falls_back_to_forward(self):
        with self.assertLogs('ingenuity.hardware.inclinometer', level='WARNING'):
            self.check_mount('invalid', (4.9, 0), (0, 4.9))
