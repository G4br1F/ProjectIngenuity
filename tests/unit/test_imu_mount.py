import math
import os
import unittest
from unittest.mock import patch

from ingenuity.hardware.inclinometer import Inclinometer


class MountTests(unittest.TestCase):
    def check_mount(self, direction, forward, left):
        with patch.dict(os.environ, {'IMU_X_DIRECTION': direction, 'IMU_SWAP_AXES': '0'}):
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

    def test_swap_preserves_signed_values_and_calibration_for_all_mounts(self):
        for direction in ('forward', 'right', 'left'):
            with self.subTest(direction=direction), patch.dict(os.environ, {'IMU_X_DIRECTION': direction}):
                with patch.dict(os.environ, {'IMU_SWAP_AXES': '0'}):
                    original = Inclinometer()
                with patch.dict(os.environ, {'IMU_SWAP_AXES': '1'}):
                    swapped = Inclinometer()
                for stamp, acceleration in [(10, (1.2, -2.3, 9.4)), (11, (-2.5, 3.2, 8.9))]:
                    with patch('ingenuity.hardware.inclinometer.time.monotonic', return_value=stamp):
                        for imu in (original, swapped):
                            imu.update(acceleration, stamp)
                        reading = original.snapshot()
                        self.assertEqual(swapped.snapshot(), {
                            'online': True, 'roll': reading['pitch'], 'pitch': reading['roll']})
                        if stamp == 10:
                            original.zero()
                            swapped.zero()
                            self.assertEqual(swapped.snapshot(), {'online': True, 'roll': 0, 'pitch': 0})
