import unittest
from unittest.mock import Mock
from ingenuity.navigation.drive import Drive, approach


class TestDrive(unittest.TestCase):
    def setUp(self):
        self.drive = Drive()
        self.drive.port = Mock()
        self.drive.port.write.side_effect = len
        self.drive.mode = 'seriale'
        self.state = {'mode': 'TRACKING', 'version': 4, 'target': {'center': [320, 180]}}
        self.batch = {'version': 4, 'size': [640, 360], 'captured_at': 10}
        self.sensors = {'range_cm': 80, 'pan_deg': 0}

    def plan(self, now=10.1):
        return approach(self.state, self.batch, self.sensors, now)[0]

    def test_signed_motor_mapping_and_stop(self):
        self.drive.mapping = (2, -1, 4, -3)
        self.drive.command('right')
        self.drive.port.write.assert_called_with(b'V -12 -12 12 12\n')
        self.drive.stop()
        self.drive.port.write.assert_called_with(b's\n')

    def test_approach_rotates_before_advancing(self):
        self.assertEqual(self.plan(), 'forward')
        self.sensors['pan_deg'] = -30
        self.assertEqual(self.plan(), 'turn_left')
        self.sensors['pan_deg'] = 0
        self.state['target']['center'][0] = 550
        self.assertEqual(self.plan(), 'turn_right')

    def test_stops_on_loss_age_range_or_invalid_association(self):
        self.assertEqual(self.plan(10.6), 'stop')
        self.sensors['range_cm'] = 30
        self.assertEqual(self.plan(), 'stop')
        self.sensors.clear()
        self.assertEqual(self.plan(), 'stop')
        self.sensors.update(range_cm=100, pan_deg=0)
        self.batch['version'] += 1
        self.assertEqual(self.plan(), 'stop')
        self.batch['version'] -= 1
        self.state['mode'] = 'LOST'
        self.assertEqual(self.plan(), 'stop')

    def test_measurements_expire_independently(self):
        self.drive.read_sensors(dict(self.sensors, battery_v=7.6, charge_pct=72), 10)
        self.assertEqual(self.drive.readings(11), {'battery_v': 7.6, 'charge_pct': 72})
        self.assertEqual(self.drive.readings(16), {})
        self.drive.read_sensors({'battery_v': float('nan'), 'charge_pct': True}, 11)
        self.assertEqual(self.drive.readings(11), {})

    def test_serial_error_releases_lease(self):
        port = self.drive.port
        port.write.side_effect = OSError('unplugged')
        self.drive.owner = object()
        self.drive.command('forward')
        self.assertIsNone(self.drive.owner)
        self.assertEqual(self.drive.action, 'stop')
        port.close.assert_called_once()

    def test_fragmented_sensor_packet_among_encoder_logs(self):
        port = self.drive.port
        chunks = [b'M1 T:0\nSENS {"battery_v":7', b'.4,"range_cm":54}\n']
        from unittest.mock import patch
        with patch('ingenuity.navigation.drive.time.monotonic', return_value=10):
            for chunk in chunks:
                port.in_waiting = len(chunk)
                port.read.return_value = chunk
                self.drive.poll()
        self.assertEqual(self.drive.readings(10), {'battery_v': 7.4, 'range_cm': 54})

    def test_partial_write_revokes_control(self):
        self.drive.port.write.side_effect = lambda data: 2
        self.drive.command('forward')
        self.assertEqual(self.drive.mode, 'errore')
        self.assertEqual(self.drive.action, 'stop')

    def test_feedback_and_expiry(self):
        port = self.drive.port
        port.in_waiting = 100
        port.read.return_value = b'M1 T:12 RPM:10.15 PWM:20 | M2 T:-12 RPM:-11.00 PWM:24\n'
        self.drive.poll()
        now = self.drive.sensors['rpm_1'][1]
        self.assertEqual(self.drive.readings(now+0.1), {'rpm_1': 10.15, 'rpm_2': -11})
        self.assertEqual(self.drive.readings(now+2), {})

    def test_stale_command_stops_and_releases(self):
        self.drive.owner = object()
        self.drive.command('left')
        self.drive.watchdog(self.drive.last_command + 0.41)
        self.drive.port.write.assert_called_with(b's\n')
        self.assertIsNone(self.drive.owner)

    def test_sonar_and_forward_interlock(self):
        import time
        sensor = self.drive.sonar
        sensor.enabled = True
        self.drive.command('forward')
        self.assertEqual(self.drive.action, 'stop')
        for ns in [6000000, 6000000, 1000000]:
            sensor._armed = True
            sensor._edge(0, 27, 1, 100)
            sensor._edge(0, 27, 0, ns+100)
            if ns == 6000000:
                self.drive.command('forward')
                self.assertEqual(self.drive.action, 'forward')
        now = time.monotonic()
        self.assertAlmostEqual(sensor.distance(now), 17.15, delta=0.1)
        self.drive.watchdog(now)
        self.assertEqual(self.drive.action, 'stop')
        self.assertIsNone(sensor.distance(now+0.3))
