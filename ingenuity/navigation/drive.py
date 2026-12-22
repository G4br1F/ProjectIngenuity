"""Commands are ordered front-left, front-right, rear-left, rear-right."""
import json
import math
import os
import re
from ingenuity.hardware.sonar import Sonar
import time

VECTORS = {
    'stop': (0, 0, 0, 0), 'forward': (1, 1, 1, 1), 'reverse': (-1, -1, -1, -1),
    'left': (-1, 1, 1, -1), 'right': (1, -1, -1, 1),
    'turn_left': (-1, 1, -1, 1), 'turn_right': (1, -1, 1, -1),
}


def approach(tracking, batch, sensors, now):
    target = tracking.get('target')
    stamp = batch.get('captured_at')
    if (stamp is None or tracking.get('mode') != 'TRACKING' or tracking.get('error') or not target
            or tracking['version'] != batch['version']
            or not 0 <= now - stamp <= 0.45):
        return 'stop', 'Attendo un bersaglio osservato di recente'
    if target.get('class') == 'person' and 'aim_kind' in target:
        if (target['aim_kind'] != 'face' or not target.get('aim_center')
                or now >= target.get('face_valid_until', math.inf)):
            return 'stop', 'Attendo la conferma del volto'
    pan = sensors.get('pan_deg')
    distance = sensors.get('range_cm')
    if pan is None or distance is None:
        return 'stop', 'Servono distanza frontale e angolo pan misurati'
    if distance <= 45:
        return 'stop', 'Distanza di arresto raggiunta'
    # Positive pan and image x both point to the right of the chassis.
    x = 2 * target['center'][0] / batch['size'][0] - 1
    if abs(pan) > 8:
        return ('turn_right' if pan > 0 else 'turn_left'), 'Allineamento alla gimbal'
    if abs(x) > 0.22:
        return ('turn_right' if x > 0 else 'turn_left'), 'Allineamento al bersaglio'
    return 'forward', 'Avvicinamento assistito'


class Drive:
    """Single event-loop owner of the serial port and operator lease."""
    def __init__(self):
        self.sonar = Sonar()
        self.last_command = 0.0
        self.port = None
        self.mapping = (1, 2, 3, 4)
        self.owner = None
        self.action = 'stop'
        self.mode = 'simulazione'
        self.reason = 'In attesa'
        self.sensors = {}
        self.buffer = b''

    def open(self):
        self.sonar.start()
        path = os.getenv('DRIVE_PORT')
        if not path:
            return
        try:
            import serial
            mapping = tuple(int(i) for i in os.getenv('DRIVE_WHEEL_MAP', '').split(','))
            if sorted(map(abs, mapping)) != [1, 2, 3, 4]:
                raise ValueError('Configurare DRIVE_WHEEL_MAP per M1…M4')
            self.mapping = mapping
            self.port = serial.Serial(path, 115200, timeout=0, write_timeout=0.1, exclusive=True)
            self.mode = 'seriale'
            self.command('stop')
        except (ImportError, OSError, ValueError) as exc:
            self.failure(exc)

    def failure(self, exc):
        port, self.port = self.port, None
        self.action, self.mode, self.reason = 'stop', 'errore', str(exc)
        self.owner = None
        self.sensors.clear()
        if port:
            port.close()

    def poll(self):
        if not self.port:
            return
        try:
            waiting = self.port.in_waiting
            if waiting > 4096:
                self.port.reset_input_buffer()
                self.buffer = b''
                self.sensors.clear()
                return
            self.buffer += self.port.read(waiting)
            lines = self.buffer.split(b'\n')
            self.buffer = lines.pop()
            if len(self.buffer) > 512:
                self.buffer = b''
            for line in lines:
                if line.startswith(b'M1 ') and len(line) <= 512:
                    for motor, rpm in re.findall(rb'M([1-4]) T:[^ ]+ RPM:([-+]?\d+(?:\.\d+)?)', line):
                        speed = float(rpm)
                        if math.isfinite(speed):
                            self.sensors['rpm_' + motor.decode()] = (speed, time.monotonic())
                if line.startswith(b'SENS ') and len(line) <= 512:
                    try:
                        packet = json.loads(line[5:])
                    except (ValueError, UnicodeError):
                        continue
                    if isinstance(packet, dict):
                        self.read_sensors(packet, time.monotonic())
        except OSError as exc:
            self.failure(exc)

    def read_sensors(self, packet, now):
        bounds = {'light_pct': (0, 100), 'battery_v': (0, 30), 'charge_pct': (0, 100),
                  'range_cm': (0.1, 500), 'pan_deg': (-180, 180)}
        for key, (low, high) in bounds.items():
            value = packet.get(key)
            if key not in packet:
                continue
            if type(value) in (float, int) and low <= value <= high and math.isfinite(value):
                self.sensors[key] = (value, now)
            else:
                self.sensors.pop(key, None)

    def readings(self, now):
        data = {key: value for key, (value, stamp) in self.sensors.items()
                if 0 <= now - stamp <= (1.0 if key.startswith('rpm_') else 0.45 if key in ('range_cm', 'pan_deg') else 5)}
        if self.sonar.enabled:
            data.pop('range_cm', None)
            cm = self.sonar.distance(now)
            if cm is not None:
                data['range_cm'] = cm
        return data

    def blocked(self, now):
        if not self.sonar.enabled:
            return False
        cm = self.sonar.distance(now)
        if cm is None or cm <= 45:
            self.reason = 'Eco assente o scaduto' if cm is None else 'Ostacolo entro 45 cm'
            return True
        return False

    def watchdog(self, now):
        if self.action == 'stop':
            return
        if now - self.last_command > 0.40:
            self.reason = 'Comando scaduto'
            self.stop()
        elif self.action == 'forward' and self.blocked(now):
            self.stop()

    def command(self, action):
        now = time.monotonic()
        if action == 'forward' and self.blocked(now):
            self.stop()
            return
        self.last_command = now
        vector = VECTORS[action]
        if self.port:
            speeds = [12 * vector[abs(i)-1] * (1 if i > 0 else -1) for i in self.mapping]
            line = 's\n' if action == 'stop' else 'V ' + ' '.join(map(str, speeds)) + '\n'
            try:
                if self.port.write(line.encode('ascii')) != len(line):
                    raise OSError('Scrittura seriale incompleta')
            except OSError as exc:
                self.failure(exc)
                return
        self.action = action if self.mode != 'errore' else 'stop'

    def stop(self):
        self.owner = None
        self.command('stop')

    def close(self):
        self.stop()
        self.sonar.close()
        if self.port:
            self.port.close()

