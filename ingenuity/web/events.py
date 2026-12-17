"""Small in-memory history of application warnings, independent of systemd."""
from collections import deque
import logging


class EventLog(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.records = deque(maxlen=50)
        self.sequence = 0

    def emit(self, record):
        self.sequence += 1
        self.records.append({'id': self.sequence, 'time': record.created,
                             'message': record.getMessage()[:300]})

    def after(self, cursor):
        self.acquire()
        try:
            if cursor == self.sequence:
                return []
            return [entry for entry in self.records if entry['id'] > cursor]
        finally:
            self.release()
