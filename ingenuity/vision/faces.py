"""Optional frontal-face detection; association never changes body identity."""
from pathlib import Path
import math
import os
import time

from ingenuity.vision.face_history import FaceHistory


class FaceLocator:
    def __init__(self, cv2):
        self.cv2 = cv2
        self.enabled = os.getenv('TRACK_FACE_ENABLED', '1') == '1'
        self.error = None
        self.detector = None
        self.backend = os.getenv('FACE_DETECTOR', 'yunet').lower()
        self.history = FaceHistory()
        if not self.enabled:
            return
        if self.backend == 'yunet':
            path = Path(__file__).with_name('models') / 'face_detection_yunet_2023mar.onnx'
            try:
                self.detector = cv2.FaceDetectorYN.create(str(path), '', (384, 224), 0.90, 0.3)
            except Exception as exc:
                self.error = str(exc)
            return
        if self.backend != 'haar':
            self.error = 'FACE_DETECTOR deve essere yunet o haar'
            return
        configured = os.getenv('FACE_CASCADE_PATH')
        candidates = [Path(configured)] if configured else [
            Path(getattr(getattr(cv2, 'data', None), 'haarcascades', '/nonexistent')) /
            'haarcascade_frontalface_default.xml',
            Path('/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml'),
        ]
        try:
            path = next((p for p in candidates if p.is_file()), None)
            if path is None:
                raise FileNotFoundError('Cascade volto assente: impostare FACE_CASCADE_PATH')
            self.detector = cv2.CascadeClassifier(str(path))
            if self.detector.empty():
                raise ValueError('Cascade volto non valida')
        except Exception as exc:
            self.error = str(exc)
            self.detector = None

    @staticmethod
    def associate(objects, faces):
        people = [obj for obj in objects if obj['class'] == 'person']
        matches = [[] for _ in people]
        shared = set()
        for face in faces:
            x1, y1, x2, y2 = face
            cx, cy = (x1+x2)/2, (y1+y2)/2
            owners = []
            for i, person in enumerate(people):
                left, top, right, bottom = person['box']
                if left <= cx <= right and top <= cy <= bottom:
                    owners.append(i)
            # Reject overlapping owners instead of steering another person's face.
            if len(owners) == 1:
                matches[owners[0]].append(face)
            elif len(owners) > 1:
                shared.update(owners)
        for i, (person, candidates) in enumerate(zip(people, matches)):
            person.pop('face_source', None)
            person.pop('face_valid_until', None)
            person.pop('face_box', None)
            person.pop('aim_center', None)
            person['aim_kind'] = 'face_missing'
            if i in shared:
                person['aim_kind'] = 'face_ambiguous'
            elif len(candidates) == 1:
                x1, y1, x2, y2 = candidates[0]
                person['face_box'] = list(candidates[0])
                person['aim_center'] = [(x1+x2)//2, (y1+y2)//2]
                person['aim_kind'] = 'face'
            elif candidates:
                person['aim_kind'] = 'face_ambiguous'

    def _yunet_faces(self, image):
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, rows = self.detector.detect(image)
        if rows is None:
            return []
        boxes = []
        for row in rows:
            if not all(math.isfinite(v) for v in row):
                continue
            x, y, w, h = row[:4]
            if min(w, h) < 12:
                continue
            # A small margin accommodates landmarks near the edge of a turned face.
            points = row[4:14].reshape(5, 2)
            if any(not (x-0.1*w <= px <= x+1.1*w and y-0.1*h <= py <= y+1.1*h)
                   for px, py in points):
                continue
            eye_y = (points[0, 1] + points[1, 1])/2
            mouth_y = (points[3, 1] + points[4, 1])/2
            if mouth_y-eye_y >= 0.12*h:
                boxes.append((x, y, w, h))
        return boxes

    def enrich(self, frame, objects, stamp=None):
        if not self.enabled:
            return
        people = [o for o in objects if o['class'] == 'person']
        self.associate(objects, [])
        if self.detector is None or not people:
            self.history.previous.clear()
            return
        try:
            height, width = frame.shape[:2]
            max_side = 384 if self.backend == 'yunet' else 640
            scale = min(1.0, max_side/max(width, height))
            small = self.cv2.resize(frame, (round(width*scale), round(height*scale)))
            if self.backend == 'yunet':
                boxes = self._yunet_faces(small)
            else:
                gray = self.cv2.cvtColor(small, self.cv2.COLOR_BGR2GRAY)
                boxes = self.detector.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
            sx, sy = small.shape[1]/width, small.shape[0]/height
            faces = []
            for x, y, w, h in boxes:
                x1, y1 = max(0, round(x/sx)), max(0, round(y/sy))
                x2, y2 = min(width-1, round((x+w)/sx)), min(height-1, round((y+h)/sy))
                if x1 < x2 and y1 < y2:
                    faces.append((x1, y1, x2, y2))
            self.associate(objects, faces)
            if self.backend == 'yunet':
                for person in people:
                    if person['aim_kind'] == 'face':
                        _, top, _, bottom = person['box']
                        if person['aim_center'][1] > top+0.72*(bottom-top):
                            person['aim_kind'] = 'face_rejected'
                            del person['face_box'], person['aim_center']
                self.history.update(frame, people, time.monotonic() if stamp is None else stamp)
            self.error = None
        except Exception as exc:
            self.history.previous.clear()
            self.associate(objects, [])
            self.error = str(exc)
