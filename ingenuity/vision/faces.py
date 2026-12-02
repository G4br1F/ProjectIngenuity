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
                self.detector = cv2.FaceDetectorYN.create(str(path), '', (384, 224), 0.78, 0.3)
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
    def associate(objects, faces, scores=None):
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
            elif len(owners) > 1 and (scores is None or scores[face] >= FaceHistory.NEW_FACE_SCORE):
                shared.update(owners)
        for i, (person, candidates) in enumerate(zip(people, matches)):
            if scores is not None and len(candidates) > 1:
                strong = [face for face in candidates if scores[face] >= FaceHistory.NEW_FACE_SCORE]
                if strong:
                    candidates = strong
            person.pop('face_source', None)
            person.pop('_face_score', None)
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
            if min(w, h) < 10:
                continue
            # A small margin accommodates landmarks near the edge of a turned face.
            points = row[4:14].reshape(5, 2)
            if any(not (x-0.1*w <= px <= x+1.1*w and y-0.1*h <= py <= y+1.1*h)
                   for px, py in points):
                continue
            eye_y = (points[0, 1] + points[1, 1])/2
            mouth_y = (points[3, 1] + points[4, 1])/2
            if mouth_y-eye_y >= 0.12*h:
                boxes.append((x, y, w, h, float(row[14])))
        return boxes

    @staticmethod
    def _person_crop(frame, body):
        height, width = frame.shape[:2]
        left, top, right, bottom = body
        margin_x = round(0.15*(right-left))
        margin_y = round(0.15*(bottom-top))
        x = max(0, left-margin_x)
        y = max(0, top-margin_y)
        right = min(width, right+margin_x+1)
        bottom = min(height, bottom+margin_y+1)
        if right-x < 32 or bottom-y < 32:
            return frame, 0, 0
        return frame[y:bottom, x:right], x, y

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
            image, offset_x, offset_y = frame, 0, 0
            if self.backend == 'yunet' and len(people) == 1:
                image, offset_x, offset_y = self._person_crop(frame, people[0]['box'])
            image_height, image_width = image.shape[:2]
            scale = min(1.0, max_side/max(image_width, image_height))
            small = self.cv2.resize(image, (round(image_width*scale), round(image_height*scale)))
            if self.backend == 'yunet':
                boxes = self._yunet_faces(small)
            else:
                gray = self.cv2.cvtColor(small, self.cv2.COLOR_BGR2GRAY)
                boxes = self.detector.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
            sx, sy = small.shape[1]/image_width, small.shape[0]/image_height
            scores = {}
            for x, y, w, h, *confidence in boxes:
                x1 = max(0, offset_x + round(x/sx))
                y1 = max(0, offset_y + round(y/sy))
                x2 = min(width-1, offset_x + round((x+w)/sx))
                y2 = min(height-1, offset_y + round((y+h)/sy))
                if x1 < x2 and y1 < y2:
                    box = (x1, y1, x2, y2)
                    score = confidence[0] if confidence else 1.0
                    scores[box] = max(score, scores.get(box, 0.0))
            self.associate(objects, scores, scores)
            if self.backend == 'yunet':
                for person in people:
                    if person['aim_kind'] == 'face':
                        person['_face_score'] = scores[tuple(person['face_box'])]
                        _, top, _, bottom = person['box']
                        if person['aim_center'][1] > top+0.72*(bottom-top):
                            person['aim_kind'] = 'face_rejected'
                            del person['face_box'], person['aim_center'], person['_face_score']
                self.history.update(frame, people, time.monotonic() if stamp is None else stamp)
            self.error = None
        except Exception as exc:
            self.history.previous.clear()
            self.associate(objects, [])
            self.error = str(exc)
