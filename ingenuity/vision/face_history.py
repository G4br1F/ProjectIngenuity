"""Confirm face detections and bridge one missed detection using image evidence."""
from dataclasses import dataclass

from ingenuity.vision.detail import DetailMatch


def overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = ((a[2]-a[0]) * (a[3]-a[1]) +
             (b[2]-b[0]) * (b[3]-b[1]) - intersection)
    return intersection / union if union > 0 else 0.0


def relative_face(face, body):
    x, y, right, bottom = body
    w, h = right-x, bottom-y
    return ((face[0]-x)/w, (face[1]-y)/h, (face[2]-x)/w, (face[3]-y)/h)


@dataclass
class Observation:
    body: tuple
    face: tuple
    stamp: float
    matcher: DetailMatch = None
    bridged: bool = False


class FaceHistory:
    CONFIRM_WINDOW = 0.8
    BRIDGE_WINDOW = 0.55

    def __init__(self):
        self.previous = []

    def update(self, frame, people, stamp):
        previous, self.previous = self.previous, []
        owners = [[i for i, person in enumerate(people)
                   if overlap(old.body, person['box']) >= 0.24]
                  for old in previous]
        for i, person in enumerate(people):
            body = tuple(person['box'])
            candidates = [k for k, indices in enumerate(owners) if i in indices]
            old = None
            if len(candidates) == 1 and owners[candidates[0]] == [i]:
                candidate = previous[candidates[0]]
                if 0 < stamp - candidate.stamp <= self.CONFIRM_WINDOW:
                    old = candidate
            kind = person['aim_kind']
            if kind == 'face':
                face = tuple(person['face_box'])
                current = Observation(body, face, stamp)
                self.previous.append(current)
                if old and overlap(relative_face(face, body),
                                   relative_face(old.face, old.body)) >= 0.20:
                    current.matcher = DetailMatch(frame, face, person['aim_center'])
                    person['face_source'] = 'detected'
                else:
                    person['aim_kind'] = 'face_pending'
                    del person['face_box'], person['aim_center']
            elif (kind == 'face_missing' and len(people) == 1 and len(previous) == 1
                  and old and old.matcher and not old.bridged
                  and stamp - old.stamp < self.BRIDGE_WINDOW):
                point = old.matcher.locate(frame, stamp-old.stamp)
                if point is None:
                    continue
                left, top, right, bottom = old.face
                dx = point[0] - (left+right)//2
                dy = point[1] - (top+bottom)//2
                shifted = (left+dx, top+dy, right+dx, bottom+dy)
                if not (body[0] <= point[0] <= body[2] and
                        body[1] <= point[1] <= body[1]+0.72*(body[3]-body[1]) and
                        0 <= shifted[0] < shifted[2] < frame.shape[1] and
                        0 <= shifted[1] < shifted[3] < frame.shape[0]):
                    continue
                person.update(aim_kind='face', face_source='visual', face_box=list(shifted),
                              aim_center=list(point), face_valid_until=old.stamp+self.BRIDGE_WINDOW)
                old.bridged = True
                self.previous.append(old)
