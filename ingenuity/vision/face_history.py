"""Confirm face detections and bridge short detection gaps using image evidence."""
from dataclasses import dataclass
import math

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
    bridged: int = 0


class FaceHistory:
    CONFIRM_WINDOW = 0.8
    BRIDGE_WINDOW = 0.55
    NEW_FACE_SCORE = 0.88
    MAX_BRIDGED_FRAMES = 2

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
                strong = person.pop('_face_score') >= self.NEW_FACE_SCORE
                consistent = old and overlap(relative_face(face, body),
                                             relative_face(old.face, old.body)) >= 0.20
                # During a crouch the face can move rapidly within the YOLO
                # box. Only a recent confirmed template plus a strong new
                # detection can override the ordinary position/overlap gate.
                x, y = person['aim_center']
                fraction = (y-body[1])/(body[3]-body[1])
                low = fraction > .72
                if ((low or not consistent) and strong and fraction <= .90
                        and len(people) == len(previous) == 1 and old and old.matcher
                        and stamp-old.stamp < self.BRIDGE_WINDOW):
                    matched = old.matcher.locate(frame, stamp-old.stamp)
                    tolerance = max(4, .20 * min(face[2]-face[0], face[3]-face[1]))
                    if matched and math.dist(matched, (x, y)) <= tolerance:
                        consistent = True
                        low = False
                if low:
                    person['aim_kind'] = 'face_rejected'
                    del person['face_box'], person['aim_center']
                    continue
                current = Observation(body, face, stamp)
                if consistent and (strong or old.matcher is not None):
                    current.matcher = DetailMatch(frame, face, person['aim_center'])
                    self.previous.append(current)
                    person['face_source'] = 'detected'
                else:
                    if strong:
                        self.previous.append(current)
                    person['aim_kind'] = 'face_pending'
                    del person['face_box'], person['aim_center']
            elif (kind == 'face_missing' and len(people) == 1 and len(previous) == 1
                  and old and old.matcher and old.bridged < self.MAX_BRIDGED_FRAMES
                  and stamp - old.stamp < self.BRIDGE_WINDOW):
                point = old.matcher.locate(frame, stamp-old.stamp)
                if point is None:
                    continue
                left, top, right, bottom = old.face
                dx = point[0] - (left+right)//2
                dy = point[1] - (top+bottom)//2
                # The matching pixels may still be visible when the outer
                # face rectangle just crossed a frame boundary.
                height, width = frame.shape[:2]
                clipped = [max(0, left+dx), max(0, top+dy),
                           min(width-1, right+dx), min(height-1, bottom+dy)]
                if not (body[0] <= point[0] <= body[2] and
                        body[1] <= point[1] <= body[1]+0.72*(body[3]-body[1]) and
                        clipped[2]-clipped[0] >= .60*(right-left) and
                        clipped[3]-clipped[1] >= .60*(bottom-top)):
                    continue
                person.update(aim_kind='face', face_source='visual', face_box=clipped,
                              aim_center=list(point), face_valid_until=old.stamp+self.BRIDGE_WINDOW)
                old.bridged += 1
                self.previous.append(old)
