"""Short-lived appearance match anchored to one confirmed YOLO frame."""
import cv2
import numpy as np


class DetailMatch:
    MAX_AGE = 0.60
    SCALE = 2
    MAX_RADIUS = 96  # pixels on the half-resolution image

    def __init__(self, anchor, box, point):
        self.point = point
        h, w = anchor.shape[:2]
        x, y = point
        # Stay inside the face/object, excluding its background and box edges.
        half_w = min(40, (x - box[0]) // 2, (box[2] - x) // 2)
        half_h = min(40, (y - box[1]) // 2, (box[3] - y) // 2)
        self.template = None
        if min(half_w, half_h) < 8:
            return
        self.left = max(0, (x - half_w) // 2)
        self.top = max(0, (y - half_h) // 2)
        right = min(w // 2, (x + half_w) // 2)
        bottom = min(h // 2, (y + half_h) // 2)
        template = self._gray_crop(anchor, self.left, self.top, right, bottom)
        if template.std() >= 10:
            self.template = template

    @staticmethod
    def _gray_crop(frame, left, top, right, bottom):
        crop = frame[2*top:2*bottom, 2*left:2*right]
        small = cv2.resize(crop, (right-left, bottom-top), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def locate(self, frame, age):
        if self.template is None or not 0 < age <= self.MAX_AGE:
            return None
        th, tw = self.template.shape
        radius = min(self.MAX_RADIUS, round(10 + 480 * age))
        left, top = max(0, self.left-radius), max(0, self.top-radius)
        right = min(frame.shape[1] // 2, self.left+tw+radius)
        bottom = min(frame.shape[0] // 2, self.top+th+radius)
        if right-left < tw or bottom-top < th:
            return None
        search = self._gray_crop(frame, left, top, right, bottom)
        scores = cv2.matchTemplate(search, self.template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (px, py) = cv2.minMaxLoc(scores)
        if peak < 0.80:
            return None
        # A second similar peak outside this neighbourhood makes the match ambiguous.
        dx, dy = max(2, tw//3), max(2, th//3)
        scores[max(0, py-dy):py+dy+1, max(0, px-dx):px+dx+1] = -1
        if peak - float(np.max(scores)) < 0.08:
            return None
        return (self.point[0] + self.SCALE * (left+px-self.left),
                self.point[1] + self.SCALE * (top+py-self.top))
