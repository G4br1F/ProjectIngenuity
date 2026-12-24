"""Short-lived appearance match anchored to one confirmed YOLO frame."""
import cv2


class DetailMatch:
    MAX_AGE = 0.60
    SCALE = 2
    MAX_RADIUS = 96  # pixels on the half-resolution image

    def __init__(self, anchor, box, point, *, allow_scale=False):
        self.allow_scale = allow_scale
        self._scaled = None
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

    @staticmethod
    def _peak(search, template):
        scores = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (px, py) = cv2.minMaxLoc(scores)
        th, tw = template.shape
        dx, dy = max(2, tw//3), max(2, th//3)
        scores[max(0, py-dy):py+dy+1, max(0, px-dx):px+dx+1] = -1
        return peak, px+tw/2, py+th/2, float(scores.max())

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
        best = self._peak(search, self.template)
        # An approaching or receding subject changes size between inferences.
        # Retry only near misses, keeping the original pixels as the anchor.
        if self.allow_scale and .55 <= best[0] < .80 and min(tw, th) >= 16:
            if self._scaled is None:
                self._scaled = [cv2.resize(self.template, (round(tw*k), round(th*k)))
                                for k in (.87, 1.13)]
            peaks = [best] + [self._peak(search, t) for t in self._scaled
                              if t.shape[0] <= search.shape[0] and t.shape[1] <= search.shape[1]]
            best = max(peaks, key=lambda p: p[0])
            # Competing locations across scales also count as ambiguity.
            for score, x, y, second in peaks:
                if (best[0]-second < .08 or
                        (best[0]-score < .08 and (abs(x-best[1]) > tw/3 or abs(y-best[2]) > th/3))):
                    return None
        peak, x, y, second = best
        if peak < .80 or peak-second < .08:
            return None
        return (self.point[0] + round(self.SCALE * (left+x-tw/2-self.left)),
                self.point[1] + round(self.SCALE * (top+y-th/2-self.top)))
