"""Image-space motion measured while the gimbal is stationary."""
from collections import deque
import math


class MotionFeedback:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sample = None
        self.velocity = (0.0, 0.0)

    def update(self, stamp, point):
        if self.sample is not None:
            previous_stamp, previous = self.sample
            elapsed = stamp-previous_stamp
            if elapsed < 0.025:
                return self.velocity
            if elapsed <= 0.45:
                rate = tuple(max(-2.0, min(2.0, (a-b)/elapsed))
                             for a, b in zip(point, previous))
                self.velocity = tuple(0.65*a+0.35*b for a, b in zip(rate, self.velocity))
            else:
                self.velocity = (0.0, 0.0)
        self.sample = (stamp, point)
        return self.velocity


class DirectionReversal:
    """Distinguish a target moving away from a stationary overshoot."""
    def __init__(self, centered_at, reverse_at):
        self.centered_at = centered_at
        self.reverse_at = reverse_at
        self.last = 0
        self.reversed = False
        self.reset_evidence()

    def reset_evidence(self):
        self.opposing = None
        self.center_since = None
        self._crossing = deque(maxlen=3)

    def crossing_center(self, error, stamp, *, confirmed):
        """Evidence for a real change of direction after the gimbal settled."""
        if not confirmed:
            self._crossing.clear()
            return False
        self._crossing.append((stamp, error))
        if len(self._crossing) != 3 or self.last * error >= 0:
            return False
        (start, first), (middle, second), _ = self._crossing
        side = math.copysign(1, error)
        return (abs(first) <= self.centered_at + .08
                and abs(error) >= max(.25, self.reverse_at)
                and .09 <= stamp-start <= .65
                and 0 < middle-start <= .35 and 0 < stamp-middle <= .35
                and (second-first)*side >= .04 and (error-second)*side >= .04
                and (error-first)*side >= .16)

    def observe(self, error, stamp):
        magnitude = abs(error)
        if magnitude <= self.centered_at:
            self.opposing = None
            if self.center_since is None:
                self.center_since = stamp
            if stamp-self.center_since >= 0.50:
                self.last = 0
                self.reversed = False
            return False
        self.center_since = None
        side = 1 if error > 0 else -1
        if not self.last or side == self.last:
            self.opposing = None
            return True
        if magnitude < self.reverse_at:
            self.opposing = None
            return False
        if self.opposing is None:
            self.opposing = (stamp, magnitude)
            return False
        start, first_error = self.opposing
        growing = magnitude >= first_error+0.10
        return stamp-start >= 0.34 and (growing or not self.reversed)

    def commanded(self, error):
        side = int(math.copysign(1, error))
        if self.last and side != self.last:
            self.reversed = True
        self.last = side
        self.reset_evidence()
