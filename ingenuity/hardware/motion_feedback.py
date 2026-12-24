"""Image-space motion measured while the gimbal is stationary."""
from collections import deque
import math


class MotionFeedback:
    def __init__(self):
        self.history = deque(maxlen=12)
        self.reset()

    def reset(self):
        self.history.clear()
        self.current = False
        self.sample = None
        self.velocity = (0.0, 0.0)

    def update(self, stamp, point, *, confirmed=True):
        self.current = False
        if not confirmed:
            self.history.clear()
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
        if confirmed:
            self.history.append((stamp, point))
            self.current = True
        self.sample = (stamp, point)
        return self.velocity

    def outward(self, axis, *, reversing=False):
        """Check for several real advances away from the centre.

        Using elapsed time instead of a fixed three-frame window gives fast
        camera frames time to show motion without counting a single jump.
        """
        if not self.current or len(self.history) < 3:
            return False
        frames = reversed(self.history)
        end, latest = next(frames)
        sign = math.copysign(1, latest[axis])
        previous = end
        current = abs(latest[axis])
        # Small offsets need a longer trend to distinguish drift from noise.
        near = current < .20
        advances = 0
        largest = 0.0
        for stamp, point in frames:
            span = end - stamp
            if span > .60 or previous-stamp > .30:
                break
            value = sign*point[axis]
            step = current-value
            if step < -.012 or (previous == end and step < .008):
                break
            largest = max(largest, step)
            if step >= .018:
                advances += 1
            distance = abs(latest[axis])-value
            if (span >= (.18 if near else .09) and advances >= (3 if near else 2)
                    and largest <= .65*distance
                    and distance >= max(.30*span, .12 if near or reversing else .09)):
                return True
            previous, current = stamp, value
        return False

    def continuing(self, axis):
        """Only for timing a correction already confirmed by the filters."""
        if not self.current or len(self.history) < 2:
            return False
        (start, a), (end, b) = self.history[-2], self.history[-1]
        return (end-start <= .15 and a[axis]*b[axis] > 0
                and abs(b[axis])-abs(a[axis]) >= max(.015, .30*(end-start)))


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

    def observe(self, error, stamp, *, at_edge=False):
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
        # The face may stop at the edge with no room to move farther.
        return stamp-start >= 0.34 and (growing or not self.reversed or at_edge)

    def other_axis_moved(self):
        # Centre dwell requires a still camera. Preserve only the timestamp
        # of an opposing offset; new post-settle samples must confirm it.
        self.center_since = None

    def commanded(self, error):
        side = int(math.copysign(1, error))
        if self.last and side != self.last:
            self.reversed = True
        self.last = side
        self.reset_evidence()
