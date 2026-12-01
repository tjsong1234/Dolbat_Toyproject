"""Display-only history of the simulated rear axle, in the current body frame."""
from collections import deque
import math

import numpy as np


PLAN_BGR = (70, 240, 75)
ACTUAL_BGR = (185, 80, 255)


class DrivenTrail:
    """Keep 5 metres of motion; stationary frames don't evict the last bend."""

    def __init__(self):
        self.samples = deque()

    def update(self, x_m, y_m, yaw_rad):
        if not self.samples:
            self.samples.append((x_m, y_m, 0.))
        last_x, last_y, last_s = self.samples[-1]
        step = math.hypot(x_m - last_x, y_m - last_y)
        station = last_s + step
        if step >= .025:
            self.samples.append((x_m, y_m, station))
        while station - self.samples[0][2] > 5.:
            self.samples.popleft()
        world_xy = [(x, y) for x, y, _ in self.samples]
        if world_xy[-1] != (x_m, y_m):
            world_xy.append((x_m, y_m))
        delta = np.asarray(world_xy) - [x_m, y_m]
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        # Dot the displacement with the present forward and left unit vectors.
        return delta @ np.array([[c, -s], [s, c]])
