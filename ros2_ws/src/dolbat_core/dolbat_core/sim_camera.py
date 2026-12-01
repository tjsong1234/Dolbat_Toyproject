"""Renderer/debug projection; independent of the perception node's fixed YAML."""
from dataclasses import dataclass
from math import cos, radians, sin, tan

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    width: int = 640
    height: int = 480
    hfov_rad: float = radians(78)
    pitch_rad: float = radians(22)  # positive points towards the road
    height_m: float = 0.55
    forward_m: float = 0.30

    @property
    def focal_px(self):
        return self.width / (2 * tan(self.hfov_rad / 2))

    def ground_to_pixel(self, xy_m):
        """Project (forward, left) ground points to pixel centres (u, v)."""
        xy = np.asarray(xy_m, dtype=float).reshape(-1, 2)
        forward = xy[:, 0] - self.forward_m
        depth = cos(self.pitch_rad) * forward + sin(self.pitch_rad) * self.height_m
        down = cos(self.pitch_rad) * self.height_m - sin(self.pitch_rad) * forward
        scale = np.full(len(depth), np.nan)
        np.divide(self.focal_px, depth, where=depth > 0, out=scale)
        return np.column_stack((
            (self.width - 1) / 2 - xy[:, 1] * scale,
            (self.height - 1) / 2 + down * scale,
        ))
