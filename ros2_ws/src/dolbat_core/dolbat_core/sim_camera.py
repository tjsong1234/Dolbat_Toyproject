"""Pinhole projection of a flat Webots road in rear-axle FLU coordinates."""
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


def configure_sim_bev(preprocessing):
    """Set metric BEV sampling and derive its homography from the camera pose."""
    camera = CameraModel()
    width, height = preprocessing['bev_size']
    lateral_cm_px, forward_cm_px = 0.25, 0.50
    origin_u, origin_v = (width - 1) / 2, height - 1
    near_m = 0.85  # forward of the rear axle at the BEV's bottom row
    far_m = near_m + origin_v * forward_cm_px / 100
    corners = np.array([[far_m, .4], [far_m, -.4], [1.1, -.4], [1.1, .4]])
    source = camera.ground_to_pixel(corners) / [camera.width - 1, camera.height - 1]
    dest = np.column_stack((
        origin_u - corners[:, 1] * 100 / lateral_cm_px,
        origin_v - (corners[:, 0] - near_m) * 100 / forward_cm_px,
    ))
    preprocessing['source_points'] = source.tolist()
    preprocessing['destination_points'] = (dest / [width - 1, height - 1]).tolist()
    top = max(0., source[0, 1] - .01)
    preprocessing['roi_polygon'] = [[0., top], [1., top], [1., 1.], [0., 1.]]
    calibration = dict(status='simulated_pinhole_ground_plane', origin_u_px=origin_u,
                       origin_v_px=origin_v, lateral_cm_per_px=lateral_cm_px,
                       forward_cm_per_px=forward_cm_px, centerline_lane_width_cm=90.,
                       canvas_size_px=[width, height])
    return calibration, [near_m, 0.]
