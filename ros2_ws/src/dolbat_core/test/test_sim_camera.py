"""Validate image/resampling geometry and the complete camera-to-steering path."""
import cv2
import numpy as np
import pytest

from dolbat_core.runtime import Runtime
from dolbat_core.sim_camera import CameraModel


def test_ground_projection_maps_back_to_rear_axle():
    runtime = Runtime(profile='simulation')
    camera = CameraModel()
    points = np.array([[1.2, .30], [1.7, -.45], [3.8, 0.0], [2.23, .11]])
    image = camera.ground_to_pixel(points)
    bev = cv2.perspectiveTransform(image[:, None], runtime.matrix)[:, 0]
    measured = runtime.rear_path(runtime.mapping.pixels_to_cm(bev))
    np.testing.assert_allclose(measured, points, atol=2e-6)
    assert np.isnan(camera.ground_to_pixel([[-2., 0.]])).all()


def camera_frame(center_y_m):
    camera = CameraModel()
    frame = np.full((camera.height, camera.width, 3), 70, dtype=np.uint8)

    def stripe(start, end, left):
        ground = [[start, left - .025], [end, left - .025],
                  [end, left + .025], [start, left + .025]]
        uv = np.rint(camera.ground_to_pixel(ground)).astype(np.int32)
        cv2.fillConvexPoly(frame, uv, (245, 245, 245), lineType=cv2.LINE_AA)

    stripe(.65, 10., center_y_m - .45)
    for start in np.arange(.65, 10., 1.):
        stripe(start, start + .5, center_y_m + .45)
    return frame


@pytest.mark.parametrize('offset', [-.10, 0., .10])
def test_sim_camera_to_steering(offset):
    rt = Runtime(profile='simulation')
    processed = rt.pre.process(camera_frame(offset))
    lanes = rt.detector.detect(processed.binary, rt.pre.paint, rt.pre.suppression.crosswalk)
    plan = rt.plan(lanes)
    result = rt.control(plan.path_cm)
    assert result.valid, (lanes.status, plan.status, result.status)
    assert abs(result.target_m[1] - offset) < .025
    if offset:
        assert result.steering_rad * offset > 0
    else:
        assert abs(result.steering_deg) < 1.0
