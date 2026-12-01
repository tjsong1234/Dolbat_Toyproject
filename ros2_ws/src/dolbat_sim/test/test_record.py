from types import SimpleNamespace
import math

import cv2
import numpy as np
from dolbat_core.runtime import Runtime
from dolbat_core.sim_camera import CameraModel
from dolbat_sim.record import dashboard, planned_sliding, _gap_gauge
from dolbat_sim.trail import ACTUAL_BGR, PLAN_BGR, DrivenTrail


def test_diagnostic_uses_copy_and_keeps_raw_sensor_clean():
    runtime = Runtime(profile='simulation')
    camera = CameraModel()
    raw = np.full((480, 640, 3), 30, np.uint8)
    binary = np.zeros((640, 800), np.uint8)
    path = SimpleNamespace(left_model_bev_cm=[], right_model_bev_cm=[],
                           path_bev_cm=[30., 0., 200., 0.],
                           perception_status='OK', status='JOINT_TWO_SIDES')
    control = SimpleNamespace(valid=True, target_x_m=1.7, target_y_m=0., status='OK')
    row = dict(frame=0, sim_s=.042, speed_mps=.5, steering_rad=0., lateral_error_m=.0)
    sliding = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    annotated = planned_sliding(sliding, path, runtime)
    assert not sliding.any()
    np.testing.assert_equal(annotated[400, 400], PLAN_BGR)
    assert np.count_nonzero(annotated[400, :, 1] > 128) <= 3
    chase = np.full_like(raw, (94, 130, 35))
    top = np.full_like(raw, (125, 45, 24))
    actual = np.column_stack([np.linspace(-3., 0., 40), np.zeros(40)])
    # The actual axle is ten centimetres to the left of its prior plan.
    comparison = SimpleNamespace(actual_rear=actual, reference_rear=actual - [0., .10],
                                 source_plan_rear=np.array([[-.5, -.10], [1., -.10]]),
                                 signed_error_m=.10, reference_frame=1)
    result = dashboard(raw, chase, binary, annotated, path, control, runtime, camera, row,
                       top=top, comparison=comparison)
    assert result.shape == (640, 1280, 3)
    assert np.all(raw == 30)
    tile = result[:240, :320]
    assert np.any((tile[:, :, 1].astype(float) - tile[:, :, 0]) > 50)
    # The old plan and the actual history must occupy the same longitudinal
    # stations. A current plan drawn ahead of the vehicle cannot pass this test.
    inset = result[327:604, 325:507]
    rows = inset[45:160].astype(float)
    green = rows[:, :, 1] - rows[:, :, 2] > 80
    pink = rows[:, :, 2] - rows[:, :, 1] > 65
    assert np.all(green[:, 96:99].any(axis=1))
    assert np.count_nonzero(pink[:, 90:93].any(axis=1)) > 55
    assert np.count_nonzero(~pink[:, 90:93].any(axis=1)) > 8  # dash gaps
    np.testing.assert_equal(result[480, 704], chase[0, 0])
    np.testing.assert_equal(result[480, 1088], top[0, 0])


def test_ruler_reports_vehicle_side_and_distinguishes_unavailable_from_zero():
    def ruler(error):
        panel = np.zeros((298, 256, 3), np.uint8)
        _gap_gauge(panel, SimpleNamespace(signed_error_m=error, reference_frame=None))
        return panel

    def markers(panel):
        row = panel[70:88].astype(float)
        return np.where((row[:, :, 2] - row[:, :, 1] > 80).any(axis=0))[0]

    assert np.mean(markers(ruler(.10))) < 65
    assert np.mean(markers(ruler(-.10))) > 185
    assert abs(np.mean(markers(ruler(0.))) - 126) < 1
    assert not len(markers(ruler(None)))


def test_real_history_rotates_about_latest_axle_and_waits_when_stopped():
    trail = DrivenTrail()
    for i in range(13):
        trail.update(0., float(i), math.pi / 2)
    history = trail.update(1., 12., 0.)
    # Previous point is now one metre straight behind. Earlier points on
    # the northbound segment appear to the car's right (negative local y).
    np.testing.assert_allclose(history[0], [-1., -4.])
    np.testing.assert_allclose(history[-2:], [[-1., 0.], [0., 0.]])
    for _ in range(20):
        np.testing.assert_allclose(trail.update(1., 12., 0.), history)
    facing_north = trail.update(1., 12., math.pi / 2)
    np.testing.assert_allclose(facing_north[-2], [0., 1.], atol=1e-10)
