from types import SimpleNamespace

import cv2
import numpy as np
from dolbat_core.runtime import Runtime
from dolbat_core.sim_camera import CameraModel
from dolbat_sim.record import dashboard


def test_diagnostic_uses_copy_and_keeps_raw_sensor_clean():
    runtime = Runtime(profile='simulation')
    camera = CameraModel()
    raw = np.full((480, 640, 3), 30, np.uint8)
    binary = np.zeros((480, 640), np.uint8)
    path = SimpleNamespace(left_model_bev_cm=[], right_model_bev_cm=[],
                           path_bev_cm=[30., 0., 200., 0.],
                           perception_status='OK', status='JOINT_TWO_SIDES')
    control = SimpleNamespace(valid=True, target_x_m=1.7, target_y_m=0., status='OK')
    row = dict(frame=0, sim_s=.042, speed_mps=.5, steering_rad=0., lateral_error_m=.0)
    result = dashboard(raw, raw, binary, cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR),
                       path, control, runtime, camera, row)
    assert result.shape == (480, 960, 3)
    assert np.all(raw == 30)
    tile = result[:240, :320]
    assert np.any((tile[:, :, 1].astype(float) - tile[:, :, 0]) > 50)
