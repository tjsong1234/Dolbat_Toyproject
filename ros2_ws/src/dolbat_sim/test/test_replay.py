"""Check later measured motion in an earlier camera frame, including the recording tail."""
import csv
import math

import cv2
import numpy as np
import pytest

from dolbat_core.metric_mapping import MetricMapping
from dolbat_sim.replay import Pose, future_traces, projected_trace, write_sliding_replay


def test_future_positions_rotate_and_translate_to_capture_frame():
    # Heading north: east is right. A point 2 m north, .4 m west is forward/left.
    start = Pose(0, 3., 5., math.pi / 2, 0.)
    end = Pose(1, 2.6, 7., 0., 2.1)
    mapping = MetricMapping(.25, .5, 399.5, 639.)
    uv, distance = projected_trace(start, [start, end], mapping, [.85, 0.], 6.)
    assert distance[-1] == 2.1
    np.testing.assert_allclose(uv[-1], [399.5 - 40/.25, 639 - 115/.5])
    uv, _ = projected_trace(end, [end], mapping, [.85, 0.], 6.)
    assert uv.shape == (0, 2)


def test_stationary_frames_do_not_expand_or_extrapolate_trace():
    def poses():
        for i in range(10000):
            yield Pose(i, 0., 0., 0., 0.)
        yield Pose(10000, .011, 0., 0., .011)
    iterator = future_traces(poses(), poses(), 6.)
    first, points = next(iterator)
    assert [p.x for p in points] == [first.x, .011]
    for last, points in iterator:
        assert len(points) <= 2
    assert points == [last]


def test_movie_finalizes_exactly_once_after_matching_input_frames(tmp_path):
    source = tmp_path / '_sliding_plan.mp4'
    frames = 8
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 24., (640, 120))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((120, 640, 3), np.uint8))
    writer.release()
    with (tmp_path/'telemetry.csv').open('w', newline='') as handle:
        csv_writer = csv.writer(handle)
        csv_writer.writerow(('frame', 'x_m', 'y_m', 'yaw_rad', 'distance_m'))
        csv_writer.writerows((i, i*.1, 0, 0, i*.1) for i in range(frames))
    mapping = MetricMapping(1., 1., 319., 119.)
    with pytest.raises(ValueError, match='Inconsistent'):
        write_sliding_replay(tmp_path, 24., mapping, [0., 0.], frames+1)
    assert source.exists() and not (tmp_path/'sliding_paths.mp4').exists()
    dst = write_sliding_replay(tmp_path, 24., mapping, [0., 0.], frames)
    assert not source.exists()
    cap = cv2.VideoCapture(str(dst))
    try:
        for i in range(frames):
            ok, frame = cap.read()
            assert ok and frame.shape[:2] == (180, 640)
            red = frame[:120, :, 2]
            assert (red.max() > 100) == (i != frames-1)
        assert not cap.grab()
    finally:
        cap.release()
