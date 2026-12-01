"""Check later measured motion in an earlier camera frame, including the recording tail."""
import csv
import io
import math

import cv2
import numpy as np
import pytest

from dolbat_core.metric_mapping import MetricMapping
from dolbat_sim.replay import (
    Pose, _draw_frame, _read_frame_plan, future_traces, projected_trace,
    replay_gap, write_frame_plan, write_sliding_replay,
)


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
            assert ok and frame.shape[:2] == (180, 968)
            red = frame[:120, :640, 2]
            assert (red.max() > 100) == (i != frames-1)
        assert not cap.grab()
    finally:
        cap.release()


def test_frame_plan_sidecar_mismatches_stop_comparison():
    stream = io.StringIO()
    write_frame_plan(stream, 0, [])
    write_frame_plan(stream, 2, [[1, .12], [3, .13]])
    stream.seek(0)
    assert _read_frame_plan(stream, 0).shape == (0, 2)
    with pytest.raises(ValueError, match='frame'):
        _read_frame_plan(stream, 1)


def test_normal_error_at_later_travel_sample_on_an_oblique_plan():
    plan = np.array([[1., 0.], [2., 1.], [3., 2.]])
    rear = np.array([[0., 0.], [2., .5]])
    stations = np.array([0., 2.])
    actual, foot, error = replay_gap(plan, rear, stations)
    np.testing.assert_allclose(actual, [1.70, .425])
    assert np.dot(actual-foot, [1., 1.]) == pytest.approx(0.)
    assert error == pytest.approx((.425 - .70) / math.sqrt(2.))
    assert replay_gap(plan, rear, [0., 1.65]) is None
    assert replay_gap(plan + 9., rear, stations) is None
    # A shorter configured lookahead must sample the vehicle earlier.
    earlier, _, _ = replay_gap(plan, rear, stations, lookahead_m=1.5)
    np.testing.assert_allclose(earlier, [1.5, .375])


def test_coincident_paths_keep_both_colours_and_zero_gap():
    mapping = MetricMapping(.25, .50, 399.5, 639.)
    poses = [Pose(i, i*.05, 0., 0., i*.05) for i in range(100)]
    plan = np.array([[.85, 0.], [2., 0.], [4., 0.]])
    out = _draw_frame(np.zeros((640, 800, 3), np.uint8), poses[0], poses, plan,
                      mapping, np.array([.85, 0.]), 4.)
    # Beneath the dotted pink stroke, green stays visible at the same station.
    stripe = out[110:380, 397:403].astype(float)
    assert ((stripe[:,:,1] - stripe[:,:,2]) > 60).any()
    assert ((stripe[:,:,2] - stripe[:,:,1]) > 75).any()
    assert replay_gap(plan, np.array([[0., 0.], [3., 0.]]), [0., 3.])[-1] == 0.
