"""Compare the plan at exposure time with the rear axle motion observed afterwards."""
import argparse
import csv
from collections import deque
from dataclasses import dataclass
from contextlib import nullcontext
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .trail import ACTUAL_BGR, PLAN_BGR
from .path_comparison import perpendicular_foot


DEFAULT_LOOKAHEAD_M = 1.7


def write_frame_plan(stream, frame_index, rear_xy_m):
    """Store the exact plan generated at exposure in the capture-frame rear-axle coordinates."""
    path = np.asarray(rear_xy_m, dtype=float).reshape(-1, 2)
    row = {'frame': int(frame_index), 'rear_xy_m': path.tolist()}
    stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')


def _read_frame_plan(stream, frame):
    if stream is None:
        return None  # Recovery of an older recording without numeric plan data.
    line = stream.readline()
    if not line:
        raise ValueError(f'Missing plan at frame {frame}')
    row = json.loads(line)
    path = np.asarray(row['rear_xy_m'], dtype=float)
    if row['frame'] != frame or (path.size and (path.ndim != 2 or path.shape[1] != 2)):
        raise ValueError(f'Invalid frame or shape in plan at frame {frame}')
    if not np.isfinite(path).all():
        raise ValueError(f'Nonfinite plan at frame {frame}')
    return path.reshape(-1, 2)


@dataclass(frozen=True)
class Pose:
    frame: int
    x: float
    y: float
    yaw: float
    distance: float


def _poses(stream):
    last_distance = 0.
    for index, row in enumerate(csv.DictReader(stream)):
        pose = Pose(int(row['frame']), *(float(row[key]) for key in
                    ('x_m', 'y_m', 'yaw_rad', 'distance_m')))
        if (pose.frame != index or pose.distance < last_distance or
                not all(map(math.isfinite, (pose.x, pose.y, pose.yaw, pose.distance)))):
            raise ValueError(f'Invalid pose at telemetry frame {index}')
        last_distance = pose.distance
        yield pose


def future_traces(current, upcoming, horizon_m):
    """Walk two CSV cursors. Retain 3 cm samples, even if the car stops indefinitely."""
    samples = deque()
    latest = None
    ended = False
    for pose in current:
        while samples and samples[0].frame <= pose.frame:
            samples.popleft()
        while not ended and (latest is None or latest.distance < pose.distance + horizon_m):
            next_pose = next(upcoming, None)
            if next_pose is None:
                ended = True
                break
            latest = next_pose
            if latest.frame > pose.frame and (
                    not samples or latest.distance >= samples[-1].distance + .03):
                samples.append(latest)
        # Include the exact final sample when it lies between distance samples.
        points = [pose]
        points.extend(p for p in samples if p.distance > pose.distance)
        if latest is not None and latest.distance > points[-1].distance:
            points.append(latest)
        yield pose, points


def _body_trace(pose, points):
    stations = np.array([p.distance - pose.distance for p in points])
    dx = np.array([p.x - pose.x for p in points])
    dy = np.array([p.y - pose.y for p in points])
    co, si = math.cos(pose.yaw), math.sin(pose.yaw)
    rear = np.column_stack((co * dx + si * dy, -si * dx + co * dy))
    return rear, stations


def _resample(rear, stations, horizon_m):
    if stations[-1] <= 0:
        return np.empty((0, 2)), np.empty(0)
    end = min(horizon_m, stations[-1])
    distances = np.r_[np.arange(0., end, .025), end]
    return np.column_stack([np.interp(distances, stations, axis) for axis in rear.T]), distances


def projected_trace(pose, points, mapping, translation, horizon_m):
    """Project subsequent world poses into this exposure's fixed metric BEV."""
    sampled, distance = _resample(*_body_trace(pose, points), horizon_m)
    return mapping.cm_to_pixels((sampled - translation) * 100.), distance


def replay_gap(plan, rear, stations, lookahead_m=DEFAULT_LOOKAHEAD_M):
    """Cross-track error against the frozen frame plan after the configured travel distance."""
    if plan is None or len(plan) < 2 or stations[-1] < lookahead_m:
        return None
    actual = np.array([np.interp(lookahead_m, stations, axis) for axis in rear.T])
    match = perpendicular_foot(actual, plan)
    if match is None:
        return None
    foot, signed_m = match
    return actual, foot, signed_m


def _polyline(canvas, points, color, width):
    if len(points) >= 2:
        uv16 = np.rint(np.clip(points, -1e6, 1e6) * 16).astype(np.int32)
        cv2.polylines(canvas, [uv16], False, color, width, cv2.LINE_AA, shift=4)


def _marker(canvas, foot, actual):
    a, b = (tuple(np.rint(p).astype(int)) for p in (foot, actual))
    cv2.line(canvas, a, b, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.circle(canvas, b, 6, ACTUAL_BGR, 2, cv2.LINE_AA)
    cv2.circle(canvas, a, 3, PLAN_BGR, -1, cv2.LINE_AA)


def _comparison_panel(height, plan, rear, stations, match, frame, lookahead_m):
    panel = np.full((height, 328, 3), (28, 27, 26), np.uint8)
    light = (237, 237, 237)
    def text(label, y, scale=.55, color=light, width=1):
        cv2.putText(panel, label, (16, y), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    color, width, cv2.LINE_AA)
    text('CROSS-TRACK GAP', 34, .76, width=2)
    text(f'After {lookahead_m:.2f} m of recorded travel', 63)
    text(f'Plan from frame {frame}', 89, .52, PLAN_BGR)
    if match is None:
        text('Unavailable', 138, .82)
        if plan is None or len(plan) < 2:
            reason = 'No numeric plan at this frame'
        elif stations[-1] < lookahead_m:
            reason = f'Later travel shorter than {lookahead_m:.2f} m'
        else:
            reason = 'Outside the sampled plan'
        text(reason, 175, .53)
        return panel

    actual, foot, signed_m = match
    cm = signed_m * 100
    side = 'LEFT' if cm > .05 else 'RIGHT' if cm < -.05 else 'CENTER'
    text(f'{abs(cm):.1f} cm  {side}', 148, .98, width=2)
    text('Actual relative to the plan', 180, .53)
    # Equal forward and lateral scales; keep a 5 cm grid until the error
    # exceeds the close-up, then halve the scale so both markers fit.
    plot = panel[211:min(height - 62, 512), 12:-12]
    if plot.shape[0] < 60:
        return panel
    plot[:] = (20, 20, 20)
    px_per_cm = 10.
    span_cm = np.abs(actual - foot)[::-1] * 100.
    while (span_cm * px_per_cm > [plot.shape[1] - 42, plot.shape[0] - 42]).any():
        px_per_cm /= 2.
    mid = (foot + actual) / 2
    center = np.array([plot.shape[1]//2, plot.shape[0]//2])
    def project(xy):
        return center - (xy - mid)[..., ::-1] * (100 * px_per_cm)
    spacing_cm = 5.
    while spacing_cm * px_per_cm < 22:
        spacing_cm *= 2
    step = round(spacing_cm * px_per_cm)
    for x in range(center[0] % step, plot.shape[1], step):
        cv2.line(plot, (x, 0), (x, plot.shape[0]), (52, 52, 52))
    for y in range(center[1] % step, plot.shape[0], step):
        cv2.line(plot, (0, y), (plot.shape[1], y), (52, 52, 52))
    _polyline(plot, project(rear), ACTUAL_BGR, 3)
    _polyline(plot, project(plan), PLAN_BGR, 1)
    _marker(plot, project(foot), project(actual))
    text(f'Zoom grid {spacing_cm:g} cm  /  forward up', 211 + len(plot) + 26, .52)
    return panel


def _draw_frame(image, pose, points, plan, mapping, translation, horizon_m, lookahead_m=DEFAULT_LOOKAHEAD_M):
    rear, stations = _body_trace(pose, points)
    sampled, distance = _resample(rear, stations, horizon_m)
    uv = mapping.cm_to_pixels((sampled - translation) * 100.)
    match = replay_gap(plan, rear, stations, lookahead_m)
    h, w = image.shape[:2]
    visible = ((uv[:, 0] >= 0) & (uv[:, 0] < w) &
               (uv[:, 1] >= 0) & (uv[:, 1] < h))
    on = np.flatnonzero((distance % .26) < .15)
    for segment in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1):
        _polyline(image, uv[segment], ACTUAL_BGR, 3)
    # A one-pixel green centre remains visible over the pink dashes at zero gap.
    if plan is not None:
        _polyline(image, mapping.cm_to_pixels((plan - translation) * 100.), PLAN_BGR, 1)
    if match is not None:
        actual, foot, _ = match
        markers = mapping.cm_to_pixels((np.array([foot, actual]) - translation) * 100.)
        _marker(image, *markers)
    # Draw outside the BEV so the legend never hides a path or lane window.
    out = cv2.copyMakeBorder(image, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.line(out, (12, h+18), (43, h+18), PLAN_BGR, 1, cv2.LINE_AA)
    cv2.putText(out, 'Plan at this frame', (52, h+24), font, .58, (245, 245, 245), 1, cv2.LINE_AA)
    for u in (276, 296):
        cv2.line(out, (u, h+18), (u+11, h+18), ACTUAL_BGR, 4)
    cv2.putText(out, 'Actual rear-axle path (later poses)', (320, h+24),
                font, .58, (245, 245, 245), 1, cv2.LINE_AA)
    note = 'Recorded travel in view' if visible.any() else 'No later recorded travel in this view'
    cv2.putText(out, f'Frame {pose.frame}    |    {note}', (12, h+49),
                font, .50, (210, 210, 210), 1, cv2.LINE_AA)
    panel = _comparison_panel(len(out), plan, rear, stations, match, pose.frame, lookahead_m)
    return np.hstack((out, panel))


def write_sliding_replay(directory, fps, mapping, translation, expected_frames):
    """Finalize the offline BEV movie; keep source data if rendering fails."""
    root = Path(directory)
    source = root / '_sliding_plan.mp4'
    destination = root / 'sliding_paths.mp4'
    telemetry = root / 'telemetry.csv'
    sidecar = root / 'frame_plans.jsonl'
    metadata_file = root / 'summary.json'
    metadata = json.loads(metadata_file.read_text(encoding='utf-8')) if metadata_file.exists() else {}
    lookahead_m = float(metadata.get('comparison_lookahead_m', DEFAULT_LOOKAHEAD_M))
    if not math.isfinite(lookahead_m) or lookahead_m <= 0:
        raise ValueError('Expected a positive, finite comparison_lookahead_m')
    if destination.exists():
        raise FileExistsError(destination)
    if not math.isfinite(fps) or fps <= 0 or expected_frames <= 0:
        raise ValueError('Replay requires positive fps and frame count')
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        raise OSError(f'Cannot open plan recording: {source}')
    temp_path = None
    writer = None
    try:
        with tempfile.NamedTemporaryFile(suffix='.mp4', prefix='.sliding-', dir=root,
                                         delete=False) as temporary:
            temp_path = Path(temporary.name)
        # A little extra arc length covers curves that are longer than their
        # forward projection. No later laps or unobserved extensions are shown.
        horizon_m = max(lookahead_m, translation[0] + mapping.origin_v_px *
                        mapping.forward_cm_per_px / 100. + 2.)
        plan_source = sidecar.open(encoding='utf-8') if sidecar.is_file() else nullcontext(None)
        with plan_source as plans, telemetry.open(newline='', encoding='utf-8') as first, \
                telemetry.open(newline='', encoding='utf-8') as second:
            count = 0
            for pose, trace in future_traces(_poses(first), _poses(second), horizon_m):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Missing sliding-window image for frame {pose.frame}')
                plan = _read_frame_plan(plans, pose.frame)
                out = _draw_frame(image, pose, trace, plan, mapping, translation, horizon_m, lookahead_m)
                if writer is None:
                    height, width = out.shape[:2]
                    writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (width, height))
                    if not writer.isOpened():
                        raise OSError('Cannot open sliding-path replay encoder')
                writer.write(out)
                count += 1
            if plans is not None and plans.readline():
                raise ValueError('Extra numeric plans after the last telemetry frame')
        if count != expected_frames or cap.grab():
            raise ValueError(f'Inconsistent telemetry and sliding-window movie: {count} poses')
        writer.release()
        cap.release()
        check = cv2.VideoCapture(str(temp_path))
        try:
            decoded = 0
            while check.grab():
                decoded += 1
            if decoded != count:
                raise OSError(f'Short sliding-path movie: decoded {decoded}/{count}')
        finally:
            check.release()
        temp_path.replace(destination)
        source.unlink()
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return destination


def main():
    """Retry post-processing if a long interactive recording was interrupted."""
    from dolbat_core.runtime import Runtime
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    root = parser.parse_args().directory
    metadata = json.loads((root / 'summary.json').read_text(encoding='utf-8'))
    runtime = Runtime(profile='simulation')
    write_sliding_replay(root, metadata['camera_fps'], runtime.mapping,
                         runtime.translation, metadata['frames'])


if __name__ == '__main__':
    main()
