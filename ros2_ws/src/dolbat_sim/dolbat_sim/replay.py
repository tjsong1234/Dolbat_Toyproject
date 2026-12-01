"""Compare the plan at exposure time with the rear axle motion observed afterwards."""
import argparse
import csv
from collections import deque
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile

import cv2
import numpy as np

from .trail import ACTUAL_BGR, PLAN_BGR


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


def projected_trace(pose, points, mapping, translation, horizon_m):
    """Project subsequent world poses into this exposure's fixed metric BEV."""
    stations = np.array([p.distance - pose.distance for p in points])
    if stations[-1] <= 0:
        return np.empty((0, 2)), np.empty(0)
    end = min(horizon_m, stations[-1])
    distances = np.r_[np.arange(0., end, .025), end]
    dx = np.interp(distances, stations, [p.x - pose.x for p in points])
    dy = np.interp(distances, stations, [p.y - pose.y for p in points])
    co, si = math.cos(pose.yaw), math.sin(pose.yaw)
    rear = np.column_stack((co * dx + si * dy, -si * dx + co * dy))
    return mapping.cm_to_pixels((rear - translation) * 100.), distances


def _draw_frame(image, pose, points, mapping, translation, horizon_m):
    uv, distance = projected_trace(pose, points, mapping, translation, horizon_m)
    h, w = image.shape[:2]
    visible = ((uv[:, 0] >= 0) & (uv[:, 0] < w) &
               (uv[:, 1] >= 0) & (uv[:, 1] < h))
    # Gaps expose the green plan even when the two paths coincide exactly.
    on = np.flatnonzero((distance % .26) < .15)
    for segment in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1):
        if len(segment) > 1:
            pixels = np.rint(uv[segment]).astype(np.int32)
            cv2.polylines(image, [pixels], False, ACTUAL_BGR, 4, cv2.LINE_AA)
    # Draw outside the BEV so the legend never hides a path or lane window.
    out = cv2.copyMakeBorder(image, 0, 60, 0, 0, cv2.BORDER_CONSTANT, value=(25, 25, 25))
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.line(out, (12, h+18), (43, h+18), PLAN_BGR, 5)
    cv2.putText(out, 'Plan at this frame', (52, h+24), font, .58, (245, 245, 245), 1, cv2.LINE_AA)
    for u in (276, 296):
        cv2.line(out, (u, h+18), (u+11, h+18), ACTUAL_BGR, 4)
    cv2.putText(out, 'Actual rear-axle path (later poses)', (320, h+24),
                font, .58, (245, 245, 245), 1, cv2.LINE_AA)
    note = 'Recorded travel in view' if visible.any() else 'No later recorded travel in this view'
    cv2.putText(out, f'Frame {pose.frame}    |    {note}', (12, h+49),
                font, .50, (210, 210, 210), 1, cv2.LINE_AA)
    return out


def write_sliding_replay(directory, fps, mapping, translation, expected_frames):
    """Finalize the offline BEV movie; keep source data if rendering fails."""
    root = Path(directory)
    source = root / '_sliding_plan.mp4'
    destination = root / 'sliding_paths.mp4'
    telemetry = root / 'telemetry.csv'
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
        horizon_m = max(1., translation[0] + mapping.origin_v_px *
                        mapping.forward_cm_per_px / 100. + 2.)
        with telemetry.open(newline='', encoding='utf-8') as first, \
                telemetry.open(newline='', encoding='utf-8') as second:
            count = 0
            for pose, trace in future_traces(_poses(first), _poses(second), horizon_m):
                ok, image = cap.read()
                if not ok:
                    raise ValueError(f'Missing sliding-window image for frame {pose.frame}')
                out = _draw_frame(image, pose, trace, mapping, translation, horizon_m)
                if writer is None:
                    height, width = out.shape[:2]
                    writer = cv2.VideoWriter(str(temp_path), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (width, height))
                    if not writer.isOpened():
                        raise OSError('Cannot open sliding-path replay encoder')
                writer.write(out)
                count += 1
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
