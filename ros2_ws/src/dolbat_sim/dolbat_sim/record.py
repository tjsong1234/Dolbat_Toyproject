"""Stream simulation measurements and optional camera recordings to a fresh run."""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


COLUMNS = ('frame', 'sim_s', 'wall_s', 'x_m', 'y_m', 'yaw_rad', 'speed_mps',
           'distance_m', 'steering_rad', 'requested_steering_rad', 'valid',
           'control_status', 'perception_status', 'path_status', 'lateral_error_m',
           'outside_lane', 'control_latency_ms', 'render_step_ms', 'encoding_ms',
           'heading_error_rad', 'target_x_m', 'target_y_m', 'camera_blake2b')


def _line(canvas, uv, color, thickness):
    uv = np.asarray(uv)
    ok = np.isfinite(uv).all(axis=1) & (np.abs(uv) < 100000).all(axis=1)
    for segment in np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1) + 1):
        if len(segment) >= 2:
            cv2.polylines(canvas, [np.int32(np.rint(uv[segment]))], False, color,
                          thickness, cv2.LINE_AA)


def _tile(image, label):
    h, w = image.shape[:2]
    scale = min(320/w, 212/h)
    image = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    tile = np.full((240, 320, 3), 22, np.uint8)
    top = 26 + (212-image.shape[0])//2
    left = (320-image.shape[1])//2
    tile[top:top+image.shape[0], left:left+image.shape[1]] = image
    cv2.putText(tile, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .5,
                (245, 245, 245), 1, cv2.LINE_AA)
    return tile


def dashboard(raw, spectator, binary, sliding, path, control, runtime, camera, row):
    """All overlays use responses to this exact sensor image."""
    overlay = raw.copy()
    for coords, color, thickness in (
            (path.left_model_bev_cm, (245, 160, 50), 2),
            (path.right_model_bev_cm, (40, 210, 250), 2),
            (path.path_bev_cm, (70, 240, 75), 3)):
        values = np.asarray(coords).reshape(-1, 2)
        if len(values):
            _line(overlay, camera.ground_to_pixel(runtime.rear_path(values)), color, thickness)
    if control.valid:
        uv = camera.ground_to_pixel([[control.target_x_m, control.target_y_m]])[0]
        if np.isfinite(uv).all() and np.abs(uv).max() < 100000:
            cv2.circle(overlay, tuple(np.rint(uv).astype(int)), 6, (230, 40, 230), -1)
    h, w = binary.shape
    bev = cv2.warpPerspective(raw, runtime.matrix, (w, h))
    upper = np.hstack((_tile(overlay, 'Camera / model / pursuit target'),
                       _tile(bev, 'BEV'), _tile(binary, 'Binary mask')))
    info = np.full((240, 320, 3), 22, np.uint8)
    texts = [
        f"Frame {row['frame']}    sim {row['sim_s']:.2f} s",
        f"Speed {row['speed_mps']:.2f} m/s",
        f"Steering {math.degrees(row['steering_rad']):+.1f} deg",
        f"Center error {row['lateral_error_m']:+.3f} m",
        str(path.perception_status), str(path.status), str(control.status),
    ]
    for i, text in enumerate(texts):
        cv2.putText(info, text, (8, 24 + i * 30), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, (235, 235, 235), 1, cv2.LINE_AA)
    lower = np.hstack((_tile(sliding, 'Sliding windows / pixel evidence'),
                       _tile(spectator, 'Spectator'), info))
    return np.vstack((upper, lower))


class RunRecord:
    def __init__(self, directory, fps, metadata):
        self.root = Path(directory).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        artifacts = ('summary.json', 'performance.png', 'camera.mp4', 'spectator.mp4', 'diagnostic.mp4')
        for name in artifacts:
            if (self.root / name).exists():
                raise FileExistsError(f'Select a new output directory; {self.root / name} already exists')
        self.stream = (self.root/'telemetry.csv').open('x', newline='', encoding='utf-8')
        self.csv = csv.DictWriter(self.stream, COLUMNS)
        self.csv.writeheader()
        self.fps = fps
        self.metadata = metadata
        self.videos = {}
        self.frames = self.valid = self.departures = 0
        self.outside = False
        self.max_error = self.distance = 0.

    def video(self, name, image):
        if name not in self.videos:
            path = str(self.root/(name + '.mp4'))
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (w, h))
            if not writer.isOpened():
                raise RuntimeError(f'Cannot open video encoder: {path}')
            self.videos[name] = writer
        self.videos[name].write(image)

    def append(self, row):
        self.csv.writerow(row)
        self.frames += 1
        self.valid += row['valid']
        self.departures += int(row['outside_lane'] and not self.outside)
        self.outside = bool(row['outside_lane'])
        self.max_error = max(self.max_error, abs(row['lateral_error_m']))
        self.distance = row['distance_m']
        if self.frames % 24 == 0:
            self.stream.flush()

    def finish(self, completed, elapsed_wall, elapsed_sim):
        self.stream.close()
        for writer in self.videos.values():
            writer.release()
        summary = dict(self.metadata, frames=self.frames, valid_frames=self.valid,
                       departures=self.departures, distance_m=self.distance,
                       max_abs_lateral_error_m=self.max_error, elapsed_wall_s=elapsed_wall,
                       elapsed_sim_s=elapsed_sim, processing_fps=self.frames/max(elapsed_wall, 1e-9),
                       real_time_factor=elapsed_sim/max(elapsed_wall, 1e-9),
                       camera_fps=self.fps, completed=completed)
        (self.root/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False),
                                               encoding='utf-8')
        if self.frames:
            self.plot()

    def plot(self):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        # Keep post-processing memory bounded on continuous runs.
        step = max(1, math.ceil(self.frames / 12000))
        with (self.root/'telemetry.csv').open(encoding='utf-8') as stream:
            points = [r for i, r in enumerate(csv.DictReader(stream)) if i % step == 0]
        ts = [float(r['sim_s']) for r in points]
        fig = Figure(figsize=(8, 6))
        FigureCanvasAgg(fig)
        axes = fig.subplots(3, 1, sharex=True)
        for ax, key, label, factor in zip(axes, ('speed_mps', 'steering_rad', 'lateral_error_m'),
                                          ('Speed [m/s]', 'Steering [deg]', 'Cross-track error [m]'),
                                          (1., 180./math.pi, 1.)):
            ax.plot(ts, [factor*float(r[key]) for r in points], lw=1.2)
            ax.grid(alpha=.25)
            ax.set_ylabel(label)
        axes[-1].set_xlabel('Simulation time [s]')
        fig.tight_layout()
        fig.savefig(self.root/'performance.png')
