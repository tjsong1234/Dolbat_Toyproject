"""Stream simulation measurements and optional camera recordings to a fresh run."""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from .replay import write_frame_plan

from .trail import ACTUAL_BGR, PLAN_BGR


COLUMNS = ('frame', 'sim_s', 'wall_s', 'x_m', 'y_m', 'yaw_rad', 'speed_mps',
           'distance_m', 'steering_rad', 'requested_steering_rad', 'valid',
           'control_status', 'perception_status', 'path_status', 'lateral_error_m',
           'outside_lane', 'control_latency_ms', 'render_step_ms', 'encoding_ms',
           'heading_error_rad', 'target_x_m', 'target_y_m', 'camera_blake2b',
           'plan_reference_frame', 'plan_reference_time_s', 'plan_reference_age_m',
           'plan_foot_x_m', 'plan_foot_y_m', 'plan_error_cm')


def _line(canvas, uv, color, thickness):
    uv = np.asarray(uv)
    ok = np.isfinite(uv).all(axis=1) & (np.abs(uv) < 100000).all(axis=1)
    for segment in np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1) + 1):
        if len(segment) >= 2:
            cv2.polylines(canvas, [np.int32(np.rint(uv[segment]))], False, color,
                          thickness, cv2.LINE_AA)


def _tile(image, label, width, height):
    h, w = image.shape[:2]
    scale = min((width - 8)/w, (height - 32)/h)
    image = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                       interpolation=cv2.INTER_AREA)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    tile = np.full((height, width, 3), 22, np.uint8)
    top = 27 + (height-32-image.shape[0])//2
    left = (width-image.shape[1])//2
    tile[top:top+image.shape[0], left:left+image.shape[1]] = image
    cv2.putText(tile, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .5,
                (245, 245, 245), 1, cv2.LINE_AA)
    return tile


def planned_sliding(sliding, path, runtime):
    """Paint the current B-spline on a copy of the native sliding-window BEV."""
    canvas = sliding.copy()
    points = np.asarray(path.path_bev_cm, dtype=float).reshape(-1, 2)
    uv = runtime.mapping.cm_to_pixels(points)
    _line(canvas, uv, PLAN_BGR, 2)
    return canvas


def _dashed_trail(plot, uv):
    """Use regular pixel-length dashes, independent of sample rate and vehicle speed."""
    # Traverse from the axle so that even the newest sample is visibly pink.
    uv = uv[::-1]
    station = 0.
    for start, end in zip(uv, uv[1:]):
        step = end - start
        length = np.linalg.norm(step)
        if not np.isfinite(length) or length < 1.e-6:
            continue
        lo = 0.
        while lo < length:
            phase = (station + lo) % 13.
            # A tiny tolerance at a dash boundary prevents a zero-length loop.
            paint = phase < 7.5
            hi = min(length, lo + max(.01, (7.5 if paint else 13.) - phase))
            if paint:
                a, b = start + step * (lo / length), start + step * (hi / length)
                cv2.line(plot, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)),
                         ACTUAL_BGR, 2, cv2.LINE_AA)
            lo = hi
        station += length


def _sliding_tile(sliding_with_plan, comparison):
    tile = np.full((342, 512, 3), 22, np.uint8)
    tile[:310, :320] = _tile(sliding_with_plan, 'Sliding windows + path', 320, 310)
    panel = tile[:310, 320:]
    cv2.putText(panel, 'Driven section / 0.5 m', (5, 19), cv2.FONT_HERSHEY_SIMPLEX,
                .48, (245, 245, 245), 1, cv2.LINE_AA)
    plot = panel[29:306, 5:-5]
    plot[:] = (30, 30, 30)
    px_per_m = 58
    grid = px_per_m // 2
    cx, cy = plot.shape[1] // 2, 29
    for x in range(cx % grid, plot.shape[1], grid):
        cv2.line(plot, (x, 0), (x, plot.shape[0]), (52, 52, 52), 1)
    for y in range(cy % grid, plot.shape[0], grid):
        cv2.line(plot, (0, y), (plot.shape[1], y), (52, 52, 52), 1)
    cv2.line(plot, (0, cy), (plot.shape[1], cy), (96, 96, 96), 1)
    # Each pair is the actual pose and the foot on its previously issued plan.
    # Both use the current body frame; left is left, forward is up on screen.
    origin = np.array([cx, cy])
    actual = origin - px_per_m * comparison.actual_rear[:, ::-1]
    planned = origin - px_per_m * comparison.reference_rear[:, ::-1]
    source_uv = origin - px_per_m * comparison.source_plan_rear[:, ::-1]
    _line(plot, source_uv, (50, 138, 58), 1)
    spacing = 0.
    for i in range(len(actual) - 1, 0, -1):
        if np.isfinite(planned[i]).all() and (i == len(actual) - 1 or spacing >= grid):
            cv2.line(plot, tuple(np.rint(actual[i]).astype(int)), tuple(np.rint(planned[i]).astype(int)),
                     (190, 190, 190), 1, cv2.LINE_AA)
            spacing = 0.
        spacing += np.linalg.norm(actual[i] - actual[i-1])
    _dashed_trail(plot, actual)
    # A thin continuous green centre remains visible even at exact coincidence.
    _line(plot, planned, PLAN_BGR, 1)
    cv2.polylines(plot, [np.int32([(cx-4, cy-4), (cx, cy-10), (cx+4, cy-4)])],
                  False, (245, 245, 245), 1, cv2.LINE_AA)
    for x, label, color in ((12, 'Earlier plan', PLAN_BGR), (164, 'Driven rear axle', ACTUAL_BGR)):
        cv2.line(tile, (x, 323), (x+21, 323), color, 1 if color == PLAN_BGR else 2, cv2.LINE_AA)
        cv2.putText(tile, label, (x+29, 329), cv2.FONT_HERSHEY_SIMPLEX, .47,
                    (230, 230, 230), 1, cv2.LINE_AA)
    return tile


def _gap_gauge(info, comparison):
    """Centimetre ruler; left edge corresponds to the vehicle's left."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(info, 'Axle vs earlier plan', (8, 24), font, .55, (245, 245, 245), 1, cv2.LINE_AA)
    cm = None if comparison.signed_error_m is None else 100. * comparison.signed_error_m
    if cm is None:
        label = 'No matched plan'
    elif abs(cm) < .05:
        label = '0.0 cm  ON PLAN'
    else:
        label = f"{abs(cm):.1f} cm  {'LEFT' if cm > 0 else 'RIGHT'}"
    cv2.putText(info, label, (8, 52), font, .64, ACTUAL_BGR if cm is not None else (180, 180, 180),
                1, cv2.LINE_AA)
    centre, half_width, y = 126, 105, 79
    cv2.line(info, (centre-half_width, y), (centre+half_width, y), (125, 125, 125), 1)
    for tick in range(-15, 16, 5):
        x = centre - tick * half_width // 15
        cv2.line(info, (x, y-3), (x, y+3), (170, 170, 170), 1)
    cv2.line(info, (centre, y-10), (centre, y+9), PLAN_BGR, 1, cv2.LINE_AA)
    if cm is not None:
        x = int(round(centre - np.clip(cm / 15., -1., 1.) * half_width))
        cv2.circle(info, (x, y), 4, ACTUAL_BGR, 2, cv2.LINE_AA)
    for label, x in [('L 15', 6), ('0', centre-4), ('15 R', 216)]:
        cv2.putText(info, label, (x, 103), font, .41, (205, 205, 205), 1, cv2.LINE_AA)
    if comparison.reference_frame is not None:
        cv2.putText(info, f"Plan from frame {comparison.reference_frame}", (8, 124), font,
                    .46, (210, 210, 210), 1, cv2.LINE_AA)


def dashboard(raw, chase, binary, sliding_with_plan, path, control, runtime, camera, row,
              *, top, comparison):
    """All overlays use responses to this exact sensor image."""
    overlay = raw.copy()
    for coords, color, thickness in (
            (path.left_model_bev_cm, (245, 160, 50), 2),
            (path.right_model_bev_cm, (40, 210, 250), 2),
            (path.path_bev_cm, PLAN_BGR, 1)):
        values = np.asarray(coords).reshape(-1, 2)
        if len(values):
            _line(overlay, camera.ground_to_pixel(runtime.rear_path(values)), color, thickness)
    if control.valid:
        uv = camera.ground_to_pixel([[control.target_x_m, control.target_y_m]])[0]
        if np.isfinite(uv).all() and np.abs(uv).max() < 100000:
            cv2.circle(overlay, tuple(np.rint(uv).astype(int)), 6, (230, 40, 230), -1)
    h, w = binary.shape
    bev = cv2.warpPerspective(raw, runtime.matrix, (w, h))
    info = np.full((298, 256, 3), 22, np.uint8)
    _gap_gauge(info, comparison)
    texts = [
        f"Frame {row['frame']}    sim {row['sim_s']:.2f} s",
        f"Speed {row['speed_mps']:.2f} m/s",
        f"Steering {math.degrees(row['steering_rad']):+.1f} deg",
        f"Road center {row['lateral_error_m']*100:+.1f} cm",
        str(path.perception_status), str(path.status), str(control.status),
    ]
    for i, text in enumerate(texts):
        cv2.putText(info, text, (8, 149 + i * 23), cv2.FONT_HERSHEY_SIMPLEX,
                    .46, (235, 235, 235), 1, cv2.LINE_AA)
    upper = np.hstack((_tile(overlay, 'Camera / model / pursuit target', 368, 298),
                       _tile(bev, 'BEV', 328, 298), _tile(binary, 'Binary mask', 328, 298), info))
    lower = np.hstack((_sliding_tile(sliding_with_plan, comparison),
                       _tile(chase, 'Elevated chase', 384, 342),
                       _tile(top, 'Forward overhead', 384, 342)))
    return np.vstack((upper, lower))


class RunRecord:
    def __init__(self, directory, fps, metadata):
        self.root = Path(directory).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        artifacts = ('summary.json', 'performance.png', 'path_history.png', 'frame_plans.jsonl',
                     'camera.mp4', 'spectator.mp4', 'diagnostic.mp4',
                     'spectator_top.mp4', 'spectator_chase.mp4', '_sliding_plan.mp4', 'sliding_paths.mp4')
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
        self.plan_stream = None

    def save_plan(self, frame, rear_plan):
        if self.plan_stream is None:
            self.plan_stream = (self.root / 'frame_plans.jsonl').open('x', encoding='utf-8')
        write_frame_plan(self.plan_stream, frame, rear_plan)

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
        if self.plan_stream is not None:
            self.plan_stream.close()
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
        points = []
        breaks = []
        missing = False
        with (self.root/'telemetry.csv').open(encoding='utf-8') as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                missing |= not row.get('plan_error_cm')
                if i % step and i + 1 != self.frames:
                    continue
                if missing and points:
                    breaks.append(len(points))
                points.append(row)
                missing = False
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

        # Preserve gaps in the reference, including missed matches between
        # two retained points when sampling a long run.
        if not any(p.get('plan_error_cm') for p in points):
            return
        station = np.array([float(p['distance_m']) for p in points])
        error_cm = np.array([float(p['plan_error_cm'] or 'nan') for p in points])
        actual = np.array([[float(p['x_m']), float(p['y_m'])] for p in points])
        feet = np.array([[float(p[k] or 'nan') for k in ('plan_foot_x_m', 'plan_foot_y_m')]
                         for p in points])
        if breaks:
            feet = np.insert(feet, breaks, np.nan, axis=0)
            station = np.insert(station, breaks, np.nan)
            error_cm = np.insert(error_cm, breaks, np.nan)

        plan_color, actual_color = '#168145', '#c83e88'
        history = Figure(figsize=(9, 7))
        FigureCanvasAgg(history)
        route, gap = history.subplots(2, 1, gridspec_kw={'height_ratios': [2., 1.]})
        driven, = route.plot(*actual.T, color=actual_color, lw=2.4,
                             ls=(0, (3, 3)), label='Driven rear axle')
        plan, = route.plot(*feet.T, color=plan_color, lw=.85, label='Earlier plan at each axle position')
        route.set_aspect('equal', adjustable='datalim')
        route.set(xlabel='World X [m]', ylabel='World Y [m]', title='Plan and driven path over the run')
        route.legend(handles=[plan, driven], loc='best')
        gap.axhline(0., color=plan_color, lw=.85)
        gap.plot(station, error_cm, color=actual_color, lw=1.1)
        limit = max(1., np.nanmax(np.abs(error_cm)) * 1.1)
        gap.set(ylim=(-limit, limit), xlabel='Distance driven [m]', ylabel='Signed gap [cm]',
                title='Rear axle relative to its earlier plan (+ left, - right)')
        for ax in (route, gap):
            ax.grid(alpha=.25)
        history.tight_layout()
        history.savefig(self.root/'path_history.png', dpi=140)
