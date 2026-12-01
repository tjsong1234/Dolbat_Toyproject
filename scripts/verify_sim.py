#!/usr/bin/env python3
"""Check frame correspondence, vehicle motion and the saved views of the drive."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


def check_saved_plans(directory, rows, summary):
    """Reconstruct each referenced polyline from the capture pose and saved numbers."""
    matches = {}
    errors = []
    for i, row in enumerate(rows):
        if row['plan_reference_frame'] == '':
            assert all(row[k] == '' for k in ('plan_foot_x_m', 'plan_foot_y_m', 'plan_error_cm'))
            continue
        j = int(row['plan_reference_frame'])
        assert 0 <= j < i
        age = float(row['distance_m']) - float(rows[j]['distance_m'])
        assert math.isclose(age, float(row['plan_reference_age_m']), abs_tol=1e-8)
        assert age >= summary['comparison_lookahead_m'] - 1e-8
        matches.setdefault(j, []).append(i)
        errors.append(float(row['plan_error_cm']))
    if summary['record']:
        count = 0
        with (directory/'frame_plans.jsonl').open() as stream:
            for j, line in enumerate(stream):
                saved = json.loads(line)
                assert saved['frame'] == j
                count += 1
                if j not in matches:
                    continue
                x, y, yaw = (float(rows[j][k]) for k in ('x_m', 'y_m', 'yaw_rad'))
                c, s = math.cos(yaw), math.sin(yaw)
                world = np.array(saved['rear_xy_m']) @ [[c, s], [-s, c]] + [x, y]
                start, delta = world[:-1], np.diff(world, axis=0)
                good = np.sum(delta**2, axis=1) > 1e-18
                start, delta = start[good], delta[good]
                for i in matches[j]:
                    row = rows[i]
                    axle = np.array([float(row['x_m']), float(row['y_m'])])
                    t = np.sum((axle-start)*delta, axis=1) / np.sum(delta**2, axis=1)
                    feet = start + np.clip(t, 0., 1.)[:, None]*delta
                    distances = np.linalg.norm(axle-feet, axis=1)
                    k = int(distances.argmin())
                    np.testing.assert_allclose(feet[k], [float(row['plan_foot_x_m']),
                                                          float(row['plan_foot_y_m'])], atol=1e-8)
                    error = float(row['plan_error_cm'])
                    assert math.isclose(abs(error), 100*distances[k], abs_tol=1e-6)
                    if 0 < t[k] < 1:
                        offset = axle-feet[k]
                        cross = delta[k, 0]*offset[1]-delta[k, 1]*offset[0]
                        assert error*cross >= -1e-10
        assert count == len(rows)
    return {'matched_frames': len(errors),
            'rms_cm': float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            'max_abs_cm': float(np.max(np.abs(errors))) if errors else None}


def verify(directory, frames, *, observe=False, reference=None):
    summary = json.loads((directory / "summary.json").read_text())
    with (directory / "telemetry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert summary["completed"] and len(rows) == summary["frames"] == frames
    assert [int(row["frame"]) for row in rows] == list(range(frames))
    fps = summary["camera_fps"]
    angles = []
    for i, row in enumerate(rows):
        if int(row["valid"]):
            x, y, delta = (float(row[k]) for k in ("target_x_m", "target_y_m", "requested_steering_rad"))
            assert math.isclose(math.hypot(x, y), 1.7, abs_tol=1e-5)
            assert math.isclose(delta, math.atan2(2*.55*y, x*x+y*y), abs_tol=1e-6)
        angles.append(float(row["steering_rad"]))
        if i + 1 == frames:
            continue
        after = rows[i + 1]
        dt = float(after["sim_s"]) - float(row["sim_s"])
        ds = float(after["distance_m"]) - float(row["distance_m"])
        dyaw = math.remainder(float(after["yaw_rad"]) - float(row["yaw_rad"]), 2*math.pi)
        assert math.isclose(dt, 1 / fps, abs_tol=1e-6)
        assert math.isclose(dyaw, ds * math.tan(angles[-1]) / .55, abs_tol=1e-6)
        if not int(row["valid"]):
            assert float(after["speed_mps"]) <= float(row["speed_mps"]) + 1e-7
    report = dict(summary)
    report['historical_plan_gap'] = check_saved_plans(directory, rows, summary)
    if summary['distance_m'] > 10 and not observe:
        assert report['historical_plan_gap']['matched_frames'] > 0
    report["valid_fraction"] = summary["valid_frames"] / frames
    report["steering_range_deg"] = list(np.degrees([min(angles), max(angles)]))
    report["lateral_rmse_m"] = math.sqrt(sum(float(r["lateral_error_m"])**2 for r in rows) / frames)
    report["control_latency_p95_ms"] = float(np.percentile([float(r["control_latency_ms"]) for r in rows], 95))
    if reference is not None:
        with (reference / "telemetry.csv").open(newline="") as stream:
            previous = list(csv.DictReader(stream))[:frames]
        assert len(previous) == frames
        for old, new in zip(previous, rows):
            # Changing the observer must not change a single control-camera pixel.
            assert old["camera_blake2b"] == new["camera_blake2b"]
            assert old["valid"] == new["valid"]
            assert math.isclose(float(old["steering_rad"]), float(new["steering_rad"]), abs_tol=1e-8)
        report["view_independent_frames"] = frames
    report["decoded"] = {}
    movies = ("camera", "spectator", "spectator_chase", "spectator_top", "diagnostic", "sliding_paths")
    samples = {}
    for name in movies if summary["record"] else ():
        cap = cv2.VideoCapture(str(directory / (name + ".mp4")))
        count = 0
        try:
            assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - fps) < .01
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if count in (0, frames//2):
                    assert image.std() > 2, f"empty {name} image"
                    cv2.imwrite(str(directory / f"{name}_{count:04d}.png"), image)
                    if count == frames//2 and name in ("spectator_chase", "spectator_top"):
                        samples[name] = image
                count += 1
        finally:
            cap.release()
        assert count == frames, f"{name}: decoded {count}/{frames}"
        report["decoded"][name] = count
    if samples:
        chase, top = samples["spectator_chase"], samples["spectator_top"]
        assert cv2.absdiff(chase, top).mean() > 2., "both spectator recordings show the same view"
    (directory / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if observe or reference:
        return
    # Short CI drive includes both bend directions; a stationary camera can also
    # produce perfectly ordered frames and zero error at its starting position.
    assert summary["distance_m"] >= 12, "vehicle did not traverse the test section"
    assert min(angles) < -.01 and max(angles) > .01, "both turns must be driven"
    assert summary["departures"] == 0, "rear axle left the test lane"
    if summary["track"] == "fixed" and frames >= 1340:
        assert any(float(r["distance_m"]) > 48 and math.hypot(float(r["x_m"]), float(r["y_m"])) < .18
                   for r in rows), "the car did not return to the start of the 52 m loop"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--observe", action="store_true", help="measure a camera perturbation, including failures")
    parser.add_argument("--compare-view", type=Path, help="compare camera bytes and steering with a second view")
    options = parser.parse_args()
    verify(options.directory, options.frames, observe=options.observe, reference=options.compare_view)
