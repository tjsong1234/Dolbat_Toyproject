#!/usr/bin/env python3
"""Check frame correspondence, vehicle motion and the three saved camera streams."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


def verify(directory, frames):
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
    report["valid_fraction"] = summary["valid_frames"] / frames
    report["steering_range_deg"] = list(np.degrees([min(angles), max(angles)]))
    report["lateral_rmse_m"] = math.sqrt(sum(float(r["lateral_error_m"])**2 for r in rows) / frames)
    report["decoded"] = {}
    for name in ("camera", "spectator", "diagnostic"):
        cap = cv2.VideoCapture(str(directory / (name + ".mp4")))
        count = 0
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if count in (0, frames//2):
                    assert image.std() > 2, f"empty {name} image"
                    cv2.imwrite(str(directory / f"{name}_{count:04d}.png"), image)
                count += 1
        finally:
            cap.release()
        assert count == frames, f"{name}: decoded {count}/{frames}"
        report["decoded"][name] = count
    (directory / "validation.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    # Short CI drive includes both bend directions; a stationary camera can also
    # produce perfectly ordered frames and zero error at its starting position.
    assert summary["distance_m"] >= 12, "vehicle did not traverse the test section"
    assert min(angles) < -.01 and max(angles) > .01, "both turns must be driven"
    assert summary["departures"] == 0, "rear axle left the test lane"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--frames", required=True, type=int)
    options = parser.parse_args()
    verify(options.directory, options.frames)
