"""Webots R2025a scene assembled from built-in nodes (no downloaded assets)."""
import math
from pathlib import Path

import numpy as np

from dolbat_core.sim_camera import CameraModel
from .road import CHUNK_M, DASH_M, LANE_WIDTH_M, PAINT_WIDTH_M, SPACING_M

WHEELBASE_M = 0.55
WHEEL_RADIUS_M = 0.085
TRACK_M = 0.33
# Pose relative to the rear axle: forward, left, up [m], pan and downward pitch [rad].
# The overhead frame includes the car behind centre and about 6.4 m of road ahead.
OBSERVER_POSES = {
    "chase": (-3.2, -0.55, 3.2, 0.10, 0.55),
    "top": (2.7, 0., 9.0, 0., math.pi / 2),
    "side": (0.25, -2.4, 0.8, math.pi / 2, 0.25),
}
OBSERVER_WIDTH, OBSERVER_HEIGHT = 480, 320
OBSERVER_FOV = 1.1


def _shape(geometry, colour, emission="0 0 0"):
    return f"""Shape {{
      appearance Appearance {{ material Material {{ diffuseColor {colour} emissiveColor {emission} }} }}
      geometry {geometry}
    }}"""


def _wheel(name, x, y):
    tyre = _shape("Cylinder { radius 0.085 height 0.042 subdivision 16 }", "0.035 0.04 0.05")
    hub = _shape("Box { size 0.145 0.05 0.015 }", "0.82 0.84 0.85")
    return f"""DEF STEER_{name} Pose {{
      translation {x} {y} {WHEEL_RADIUS_M}
      children [ DEF SPIN_{name} Pose {{ children [
        Pose {{ rotation 1 0 0 1.57079633 children [ {tyre} ] }}
        {hub}
      ] }} ]
    }}"""


def _recording_camera(view):
    forward, left, height, pan, pitch = OBSERVER_POSES[view]
    rotation = " ".join(str(v) for v in _yaw_pitch(pan, pitch))
    return f"""Camera {{ name "{view}_camera" translation {forward} {left} {height}
      rotation {rotation} width {OBSERVER_WIDTH} height {OBSERVER_HEIGHT}
      fieldOfView {OBSERVER_FOV} near 0.03 far 65 }}"""


def write_world(path, timestep_ms=8, camera_pitch_offset_deg=0.0):
    """Create an externally controlled world in the supplied writable run directory."""
    cam = CameraModel()
    if not math.isfinite(camera_pitch_offset_deg) or abs(camera_pitch_offset_deg) > 10:
        raise ValueError("camera_pitch_offset_deg must be finite and within [-10, 10]")
    # Change only the rendered sensor. The nominal homography remains fixed so
    # this experiment measures sensitivity to a misaligned camera mount.
    sensor_pitch = cam.pitch_rad + math.radians(camera_pitch_offset_deg)
    body = _shape("Box { size 0.76 0.29 0.11 }", "0.04 0.31 0.49")
    roof = _shape("Box { size 0.27 0.245 0.12 }", "0.08 0.15 0.20")
    wheels = "\n".join(_wheel(n, x, y) for n, x, y in (
        ("FL", WHEELBASE_M, TRACK_M / 2), ("FR", WHEELBASE_M, -TRACK_M / 2),
        ("RL", 0., TRACK_M / 2), ("RR", 0., -TRACK_M / 2)))
    ground = _shape("Plane { size 150 150 }", "0.22 0.53 0.31")
    model = f"""#VRML_SIM R2025a utf8
WorldInfo {{ basicTimeStep {float(timestep_ms)} coordinateSystem "ENU" }}
DEF VIEW Viewpoint {{
  orientation 0 1 0 0.4 position -2.5 0 1.4 fieldOfView 1.1
  ambientOcclusionRadius 0 bloomThreshold -1 far 65
}}
Background {{ skyColor [ 0.65 0.78 0.87 ] }}
DirectionalLight {{ direction -0.2 -0.3 -1 ambientIntensity 0.65 intensity 0.8 castShadows FALSE }}
DEF GROUND Pose {{ translation 0 0 -0.015 children [ {ground} ] }}
DEF ROAD Group {{ children [] }}
DEF CAR Robot {{
  name "dolbat"
  supervisor TRUE
  controller "<extern>"
  children [
    Pose {{ translation 0.27 0 0.135 children [ {body} ] }}
    Pose {{ translation 0.17 0 0.24 children [ {roof} ] }}
    {wheels}
    DEF FRONT_CAMERA Camera {{ name "front_camera" translation {cam.forward_m} 0 {cam.height_m}
      rotation 0 1 0 {sensor_pitch} width {cam.width} height {cam.height}
      fieldOfView {cam.hfov_rad} near 0.025 far 40 }}
    DEF SPECTATOR Camera {{ name "spectator_camera" width {OBSERVER_WIDTH} height {OBSERVER_HEIGHT}
      fieldOfView {OBSERVER_FOV} near 0.03 far 65 }}
    {_recording_camera("chase")}
    {_recording_camera("top")}
  ]
}}
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(model, encoding="utf-8")
    return path


def _ribbon(rows, left, right, height, colour, emission, segment_mask=None):
    normal = np.column_stack((-np.sin(rows[:, 2]), np.cos(rows[:, 2])))
    edges = np.stack((rows[:, :2] + left * normal, rows[:, :2] + right * normal), axis=1)
    points = ", ".join(f"{x:.6f} {y:.6f} {height}" for x, y in edges.reshape((-1, 2)))
    indices = range(len(rows) - 1) if segment_mask is None else np.flatnonzero(segment_mask)
    faces = ", ".join(f"{2*i} {2*i+1} {2*i+3} {2*i+2} -1" for i in indices)
    return _shape(f"IndexedFaceSet {{ coord Coordinate {{ point [ {points} ] }} "
                  f"coordIndex [ {faces} ] }}", colour, emission)


def _chunk_mesh(road, chunk):
    start = chunk * CHUNK_M
    end = start + CHUNK_M
    if road.length_m is not None:
        end = min(end, road.length_m)
    stations = np.linspace(start, end, round((end - start) / SPACING_M) + 1)
    rows = road.sample(stations)
    lane = LANE_WIDTH_M * 0.5
    half = PAINT_WIDTH_M * 0.5
    white = "0.95 0.95 0.95"
    glow = "0.8 0.8 0.8"
    # The original video has a second paved lane left of the dashes and green
    # runoff next to the right solid boundary. Vary asphalt shade by panel.
    shade = 0.12 + 0.015 * math.sin(0.7 * chunk)
    pavement = f"{shade:.3f} {shade:.3f} {shade + 0.02:.3f}"
    outer = lane + LANE_WIDTH_M
    asphalt = _ribbon(rows, outer + half, -lane - half, 0., pavement, "0.035 0.035 0.035")
    # A continuous station grid preserves dash phase at generated chunk boundaries.
    marks = (stations[:-1] + stations[1:]) * 0.5 % (2 * DASH_M) < DASH_M
    lhs = _ribbon(rows, lane + half, lane - half, 0.001, white, glow, marks)
    rhs = _ribbon(rows, -lane + half, -lane - half, 0.001, white, glow)
    far_lhs = _ribbon(rows, outer + half, outer - half, 0.001, white, glow)
    crossing = ""
    if chunk % 7 == 2:
        cross_rows = road.sample([start + 2., start + 2.015])
        crossing = _ribbon(cross_rows, outer - half, -lane + half, 0.0012,
                           "0.72 0.72 0.72", "0.45 0.45 0.45")
    return f"Group {{ children [ {asphalt} {lhs} {rhs} {far_lhs} {crossing} ] }}"


def _yaw_pitch(yaw, pitch):
    # Axis-angle corresponding to Rz(yaw) Ry(pitch) for the Webots FLU camera.
    si, co = math.sin(yaw / 2), math.cos(yaw / 2)
    sp, cp = math.sin(pitch / 2), math.cos(pitch / 2)
    norm = math.sqrt(sp * sp + (si * cp)**2)
    if norm < 1e-12:
        return [0., 0., 1., 0.]
    return [-si * sp / norm, co * sp / norm, si * cp / norm, 2 * math.atan2(norm, co * cp)]


class Scene:
    """Map kinematic state to Webots nodes; track geometry never sets vehicle pose."""

    def __init__(self, supervisor, road):
        self.road = road
        self._nodes = {}
        self._prev_chunks = None
        self._children = supervisor.getFromDef("ROAD").getField("children")
        self._ground = supervisor.getFromDef("GROUND").getField("translation")
        self._view = supervisor.getFromDef("VIEW")
        self._car = supervisor.getFromDef("CAR")
        self._spectator = supervisor.getFromDef("SPECTATOR")
        self._front = [supervisor.getFromDef("STEER_" + n).getField("rotation") for n in ("FL", "FR")]
        self._wheels = [supervisor.getFromDef("SPIN_" + n).getField("rotation")
                        for n in ("FL", "FR", "RL", "RR")]
        self.camera = CameraModel()
        self._sensor_pitch = supervisor.getFromDef("FRONT_CAMERA").getField("rotation").getSFRotation()[3]

    def _render_chunks(self, station, x, y):
        chunks = self.road.visible_chunks(station)
        if chunks == self._prev_chunks:
            return
        active = set(chunks)
        for old in self._nodes.keys() - active:
            self._nodes.pop(old).remove()
        for chunk in sorted(active - self._nodes.keys()):
            self._children.importMFNodeFromString(-1, _chunk_mesh(self.road, chunk))
            new = self._children.getMFNode(self._children.getCount() - 1)
            if new is None:
                raise RuntimeError(f"Webots failed to import road chunk {chunk}")
            self._nodes[chunk] = new
        self._ground.setSFVec3f([x, y, -0.015])
        self._prev_chunks = chunks

    def _place_view(self, x, y, yaw, view):
        if view == "driver":
            forward, left, height = self.camera.forward_m, 0., self.camera.height_m
            pan, pitch = 0., self._sensor_pitch
        elif view in OBSERVER_POSES:
            forward, left, height, pan, pitch = OBSERVER_POSES[view]
        else:
            raise ValueError(f"unknown view {view!r}")
        self._spectator.getField("translation").setSFVec3f([forward, left, height])
        self._spectator.getField("rotation").setSFRotation(_yaw_pitch(pan, pitch))
        co, si = math.cos(yaw), math.sin(yaw)
        self._view.getField("position").setSFVec3f([x + co*forward - si*left,
                                                   y + si*forward + co*left, height])
        self._view.getField("orientation").setSFRotation(_yaw_pitch(yaw + pan, pitch))

    def update(self, x, y, yaw, steering_rad, distance_m, view="chase"):
        self._car.getField("translation").setSFVec3f([x, y, 0.])
        self._car.getField("rotation").setSFRotation([0., 0., 1., yaw])
        tangent = math.tan(steering_rad)
        for field, side in zip(self._front, (1, -1)):
            angle = math.atan2(tangent, 1 - side * TRACK_M * tangent / (2 * WHEELBASE_M))
            field.setSFRotation([0., 0., 1., angle])
        spin = (distance_m / WHEEL_RADIUS_M) % math.tau
        for field in self._wheels:
            field.setSFRotation([0., 1., 0., spin])
        self._place_view(x, y, yaw, view)
        station, lateral, _ = self.road.project(x, y)
        self._render_chunks(station, x, y)
        return lateral
