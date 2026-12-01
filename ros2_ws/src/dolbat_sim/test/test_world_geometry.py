import math
import re

import numpy as np
import pytest

from dolbat_core.sim_camera import CameraModel
from dolbat_sim.road import CHUNK_M, LANE_WIDTH_M, SPACING_M, Road
from dolbat_sim.world import _chunk_mesh, _yaw_pitch, write_world


@pytest.mark.parametrize("mode", ("fixed", "procedural"))
def test_stations_project_back_to_lane_offset(mode):
    road = Road(mode, seed=7)
    for s in np.arange(.25, road.length_m or 180., .875):
        x, y, yaw = road.sample(s)
        x -= .10 * math.sin(yaw)
        y += .10 * math.cos(yaw)
        recovered, error, heading = road.project(x, y)
        assert recovered == pytest.approx(s, abs=.006)
        assert error == pytest.approx(.10, abs=.001)
        assert math.cos(heading - yaw) > .999


def test_fixed_lap_seam_and_curves():
    road = Road("fixed")
    assert road.length_m == 52.
    samples = road.sample(np.arange(0., road.length_m + SPACING_M, SPACING_M))
    assert np.linalg.norm(samples[0, :2] - samples[-1, :2]) < 1e-8
    assert np.allclose(np.linalg.norm(np.diff(samples[:, :2], axis=0), axis=1), SPACING_M)
    turn_rates = np.diff(np.unwrap(samples[:, 2])) / SPACING_M
    assert np.any(turn_rates > .1)
    assert np.any(turn_rates < -.1)
    assert np.max(abs(turn_rates)) < .36


def test_procedural_far_chunks_bounded_reproducible_and_seamless():
    road = Road("procedural", 23)
    stations = np.arange(-35., 146., SPACING_M)
    samples = road.sample(stations)
    assert np.allclose(np.linalg.norm(np.diff(samples[:, :2], axis=0), axis=1), SPACING_M)
    assert np.all(np.diff(samples[:, 0]) > 0)
    assert np.allclose(Road("procedural", 23).sample(stations), samples)
    assert not np.allclose(Road("procedural", 24).sample(stations), samples)
    for s in np.arange(0., 14_000., 128):
        road.project(*road.sample(s)[:2])
        assert len(road.visible_chunks(s)) == 10
    assert road._block.cache_info().currsize <= 8
    np.testing.assert_allclose(road.sample(stations), samples)


def test_world_is_self_contained_and_matches_model(tmp_path):
    world = write_world(tmp_path / "course.wbt", 42).read_text(encoding="utf-8")
    assert 'controller "<extern>"' in world and "EXTERNPROTO" not in world
    assert "basicTimeStep 42" in world
    assert 'name "front_camera"' in world and 'name "spectator_camera"' in world
    assert "DEF CAR Robot" in world and world.count("DEF SPIN_") == 4
    chunk = _chunk_mesh(Road(), 0)
    # Asphalt, two solid boundaries and a half-duty dashed divider.
    assert chunk.count(" -1") == 3.5 * CHUNK_M / SPACING_M
    assert LANE_WIDTH_M == .90


def test_camera_axis_angle_rotates_forward_to_look_direction():
    yaw, pitch = 1.3, .42
    a, b, c, theta = _yaw_pitch(yaw, pitch)
    axis = np.array((a, b, c))
    forward = np.array((1., 0., 0.))
    rotated = (forward * math.cos(theta) + np.cross(axis, forward) * math.sin(theta)
               + axis * np.dot(axis, forward) * (1. - math.cos(theta)))
    np.testing.assert_allclose(rotated, (math.cos(yaw) * math.cos(pitch),
                                        math.sin(yaw) * math.cos(pitch), -math.sin(pitch)))


@pytest.mark.parametrize("view", ["chase", "top"])
def test_elevated_recording_camera_frames_vehicle_and_road_ahead(tmp_path, view):
    # Read the emitted camera node, so swapped axes or an incorrect camera mount
    # in the world are caught even if the nominal view parameters were correct.
    world = write_world(tmp_path / "course.wbt").read_text(encoding="utf-8")
    match = re.search(rf'Camera \{{ name "{view}_camera" translation ([^\n]+)\s+'
                      r'rotation (.+?) width (\d+) height (\d+)\s+fieldOfView (\S+)', world)
    assert match is not None
    position = np.fromstring(match[1], sep=" ")
    axis_angle = np.fromstring(match[2], sep=" ")
    axis, theta = axis_angle[:3], axis_angle[3]
    skew = np.cross(axis, np.eye(3)).T
    rotation = np.eye(3) + math.sin(theta)*skew + (1 - math.cos(theta))*(skew @ skew)
    width, height, fov = map(float, match.group(3, 4, 5))
    points = np.array([[-.12, -.20, .05], [.68, .20, .30], [5.5, -.45, 0.], [5.5, .45, 0.]])
    local = (points - position) @ rotation
    assert (local[:, 0] > 0).all()
    focal = width / (2*math.tan(fov/2))
    u = width/2 - focal*local[:, 1]/local[:, 0]
    v = height/2 - focal*local[:, 2]/local[:, 0]
    assert np.all((u > 2) & (u < width - 2))
    assert np.all((v > 2) & (v < height - 2))
    assert np.mean(v[:2]) > .65 * height  # room for the approaching bend above the car


def test_mount_challenge_changes_only_the_rendered_camera_pitch(tmp_path):
    nominal = CameraModel()
    path = tmp_path / "mount.wbt"
    reference = write_world(path).read_text(encoding="utf-8")
    moved = write_world(path, camera_pitch_offset_deg=3.).read_text(encoding="utf-8")
    assert moved != reference
    actual = nominal.pitch_rad + math.radians(3.)
    assert moved == reference.replace(f"rotation 0 1 0 {nominal.pitch_rad} width",
                                      f"rotation 0 1 0 {actual} width")
    for bad in (float("nan"), float("inf"), 11., -11.):
        with pytest.raises(ValueError, match="camera_pitch_offset_deg"):
            write_world(path, camera_pitch_offset_deg=bad)
