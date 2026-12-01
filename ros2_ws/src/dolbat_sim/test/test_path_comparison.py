import math

import numpy as np
import pytest
from dolbat_sim.path_comparison import PathComparison, perpendicular_foot


@pytest.mark.parametrize('offset', [-.11, 0., .18])
def test_signed_perpendicular_distance_in_rotated_world(offset):
    heading = .72
    tangent = np.array([math.cos(heading), math.sin(heading)])
    normal = np.array([-tangent[1], tangent[0]])
    start = np.array([12.2, -3.75])
    path = start + np.array([.8, 1.6, 1.6, 2.8])[:, None] * tangent
    expected = start + 1.83 * tangent
    foot, signed = perpendicular_foot(expected + offset * normal, path)
    np.testing.assert_allclose(foot, expected, atol=1e-12)
    assert signed == pytest.approx(offset, abs=1e-12)


def test_path_support_has_no_end_caps_or_bridges_across_missing_sections():
    path = [[1., 0.], [2., 0.], [np.nan, np.nan], [4., 0.], [5., 0.]]
    for station in (.6, 1., 2., 3., 4., 5., 5.4):
        assert perpendicular_foot([station, .3], path) is None
    foot, distance = perpendicular_foot([1.4, -.13], path)
    np.testing.assert_allclose(foot, [1.4, 0.])
    assert distance == pytest.approx(-.13)


def test_frozen_early_plan_compares_with_arrival_even_after_replanning():
    tracker = PathComparison(1.7)
    initial_plan = np.array([[.85, 0.], [1.7, 0.], [3.0, 0.]])
    # Vehicle initially points north; later plans shift their centre.
    for i in range(18):
        s = i / 10.
        result = tracker.update(i, i * .1, s, 3. - .011*i, 4. + s,
                                math.pi / 2, initial_plan)
        if i == 0:
            initial_plan[:, 1] = 1.   # previously saved geometry must own its data
        if i < 17:
            assert result.reference_frame is None and result.signed_error_m is None
    assert result.reference_frame == 0 and result.reference_time_s == 0.
    assert result.reference_age_m == pytest.approx(1.7)
    assert result.signed_error_m == pytest.approx(.187)
    np.testing.assert_allclose(result.foot_world, [3., 5.7])
    np.testing.assert_allclose(result.reference_rear[-1], [0., -.187], atol=1e-12)
    np.testing.assert_allclose(result.actual_rear[-1], [0., 0.])
    np.testing.assert_allclose(result.source_plan_rear[:, 1], -.187)
    assert np.isnan(result.reference_rear[:-1]).all()


def test_no_substitution_when_prescribed_source_has_no_plan():
    tracker = PathComparison(1.)
    path = [[.25, 0.], [2., 0.]]
    for i in range(42):
        source_path = None if i == 20 else path
        result = tracker.update(i, i/10., i/20., i/20., .05, 0., source_path)
        if i == 40:
            assert result.reference_frame is None
            assert np.isnan(result.reference_rear[-1]).all()
    assert result.reference_frame == 21
    assert not np.isfinite(result.reference_rear[-2]).any()
    assert np.isfinite(result.reference_rear[-1]).all()


def test_stop_does_not_overwrite_observed_past_or_grow_storage():
    tracker = PathComparison(1.7)
    path = [[.6, 0.], [2.4, 0.]]
    for i in range(160):
        tracker.update(i, i/10., i/20., i/20., 0., 0., path)
    size = len(tracker._plans), len(tracker._pairs)
    for i in range(160, 1200):
        result = tracker.update(i, i/10., 7.95, 7.95, 0., 0., None)
    assert (len(tracker._plans), len(tracker._pairs)) == size
    assert len(result.reference_rear) <= 103
    assert result.reference_frame == 125 and result.signed_error_m == pytest.approx(0.)
    np.testing.assert_allclose(result.actual_rear[-1], [0., 0.])
