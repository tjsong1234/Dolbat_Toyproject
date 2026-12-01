"""Compare rear axle positions with plans saved before the vehicle reached them."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


def perpendicular_foot(actual_xy, plan_xy):
    """Closest point and signed distance in metres; left of forward travel is positive.

    Coordinates can be world or body coordinates. NaNs break a plan into runs.
    If the nearest point is at a run's end, its local continuation is unknown.
    At an interior polyline joint use the adjacent tangents to determine the side.
    """
    xy = np.asarray(actual_xy, dtype=float)
    if plan_xy is None:
        return None
    path = np.asarray(plan_xy, dtype=float).reshape(-1, 2)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        return None
    finite = np.flatnonzero(np.isfinite(path).all(axis=1))
    closest_squared = math.inf
    result = None
    for indices in np.split(finite, np.flatnonzero(np.diff(finite) != 1) + 1):
        if len(indices) < 2:
            continue
        run = path[indices]
        # Consecutive duplicate samples do not define a tangent.
        run = run[np.r_[True, np.any(np.diff(run, axis=0) != 0., axis=1)]]
        if len(run) < 2:
            continue
        edges = np.diff(run, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        units = edges / lengths[:, None]
        along = np.clip(np.einsum('ij,ij->i', xy - run[:-1], units), 0., lengths)
        feet = run[:-1] + along[:, None] * units
        residual = xy - feet
        squared = np.einsum('ij,ij->i', residual, residual)
        i = int(np.argmin(squared))
        if squared[i] >= closest_squared:
            continue
        closest_squared = squared[i]
        result = None
        if (i == 0 and along[i] <= 1e-10 or
                i == len(edges) - 1 and lengths[i] - along[i] <= 1e-10):
            continue
        tangent = units[i]
        if along[i] <= 1e-10:
            tangent = units[i - 1] + tangent
        elif lengths[i] - along[i] <= 1e-10:
            tangent = tangent + units[i + 1]
        if np.linalg.norm(tangent) < 1e-10:
            continue
        cross = tangent[0] * residual[i, 1] - tangent[1] * residual[i, 0]
        result = feet[i], math.copysign(math.sqrt(closest_squared), cross)
    return result


@dataclass(frozen=True)
class ComparisonFrame:
    actual_rear: np.ndarray
    reference_rear: np.ndarray
    source_plan_rear: np.ndarray
    reference_frame: int | None
    reference_time_s: float | None
    reference_age_m: float | None
    foot_world: tuple[float, float] | None
    signed_error_m: float | None


@dataclass(frozen=True)
class _Plan:
    frame: int
    time_s: float
    station: float
    world: np.ndarray


@dataclass(frozen=True)
class _Pair:
    station: float
    actual: np.ndarray
    foot: np.ndarray


class PathComparison:
    """Distance-indexed frozen plans and measured axle/foot pairs for display."""

    def __init__(self, lookahead_m):
        if not math.isfinite(lookahead_m) or lookahead_m <= 0:
            raise ValueError('lookahead_m must be positive and finite')
        self.lookahead_m = lookahead_m
        # 0.20 m covers one 42 ms tick at the simulator's max 4 m/s.
        self._max_station_slack = .20
        self._spacing = .025
        self._plans = deque()
        self._pairs = deque()
        self._gap = None
        self._last_frame = -1
        self._last_station = 0.

    def _historical_plan(self, station):
        # Predetermine the source by station, rather than choosing whichever
        # plan best fits the position after the car arrives.
        target = station - self.lookahead_m
        while self._plans and self._plans[0].station < target - self._max_station_slack:
            self._plans.popleft()
        while len(self._plans) > 1 and self._plans[1].station <= target + 1e-10:
            self._plans.popleft()
        if self._plans and self._plans[0].station <= target + 1e-10:
            return self._plans[0]
        return None

    def _recent_pairs(self, current):
        # One pair per distance sample plus at most one break per interval,
        # so even repeated stops never build an unbounded display history.
        while self._pairs and current.station - self._pairs[0].station > 5.:
            self._pairs.popleft()
        if (self._pairs and self._gap is None and np.isnan(current.foot[0])
                and np.isfinite(self._pairs[-1].foot[0])):
            self._gap = current
        if not self._pairs or current.station - self._pairs[-1].station >= self._spacing:
            if self._gap is not None and np.isfinite(current.foot[0]):
                self._pairs.append(self._gap)
            self._pairs.append(current)
            self._gap = None
            return list(self._pairs)
        extra = [self._gap] if self._gap is not None and np.isfinite(current.foot[0]) else []
        return [*self._pairs, *extra, current]

    def update(self, frame, sim_s, distance_m, x_m, y_m, yaw_rad, plan_rear):
        """Stamp the current world pose and plan; compare only with an earlier plan.

        distance_m is cumulative travelled distance, not distance to the road's
        ideal centre. The source is the latest sampled plan at least one lookahead
        of travel behind the current pose (within one max-speed tick of that age).
        """
        if (frame <= self._last_frame or distance_m < self._last_station or
                not all(map(math.isfinite, (sim_s, distance_m, x_m, y_m, yaw_rad)))):
            raise ValueError('Expected chronological frames, finite poses and nondecreasing travel')
        self._last_frame, self._last_station = frame, distance_m
        origin = np.array([x_m, y_m])
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        to_world = np.array([[c, s], [-s, c]])
        source = self._historical_plan(distance_m)
        match = perpendicular_foot(origin, source.world) if source is not None else None
        if (not self._plans or distance_m - self._plans[-1].station >= self._spacing
                or distance_m == self._plans[-1].station):
            path = np.empty((0, 2)) if plan_rear is None else np.asarray(plan_rear, dtype=float).reshape(-1, 2)
            snapshot = _Plan(frame, sim_s, distance_m, path @ to_world + origin)
            if self._plans and distance_m == self._plans[-1].station:
                self._plans[-1] = snapshot
            else:
                self._plans.append(snapshot)
        foot = match[0] if match is not None else np.full(2, np.nan)
        pairs = self._recent_pairs(_Pair(distance_m, origin, foot))
        actual = (np.array([pair.actual for pair in pairs]) - origin) @ to_world.T
        reference = (np.array([pair.foot for pair in pairs]) - origin) @ to_world.T
        if match is None:
            return ComparisonFrame(actual, reference, np.empty((0, 2)), None, None,
                                   None, None, None)
        return ComparisonFrame(actual, reference, (source.world - origin) @ to_world.T,
                               source.frame, source.time_s, distance_m - source.station,
                               tuple(map(float, foot)), match[1])
