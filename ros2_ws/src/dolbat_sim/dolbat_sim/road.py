"""Flat, arc-length sampled road geometry shared by rendering and evaluation."""
from functools import lru_cache
import math
import random

import numpy as np

LANE_WIDTH_M = 0.90  # distance between paint centres
PAINT_WIDTH_M = 0.05
DASH_M = 0.50
SPACING_M = 0.125
CHUNK_M = 4.0
_SLOT_M = 3.0
_BLOCK_M = 6 * _SLOT_M


def _integrate(headings):
    """Midpoint rule on a uniform arc-length grid; column order is x, y, yaw."""
    mid = (headings[:-1] + headings[1:]) * 0.5
    delta = SPACING_M * np.column_stack((np.cos(mid), np.sin(mid)))
    return np.column_stack((np.vstack(((0., 0.), np.cumsum(delta, axis=0))), headings))


def _fixed_loop():
    # Two congruent half laps rotated 180 degrees close the road exactly.
    # Each half has a straight, two opposite bends, then a smooth U turn.
    half_m = 26.0
    s = np.arange(0., half_m + SPACING_M, SPACING_M)
    chicane = np.clip((s - 2.) / 6., 0., 1.)
    bend = np.clip((s - 8.) / 18., 0., 1.)
    yaw = 0.23 * np.sin(2 * np.pi * chicane) ** 3
    yaw += np.pi * (bend - np.sin(2 * np.pi * bend) / (2 * np.pi))
    return _integrate(np.concatenate((yaw[:-1], yaw + np.pi)))


class Road:
    """Generate stations on demand. Procedural blocks can be addressed in any order."""

    def __init__(self, mode="fixed", seed=1):
        if mode not in ("fixed", "procedural"):
            raise ValueError(f"unknown track {mode!r}")
        self.mode = mode
        self.seed = int(seed)
        self._loop = _fixed_loop() if mode == "fixed" else None
        self.length_m = (len(self._loop) - 1) * SPACING_M if self._loop is not None else None
        self._block = lru_cache(maxsize=8)(self._generate_block)
        if self.mode == "procedural":
            self._block_span_x = float(self._block(0)[-1, 0])

    def _generate_block(self, number):
        # All permutations have equal arc length, equal forward displacement and
        # zero net lateral displacement. Arbitrary seeds need no unbounded history.
        signs = [-1, -1, 0, 0, 1, 1]
        random.Random(f"{self.seed}/{number}").shuffle(signs)
        t = np.arange(0., _SLOT_M, SPACING_M) / _SLOT_M
        pulse = 0.24 * np.sin(np.pi * t) ** 2
        headings = np.r_[np.concatenate([sign * pulse for sign in signs]), 0.]
        return _integrate(headings)

    def sample(self, stations):
        """Return (..., 3) rows of (world x, world y, tangent heading in radians)."""
        s = np.asarray(stations, dtype=float)
        flat = s.ravel()
        if self._loop is not None:
            local = np.remainder(flat, self.length_m)
            rows = self._interpolate(self._loop, local)
        else:
            blocks = np.floor(flat / _BLOCK_M).astype(np.int64)
            rows = np.empty((len(flat), 3))
            for block in np.unique(blocks):
                selected = blocks == block
                row = self._interpolate(self._block(int(block)), flat[selected] - block * _BLOCK_M)
                row[:, 0] += block * self._block_span_x
                rows[selected] = row
        return rows.reshape(s.shape + (3,))

    @staticmethod
    def _interpolate(nodes, s):
        fraction = s / SPACING_M
        indices = np.clip(fraction.astype(int), 0, len(nodes) - 2)
        return nodes[indices] + (fraction - indices)[:, None] * (nodes[indices + 1] - nodes[indices])

    def project(self, x, y):
        """Closest centreline station, lateral error (positive left), tangent heading."""
        if self._loop is not None:
            nodes = self._loop
            offset = 0.
        else:
            block = math.floor(x / self._block_span_x)
            offset = (block - 1) * _BLOCK_M
            nodes = self.sample(offset + np.arange(0., 3 * _BLOCK_M + SPACING_M, SPACING_M))
        edges = np.diff(nodes[:, :2], axis=0)
        rel = (x, y) - nodes[:-1, :2]
        t = np.clip(np.einsum("ij,ij->i", rel, edges) / SPACING_M**2, 0., 1.)
        errors = rel - t[:, None] * edges
        index = np.argmin(np.einsum("ij,ij->i", errors, errors))
        heading = nodes[index, 2] + t[index] * (nodes[index + 1, 2] - nodes[index, 2])
        error = -math.sin(heading) * errors[index, 0] + math.cos(heading) * errors[index, 1]
        return offset + SPACING_M * (index + t[index]), float(error), float(heading)

    def visible_chunks(self, station):
        if self.length_m is not None:
            return range(math.ceil(self.length_m / CHUNK_M))
        origin = math.floor(station / CHUNK_M)
        return range(origin - 2, origin + 8)
