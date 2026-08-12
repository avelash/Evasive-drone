"""Pure geometry helpers for evasion planning.

No mujoco, no mutable state -- everything here is arrays in, numbers out,
which is what makes the planner testable without a simulator.
"""

from __future__ import annotations

import numpy as np

from threats.tracker import PredictedPath

# Below this length a direction vector is treated as degenerate (no usable
# direction) rather than normalised into numerical noise.
_MIN_DIRECTION_NORM = 1e-6


def _min_separation(separation: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    """Smallest gap along a sampled separation vector, refined between samples.

    Taking the smallest *sampled* value alone is not enough: a fast threat
    covers metres between samples, so it can pass clean through the drone
    without any single sample looking close. At 0.1s spacing a 40 m/s sphere
    jumps 4m per sample and would be missed entirely.

    So each consecutive pair is treated as a straight segment and minimised
    analytically -- for separation going from p to q, |p + s(q - p)| is
    smallest at s = -p.(q-p) / |q-p|^2, clamped to the segment. That gives
    sub-sample accuracy without paying for a denser horizon.
    """
    if len(times) < 2:
        distance = float(np.linalg.norm(separation[0]))
        return distance, float(times[0])

    start = separation[:-1]  # (N-1, 3)
    delta = separation[1:] - start
    delta_sq = np.einsum("ij,ij->i", delta, delta)

    # Where delta is ~zero the bodies are not moving relative to each other,
    # so the segment minimum is just its start point (s = 0).
    safe_delta_sq = np.where(delta_sq > 1e-18, delta_sq, 1.0)
    s = -np.einsum("ij,ij->i", start, delta) / safe_delta_sq
    s = np.clip(np.where(delta_sq > 1e-18, s, 0.0), 0.0, 1.0)

    closest = start + s[:, None] * delta
    distances = np.linalg.norm(closest, axis=1)
    nearest = int(distances.argmin())

    segment_times = times[:-1] + s * (times[1:] - times[:-1])
    return float(distances[nearest]), float(segment_times[nearest])


def min_separation_batch(separations: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Same segment-refined minimum as _min_separation, for many pairs at once.

    `separations` is (C, T, 3) -- C candidate trajectories, each sampled at
    the same T times -- and the result is (C,) closest approaches. The planner
    scores ~100 candidates against every threat on each replan, and doing that
    one numpy call at a time is dominated by per-call overhead rather than by
    the arithmetic. Batching turns hundreds of tiny calls into a handful of
    large ones.
    """
    if separations.shape[1] < 2:
        return np.linalg.norm(separations[:, 0, :], axis=1)

    start = separations[:, :-1, :]  # (C, T-1, 3)
    delta = separations[:, 1:, :] - start
    delta_sq = np.einsum("ctj,ctj->ct", delta, delta)

    # Where delta is ~zero the bodies are not moving relative to each other,
    # so the segment minimum is just its start point (s = 0).
    moving = delta_sq > 1e-18
    safe = np.where(moving, delta_sq, 1.0)
    s = -np.einsum("ctj,ctj->ct", start, delta) / safe
    s = np.clip(np.where(moving, s, 0.0), 0.0, 1.0)

    closest = start + s[..., None] * delta
    return np.linalg.norm(closest, axis=2).min(axis=1)


def closest_approach_to_point(path: PredictedPath, point: np.ndarray) -> tuple[float, float]:
    """Nearest the threat gets to a fixed location, as (distance, time).

    Treats the drone as stationary, so this answers "how close does it come
    to where I am standing right now". Use it to judge present danger and to
    derive an escape direction -- not to score a candidate the drone has yet
    to fly to, which needs closest_approach_between.
    """
    separation = path.positions - np.asarray(point, dtype=float)
    return _min_separation(separation, path.times)


def closest_approach_between(
    positions_a: np.ndarray,
    positions_b: np.ndarray,
    times: np.ndarray,
) -> tuple[float, float]:
    """Nearest two moving bodies get to each other, as (distance, time).

    Both arrays are (N, 3) sampled at the same `times`, so row i of each is
    the same moment. That shared sampling is the whole point: it compares
    where each body actually is at each instant, which catches a drone that
    would fly *through* a threat on its way to an otherwise-safe point.
    """
    return _min_separation(np.asarray(positions_a) - np.asarray(positions_b), times)


def escape_direction(path: PredictedPath, point: np.ndarray) -> np.ndarray:
    """Unit vector pointing the cheapest way clear of a threat's path.

    Taken as "directly away from the point of closest approach", which is
    perpendicular to the threat's track and therefore the minimum-displacement
    escape -- any other direction needs more travel for the same clearance.
    That is what serves the Kinematic Efficiency KPI.
    """
    point = np.asarray(point, dtype=float)
    distances = np.linalg.norm(path.positions - point, axis=1)
    nearest = int(distances.argmin())

    away = point - path.positions[nearest]
    norm = float(np.linalg.norm(away))
    if norm >= _MIN_DIRECTION_NORM:
        return away / norm

    # Dead-on threat: its closest point is the drone itself, so "away" is a
    # zero vector -- degenerate exactly when the danger is greatest. Fall back
    # to a direction perpendicular to the threat's travel, preferring
    # horizontal (climbing is slow, descending risks the floor).
    return _horizontal_perpendicular(path)


def _horizontal_perpendicular(path: PredictedPath) -> np.ndarray:
    """A horizontal unit vector at right angles to the path's direction."""
    travel = path.positions[-1] - path.positions[0]
    horizontal = np.array([travel[0], travel[1], 0.0])
    norm = float(np.linalg.norm(horizontal))
    if norm < _MIN_DIRECTION_NORM:
        # Threat falling straight down: any horizontal direction works.
        return np.array([1.0, 0.0, 0.0])
    # Rotate 90 degrees in the xy plane: (x, y) -> (-y, x).
    return np.array([-horizontal[1], horizontal[0], 0.0]) / norm
