"""How fast the drone can actually get somewhere.

The planner needs this to avoid committing to dodges that arrive after the
threat does. The drone cannot teleport: it must first tilt (producing no
lateral motion at all) before any sideways force exists.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Calibrated by commanding a lateral step from hover and timing the result:
#
#     0.25m -> 0.374s    1.00m -> 0.664s
#     0.50m -> 0.498s    1.50m -> 0.792s
#     0.75m -> 0.588s
#
# Fitting d = 0.5 * a * (t - dead_time)^2 reproduces all five within 4ms.
# The fitted acceleration lands just under g*tan(35 deg) = 6.87 m/s^2, the
# theoretical maximum at the controller's tilt limit -- the sanity check
# that this is a physical model and not a curve pulled from nowhere.
#
# IMPORTANT: these numbers describe the *controller as tuned*, so they must
# be re-measured whenever HoverControllerConfig's xy_gains, attitude_gains or
# max_tilt_rad change. A stale model here makes the planner mis-predict how
# far the drone can get, and it will commit to dodges it cannot finish.
DEFAULT_DEAD_TIME = 0.084
DEFAULT_LATERAL_ACCEL = 5.95


@dataclass(frozen=True)
class DroneAgility:
    """Motion model used to predict the drone's own near-future path."""

    dead_time: float = DEFAULT_DEAD_TIME
    lateral_accel: float = DEFAULT_LATERAL_ACCEL

    def time_to_travel(self, distance: float) -> float:
        """Seconds to cover `distance` from a standstill."""
        if distance <= 0.0:
            return 0.0
        return self.dead_time + math.sqrt(2.0 * distance / self.lateral_accel)

    def reachable_distance(self, time: float) -> float:
        """How far the drone can get in `time` seconds from a standstill."""
        moving_time = time - self.dead_time
        if moving_time <= 0.0:
            return 0.0
        return 0.5 * self.lateral_accel * moving_time**2

    def predict_path(
        self,
        start: np.ndarray,
        target: np.ndarray,
        times: np.ndarray,
    ) -> np.ndarray:
        """Predicted drone positions at `times`, heading from start to target.

        Accelerates along the straight line to the target, then holds there.
        Deliberately ignores the drone's current velocity: it is a
        conservative approximation that is right when starting from hover
        (the common case) and errs toward under-estimating agility, so the
        planner will not over-promise a dodge it cannot deliver.

        Returns an (N, 3) array aligned with `times`, ready to compare
        against a threat's PredictedPath.positions.
        """
        start = np.asarray(start, dtype=float)
        target = np.asarray(target, dtype=float)
        offset = target - start
        total_distance = float(np.linalg.norm(offset))
        if total_distance < 1e-9:
            return np.repeat(start[np.newaxis, :], len(times), axis=0)

        direction = offset / total_distance
        travelled = np.array([
            min(self.reachable_distance(float(t)), total_distance) for t in times
        ])
        return start + travelled[:, np.newaxis] * direction
