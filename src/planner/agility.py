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
#     0.25m -> 0.290s    1.00m -> 0.520s
#     0.50m -> 0.386s    1.50m -> 0.636s
#     0.75m -> 0.458s
#
# Fitting d = 0.5 * a * (t - dead_time)^2 reproduces all five within 13ms.
# The fitted acceleration lands under g*tan(55 deg) = 14.01 m/s^2, the
# theoretical maximum at the controller's tilt limit -- the sanity check
# that this is a physical model and not a curve pulled from nowhere.
#
# IMPORTANT: these numbers describe the *controller as tuned*, so they must
# be re-measured whenever HoverControllerConfig's xy_gains, attitude_gains or
# max_tilt_rad change. A stale model here makes the planner mis-predict how
# far the drone can get, and it will commit to dodges it cannot finish.
DEFAULT_DEAD_TIME = 0.060
DEFAULT_LATERAL_ACCEL = 9.45

# The position loop is proportional, so how fast the drone moves depends on
# how far away you aim, not just on how far you actually want to go. Measured
# displacement 0.375s after commanding a step:
#
#     aim 0.6m -> 0.181m      aim 2.0m -> 0.445m
#     aim 1.0m -> 0.280m      aim 3.0m -> 0.473m
#
# A model that ignored this would tell the planner a cheap 0.6m dodge is as
# quick as a big one, and it would pick the cheap option and get hit. So
# predict_path replays the actual control law instead of assuming the drone
# charges at full acceleration regardless of target.
#
# These must mirror HoverControllerConfig.xy_gains.
DEFAULT_KP = 8.0
DEFAULT_KD = 3.5


@dataclass(frozen=True)
class DroneAgility:
    """Motion model used to predict the drone's own near-future path."""

    dead_time: float = DEFAULT_DEAD_TIME
    lateral_accel: float = DEFAULT_LATERAL_ACCEL
    kp: float = DEFAULT_KP
    kd: float = DEFAULT_KD

    def time_to_travel(self, distance: float) -> float:
        """Best-case seconds to cover `distance`, aiming far enough to saturate.

        This is the drone's ceiling, not what it does on a short hop: aiming
        only `distance` away makes the proportional loop ease off long before
        arriving. Use predict_path for what actually happens.
        """
        if distance <= 0.0:
            return 0.0
        return self.dead_time + math.sqrt(2.0 * distance / self.lateral_accel)

    def reachable_distance(self, time: float) -> float:
        """Best-case distance covered in `time`, aiming far enough to saturate."""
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

        Replays the controller's own law rather than assuming a flat-out
        charge: acceleration is kp * remaining - kd * speed, capped at what
        the tilt limit allows. That is what makes a modest 0.6m dodge come
        out slower than a big one, so the planner can tell the difference and
        aim further when it is short of time.

        Deliberately starts from rest, ignoring the drone's current velocity:
        right when starting from hover (the common case) and otherwise errs
        toward under-estimating agility, so the planner will not over-promise
        a dodge it cannot deliver.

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
        travelled = self._travel_profile(total_distance, np.asarray(times, dtype=float))
        return start + travelled[:, np.newaxis] * direction

    def _travel_profile(self, distance: float, times: np.ndarray) -> np.ndarray:
        """Distance along the straight line to the target at each of `times`.

        Closed form rather than a stepped simulation, because the planner
        evaluates this for every candidate on every replan and a loop here
        blows the per-step timing budget.

        Two regimes, and the drone is limited by whichever bites first:

        * early on it is acceleration-limited -- the tilt limit caps how hard
          it can push, giving the familiar 0.5*a*t^2 ramp;
        * later it is command-limited -- the proportional loop eases off as
          the gap closes, which is the standard second-order step response.

        The loop is under-damped (zeta ~ 0.62), so that second term also
        reproduces the real overshoot instead of stopping dead on target.
        """
        moving = np.maximum(np.asarray(times, dtype=float) - self.dead_time, 0.0)

        omega = math.sqrt(self.kp)
        zeta = self.kd / (2.0 * omega)
        if zeta < 1.0:  # under-damped: oscillatory approach
            damped = omega * math.sqrt(1.0 - zeta**2)
            envelope = np.exp(-zeta * omega * moving)
            shape = 1.0 - envelope * (
                np.cos(damped * moving) + (zeta * omega / damped) * np.sin(damped * moving)
            )
        else:  # critically or over-damped: no overshoot
            shape = 1.0 - np.exp(-omega * moving) * (1.0 + omega * moving)
        command_limited = distance * shape

        accel_limited = 0.5 * self.lateral_accel * moving**2
        return np.minimum(command_limited, accel_limited)
