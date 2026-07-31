from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.state import ThreatState


@dataclass(frozen=True)
class PredictedPath:
    """Where one threat is expected to be over the next `times[-1]` seconds.

    `times[i]` is seconds from now, `positions[i]` is the matching predicted
    point -- together they are the "spatiotemporal map" the planner consumes.
    """

    times: np.ndarray  # shape (N,)
    positions: np.ndarray  # shape (N, 3)


class ObjectTracker:
    """Projects threat trajectories forward using Newtonian kinematics.

    Threats are unpowered once launched, so their future is fully determined
    by the constant-acceleration equation

        p(t) = p0 + v0 * t + 0.5 * g * t^2

    with gravity the only force acting (no drag modelled). That makes
    prediction exact rather than statistical -- there is nothing to estimate,
    which is why this reads qpos/qvel directly ("idealized radar") instead of
    running a filter over noisy measurements.

    This class only predicts. Deciding whether a predicted path is dangerous,
    and what to do about it, belongs to the planner.
    """

    def __init__(self, horizon_seconds: float = 3.0, samples: int = 30, gravity: float = 9.81):
        self.horizon_seconds = horizon_seconds
        self.samples = samples
        self.gravity = gravity
        # Sample times are fixed, so compute them once rather than per call.
        self._times = np.linspace(0.0, horizon_seconds, samples)

    def predict_path(self, threat: ThreatState) -> PredictedPath:
        """Project one threat over the horizon."""
        times = self._times[:, np.newaxis]  # (N, 1) so it broadcasts against (3,)
        acceleration = np.array([0.0, 0.0, -self.gravity])
        positions = (
            threat.position
            + threat.velocity * times
            + 0.5 * acceleration * times**2
        )
        return PredictedPath(times=self._times, positions=positions)

    def predict_all(self, threats: dict[int, ThreatState]) -> dict[int, PredictedPath]:
        """Project every active threat, keyed by its pool index."""
        return {index: self.predict_path(threat) for index, threat in threats.items()}
