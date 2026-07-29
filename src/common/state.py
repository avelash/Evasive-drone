from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DroneState:
    """Position and velocity of the drone's free joint, decoupled from mujoco."""

    position: np.ndarray
    velocity: np.ndarray

    @classmethod
    def from_mujoco(cls, data) -> "DroneState":
        return cls(
            position=np.array(data.qpos[0:3], dtype=float),
            velocity=np.array(data.qvel[0:3], dtype=float),
        )
