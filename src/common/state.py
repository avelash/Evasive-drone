from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


def _quat_to_roll_pitch(quat: np.ndarray) -> tuple[float, float]:
    """Roll (rotation about x) and pitch (rotation about y), in radians.

    Converts via mujoco's own quat->rotation-matrix (avoids hand-rolled
    quaternion trig), then reads roll/pitch off the matrix with the
    standard formula. Only valid away from the pitch = +/-90 degree
    singularity, which this project never approaches (tilt is clamped
    to a small angle).
    """
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    roll = math.atan2(mat[7], mat[8])
    pitch = math.atan2(-mat[6], math.sqrt(mat[7] ** 2 + mat[8] ** 2))
    return roll, pitch


@dataclass(frozen=True)
class DroneState:
    """Position, velocity, and tilt (roll/pitch) of the drone's free joint, decoupled from mujoco."""

    position: np.ndarray
    velocity: np.ndarray
    roll: float = 0.0
    pitch: float = 0.0
    roll_rate: float = 0.0
    pitch_rate: float = 0.0

    @classmethod
    def from_mujoco(cls, data) -> "DroneState":
        roll, pitch = _quat_to_roll_pitch(data.qpos[3:7])
        return cls(
            position=np.array(data.qpos[0:3], dtype=float),
            velocity=np.array(data.qvel[0:3], dtype=float),
            roll=roll,
            pitch=pitch,
            roll_rate=float(data.qvel[3]),
            pitch_rate=float(data.qvel[4]),
        )
