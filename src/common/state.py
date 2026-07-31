from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np


def _quat_to_euler(quat: np.ndarray) -> tuple[float, float, float]:
    """Roll (about x), pitch (about y) and yaw (about z), in radians.

    Converts via mujoco's own quat->rotation-matrix (avoids hand-rolled
    quaternion trig), then reads the angles off the matrix with the
    standard formula. Only valid away from the pitch = +/-90 degree
    singularity, which this project never approaches (tilt is clamped
    to a small angle).
    """
    mat = np.zeros(9)
    mujoco.mju_quat2Mat(mat, quat)
    roll = math.atan2(mat[7], mat[8])
    pitch = math.atan2(-mat[6], math.sqrt(mat[7] ** 2 + mat[8] ** 2))
    yaw = math.atan2(mat[3], mat[0])
    return roll, pitch, yaw


@dataclass(frozen=True)
class ThreatState:
    """Position and velocity of one threat sphere.

    Threats are unpowered projectiles, so unlike the drone their orientation
    is irrelevant -- a sphere flying through the air is fully described by
    where it is and how fast it is going.
    """

    position: np.ndarray
    velocity: np.ndarray

    @classmethod
    def from_mujoco(cls, data, qpos_adr: int, qvel_adr: int) -> "ThreatState":
        """Read one threat out of mujoco's flat state arrays.

        Unlike the drone (always first, so its slice is hardcoded), threats
        sit at varying offsets, so the caller passes in the addresses it
        looked up from the model.
        """
        return cls(
            position=np.array(data.qpos[qpos_adr : qpos_adr + 3], dtype=float),
            velocity=np.array(data.qvel[qvel_adr : qvel_adr + 3], dtype=float),
        )


@dataclass(frozen=True)
class DroneState:
    """Position, velocity, and tilt (roll/pitch) of the drone's free joint, decoupled from mujoco."""

    position: np.ndarray
    velocity: np.ndarray
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    yaw_rate: float = 0.0

    @classmethod
    def from_mujoco(cls, data) -> "DroneState":
        roll, pitch, yaw = _quat_to_euler(data.qpos[3:7])
        return cls(
            position=np.array(data.qpos[0:3], dtype=float),
            velocity=np.array(data.qvel[0:3], dtype=float),
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            roll_rate=float(data.qvel[3]),
            pitch_rate=float(data.qvel[4]),
            yaw_rate=float(data.qvel[5]),
        )
