import math

import mujoco
import numpy as np

from common.state import _quat_to_roll_pitch


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([roll, pitch, yaw]), "xyz")
    return quat


def test_level_orientation_is_zero():
    roll, pitch = _quat_to_roll_pitch(np.array([1.0, 0.0, 0.0, 0.0]))
    assert math.isclose(roll, 0.0, abs_tol=1e-9)
    assert math.isclose(pitch, 0.0, abs_tol=1e-9)


def test_pure_roll_is_recovered():
    quat = _quat_from_euler(math.radians(15), 0.0, 0.0)
    roll, pitch = _quat_to_roll_pitch(quat)
    assert math.isclose(roll, math.radians(15), abs_tol=1e-9)
    assert math.isclose(pitch, 0.0, abs_tol=1e-9)


def test_pure_pitch_is_recovered():
    quat = _quat_from_euler(0.0, math.radians(15), 0.0)
    roll, pitch = _quat_to_roll_pitch(quat)
    assert math.isclose(roll, 0.0, abs_tol=1e-9)
    assert math.isclose(pitch, math.radians(15), abs_tol=1e-9)
