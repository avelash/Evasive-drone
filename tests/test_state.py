import math

import mujoco
import numpy as np

from common.state import _quat_to_euler


def _quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Build a quaternion matching _quat_to_euler's convention.

    Upper-case "XYZ" means extrinsic rotations, i.e. R = Rz(yaw) Ry(pitch)
    Rx(roll) -- the standard aerospace yaw-pitch-roll order that the
    extraction formula assumes. Lower-case "xyz" is intrinsic and composes
    in the opposite order, which only agrees for single-axis rotations.
    """
    quat = np.zeros(4)
    mujoco.mju_euler2Quat(quat, np.array([roll, pitch, yaw]), "XYZ")
    return quat


def test_level_orientation_is_zero():
    roll, pitch, yaw = _quat_to_euler(np.array([1.0, 0.0, 0.0, 0.0]))
    assert math.isclose(roll, 0.0, abs_tol=1e-9)
    assert math.isclose(pitch, 0.0, abs_tol=1e-9)
    assert math.isclose(yaw, 0.0, abs_tol=1e-9)


def test_pure_roll_is_recovered():
    quat = _quat_from_euler(math.radians(15), 0.0, 0.0)
    roll, pitch, yaw = _quat_to_euler(quat)
    assert math.isclose(roll, math.radians(15), abs_tol=1e-9)
    assert math.isclose(pitch, 0.0, abs_tol=1e-9)
    assert math.isclose(yaw, 0.0, abs_tol=1e-9)


def test_pure_pitch_is_recovered():
    quat = _quat_from_euler(0.0, math.radians(15), 0.0)
    roll, pitch, yaw = _quat_to_euler(quat)
    assert math.isclose(roll, 0.0, abs_tol=1e-9)
    assert math.isclose(pitch, math.radians(15), abs_tol=1e-9)
    assert math.isclose(yaw, 0.0, abs_tol=1e-9)


def test_pure_yaw_is_recovered():
    quat = _quat_from_euler(0.0, 0.0, math.radians(40))
    roll, pitch, yaw = _quat_to_euler(quat)
    assert math.isclose(roll, 0.0, abs_tol=1e-9)
    assert math.isclose(pitch, 0.0, abs_tol=1e-9)
    assert math.isclose(yaw, math.radians(40), abs_tol=1e-9)


def test_combined_orientation_is_recovered():
    quat = _quat_from_euler(math.radians(10), math.radians(-8), math.radians(120))
    roll, pitch, yaw = _quat_to_euler(quat)
    assert math.isclose(roll, math.radians(10), abs_tol=1e-9)
    assert math.isclose(pitch, math.radians(-8), abs_tol=1e-9)
    assert math.isclose(yaw, math.radians(120), abs_tol=1e-9)
