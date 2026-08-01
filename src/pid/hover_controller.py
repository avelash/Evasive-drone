from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from common.state import DroneState
from pid.gains import PIDController, PIDGains
from pid.mixer import QuadXMixer, RotorCommand


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


def _accel_to_tilt(accel: float, gravity: float) -> float:
    """Tilt angle that produces `accel` sideways while still holding altitude."""
    return math.atan(accel / gravity)


def _wrap_angle(angle: float) -> float:
    """Fold an angle into [-pi, pi].

    Yaw is circular: going from +179 to -179 degrees is a 2 degree turn, not
    a 358 degree one. Without this the controller would spin the long way
    round whenever the heading crossed the +/-180 boundary.
    """
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


@dataclass(frozen=True)
class HoverControllerConfig:
    target: np.ndarray
    drone_mass: float
    gravity: float = 9.81
    z_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=8.0, kd=4.0))
    xy_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=8.0, kd=3.5))
    attitude_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=20.0, kd=1.0))
    yaw_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=4.0, kd=2.0))
    # ~55 degrees. Far outside "small angle" territory, which is why the
    # accel->tilt conversion below uses exact arctan rather than the usual
    # linear approximation. Nowhere near a motor limit: even this tilt needs
    # only ~1.7 of the 10 available thrust per rotor to hold altitude.
    max_tilt_rad: float = 0.96
    target_yaw: float = 0.0  # hold a fixed heading; nothing steers it yet


class HoverController:
    """Holds the drone at self.target (x, y, z) via a cascaded PID:

    outer loop (position -> desired tilt) feeds an inner loop
    (tilt -> roll/pitch torque), on top of the existing altitude PID.
    """

    def __init__(self, config: HoverControllerConfig, mixer: QuadXMixer | None = None):
        self.config = config
        # config is frozen, so the live target lives here and can be retargeted mid-flight.
        self.target = np.array(config.target, dtype=float)
        self.mixer = mixer or QuadXMixer()
        self._z_pid = PIDController(config.z_gains)
        self._x_pid = PIDController(config.xy_gains)
        self._y_pid = PIDController(config.xy_gains)
        self._roll_pid = PIDController(config.attitude_gains)
        self._pitch_pid = PIDController(config.attitude_gains)
        self._yaw_pid = PIDController(config.yaw_gains)
        self._hover_thrust_total = config.drone_mass * config.gravity

    def set_target(self, target: np.ndarray) -> None:
        self.target = np.array(target, dtype=float)

    def at_target(self, state: DroneState, tolerance: float) -> bool:
        return bool(np.linalg.norm(self.target - state.position) <= tolerance)

    def reset(self) -> None:
        self._z_pid.reset()
        self._x_pid.reset()
        self._y_pid.reset()
        self._roll_pid.reset()
        self._pitch_pid.reset()
        self._yaw_pid.reset()

    def compute(self, state: DroneState, dt: float) -> RotorCommand:
        z_error = self.target[2] - state.position[2]
        z_error_rate = -state.velocity[2]
        z_correction = self._z_pid.update(z_error, z_error_rate, dt)
        thrust_total = self._hover_thrust_total + self.config.drone_mass * z_correction

        # Outer loop: position error -> desired tilt angle.
        #
        # A tilted rotor splits its thrust into g upward and g*tan(theta)
        # sideways, so the exact inverse is theta = arctan(a / g). The usual
        # textbook shortcut theta = a / g only holds for small angles: at this
        # controller's 55 degree limit it under-commands by a third, which
        # would quietly throw away most of the tilt authority the drone has.
        x_error = self.target[0] - state.position[0]
        x_error_rate = -state.velocity[0]
        desired_accel_x = self._x_pid.update(x_error, x_error_rate, dt)
        desired_pitch = _clamp(_accel_to_tilt(desired_accel_x, self.config.gravity),
                               self.config.max_tilt_rad)

        y_error = self.target[1] - state.position[1]
        y_error_rate = -state.velocity[1]
        desired_accel_y = self._y_pid.update(y_error, y_error_rate, dt)
        desired_roll = _clamp(-_accel_to_tilt(desired_accel_y, self.config.gravity),
                              self.config.max_tilt_rad)

        # Inner loop: tilt error -> roll/pitch torque command.
        roll_error = desired_roll - state.roll
        roll_error_rate = -state.roll_rate
        roll_cmd = self._roll_pid.update(roll_error, roll_error_rate, dt)

        pitch_error = desired_pitch - state.pitch
        pitch_error_rate = -state.pitch_rate
        pitch_cmd = self._pitch_pid.update(pitch_error, pitch_error_rate, dt)

        # Yaw holds a fixed heading. Without this an impact spins the drone
        # indefinitely (nothing damps it), and because roll/pitch are measured
        # against world axes while the mixer torques the body frame, a spinning
        # drone steers in the wrong direction and never recovers.
        yaw_error = _wrap_angle(self.config.target_yaw - state.yaw)
        yaw_error_rate = -state.yaw_rate
        yaw_cmd = self._yaw_pid.update(yaw_error, yaw_error_rate, dt)

        return self.mixer.mix(thrust_total, roll_cmd, pitch_cmd, yaw_cmd)
