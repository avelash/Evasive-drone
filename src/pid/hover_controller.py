from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.state import DroneState
from pid.gains import PIDController, PIDGains
from pid.mixer import QuadXMixer, RotorCommand


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


@dataclass(frozen=True)
class HoverControllerConfig:
    target: np.ndarray
    drone_mass: float
    gravity: float = 9.81
    z_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=8.0, kd=4.0))
    xy_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=2.0, kd=1.5))
    attitude_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=6.0, kd=1.0))
    max_tilt_rad: float = 0.26  # ~15 degrees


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

    def compute(self, state: DroneState, dt: float) -> RotorCommand:
        z_error = self.target[2] - state.position[2]
        z_error_rate = -state.velocity[2]
        z_correction = self._z_pid.update(z_error, z_error_rate, dt)
        thrust_total = self._hover_thrust_total + self.config.drone_mass * z_correction

        # Outer loop: position error -> desired tilt angle (accel ~= g * angle for small angles).
        x_error = self.target[0] - state.position[0]
        x_error_rate = -state.velocity[0]
        desired_accel_x = self._x_pid.update(x_error, x_error_rate, dt)
        desired_pitch = _clamp(desired_accel_x / self.config.gravity, self.config.max_tilt_rad)

        y_error = self.target[1] - state.position[1]
        y_error_rate = -state.velocity[1]
        desired_accel_y = self._y_pid.update(y_error, y_error_rate, dt)
        desired_roll = _clamp(-desired_accel_y / self.config.gravity, self.config.max_tilt_rad)

        # Inner loop: tilt error -> roll/pitch torque command.
        roll_error = desired_roll - state.roll
        roll_error_rate = -state.roll_rate
        roll_cmd = self._roll_pid.update(roll_error, roll_error_rate, dt)

        pitch_error = desired_pitch - state.pitch
        pitch_error_rate = -state.pitch_rate
        pitch_cmd = self._pitch_pid.update(pitch_error, pitch_error_rate, dt)

        return self.mixer.mix(thrust_total, roll_cmd, pitch_cmd)
