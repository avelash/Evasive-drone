from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from common.state import DroneState
from pid.gains import PIDController, PIDGains
from pid.mixer import QuadXMixer, RotorCommand


@dataclass(frozen=True)
class HoverControllerConfig:
    target: np.ndarray
    drone_mass: float
    gravity: float = 9.81
    z_gains: PIDGains = field(default_factory=lambda: PIDGains(kp=8.0, kd=4.0))


class HoverController:
    """Holds the drone at config.target using altitude-only PID (no attitude control yet)."""

    def __init__(self, config: HoverControllerConfig, mixer: QuadXMixer | None = None):
        self.config = config
        self.mixer = mixer or QuadXMixer()
        self._z_pid = PIDController(config.z_gains)
        self._hover_thrust_total = config.drone_mass * config.gravity

    def reset(self) -> None:
        self._z_pid.reset()

    def compute(self, state: DroneState, dt: float) -> RotorCommand:
        z_error = self.config.target[2] - state.position[2]
        z_error_rate = -state.velocity[2]
        z_correction = self._z_pid.update(z_error, z_error_rate, dt)
        thrust_total = self._hover_thrust_total + self.config.drone_mass * z_correction
        return self.mixer.mix(thrust_total)
