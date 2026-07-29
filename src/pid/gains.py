from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PIDGains:
    kp: float
    ki: float = 0.0
    kd: float = 0.0


class PIDController:
    """Single-axis PID. Caller supplies error and error rate directly (no internal differentiation)."""

    def __init__(self, gains: PIDGains, integral_limit: float | None = None):
        self.gains = gains
        self.integral_limit = integral_limit
        self._integral = 0.0

    def reset(self) -> None:
        self._integral = 0.0

    def update(self, error: float, error_rate: float, dt: float) -> float:
        self._integral += error * dt
        if self.integral_limit is not None:
            self._integral = max(-self.integral_limit, min(self.integral_limit, self._integral))
        return self.gains.kp * error + self.gains.ki * self._integral + self.gains.kd * error_rate
