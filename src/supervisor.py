"""Fault isolation between the flight controller and everything above it.

The control loop has a hard obligation: every physics step, the motors get a
valid command. Nothing in the think stage -- tracking, planning, the scenario
-- is allowed to break that. A drone that falls out of the sky because a
planner raised on a degenerate input has failed worse than one that simply
stopped dodging.

So the layers are ranked by how much they can be trusted:

    controller  always runs, and its output is checked before use
    planner     may raise, may be slow, may return nonsense -> isolated
    hover       the floor: cancel gravity and hold still, needs nothing

Each stage degrades to the one below it rather than propagating a failure up.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from common.state import DroneState
from pid.mixer import RotorCommand


@dataclass
class SupervisorHealth:
    """What went wrong, so a run can be reported honestly rather than silently."""

    steps: int = 0
    planner_errors: int = 0
    planner_overruns: int = 0
    controller_errors: int = 0
    invalid_states: int = 0
    invalid_commands: int = 0
    worst_plan_seconds: float = 0.0  # CPU time, so machine load does not skew it
    last_error: str = ""

    @property
    def degraded_steps(self) -> int:
        return (
            self.planner_errors
            + self.controller_errors
            + self.invalid_states
            + self.invalid_commands
        )

    @property
    def clean(self) -> bool:
        return self.degraded_steps == 0

    def summary(self) -> str:
        if self.clean and not self.planner_overruns:
            return f"no faults in {self.steps} steps"
        return (
            f"{self.degraded_steps} degraded of {self.steps} steps "
            f"(planner errors {self.planner_errors}, overruns {self.planner_overruns}, "
            f"controller errors {self.controller_errors}, "
            f"bad states {self.invalid_states}, bad commands {self.invalid_commands})"
        )


@dataclass(frozen=True)
class SupervisorConfig:
    # Planning is allowed to take longer than one physics step -- a full
    # replan legitimately does -- but a gross overrun means the plan in hand
    # is stale, and reusing the last one beats blocking the loop.
    plan_budget_seconds: float = 0.010
    ctrl_min: float = 0.0
    ctrl_max: float = 10.0


class FlightSupervisor:
    """Runs one think-act step and guarantees a usable motor command."""

    def __init__(
        self,
        controller,
        planner,
        tracker,
        home: np.ndarray,
        drone_mass: float,
        gravity: float = 9.81,
        config: SupervisorConfig | None = None,
    ):
        self.controller = controller
        self.planner = planner
        self.tracker = tracker
        self.home = np.asarray(home, dtype=float)
        self.config = config or SupervisorConfig()
        self.health = SupervisorHealth()
        # The last resort: split the drone's own weight across four rotors.
        # Computed once, depends on nothing, cannot fail.
        self._hover_per_rotor = float(
            np.clip(drone_mass * gravity / 4.0, self.config.ctrl_min, self.config.ctrl_max)
        )

    @property
    def hover_command(self) -> RotorCommand:
        """Cancel gravity, hold still. Valid regardless of any other state."""
        v = self._hover_per_rotor
        return RotorCommand(fr=v, bl=v, fl=v, br=v)

    def step(self, state: DroneState, threats: dict, dt: float, evade: bool = True) -> RotorCommand:
        """One think-act cycle that never raises and never returns nonsense."""
        self.health.steps += 1

        if not self._state_is_sane(state):
            # Garbage in: the controller's own maths would only spread it.
            self.health.invalid_states += 1
            return self.hover_command

        if evade:
            target = self._plan_target(state, threats)
            try:
                self.controller.set_target(target)
            except Exception as exc:  # noqa: BLE001 - deliberately broad
                self._record("controller", exc)

        try:
            command = self.controller.compute(state, dt=dt)
        except Exception as exc:  # noqa: BLE001 - deliberately broad
            self._record("controller", exc)
            self.health.controller_errors += 1
            return self.hover_command

        return self._sanitise(command)

    def _plan_target(self, state: DroneState, threats: dict) -> np.ndarray:
        """Where to fly. Falls back to home if planning cannot be trusted."""
        try:
            # CPU time, not wall-clock. Wall-clock cannot tell "the planner is
            # slow" from "the machine is busy": with the viewer attached, the
            # renderer preempts this thread and a 2ms plan can measure 170ms.
            # thread_time counts only work actually done here, so the budget
            # means the same thing on a loaded laptop as on an idle one.
            started = time.thread_time()
            paths = self.tracker.predict_all(threats)
            plan = self.planner.plan(state, paths, self.home)
            elapsed = time.thread_time() - started
        except Exception as exc:  # noqa: BLE001 - deliberately broad
            # Losing evasion is survivable; losing flight is not. Hold station
            # and let the next step try again.
            self._record("planner", exc)
            self.health.planner_errors += 1
            return self.home

        self.health.worst_plan_seconds = max(self.health.worst_plan_seconds, elapsed)
        if elapsed > self.config.plan_budget_seconds:
            self.health.planner_overruns += 1

        if plan is None:
            return self.home
        target = np.asarray(plan.target, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            self.health.planner_errors += 1
            return self.home
        return target

    @staticmethod
    def _state_is_sane(state: DroneState) -> bool:
        try:
            return bool(
                np.all(np.isfinite(state.position))
                and np.all(np.isfinite(state.velocity))
                and np.isfinite(state.roll)
                and np.isfinite(state.pitch)
                and np.isfinite(state.yaw)
            )
        except Exception:  # noqa: BLE001 - a malformed state must not raise here
            return False

    def _sanitise(self, command: RotorCommand) -> RotorCommand:
        """Clamp to what the motors accept; replace anything non-finite."""
        try:
            values = np.asarray(command.as_array(), dtype=float)
        except Exception as exc:  # noqa: BLE001 - deliberately broad
            self._record("command", exc)
            self.health.invalid_commands += 1
            return self.hover_command

        if values.shape != (4,) or not np.all(np.isfinite(values)):
            self.health.invalid_commands += 1
            return self.hover_command

        clipped = np.clip(values, self.config.ctrl_min, self.config.ctrl_max)
        if np.array_equal(clipped, values):
            return command
        fr, bl, fl, br = (float(v) for v in clipped)
        return RotorCommand(fr=fr, bl=bl, fl=fl, br=br)

    def _record(self, where: str, exc: Exception) -> None:
        self.health.last_error = f"{where}: {type(exc).__name__}: {exc}"
