import numpy as np
import pytest

from common.state import DroneState
from pid.mixer import RotorCommand
from supervisor import FlightSupervisor, SupervisorConfig

HOME = np.array([0.0, 0.0, 3.0])
MASS = 0.4


class FakeController:
    """Stands in for the hover controller; can be told to misbehave."""

    def __init__(self, output=None, raise_on_compute=False, raise_on_target=False):
        self.output = output if output is not None else RotorCommand(1.0, 1.0, 1.0, 1.0)
        self.raise_on_compute = raise_on_compute
        self.raise_on_target = raise_on_target
        self.targets = []

    def set_target(self, target):
        if self.raise_on_target:
            raise RuntimeError("boom in set_target")
        self.targets.append(np.asarray(target, dtype=float))

    def compute(self, state, dt):
        if self.raise_on_compute:
            raise RuntimeError("boom in compute")
        return self.output


class FakePlanner:
    def __init__(self, plan=None, raises=False, burn_seconds=0.0):
        self.plan_result = plan
        self.raises = raises
        self.burn_seconds = burn_seconds

    def plan(self, state, paths, home):
        if self.raises:
            raise ValueError("boom in plan")
        if self.burn_seconds:
            # Actually consume CPU rather than sleeping: the supervisor
            # measures thread time, so a sleeping planner is correctly not
            # counted as expensive.
            import time

            deadline = time.thread_time() + self.burn_seconds
            while time.thread_time() < deadline:
                pass
        return self.plan_result


class FakeTracker:
    def __init__(self, raises=False):
        self.raises = raises

    def predict_all(self, threats):
        if self.raises:
            raise KeyError("boom in tracker")
        return {}


class FakePlan:
    def __init__(self, target):
        self.target = target


def build(controller=None, planner=None, tracker=None, config=None):
    return FlightSupervisor(
        controller=controller or FakeController(),
        planner=planner or FakePlanner(),
        tracker=tracker or FakeTracker(),
        home=HOME,
        drone_mass=MASS,
        config=config,
    )


def hovering() -> DroneState:
    return DroneState(position=HOME.copy(), velocity=np.zeros(3))


def test_hover_command_cancels_gravity():
    sup = build()
    expected = MASS * 9.81 / 4.0
    assert sup.hover_command.fr == pytest.approx(expected)
    assert sum(sup.hover_command.as_array()) == pytest.approx(MASS * 9.81)


def test_normal_step_passes_the_controller_output_through():
    controller = FakeController(output=RotorCommand(1.0, 2.0, 3.0, 4.0))
    sup = build(controller=controller)

    command = sup.step(hovering(), {}, dt=0.002)

    assert command.as_array().tolist() == [1.0, 2.0, 3.0, 4.0]
    assert sup.health.clean


def test_planner_exception_falls_back_to_home_and_keeps_flying():
    """Losing evasion is survivable; losing flight is not."""
    controller = FakeController()
    sup = build(controller=controller, planner=FakePlanner(raises=True))

    command = sup.step(hovering(), {}, dt=0.002)

    assert command is not None
    assert np.allclose(controller.targets[-1], HOME)
    assert sup.health.planner_errors == 1
    assert "ValueError" in sup.health.last_error


def test_tracker_exception_is_also_isolated():
    controller = FakeController()
    sup = build(controller=controller, tracker=FakeTracker(raises=True))

    sup.step(hovering(), {}, dt=0.002)

    assert np.allclose(controller.targets[-1], HOME)
    assert sup.health.planner_errors == 1


def test_controller_exception_degrades_to_hover():
    sup = build(controller=FakeController(raise_on_compute=True))

    command = sup.step(hovering(), {}, dt=0.002)

    assert command.as_array().tolist() == sup.hover_command.as_array().tolist()
    assert sup.health.controller_errors == 1


def test_non_finite_state_never_reaches_the_controller():
    controller = FakeController()
    sup = build(controller=controller)
    broken = DroneState(position=np.array([np.nan, 0.0, 3.0]), velocity=np.zeros(3))

    command = sup.step(broken, {}, dt=0.002)

    assert command.as_array().tolist() == sup.hover_command.as_array().tolist()
    assert sup.health.invalid_states == 1
    assert controller.targets == []  # never asked to fly at garbage


def test_non_finite_command_is_replaced_by_hover():
    sup = build(controller=FakeController(output=RotorCommand(np.nan, 1.0, 1.0, 1.0)))

    command = sup.step(hovering(), {}, dt=0.002)

    assert command.as_array().tolist() == sup.hover_command.as_array().tolist()
    assert sup.health.invalid_commands == 1


def test_out_of_range_command_is_clamped_not_discarded():
    sup = build(controller=FakeController(output=RotorCommand(-5.0, 99.0, 1.0, 1.0)))

    command = sup.step(hovering(), {}, dt=0.002)

    assert command.as_array().tolist() == [0.0, 10.0, 1.0, 1.0]


def test_plan_with_a_broken_target_is_rejected():
    planner = FakePlanner(plan=FakePlan(np.array([np.inf, 0.0, 3.0])))
    controller = FakeController()
    sup = build(controller=controller, planner=planner)

    sup.step(hovering(), {}, dt=0.002)

    assert np.allclose(controller.targets[-1], HOME)
    assert sup.health.planner_errors == 1


def test_a_good_plan_is_followed():
    target = np.array([1.0, 2.0, 3.0])
    controller = FakeController()
    sup = build(controller=controller, planner=FakePlanner(plan=FakePlan(target)))

    sup.step(hovering(), {}, dt=0.002)

    assert np.allclose(controller.targets[-1], target)
    assert sup.health.clean


def test_slow_planning_is_counted_but_not_fatal():
    planner = FakePlanner(burn_seconds=0.02)
    sup = build(planner=planner, config=SupervisorConfig(plan_budget_seconds=0.001))

    sup.step(hovering(), {}, dt=0.002)

    assert sup.health.planner_overruns == 1
    assert sup.health.worst_plan_seconds > 0.001
    assert sup.health.controller_errors == 0  # the loop carried on


def test_a_blocked_planner_is_not_mistaken_for_a_slow_one():
    """Waiting is not computing.

    The budget is about work done, not wall-clock elapsed. Measuring wall time
    would flag the planner as over budget whenever the machine was busy --
    which is exactly what a renderer sharing the CPU looks like.
    """
    import time

    class BlockingPlanner:
        def plan(self, state, paths, home):
            time.sleep(0.02)  # blocked, but consuming no CPU
            return None

    sup = build(planner=BlockingPlanner(),
                config=SupervisorConfig(plan_budget_seconds=0.001))

    sup.step(hovering(), {}, dt=0.002)

    assert sup.health.planner_overruns == 0


def test_evade_false_skips_planning_entirely():
    controller = FakeController()
    sup = build(controller=controller, planner=FakePlanner(raises=True))

    command = sup.step(hovering(), {}, dt=0.002, evade=False)

    assert command is not None
    assert controller.targets == []
    assert sup.health.planner_errors == 0  # never consulted


def test_health_summary_reports_faults():
    sup = build(controller=FakeController(raise_on_compute=True))
    for _ in range(3):
        sup.step(hovering(), {}, dt=0.002)

    assert not sup.health.clean
    assert sup.health.degraded_steps == 3
    assert "3 degraded of 3 steps" in sup.health.summary()
