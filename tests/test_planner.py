import numpy as np
import pytest

from common.state import DroneState
from planner.planner import EvasionPlanner, PlannerConfig
from threats.tracker import PredictedPath

HOME = np.array([0.0, 0.0, 3.0])


def straight_path(start, velocity, duration=3.0, samples=31) -> PredictedPath:
    """Gravity-free straight line, so danger geometry stays hand-checkable."""
    times = np.linspace(0.0, duration, samples)
    positions = np.asarray(start, dtype=float) + times[:, None] * np.asarray(velocity, dtype=float)
    return PredictedPath(times=times, positions=positions)


def hovering_at_home() -> DroneState:
    return DroneState(position=HOME.copy(), velocity=np.zeros(3))


def incoming_path() -> PredictedPath:
    """Aimed straight at home and close enough to demand action now.

    Inside the planner's commit deadline, so deferral does not apply -- these
    are the tests about *how* it dodges, not *when*.
    """
    return straight_path(start=[3.0, 0.0, 3.0], velocity=[-4.0, 0.0, 0.0])


def distant_path() -> PredictedPath:
    """Aimed at home but still far enough off to wait out."""
    return straight_path(start=[10.0, 0.0, 3.0], velocity=[-4.0, 0.0, 0.0])


def test_no_threats_means_no_plan():
    planner = EvasionPlanner()
    assert planner.plan(hovering_at_home(), {}, HOME) is None


def test_decoy_passing_wide_is_ignored():
    planner = EvasionPlanner()
    # passes 5m to the side of home -- never a danger
    decoy = straight_path(start=[6.0, 5.0, 3.0], velocity=[-4.0, 0.0, 0.0])

    assert planner.plan(hovering_at_home(), {0: decoy}, HOME) is None


def test_incoming_threat_produces_a_plan_away_from_home():
    planner = EvasionPlanner()

    plan = planner.plan(hovering_at_home(), {0: incoming_path()}, HOME)

    assert plan is not None
    assert np.linalg.norm(plan.target - HOME) > 0.0


def test_plan_clears_the_threat():
    planner = EvasionPlanner()

    plan = planner.plan(hovering_at_home(), {0: incoming_path()}, HOME)

    assert plan is not None
    assert plan.safety >= PlannerConfig().safety_radius


def test_planner_prefers_the_cheapest_safe_option():
    """Given several safe escapes, the one nearest home must win.

    This is the Kinematic Efficiency / Home Stabilization KPI encoded as a
    test: dodging further than necessary is a scoring failure, not a
    stylistic one.
    """
    # commit_margin=0 so this exercises selection only, not when to commit
    planner = EvasionPlanner(
        PlannerConfig(escape_distances=(1.0, 4.0, 8.0), commit_margin=0.0)
    )

    plan = planner.plan(hovering_at_home(), {0: distant_path()}, HOME)

    assert plan is not None
    assert np.linalg.norm(plan.target - HOME) < 4.0


def test_plan_is_held_while_the_threat_set_is_unchanged():
    """Re-deciding mid-dodge would waste the drone's dead time."""
    planner = EvasionPlanner()
    paths = {0: incoming_path()}
    state = hovering_at_home()

    first = planner.plan(state, paths, HOME)
    second = planner.plan(state, paths, HOME)

    assert first is not None
    assert second is first


def test_best_effort_plan_is_also_held():
    """A plan that could not reach full clearance must still stick.

    Best-effort plans are chosen precisely because nothing scores safe, so
    testing them against the safety radius would discard them immediately and
    re-plan every step -- burning the drone's dead time and the per-step
    timing budget at the worst possible moment.
    """
    planner = EvasionPlanner()
    state = hovering_at_home()
    # close and very fast: no candidate reaches the full safety radius
    paths = {0: straight_path(start=[6.0, 0.0, 3.0], velocity=[-16.0, 0.0, 0.0])}

    first = planner.plan(state, paths, HOME)
    second = planner.plan(state, paths, HOME)

    assert first is not None
    assert first.safety < PlannerConfig().safety_radius  # genuinely best-effort
    assert second is first  # ...and still held


def test_plan_is_dropped_once_threats_are_gone():
    planner = EvasionPlanner()
    state = hovering_at_home()
    planner.plan(state, {0: incoming_path()}, HOME)

    assert planner.plan(state, {}, HOME) is None
    assert planner.current_plan is None


def test_reset_clears_the_held_plan():
    planner = EvasionPlanner()
    state = hovering_at_home()
    planner.plan(state, {0: incoming_path()}, HOME)

    planner.reset()

    assert planner.current_plan is None


def test_distant_threat_is_not_worth_leaving_home_for_yet():
    """Staying put is the cheapest option while there is still time to dodge.

    Committing early would park the drone off-station waiting for a threat
    that has not arrived, losing Home Stabilization for no survival gain.
    """
    planner = EvasionPlanner()

    assert planner.plan(hovering_at_home(), {0: distant_path()}, HOME) is None


def test_the_same_threat_is_acted_on_once_it_closes_in():
    """Deferring is not ignoring: the plan appears when the deadline arrives."""
    planner = EvasionPlanner()

    assert planner.plan(hovering_at_home(), {0: distant_path()}, HOME) is None
    assert planner.plan(hovering_at_home(), {0: incoming_path()}, HOME) is not None


def test_commit_margin_zero_disables_deferral():
    planner = EvasionPlanner(PlannerConfig(commit_margin=0.0))

    assert planner.plan(hovering_at_home(), {0: distant_path()}, HOME) is not None


def test_a_committed_dodge_is_not_deferred_midway():
    """Once moving, the drone sees the dodge through rather than going back."""
    planner = EvasionPlanner()
    planner.plan(hovering_at_home(), {0: incoming_path()}, HOME)

    # still mid-dodge, away from home, with the threat now further off
    moving = DroneState(position=HOME + np.array([0.0, 0.5, 0.0]), velocity=np.zeros(3))
    assert planner.plan(moving, {0: incoming_path()}, HOME) is not None


def test_two_threats_are_scored_together():
    """An escape that dodges one threat into another must not be chosen."""
    # commit_margin=0 so this exercises scoring only, not when to commit
    planner = EvasionPlanner(PlannerConfig(commit_margin=0.0))
    state = hovering_at_home()
    # one from +x, one from +y, so the safe direction is neither
    paths = {
        0: straight_path(start=[6.0, 0.0, 3.0], velocity=[-4.0, 0.0, 0.0]),
        1: straight_path(start=[0.0, 6.0, 3.0], velocity=[0.0, -4.0, 0.0]),
    }

    plan = planner.plan(state, paths, HOME)

    assert plan is not None
    # The escape from either threat alone points into the other, so a planner
    # that only considered per-threat directions would have no good option.
    assert plan.safety >= PlannerConfig().safety_radius
    for path in paths.values():
        gaps = np.linalg.norm(path.positions - plan.target, axis=1)
        assert gaps.min() > 0.4


def test_partially_dodgeable_threat_still_moves():
    """When full clearance is unreachable, take what clearance there is.

    Standing still would mean a direct hit, so a glancing blow is the better
    outcome. Arrives in 0.3s -- far less than the ~0.9s a full dodge needs.
    """
    planner = EvasionPlanner()
    state = hovering_at_home()
    fast = straight_path(start=[6.0, 0.0, 3.0], velocity=[-20.0, 0.0, 0.0])

    plan = planner.plan(state, {0: fast}, HOME)

    assert plan is not None
    assert plan.safety < PlannerConfig().safety_radius  # cannot fully clear
    assert np.linalg.norm(plan.target - HOME) > 0.0  # but still tries


def test_truly_unavoidable_threat_does_not_pretend():
    """Faster than the drone can react: honestly nothing to be done."""
    planner = EvasionPlanner()
    state = hovering_at_home()
    # 1m away at 40 m/s arrives in 0.025s, well inside the drone's dead time
    brutal = straight_path(start=[1.0, 0.0, 3.0], velocity=[-40.0, 0.0, 0.0])

    plan = planner.plan(state, {0: brutal}, HOME)

    # Must not crash, and must not claim a clearance it cannot achieve --
    # whatever it tries here is still a hit.
    assert plan is None or plan.safety < 0.05


# --- proximity emergency burst -------------------------------------------
# Measured across 18 threshold combinations and off by default: every one was
# worse than leaving it off. These tests pin the mechanism and the default, so
# a future change to either is deliberate rather than accidental.


def test_burst_is_disabled_by_default():
    assert PlannerConfig().burst_enabled is False


def test_burst_fires_on_an_imminent_close_threat():
    planner = EvasionPlanner(PlannerConfig(burst_enabled=True, burst_distance=5.0))
    state = hovering_at_home()
    # arrives in ~0.25s, dead on
    imminent = straight_path(start=[1.0, 0.0, 3.0], velocity=[-4.0, 0.0, 0.0])

    plan = planner.plan(state, {0: imminent}, HOME)

    assert plan is not None
    # aims far, which is what keeps the controller at maximum tilt
    assert np.linalg.norm(plan.target - state.position) == pytest.approx(5.0, rel=1e-6)


def test_burst_ignores_a_threat_that_is_not_yet_imminent():
    planner = EvasionPlanner(PlannerConfig(burst_enabled=True))
    state = hovering_at_home()
    # same geometry, but seconds away rather than fractions of one
    distant = straight_path(start=[10.0, 0.0, 3.0], velocity=[-4.0, 0.0, 0.0])

    planner.plan(state, {0: distant}, HOME)

    assert planner._bursting is False


def test_burst_direction_is_off_the_threats_track():
    planner = EvasionPlanner(PlannerConfig(burst_enabled=True))
    state = hovering_at_home()
    imminent = straight_path(start=[1.2, 0.5, 3.0], velocity=[-4.0, 0.0, 0.0])

    plan = planner.plan(state, {0: imminent}, HOME)

    assert plan is not None
    heading = plan.target - state.position
    heading /= np.linalg.norm(heading)
    # Straight off the track: no component along the threat's direction of
    # travel, and pointing away from the side it passes.
    assert abs(float(np.dot(heading, [1.0, 0.0, 0.0]))) < 0.05
    assert heading[1] < 0.0  # threat passes at +y, so escape is toward -y


def test_burst_is_held_rather_than_re_aimed_every_step():
    """Re-deciding mid-burst would waste the drone's dead time."""
    planner = EvasionPlanner(PlannerConfig(burst_enabled=True))
    state = hovering_at_home()
    imminent = straight_path(start=[1.0, 0.0, 3.0], velocity=[-4.0, 0.0, 0.0])

    first = planner.plan(state, {0: imminent}, HOME)
    second = planner.plan(state, {0: imminent}, HOME)

    assert second is first
