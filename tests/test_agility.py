import numpy as np
import pytest

from planner.agility import DroneAgility

# The measurements the model was fitted to (see agility.py). If the
# controller's gains or tilt limit change, re-measure and update these --
# a stale model makes the planner promise dodges the drone cannot deliver.
MEASURED = [(0.25, 0.290), (0.50, 0.386), (0.75, 0.458), (1.00, 0.520), (1.50, 0.636)]


@pytest.mark.parametrize("distance,measured_time", MEASURED)
def test_matches_measured_step_response(distance, measured_time):
    agility = DroneAgility()
    assert agility.time_to_travel(distance) == pytest.approx(measured_time, abs=0.02)


def test_zero_distance_takes_no_time():
    assert DroneAgility().time_to_travel(0.0) == 0.0


def test_time_to_travel_is_monotonic():
    agility = DroneAgility()
    times = [agility.time_to_travel(d) for d in (0.1, 0.5, 1.0, 2.0, 5.0)]
    assert times == sorted(times)


def test_nothing_is_reachable_during_the_dead_time():
    agility = DroneAgility(dead_time=0.13)
    assert agility.reachable_distance(0.0) == 0.0
    assert agility.reachable_distance(0.13) == 0.0
    assert agility.reachable_distance(0.20) > 0.0


def test_reachable_distance_inverts_time_to_travel():
    agility = DroneAgility()
    for distance in (0.3, 0.8, 2.0):
        assert agility.reachable_distance(agility.time_to_travel(distance)) == pytest.approx(
            distance, rel=1e-6
        )


def test_predict_path_starts_at_start_and_settles_on_target():
    agility = DroneAgility()
    times = np.linspace(0.0, 5.0, 51)
    start = np.array([0.0, 0.0, 3.0])
    target = np.array([1.0, 0.0, 3.0])

    path = agility.predict_path(start, target, times)

    assert path.shape == (51, 3)
    assert np.allclose(path[0], start)
    assert np.allclose(path[-1], target, atol=1e-3)  # long horizon: arrived


def test_predict_path_overshoots_like_the_real_drone():
    """The controller is under-damped, so a step response overshoots.

    Measured overshoot on the real drone is ~13%; a model that clamped at
    the target would under-state how far the drone actually swings.
    """
    agility = DroneAgility()
    times = np.linspace(0.0, 10.0, 201)
    start = np.zeros(3)
    target = np.array([0.5, 0.0, 0.0])

    path = agility.predict_path(start, target, times)

    travelled = np.linalg.norm(path - start, axis=1)
    overshoot = (travelled.max() - 0.5) / 0.5
    assert 0.0 < overshoot < 0.25
    assert travelled[-1] == pytest.approx(0.5, abs=1e-3)  # settles back


def test_short_hops_are_slower_than_long_ones():
    """A proportional loop eases off near its target, so aiming further moves
    the drone further in the same time. The planner depends on seeing this."""
    agility = DroneAgility()
    times = np.array([0.375])

    near = agility.predict_path(np.zeros(3), np.array([0.6, 0.0, 0.0]), times)[0][0]
    far = agility.predict_path(np.zeros(3), np.array([3.0, 0.0, 0.0]), times)[0][0]

    assert far > 2.0 * near


def test_predict_path_is_stationary_when_already_at_target():
    agility = DroneAgility()
    times = np.linspace(0.0, 3.0, 31)
    point = np.array([1.0, 2.0, 3.0])

    path = agility.predict_path(point, point, times)

    assert np.allclose(path, point)
