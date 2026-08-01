import numpy as np
import pytest

from planner.agility import DroneAgility

# The measurements the model was fitted to (see agility.py). If the
# controller's gains or tilt limit change, re-measure and update these --
# a stale model makes the planner promise dodges the drone cannot deliver.
MEASURED = [(0.25, 0.374), (0.50, 0.498), (0.75, 0.588), (1.00, 0.664), (1.50, 0.792)]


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


def test_predict_path_starts_at_start_and_saturates_at_target():
    agility = DroneAgility()
    times = np.linspace(0.0, 5.0, 51)
    start = np.array([0.0, 0.0, 3.0])
    target = np.array([1.0, 0.0, 3.0])

    path = agility.predict_path(start, target, times)

    assert path.shape == (51, 3)
    assert np.allclose(path[0], start)
    assert np.allclose(path[-1], target)  # long horizon: arrived and held


def test_predict_path_does_not_overshoot_the_target():
    agility = DroneAgility()
    times = np.linspace(0.0, 10.0, 101)
    start = np.zeros(3)
    target = np.array([0.5, 0.0, 0.0])

    path = agility.predict_path(start, target, times)

    travelled = np.linalg.norm(path - start, axis=1)
    assert travelled.max() <= 0.5 + 1e-9


def test_predict_path_is_stationary_when_already_at_target():
    agility = DroneAgility()
    times = np.linspace(0.0, 3.0, 31)
    point = np.array([1.0, 2.0, 3.0])

    path = agility.predict_path(point, point, times)

    assert np.allclose(path, point)
