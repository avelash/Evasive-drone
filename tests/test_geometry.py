import numpy as np

from planner.geometry import (
    closest_approach_between,
    closest_approach_to_point,
    escape_direction,
)
from threats.tracker import PredictedPath


def straight_path(start, velocity, duration=2.0, samples=21) -> PredictedPath:
    """A gravity-free straight line, so expected values stay hand-computable."""
    times = np.linspace(0.0, duration, samples)
    positions = np.asarray(start, dtype=float) + times[:, None] * np.asarray(velocity, dtype=float)
    return PredictedPath(times=times, positions=positions)


def test_closest_approach_to_point_finds_perpendicular_miss():
    # travels along +x at y = 0.5, so it never gets nearer than 0.5m
    path = straight_path(start=[-5.0, 0.5, 0.0], velocity=[5.0, 0.0, 0.0])

    distance, time = closest_approach_to_point(path, np.zeros(3))

    assert np.isclose(distance, 0.5, atol=1e-6)
    assert np.isclose(time, 1.0, atol=0.06)  # crosses x=0 at t=1


def test_closest_approach_to_point_is_zero_for_direct_hit():
    path = straight_path(start=[-5.0, 0.0, 0.0], velocity=[5.0, 0.0, 0.0])

    distance, _ = closest_approach_to_point(path, np.zeros(3))

    assert np.isclose(distance, 0.0, atol=1e-6)


def test_closest_approach_between_two_moving_bodies():
    times = np.linspace(0.0, 2.0, 21)
    # approaching head on along x, closing 10 m/s combined from 10m apart
    a = np.array([-5.0, 0.0, 0.0]) + times[:, None] * np.array([5.0, 0.0, 0.0])
    b = np.array([5.0, 0.0, 0.0]) + times[:, None] * np.array([-5.0, 0.0, 0.0])

    distance, time = closest_approach_between(a, b, times)

    assert np.isclose(distance, 0.0, atol=1e-6)
    assert np.isclose(time, 1.0, atol=1e-6)


def test_closest_approach_between_catches_transit_crossing():
    """A body that ends up safe may still pass through danger on the way."""
    times = np.linspace(0.0, 2.0, 21)
    # drone slides from x=0 to x=4; threat sits parked at x=2
    drone = np.array([0.0, 0.0, 0.0]) + times[:, None] * np.array([2.0, 0.0, 0.0])
    threat = np.repeat(np.array([[2.0, 0.0, 0.0]]), len(times), axis=0)

    endpoint_gap = np.linalg.norm(drone[-1] - threat[-1])
    distance, _ = closest_approach_between(drone, threat, times)

    assert endpoint_gap == 2.0  # looks fine if you only check the destination
    assert np.isclose(distance, 0.0, atol=1e-6)  # but it went straight through


def test_escape_direction_points_away_from_the_track():
    path = straight_path(start=[-5.0, 0.5, 0.0], velocity=[5.0, 0.0, 0.0])

    direction = escape_direction(path, np.zeros(3))

    assert np.isclose(np.linalg.norm(direction), 1.0)
    assert direction[1] < 0.0  # threat passes at +y, so escape is toward -y


def test_escape_direction_is_perpendicular_to_threat_travel():
    path = straight_path(start=[-5.0, 0.5, 0.0], velocity=[5.0, 0.0, 0.0])

    direction = escape_direction(path, np.zeros(3))

    travel = np.array([1.0, 0.0, 0.0])
    assert abs(float(np.dot(direction, travel))) < 1e-6


def test_escape_direction_handles_dead_on_threat():
    """The degenerate case: 'away from closest point' is a zero vector."""
    path = straight_path(start=[-5.0, 0.0, 0.0], velocity=[5.0, 0.0, 0.0])

    direction = escape_direction(path, np.zeros(3))

    assert np.isclose(np.linalg.norm(direction), 1.0)  # still usable
    assert abs(float(np.dot(direction, [1.0, 0.0, 0.0]))) < 1e-6  # sideways
    assert np.isclose(direction[2], 0.0)  # horizontal, not a climb


def test_escape_direction_for_vertical_faller_is_horizontal():
    path = straight_path(start=[0.0, 0.0, 10.0], velocity=[0.0, 0.0, -5.0])

    direction = escape_direction(path, np.zeros(3))

    assert np.isclose(np.linalg.norm(direction), 1.0)
    assert np.isclose(direction[2], 0.0)
