import numpy as np

from threats.launcher import ballistic_velocity


def _simulate_flight(start, velocity, flight_time, gravity=9.81, steps=2000):
    """Analytically integrate p = p0 + v*t + 0.5*g*t^2 to the landing time."""
    t = flight_time
    acceleration = np.array([0.0, 0.0, -gravity])
    return start + velocity * t + 0.5 * acceleration * t**2


def test_aim_lands_on_target_at_expected_time():
    start = np.array([10.0, 0.0, 1.0])
    target = np.array([0.0, 0.0, 1.0])
    speed = 5.0

    velocity = ballistic_velocity(start, target, speed)

    distance = float(np.linalg.norm(target - start))
    flight_time = distance / speed
    landed = _simulate_flight(start, velocity, flight_time)
    assert np.allclose(landed, target, atol=1e-9)


def test_aim_compensates_upward_for_gravity_drop():
    start = np.array([10.0, 0.0, 1.0])
    target = np.array([0.0, 0.0, 1.0])

    velocity = ballistic_velocity(start, target, speed=5.0)

    # level shot, so a naive straight-line aim would have vz == 0
    assert velocity[2] > 0.0


def test_faster_shots_need_less_gravity_compensation():
    start = np.array([10.0, 0.0, 1.0])
    target = np.array([0.0, 0.0, 1.0])

    slow = ballistic_velocity(start, target, speed=3.0)
    fast = ballistic_velocity(start, target, speed=15.0)

    assert fast[2] < slow[2]  # less time in the air, less drop to correct for


def test_diagonal_shot_also_lands_on_target():
    start = np.array([8.0, -6.0, 4.0])
    target = np.array([-1.0, 2.0, 1.5])
    speed = 7.0

    velocity = ballistic_velocity(start, target, speed)

    flight_time = float(np.linalg.norm(target - start)) / speed
    landed = _simulate_flight(start, velocity, flight_time)
    assert np.allclose(landed, target, atol=1e-9)


def test_degenerate_inputs_return_zero_velocity():
    point = np.array([1.0, 2.0, 3.0])
    assert np.allclose(ballistic_velocity(point, point, speed=5.0), np.zeros(3))
    assert np.allclose(ballistic_velocity(point, np.zeros(3), speed=0.0), np.zeros(3))
