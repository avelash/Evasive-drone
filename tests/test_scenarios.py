import numpy as np
import pytest

import scenarios
from common.state import DroneState
from scenarios import Aim, Shot, aim_point

HOME = np.array([0.0, 0.0, 3.0])


def drone_at(position, velocity=(0.0, 0.0, 0.0)) -> DroneState:
    return DroneState(
        position=np.asarray(position, dtype=float),
        velocity=np.asarray(velocity, dtype=float),
    )


def shot(aim, **kwargs) -> Shot:
    defaults = dict(label="t", bearing_deg=0.0, distance=10.0, height=3.0, speed=10.0)
    defaults.update(kwargs)
    return Shot(aim=aim, **defaults)


def test_spawn_point_uses_bearing_and_distance():
    assert np.allclose(shot(Aim.HOME, bearing_deg=0).spawn_point(), [10.0, 0.0, 3.0])
    assert np.allclose(shot(Aim.HOME, bearing_deg=90).spawn_point(), [0.0, 10.0, 3.0], atol=1e-9)


def test_home_aim_ignores_where_the_drone_is():
    state = drone_at([2.0, 2.0, 3.0])
    assert np.allclose(aim_point(shot(Aim.HOME), state, HOME), HOME)


def test_drone_aim_follows_the_drone():
    state = drone_at([2.0, -1.0, 4.0])
    assert np.allclose(aim_point(shot(Aim.DRONE), state, HOME), state.position)


def test_cutoff_aims_between_the_drone_and_home():
    """Not at the drone at all -- at the space it must fly through to get back."""
    state = drone_at([2.0, 0.0, 3.0])

    target = aim_point(shot(Aim.CUTOFF), state, HOME)

    assert np.allclose(target, [1.0, 0.0, 3.0])
    assert not np.allclose(target, state.position)
    assert not np.allclose(target, HOME)


def test_lead_aims_ahead_of_a_moving_drone():
    """A stationary aim would trail a drone that is already sliding away."""
    state = drone_at([0.0, 0.0, 3.0], velocity=[0.0, 2.0, 0.0])

    target = aim_point(shot(Aim.LEAD, bearing_deg=0, distance=10.0), state, HOME)

    assert target[1] > 0.0  # led in the direction of travel
    assert target[1] == pytest.approx(2.0 * 10.0 / 10.0, rel=0.3)  # ~ speed x flight time


def test_lead_matches_drone_aim_when_the_drone_is_still():
    state = drone_at([1.0, 1.0, 3.0])

    led = aim_point(shot(Aim.LEAD), state, HOME)

    assert np.allclose(led, state.position)


def test_aim_offset_shifts_the_target():
    state = drone_at([0.0, 0.0, 3.0])
    offset = np.array([0.0, 3.0, 1.0])

    target = aim_point(shot(Aim.HOME, aim_offset=offset), state, HOME)

    assert np.allclose(target, HOME + offset)


def test_phase_1_is_sequential_and_phase_2_is_timed():
    assert all(s.fire_at is None for s in scenarios.PHASE_1)
    assert all(s.fire_at is not None for s in scenarios.PHASE_2)


def test_phase_2_shots_overlap():
    """Firing times must be closer together than the shots take to arrive."""
    times = [s.fire_at for s in scenarios.PHASE_2]
    assert times == sorted(times)
    gaps = np.diff(times)
    assert gaps.max() < 2.0  # tighter than the ~2s slowest flight time


def test_every_shot_spawns_inside_the_arena_walls():
    for s in (*scenarios.PHASE_1, *scenarios.PHASE_2):
        assert s.distance <= scenarios.MAX_SPAWN_DISTANCE, s.label
