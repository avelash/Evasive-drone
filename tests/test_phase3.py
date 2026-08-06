import collections

import numpy as np

from common.state import DroneState
from scenarios import MAX_SPAWN_DISTANCE, Aim, Phase3Config, Phase3Director

HOME = np.array([0.0, 0.0, 3.0])


def hovering() -> DroneState:
    return DroneState(position=HOME.copy(), velocity=np.zeros(3))


def collect(director: Phase3Director, volleys: int, step: float = 0.02):
    """Run the director until it has fired `volleys`, grouped by volley."""
    grouped = collections.defaultdict(list)
    t = 0.0
    while director.volleys_fired < volleys:
        for shot in director.due(t, hovering(), HOME):
            grouped[shot.label.split()[0]].append(shot)
        t += step
    return [grouped[f"v{i}"] for i in range(1, volleys) if grouped[f"v{i}"]]


def test_progress_counts_volleys_not_seconds():
    director = Phase3Director(Phase3Config(ramp_volleys=10))
    assert director.progress == 0.0  # nothing fired yet

    collect(director, volleys=10)

    # ten volleys in, regardless of how long that took
    assert director.volleys_fired == 10
    assert director.progress == 1.0


def test_progress_keeps_climbing_past_the_ramp():
    """No maximum intensity: otherwise a good enough drone never gets hit."""
    director = Phase3Director(Phase3Config(ramp_volleys=10))
    collect(director, volleys=30)

    assert director.progress > 2.0


def test_speed_escalates_without_limit():
    director = Phase3Director(Phase3Config(ramp_volleys=10, speed_range=(7.0, 26.0)))
    volleys = collect(director, volleys=40)

    fastest_in_ramp = max(s.speed for v in volleys[:10] for s in v)
    fastest_late = max(s.speed for v in volleys[-5:] for s in v)

    assert fastest_late > 26.0  # past the nominal top of the range
    assert fastest_late > fastest_in_ramp


def test_volley_size_grows_then_stops_at_the_pool_limit():
    """Size has a physical cap -- unlike speed, it cannot grow forever."""
    config = Phase3Config(ramp_volleys=10, max_volley_size=5)
    volleys = collect(Phase3Director(config), volleys=40)

    assert len(volleys[0]) == config.volley_range[0]
    assert max(len(v) for v in volleys) == config.max_volley_size


def test_opening_volleys_are_staggered_and_late_ones_are_simultaneous():
    """'One after the other' early, 'working in unison' at full intensity."""
    director = Phase3Director(Phase3Config(ramp_volleys=10))
    releases = collections.defaultdict(set)
    t = 0.0
    while director.volleys_fired < 25:
        for shot in director.due(t, hovering(), HOME):
            releases[shot.label.split()[0]].add(round(t, 3))
        t += 0.02

    assert len(releases["v1"]) > 1  # arrived at different moments
    assert len(releases["v20"]) == 1  # all landed together


def test_volleys_use_complementary_aims():
    """A volley must threaten different things, not repeat one attack."""
    volleys = collect(Phase3Director(Phase3Config(ramp_volleys=10)), volleys=25)

    big = [v for v in volleys if len(v) >= 3]
    assert big, "escalation never produced a volley of 3+"
    for shots in big:
        assert len({s.aim for s in shots}) >= 3


def test_first_shot_of_a_volley_attacks_the_drone_itself():
    volleys = collect(Phase3Director(), volleys=3)
    assert volleys[0][0].aim is Aim.DRONE


def test_shots_are_spread_around_the_drone():
    volleys = collect(Phase3Director(Phase3Config(ramp_volleys=10)), volleys=25)

    big = [v for v in volleys if len(v) >= 4]
    assert big, "escalation never produced a volley of 4+"
    for shots in big:
        bearings = sorted(s.bearing_deg for s in shots)
        assert np.diff(bearings).min() > 20.0  # not clustered on one side


def test_shots_stay_inside_the_arena_walls():
    for shots in collect(Phase3Director(), volleys=60):
        for shot in shots:
            assert shot.distance <= MAX_SPAWN_DISTANCE
            assert shot.height > 0.0


def test_the_director_never_stops_on_its_own():
    """The run ends when the drone is hit -- nowhere else."""
    director = Phase3Director(Phase3Config(ramp_volleys=5))
    collect(director, volleys=50)

    t = 10_000.0  # absurdly far into a run
    fired = []
    while not fired and t < 10_100.0:
        fired = director.due(t, hovering(), HOME)
        t += 0.02
    assert fired


def test_same_seed_reproduces_the_same_run():
    a = collect(Phase3Director(Phase3Config(seed=3)), volleys=20)
    b = collect(Phase3Director(Phase3Config(seed=3)), volleys=20)

    flat = lambda vs: [(s.bearing_deg, s.speed) for v in vs for s in v]  # noqa: E731
    assert flat(a) == flat(b)
