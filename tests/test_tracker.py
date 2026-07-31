import numpy as np

from common.state import ThreatState
from threats.tracker import ObjectTracker


def test_first_sample_is_the_current_position():
    tracker = ObjectTracker(horizon_seconds=2.0, samples=10)
    threat = ThreatState(position=np.array([1.0, 2.0, 3.0]), velocity=np.array([4.0, 0.0, 0.0]))

    path = tracker.predict_path(threat)

    assert path.times[0] == 0.0
    assert np.allclose(path.positions[0], threat.position)


def test_path_shape_matches_sample_count():
    tracker = ObjectTracker(horizon_seconds=3.0, samples=25)
    threat = ThreatState(position=np.zeros(3), velocity=np.zeros(3))

    path = tracker.predict_path(threat)

    assert path.times.shape == (25,)
    assert path.positions.shape == (25, 3)
    assert path.times[-1] == 3.0


def test_stationary_threat_falls_straight_down_under_gravity():
    tracker = ObjectTracker(horizon_seconds=1.0, samples=2, gravity=10.0)
    threat = ThreatState(position=np.array([5.0, 5.0, 100.0]), velocity=np.zeros(3))

    path = tracker.predict_path(threat)

    # after 1s of free fall from rest: dropped 0.5 * 10 * 1^2 = 5m, x/y unchanged
    assert np.allclose(path.positions[-1], [5.0, 5.0, 95.0])


def test_horizontal_motion_is_unaffected_by_gravity():
    tracker = ObjectTracker(horizon_seconds=2.0, samples=3, gravity=9.81)
    threat = ThreatState(position=np.zeros(3), velocity=np.array([3.0, -4.0, 0.0]))

    path = tracker.predict_path(threat)

    assert np.isclose(path.positions[-1][0], 6.0)  # 3 m/s * 2s
    assert np.isclose(path.positions[-1][1], -8.0)  # -4 m/s * 2s


def test_predict_all_keys_match_input_indices():
    tracker = ObjectTracker(horizon_seconds=1.0, samples=5)
    threats = {
        2: ThreatState(position=np.zeros(3), velocity=np.zeros(3)),
        7: ThreatState(position=np.ones(3), velocity=np.zeros(3)),
    }

    paths = tracker.predict_all(threats)

    assert set(paths.keys()) == {2, 7}
    assert np.allclose(paths[7].positions[0], np.ones(3))
