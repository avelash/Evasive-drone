import mujoco
import numpy as np
import pytest

from threats.impact import StrikeClassifier

HOME = np.array([0.0, 0.0, 3.0])
KILL_RADIUS = 0.45  # mirrors run_sim.py


@pytest.fixture
def rig():
    """A loaded model plus a helper that parks threat 0 at an offset from the drone."""
    model = mujoco.MjModel.from_xml_path("evasive_drone_simulation.xml")
    data = mujoco.MjData(model)
    data.qpos[0:3] = HOME
    address = int(model.joint(model.body("threat_0").jntadr[0]).qposadr[0])
    classifier = StrikeClassifier(model, "drone", ["threat_0"])

    def place(offset, roll=0.0):
        """Puts threat 0 at HOME + offset, optionally rolling the drone first."""
        data.qpos[3:7] = [np.cos(roll / 2), np.sin(roll / 2), 0.0, 0.0]
        data.qpos[address : address + 3] = HOME + np.asarray(offset, dtype=float)
        mujoco.mj_forward(model, data)
        return classifier.classify(data, 0)

    return place


def test_same_range_is_contact_down_an_arm_and_a_miss_at_the_hub(rig):
    """The whole point of the classifier: 0.44m is both, depending on approach."""
    along_arm = rig([0.44, 0.0, 0.0])
    at_hub = rig([0.0, 0.0, 0.44])

    assert along_arm.kind == "contact"
    assert at_hub.kind == "bubble"
    # Both are inside the kill radius, so both are scored as kills either way.
    assert np.linalg.norm([0.44, 0.0, 0.0]) < KILL_RADIUS


def test_separation_matches_the_geometry_in_the_mjcf(rig):
    """Hub is 0.1m, threat sphere is 0.15m, so surfaces meet at 0.25m."""
    assert rig([0.0, 0.0, 0.25]).separation == pytest.approx(0.0, abs=1e-6)
    assert rig([0.0, 0.0, 0.30]).separation == pytest.approx(0.05, abs=1e-6)
    assert rig([0.0, 0.0, 0.20]).separation == pytest.approx(-0.05, abs=1e-6)


def test_grazing_contact_is_still_contact(rig):
    """Arms reach 0.3m plus a 0.02m radius, so an arm tip touches at 0.47m."""
    assert rig([0.46, 0.0, 0.0]).kind == "contact"
    assert rig([0.48, 0.0, 0.0]).kind == "bubble"


def test_description_says_which_and_by_how_much(rig):
    assert rig([0.0, 0.0, 0.44]).description == "bubble entry, 0.19m clear of the frame"
    assert rig([0.0, 0.0, 0.20]).description == "airframe contact, 0.05m into the frame"


def test_separation_follows_the_airframe_when_it_rolls(rig):
    """Measured against the real pose, not a bounding sphere.

    Rolled 90 degrees the y arm points straight up, so a shot directly above
    the hub that cleared the level drone now meets an arm tip instead.
    """
    assert rig([0.0, 0.0, 0.44]).kind == "bubble"
    assert rig([0.0, 0.0, 0.44], roll=np.pi / 2).kind == "contact"
