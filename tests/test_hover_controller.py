import math

import numpy as np

from common.state import DroneState
from pid.hover_controller import HoverController, HoverControllerConfig
from pid.mixer import RotorCommand


class _RecordingMixer:
    """Test double that records the (total_thrust, roll_cmd, pitch_cmd) it was called with."""

    def __init__(self):
        self.calls = []

    def mix(self, total_thrust, roll_cmd=0.0, pitch_cmd=0.0, yaw_cmd=0.0):
        self.calls.append((total_thrust, roll_cmd, pitch_cmd, yaw_cmd))
        return RotorCommand(fr=0.0, bl=0.0, fl=0.0, br=0.0)


def make_config(**overrides):
    defaults = dict(target=np.array([0.0, 0.0, 1.0]), drone_mass=0.4, gravity=9.81)
    defaults.update(overrides)
    return HoverControllerConfig(**defaults)


def test_matches_original_pd_formula_at_hover():
    config = make_config()
    controller = HoverController(config)
    state = DroneState(position=np.array([0.0, 0.0, 0.7]), velocity=np.array([0.0, 0.0, -0.5]))

    cmd = controller.compute(state, dt=0.002)

    z_error = 1.0 - 0.7
    z_correction = config.z_gains.kp * z_error - config.z_gains.kd * (-0.5)
    thrust_total = config.drone_mass * config.gravity + config.drone_mass * z_correction
    expected_per_rotor = np.clip(thrust_total / 4.0, 0.0, 10.0)

    assert np.isclose(cmd.fr, expected_per_rotor)
    assert cmd.fr == cmd.bl == cmd.fl == cmd.br


def test_exactly_at_hover_with_zero_velocity_only_offsets_gravity():
    config = make_config(drone_mass=0.4, gravity=9.81)
    controller = HoverController(config)
    state = DroneState(position=config.target.copy(), velocity=np.zeros(3))

    cmd = controller.compute(state, dt=0.002)

    expected_per_rotor = (config.drone_mass * config.gravity) / 4.0
    assert np.isclose(cmd.fr, expected_per_rotor)


def test_reset_clears_integral_term():
    config = make_config()
    controller = HoverController(config)
    falling_state = DroneState(position=np.array([0.0, 0.0, 0.0]), velocity=np.zeros(3))
    for _ in range(50):
        controller.compute(falling_state, dt=0.01)

    controller.reset()
    hover_state = DroneState(position=config.target.copy(), velocity=np.zeros(3))
    cmd = controller.compute(hover_state, dt=0.01)

    expected_per_rotor = (config.drone_mass * config.gravity) / 4.0
    assert np.isclose(cmd.fr, expected_per_rotor)


def test_off_target_in_x_produces_thrust_asymmetry_toward_target():
    config = make_config(target=np.array([2.0, 0.0, 1.0]))
    controller = HoverController(config)
    # drone below and behind target in x, otherwise level and at rest
    state = DroneState(position=np.array([0.0, 0.0, 1.0]), velocity=np.zeros(3))

    cmd = controller.compute(state, dt=0.002)

    # front rotors (fl, fr have pitch coeff -1/-1... front pair is fr,fl) should
    # differ from back rotors (bl, br) once pitching to move toward +x.
    assert not np.isclose(cmd.fr, cmd.bl)


def test_tilt_clamps_at_max_tilt_rad():
    # If the outer loop's clamp is working, making the target error 1000x
    # larger shouldn't change the resulting pitch command at all -- both
    # cases should have already saturated at the same max_tilt_rad.
    state = DroneState(position=np.array([0.0, 0.0, 1.0]), velocity=np.zeros(3))

    mixer_near = _RecordingMixer()
    config_near = make_config(target=np.array([1000.0, 0.0, 1.0]), max_tilt_rad=0.1)
    HoverController(config_near, mixer=mixer_near).compute(state, dt=0.002)

    mixer_far = _RecordingMixer()
    config_far = make_config(target=np.array([1_000_000.0, 0.0, 1.0]), max_tilt_rad=0.1)
    HoverController(config_far, mixer=mixer_far).compute(state, dt=0.002)

    _, _, pitch_cmd_near, _ = mixer_near.calls[-1]
    _, _, pitch_cmd_far, _ = mixer_far.calls[-1]
    assert math.isclose(pitch_cmd_near, pitch_cmd_far)


def test_spinning_drone_gets_opposing_yaw_command():
    mixer = _RecordingMixer()
    controller = HoverController(make_config(), mixer=mixer)
    spinning = DroneState(
        position=np.array([0.0, 0.0, 1.0]), velocity=np.zeros(3), yaw_rate=5.0
    )

    controller.compute(spinning, dt=0.002)

    _, _, _, yaw_cmd = mixer.calls[-1]
    assert yaw_cmd < 0.0  # opposes the spin


def test_yaw_error_takes_the_short_way_around():
    mixer = _RecordingMixer()
    # target yaw 170 deg, drone sitting at -170 deg: a 20 deg turn, not 340
    config = make_config(target_yaw=math.radians(170))
    controller = HoverController(config, mixer=mixer)
    state = DroneState(
        position=config.target.copy(),
        velocity=np.zeros(3),
        yaw=math.radians(-170),
    )

    controller.compute(state, dt=0.002)

    _, _, _, yaw_cmd = mixer.calls[-1]
    # shortest path from -170 to +170 is -20 deg, so the command must be negative
    assert yaw_cmd < 0.0


def test_set_target_retargets_without_mutating_frozen_config():
    config = make_config(target=np.array([0.0, 0.0, 1.0]))
    controller = HoverController(config)

    controller.set_target(np.array([5.0, -5.0, 3.0]))

    assert list(controller.target) == [5.0, -5.0, 3.0]
    assert list(config.target) == [0.0, 0.0, 1.0]  # frozen config untouched


def test_at_target_respects_tolerance():
    controller = HoverController(make_config(target=np.array([0.0, 0.0, 1.0])))
    state = DroneState(position=np.array([0.0, 0.0, 1.2]), velocity=np.zeros(3))

    assert controller.at_target(state, tolerance=0.25)
    assert not controller.at_target(state, tolerance=0.1)


def test_reset_clears_all_five_pids_not_just_z():
    config = make_config(target=np.array([2.0, 0.0, 1.0]))
    controller = HoverController(config)
    off_target_state = DroneState(position=np.array([0.0, 0.0, 0.0]), velocity=np.zeros(3))
    for _ in range(50):
        controller.compute(off_target_state, dt=0.01)

    controller.reset()
    at_target_state = DroneState(position=config.target.copy(), velocity=np.zeros(3))
    cmd = controller.compute(at_target_state, dt=0.01)

    expected_per_rotor = (config.drone_mass * config.gravity) / 4.0
    assert np.isclose(cmd.fr, expected_per_rotor)
    assert cmd.fr == cmd.bl == cmd.fl == cmd.br
