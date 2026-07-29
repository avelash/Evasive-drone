import numpy as np

from common.state import DroneState
from pid.hover_controller import HoverController, HoverControllerConfig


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
