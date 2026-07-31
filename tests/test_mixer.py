from pid.mixer import QuadXMixer


def test_even_split_across_four_rotors():
    mixer = QuadXMixer()
    cmd = mixer.mix(total_thrust=4.0)
    assert (cmd.fr, cmd.bl, cmd.fl, cmd.br) == (1.0, 1.0, 1.0, 1.0)


def test_clamped_to_ctrl_max():
    mixer = QuadXMixer(ctrl_min=0.0, ctrl_max=10.0)
    cmd = mixer.mix(total_thrust=1000.0)
    assert cmd.fr == 10.0


def test_clamped_to_ctrl_min():
    mixer = QuadXMixer(ctrl_min=0.0, ctrl_max=10.0)
    cmd = mixer.mix(total_thrust=-40.0)
    assert cmd.fr == 0.0


def test_as_array_order_matches_actuator_order():
    mixer = QuadXMixer()
    cmd = mixer.mix(total_thrust=8.0)
    arr = cmd.as_array()
    assert list(arr) == [2.0, 2.0, 2.0, 2.0]


def test_pure_roll_command_matches_coefficient_table():
    mixer = QuadXMixer()
    cmd = mixer.mix(total_thrust=4.0, roll_cmd=0.5)
    assert (cmd.fr, cmd.bl, cmd.fl, cmd.br) == (0.5, 1.5, 1.5, 0.5)


def test_pure_pitch_command_matches_coefficient_table():
    mixer = QuadXMixer()
    cmd = mixer.mix(total_thrust=4.0, pitch_cmd=0.5)
    assert (cmd.fr, cmd.bl, cmd.fl, cmd.br) == (0.5, 1.5, 0.5, 1.5)


def test_pure_yaw_command_splits_by_spin_direction():
    mixer = QuadXMixer()
    cmd = mixer.mix(total_thrust=4.0, yaw_cmd=0.5)
    # CW pair (fr, bl) up, CCW pair (fl, br) down
    assert (cmd.fr, cmd.bl, cmd.fl, cmd.br) == (1.5, 1.5, 0.5, 0.5)


def test_pure_rotation_commands_preserve_total_lift():
    mixer = QuadXMixer()
    for kwargs in ({"roll_cmd": 0.3}, {"pitch_cmd": 0.3}, {"yaw_cmd": 0.3}):
        cmd = mixer.mix(total_thrust=4.0, **kwargs)
        assert sum(cmd.as_array()) == 4.0


def test_combined_commands_still_clip_to_ctrl_range():
    mixer = QuadXMixer(ctrl_min=0.0, ctrl_max=10.0)
    cmd = mixer.mix(total_thrust=4.0, roll_cmd=20.0, pitch_cmd=20.0)
    assert cmd.bl == 10.0  # +1 roll, +1 pitch: would be 1 + 20 + 20, clipped
    assert cmd.fr == 0.0  # -1 roll, -1 pitch: would be 1 - 20 - 20, clipped
