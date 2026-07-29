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
