from pid.gains import PIDController, PIDGains


def test_proportional_only():
    pid = PIDController(PIDGains(kp=2.0))
    assert pid.update(error=3.0, error_rate=0.0, dt=0.01) == 6.0


def test_derivative_term():
    pid = PIDController(PIDGains(kp=0.0, kd=1.5))
    assert pid.update(error=0.0, error_rate=2.0, dt=0.01) == 3.0


def test_integral_accumulates_over_time():
    pid = PIDController(PIDGains(kp=0.0, ki=1.0))
    pid.update(error=1.0, error_rate=0.0, dt=0.5)
    out = pid.update(error=1.0, error_rate=0.0, dt=0.5)
    assert out == 1.0  # integral = 0.5 + 0.5


def test_integral_clamped_to_limit():
    pid = PIDController(PIDGains(kp=0.0, ki=1.0), integral_limit=0.6)
    for _ in range(10):
        pid.update(error=1.0, error_rate=0.0, dt=1.0)
    assert pid.update(error=1.0, error_rate=0.0, dt=1.0) == 0.6


def test_reset_clears_integral():
    pid = PIDController(PIDGains(kp=0.0, ki=1.0))
    pid.update(error=5.0, error_rate=0.0, dt=1.0)
    pid.reset()
    assert pid.update(error=0.0, error_rate=0.0, dt=1.0) == 0.0
