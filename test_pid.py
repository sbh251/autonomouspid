"""Sanity check: the PID controllers actually converge. Run with `python test_pid.py`."""
from simulation import simulate, TARGET_SPEED


def test_steering_converges():
    log = simulate(duration=40.0, noise=False)
    settled_cte = log["cte"][-100:]
    assert abs(settled_cte.mean()) < 0.3, f"steering PID did not converge, mean cte={settled_cte.mean():.3f}"


def test_speed_converges():
    log = simulate(duration=40.0, noise=False)
    settled_v = log["v"][-100:]
    assert abs(settled_v.mean() - TARGET_SPEED) < 0.5, f"speed PID did not converge to target, mean v={settled_v.mean():.3f}"


def test_noisy_run_is_stable():
    log = simulate(duration=40.0, noise=True)
    assert abs(log["cte"][-1]) < 2.0, "vehicle diverged from lane under noise/disturbance"


if __name__ == "__main__":
    test_steering_converges()
    test_speed_converges()
    test_noisy_run_is_stable()
    print("all PID sanity checks passed")
