# PID Speed & Steering Controller for an Autonomous Vehicle

A kinematic bicycle-model vehicle drives along a sinusoidal lane center. Two
independent PID loops control it:

- **Steering PID** — corrects cross-track error (lateral distance from the
  lane center) by commanding a steering angle.
- **Speed PID** — corrects the error between target speed and measured speed
  by commanding acceleration.

The simulation can inject Gaussian sensor noise and a sinusoidal road-slope
disturbance to demonstrate PID robustness.

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Run

```bash
python simulation.py                  # live animation, with noise + slope disturbance
python simulation.py --no-noise       # clean run, no disturbances
python simulation.py --duration 60    # longer run
python simulation.py --save demo.mp4  # save the animation instead of displaying it
```

The window shows three live-updating plots: the vehicle trajectory vs. the
lane center, the cross-track error over time, and the speed vs. target speed
over time. Record your screen while it runs for the submission video.

## Test

```bash
python test_pid.py
```

Asserts that both PID loops converge (clean run) and that the vehicle stays
on the road under noise and disturbance.

## Files

- `simulation.py` — vehicle model, PID controller, simulation loop, animation.
- `test_pid.py` — convergence/stability sanity checks.