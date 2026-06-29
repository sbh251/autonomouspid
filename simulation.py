"""PID speed & steering controller for an autonomous vehicle (kinematic bicycle model).

Run:
    python simulation.py            # animated simulation with sensor noise + a slope disturbance
    python simulation.py --no-noise # clean run, no sensor noise / disturbance
    python simulation.py --save out.mp4  # save animation instead of showing it live
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

DT = 0.05          # s, simulation step
L = 2.5            # m, vehicle wheelbase
TARGET_SPEED = 8.0  # m/s
PATH_AMPLITUDE = 4.0   # m, lane curvature amplitude
PATH_WAVELENGTH = 60.0  # m


def path_y(x):
    return PATH_AMPLITUDE * np.sin(2 * np.pi * x / PATH_WAVELENGTH)


def path_heading(x):
    dydx = PATH_AMPLITUDE * (2 * np.pi / PATH_WAVELENGTH) * np.cos(2 * np.pi * x / PATH_WAVELENGTH)
    return np.arctan(dydx)


class PID:
    """Textbook PID: u = Kp*e + Ki*integral(e) + Kd*d(e)/dt."""

    def __init__(self, kp, ki, kd, out_limit=None):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_limit = out_limit
        self.integral = 0.0
        self.prev_error = 0.0

    def step(self, error, dt):
        self.integral += error * dt
        derivative = (error - self.prev_error) / dt
        self.prev_error = error
        u = self.kp * error + self.ki * self.integral + self.kd * derivative
        if self.out_limit is not None:
            u = float(np.clip(u, -self.out_limit, self.out_limit))
        return u


class Vehicle:
    """Kinematic bicycle model."""

    def __init__(self, x=0.0, y=0.0, theta=0.0, v=0.0):
        self.x, self.y, self.theta, self.v = x, y, theta, v

    def step(self, accel, steer, dt):
        self.x += self.v * np.cos(self.theta) * dt
        self.y += self.v * np.sin(self.theta) * dt
        self.theta += self.v / L * np.tan(steer) * dt
        self.v += accel * dt
        self.v = max(self.v, 0.0)


def slope_disturbance(x):
    """Simulated road slope acting as a drag/boost disturbance on acceleration."""
    return 1.5 * np.sin(x / 25.0)


def simulate(duration=40.0, noise=True, steer_limit=np.radians(25), accel_limit=3.0):
    steer_pid = PID(kp=0.9, ki=0.02, kd=0.6, out_limit=steer_limit)
    speed_pid = PID(kp=1.2, ki=0.3, kd=0.05, out_limit=accel_limit)

    car = Vehicle(y=1.0)
    rng = np.random.default_rng(0)

    n_steps = int(duration / DT)
    log = {"t": [], "x": [], "y": [], "y_ref": [], "cte": [], "v": [], "v_err": []}

    for i in range(n_steps):
        t = i * DT

        y_ref = path_y(car.x)
        heading_ref = path_heading(car.x)
        cte = car.y - y_ref  # cross-track error (small-angle approx)
        heading_err = heading_ref - car.theta

        sensed_cte = cte + (rng.normal(0, 0.15) if noise else 0.0)
        # error fed to the PID is (reference - actual): positive cte means the
        # car is above the lane center, so it must steer down (negative angle).
        steer = steer_pid.step(-sensed_cte, DT) + 0.5 * heading_err

        sensed_v = car.v + (rng.normal(0, 0.2) if noise else 0.0)
        v_err = TARGET_SPEED - sensed_v
        accel = speed_pid.step(v_err, DT)
        if noise:
            accel += slope_disturbance(car.x)

        car.step(accel, steer, DT)

        log["t"].append(t)
        log["x"].append(car.x)
        log["y"].append(car.y)
        log["y_ref"].append(y_ref)
        log["cte"].append(cte)
        log["v"].append(car.v)
        log["v_err"].append(v_err)

    return {k: np.array(v) for k, v in log.items()}


def animate(log, save_path=None):
    fig, (ax_path, ax_cte, ax_v) = plt.subplots(3, 1, figsize=(8, 9))

    ax_path.plot(log["x"], log["y_ref"], "k--", label="lane center (reference)")
    car_line, = ax_path.plot([], [], "b-", label="vehicle trajectory")
    ax_path.set_xlim(0, log["x"][-1])
    ax_path.set_ylim(min(log["y"].min(), log["y_ref"].min()) - 1, max(log["y"].max(), log["y_ref"].max()) + 1)
    ax_path.set_xlabel("x [m]"); ax_path.set_ylabel("y [m]"); ax_path.legend(loc="upper right")
    ax_path.set_title("Steering PID: trajectory vs. lane center")

    cte_line, = ax_cte.plot([], [], "r-")
    ax_cte.set_xlim(0, log["t"][-1]); ax_cte.set_ylim(log["cte"].min() - 0.5, log["cte"].max() + 0.5)
    ax_cte.set_xlabel("t [s]"); ax_cte.set_ylabel("cross-track error [m]")

    v_line, = ax_v.plot([], [], "g-")
    ax_v.axhline(TARGET_SPEED, color="k", linestyle="--", linewidth=0.8)
    ax_v.set_xlim(0, log["t"][-1]); ax_v.set_ylim(0, max(log["v"].max(), TARGET_SPEED) + 1)
    ax_v.set_xlabel("t [s]"); ax_v.set_ylabel("speed [m/s]")
    ax_v.set_title("Speed PID: actual vs. target")

    fig.tight_layout()

    step = 3  # thin out frames for a smoother/faster animation

    def update(frame):
        i = frame * step
        car_line.set_data(log["x"][:i], log["y"][:i])
        cte_line.set_data(log["t"][:i], log["cte"][:i])
        v_line.set_data(log["t"][:i], log["v"][:i])
        return car_line, cte_line, v_line

    n_frames = len(log["t"]) // step
    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=20, blit=True)

    if save_path:
        anim.save(save_path, fps=30)
    else:
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-noise", action="store_true", help="disable sensor noise and slope disturbance")
    parser.add_argument("--duration", type=float, default=40.0)
    parser.add_argument("--save", type=str, default=None, help="save animation to this file instead of showing it")
    args = parser.parse_args()

    result = simulate(duration=args.duration, noise=not args.no_noise)
    print(f"final cross-track error: {result['cte'][-1]:.3f} m, final speed: {result['v'][-1]:.2f} m/s")
    animate(result, save_path=args.save)
