"""
Classical baselines: PID + feedforward, ZV and ZVD input shaping

Comparison with MPC and RL on the same plant and sensor: bandingkan_kontroler.py
"""

import numpy as np
import matplotlib.pyplot as plt
from trajectories import (
    DT, M_MOTOR_X, M_MOTOR_Y, M_MOTOR_Z,
    M_NOZZLE_X, M_NOZZLE_Y, M_NOZZLE_Z,
    B_MOTOR_X, B_MOTOR_Y, B_MOTOR_Z,
    K_BELT_X, K_BELT_Y, C_BELT_X, C_BELT_Y,
    GRAVITY, traj_square
)

# ==============================================================================
# HEADER CONFIG: BASELINE CONTROLLER TUNING
# ==============================================================================
# PID Feedback Gains for [X, Y, Z] axes
KP = np.array([1800.0, 2200.0, 3000.0])
KI = np.array([50.0,   50.0,   100.0])
KD = np.array([45.0,   55.0,   80.0])

# Motor Actuator Force Saturation Limits (Newtons)
F_MAX = np.array([60.0, 60.0, 60.0])
# ==============================================================================


class DummyBeltRobotSim:
    """
    3-DOF physics simulator (2-mass spring-damper for X/Y, rigid leadscrew for Z).
    """
    def __init__(self, dt=DT, m_nozzle_scale=1.0, k_belt_scale=1.0):
        self.dt = dt
        self.m_m = np.array([M_MOTOR_X, M_MOTOR_Y, M_MOTOR_Z])
        self.m_n = np.array([M_NOZZLE_X, M_NOZZLE_Y, M_NOZZLE_Z]) * m_nozzle_scale
        self.b_m = np.array([B_MOTOR_X, B_MOTOR_Y, B_MOTOR_Z])
        self.k_b = np.array([K_BELT_X, K_BELT_Y, 0.0]) * k_belt_scale
        self.c_b = np.array([C_BELT_X, C_BELT_Y, 0.0])
        self.reset()

    def reset(self, init_pos=None):
        p0 = np.zeros(3) if init_pos is None else np.array(init_pos, dtype=float)
        self.p_motor = p0.copy()
        self.v_motor = np.zeros(3)
        self.p_nozzle = p0.copy()
        self.v_nozzle = np.zeros(3)
        return self.get_state()

    def get_state(self):
        return {
            "p_motor": self.p_motor.copy(),
            "v_motor": self.v_motor.copy(),
            "p_nozzle": self.p_nozzle.copy(),
            "v_nozzle": self.v_nozzle.copy(),
        }

    def step(self, force_cmd):
        u = np.clip(force_cmd, -F_MAX, F_MAX)

        # X and Y Axes: Two-Mass Elastic Belt Dynamics
        for ax in [0, 1]:
            f_belt = self.k_b[ax] * (self.p_motor[ax] - self.p_nozzle[ax]) + \
                     self.c_b[ax] * (self.v_motor[ax] - self.v_nozzle[ax])

            a_m = (u[ax] - self.b_m[ax] * self.v_motor[ax] - f_belt) / self.m_m[ax]
            a_n = f_belt / self.m_n[ax]

            self.v_motor[ax] += a_m * self.dt
            self.p_motor[ax] += self.v_motor[ax] * self.dt
            self.v_nozzle[ax] += a_n * self.dt
            self.p_nozzle[ax] += self.v_nozzle[ax] * self.dt

        # Z Axis: Rigid Leadscrew with Gravity Load
        m_z_tot = self.m_m[2] + self.m_n[2]
        a_z = (u[2] - self.b_m[2] * self.v_motor[2] - m_z_tot * GRAVITY) / m_z_tot
        self.v_motor[2] += a_z * self.dt
        self.p_motor[2] += self.v_motor[2] * self.dt
        self.v_nozzle[2] = self.v_motor[2]
        self.p_nozzle[2] = self.p_motor[2]

        return self.get_state()


class PIDFeedforwardController:
    """
    Classical Baseline 1: Motor-Encoder Feedback PID + Rigid-Body Dynamics Feedforward.
    """
    def __init__(self, kp=KP, ki=KI, kd=KD, dt=DT):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt
        self.m_total = np.array([
            M_MOTOR_X + M_NOZZLE_X,
            M_MOTOR_Y + M_NOZZLE_Y,
            M_MOTOR_Z + M_NOZZLE_Z
        ])
        self.b_total = np.array([B_MOTOR_X, B_MOTOR_Y, B_MOTOR_Z])
        self.integral_err = np.zeros(3)

    def reset(self):
        self.integral_err = np.zeros(3)

    def compute(self, state, p_ref, v_ref, a_ref):
        # Realistic sensor assumption: feedback uses motor encoder only (no direct nozzle sensor)
        err = p_ref - state["p_motor"]
        d_err = v_ref - state["v_motor"]
        self.integral_err += err * self.dt

        u_fb = self.kp * err + self.ki * self.integral_err + self.kd * d_err
        u_ff = self.m_total * a_ref + self.b_total * v_ref
        u_ff[2] += self.m_total[2] * GRAVITY  # Gravity compensation on Z-axis

        return np.clip(u_fb + u_ff, -F_MAX, F_MAX)


class ZVInputShaper:
    """
    Classical Baseline 2: Zero-Vibration (ZV) and Zero-Vibration-Derivative (ZVD) Input Shaper.
    Computes impulse amplitudes and time delays analytically from nominal belt parameters.
    """
    def __init__(self, m_nozzle, k_belt, c_belt, dt=DT, mode="ZV"):
        self.dt = dt
        wn = np.sqrt(k_belt / m_nozzle)
        zeta = c_belt / (2.0 * np.sqrt(k_belt * m_nozzle))
        wd = wn * np.sqrt(max(1e-6, 1.0 - zeta**2))

        K = np.exp(-zeta * np.pi / np.sqrt(max(1e-6, 1.0 - zeta**2)))
        delta_t = np.pi / wd

        if mode.upper() == "ZV":
            self.amps = np.array([1.0 / (1.0 + K), K / (1.0 + K)])
            self.delays = np.array([0, int(round(delta_t / dt))])
        elif mode.upper() == "ZVD":
            denom = (1.0 + K) ** 2
            self.amps = np.array([1.0 / denom, (2.0 * K) / denom, (K ** 2) / denom])
            self.delays = np.array([0, int(round(delta_t / dt)), int(round(2.0 * delta_t / dt))])
        else:
            raise ValueError("Shaper mode must be 'ZV' or 'ZVD'")

        self.wn = wn
        self.zeta = zeta

    def shape_trajectory(self, traj_1d):
        """Convolves a 1D reference array with the discrete shaper impulse sequence."""
        max_delay = self.delays[-1]
        padded = np.pad(traj_1d, (0, max_delay), mode="edge")
        shaped = np.zeros_like(padded)

        for amp, d in zip(self.amps, self.delays):
            shifted = np.roll(padded, d)
            shifted[:d] = padded[0]
            shaped += amp * shifted

        return shaped


def run_baseline_experiment(traj, use_shaper=False, shaper_mode="ZV",
                            m_nozzle_scale=1.0, k_belt_scale=1.0):
    """
    Executes a full closed-loop simulation for a given trajectory dictionary
    using either PID+FF or ZV/ZVD Input Shaping + PID+FF.
    """
    pos_ref = traj["pos"].copy()
    vel_ref = traj["vel"].copy()
    acc_ref = traj["acc"].copy()
    acc_ref[-1] = 0.0  # robot is at rest at the last sample, otherwise the shaper pads a constant force

    if use_shaper:
        shaper_x = ZVInputShaper(M_NOZZLE_X, K_BELT_X, C_BELT_X, DT, mode=shaper_mode)
        shaper_y = ZVInputShaper(M_NOZZLE_Y, K_BELT_Y, C_BELT_Y, DT, mode=shaper_mode)

        px = shaper_x.shape_trajectory(pos_ref[:, 0])
        py = shaper_y.shape_trajectory(pos_ref[:, 1])
        max_len = max(len(px), len(py))

        def pad_to(arr, target_len):
            return np.pad(arr, (0, target_len - len(arr)), mode="edge")

        pos_cmd = np.column_stack([
            pad_to(px, max_len),
            pad_to(py, max_len),
            pad_to(pos_ref[:, 2], max_len)
        ])
        vel_cmd = np.column_stack([
            pad_to(shaper_x.shape_trajectory(vel_ref[:, 0]), max_len),
            pad_to(shaper_y.shape_trajectory(vel_ref[:, 1]), max_len),
            pad_to(vel_ref[:, 2], max_len)
        ])
        acc_cmd = np.column_stack([
            pad_to(shaper_x.shape_trajectory(acc_ref[:, 0]), max_len),
            pad_to(shaper_y.shape_trajectory(acc_ref[:, 1]), max_len),
            pad_to(acc_ref[:, 2], max_len)
        ])
    else:
        pos_cmd, vel_cmd, acc_cmd = pos_ref, vel_ref, acc_ref

    # Append 0.2 s stationary dwell time at the end to measure residual vibration
    hold_steps = int(0.2 / DT)
    pos_cmd = np.vstack([pos_cmd, np.repeat(pos_cmd[-1:], hold_steps, axis=0)])
    vel_cmd = np.vstack([vel_cmd, np.zeros((hold_steps, 3))])
    acc_cmd = np.vstack([acc_cmd, np.zeros((hold_steps, 3))])

    sim = DummyBeltRobotSim(DT, m_nozzle_scale=m_nozzle_scale, k_belt_scale=k_belt_scale)
    ctrl = PIDFeedforwardController(dt=DT)
    state = sim.reset(init_pos=pos_cmd[0])

    N = len(pos_cmd)
    hist_nozzle = np.zeros((N, 3))
    hist_motor = np.zeros((N, 3))
    hist_force = np.zeros((N, 3))

    for i in range(N):
        u = ctrl.compute(state, pos_cmd[i], vel_cmd[i], acc_cmd[i])
        state = sim.step(u)
        hist_nozzle[i] = state["p_nozzle"]
        hist_motor[i] = state["p_motor"]
        hist_force[i] = u

    return {
        "t": np.arange(N) * DT,
        "p_nozzle": hist_nozzle,
        "p_motor": hist_motor,
        "p_cmd": pos_cmd,
        "force": hist_force,
    }


if __name__ == "__main__":
    sq = traj_square(side=0.10, profile_type="trapezoidal", v_max=0.40, a_max=10.0)

    # Run 4 benchmark cases (Nominal vs. +30% Nozzle Mass & -20% Belt Stiffness Mismatch)
    cases = {
        "PID+FF (Nominal)": run_baseline_experiment(sq, use_shaper=False),
        "ZV + PID+FF (Nominal)": run_baseline_experiment(sq, use_shaper=True, shaper_mode="ZV"),
        "ZV + PID+FF (Mismatch)": run_baseline_experiment(
            sq, use_shaper=True, shaper_mode="ZV", m_nozzle_scale=1.3, k_belt_scale=0.8
        ),
        "ZVD + PID+FF (Mismatch)": run_baseline_experiment(
            sq, use_shaper=True, shaper_mode="ZVD", m_nozzle_scale=1.3, k_belt_scale=0.8
        ),
    }

    # Print quantitative evaluation table for IEEE report
    print("\n" + "="*78)
    print(f"{'Controller Case':<26} | {'RMSE (mm)':>10} | {'Max Err (mm)':>12} | {'Res. Vib (mm)':>13} | {'Time (s)':>8}")
    print("-"*78)

    hold_steps = int(0.2 / DT)
    errors_x = {}

    for name, res in cases.items():
        err_vec = (res["p_cmd"] - res["p_nozzle"]) * 1000.0  # Convert to mm
        err_norm = np.linalg.norm(err_vec[:, :2], axis=1)
        rmse = np.sqrt(np.mean(err_norm**2))
        max_err = np.max(err_norm)
        res_vib = np.max(err_norm[-hold_steps:])
        cycle_time = res["t"][-1] - 0.2
        errors_x[name] = err_vec[:, 0]
        print(f"{name:<26} | {rmse:10.3f} | {max_err:12.3f} | {res_vib:13.4f} | {cycle_time:8.3f}")
    print("="*78 + "\n")

    # Generate 2-panel comparison figure
    fig, axs = plt.subplots(2, 1, figsize=(9.5, 8))

    # Panel 1: Zoomed view of sharp bottom-right corner (100 mm, 0 mm)
    axs[0].plot(sq["pos"][:, 0]*1000, sq["pos"][:, 1]*1000, "k--", linewidth=1.5, label="Reference Corner")
    styles = ["-", "-", "--", "-."]
    for (name, res), st in zip(cases.items(), styles):
        axs[0].plot(res["p_nozzle"][:, 0]*1000, res["p_nozzle"][:, 1]*1000, linestyle=st, label=name)
    axs[0].set_xlim(93, 104)
    axs[0].set_ylim(-2.5, 11)
    axs[0].set_xlabel("X Position (mm)")
    axs[0].set_ylabel("Y Position (mm)")
    axs[0].set_title("Sharp Corner Trajectory (100 mm, 0 mm): PID+FF vs. ZV & ZVD Input Shaping")
    axs[0].legend(loc="upper left")
    axs[0].grid(True)

    # Panel 2: X-axis tracking error & residual vibration over time
    for (name, res), st in zip(cases.items(), styles):
        axs[1].plot(res["t"], errors_x[name], linestyle=st, label=name)
    axs[1].set_xlabel("Time (s)")
    axs[1].set_ylabel("X Tracking Error (mm)")
    axs[1].set_title("Nozzle X-Axis Tracking Error & Residual Vibration")
    axs[1].legend(loc="lower right")
    axs[1].grid(True)

    plt.tight_layout()
    plt.savefig("baseline_comparison.png", dpi=150)
    print("Successfully updated baseline_comparison.png!")
