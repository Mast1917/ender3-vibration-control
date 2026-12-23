"""
Reference trajectories and motion profiles (trapezoidal and S-curve)

Parameters of the printer are in the header below and are shared by every controller.
Each generator returns arrays t, pos, vel, acc, jerk in SI units.
"""

import numpy as np
import matplotlib.pyplot as plt

# ==============================================================================
# HEADER CONFIG: SYSTEM PARAMETERS
# ==============================================================================
DT = 0.001  # Simulation timestep (seconds) -> 1 kHz sampling rate

# Robot Physical Parameters (SI Units: kg, N/m, Ns/m)
# Creality Ender-3 V2, MK8 hotend, 0.4 mm brass nozzle
M_MOTOR_X, M_MOTOR_Y, M_MOTOR_Z = 0.13, 0.13, 0.50     # Equivalent motor mass (kg)
M_NOZZLE_X, M_NOZZLE_Y, M_NOZZLE_Z = 0.40, 0.85, 1.20  # carriage, bed, gantry (kg)
B_MOTOR_X, B_MOTOR_Y, B_MOTOR_Z = 0.5, 0.5, 5.0        # Motor viscous damping (Ns/m)

# Timing Belt Elasticity & Internal Damping (X and Y axes)
K_BELT_X, K_BELT_Y = 8000.0, 8000.0  # Belt stiffness (N/m)
C_BELT_X, C_BELT_Y = 2.8, 2.8         # Belt internal damping (Ns/m)
GRAVITY = 9.81                         # Gravitational acceleration for Z-axis (m/s^2)

# Default Printer Kinematic Limits
V_MAX_DEFAULT = 0.30   # Maximum velocity (m/s) -> 300 mm/s
A_MAX_DEFAULT = 5.0    # Maximum acceleration (m/s^2) -> 5000 mm/s^2
J_MAX_DEFAULT = 150.0  # Maximum jerk for S-Curve profile (m/s^3)
# ==============================================================================


def generate_1d_profile(distance, v_max, a_max, j_max=None, profile_type="scurve", dt=DT):
    """
    Generates a 1D motion profile (position s, velocity v, acceleration a, jerk j)
    for a scalar displacement `distance` (meters).

    Parameters:
        profile_type : "trapezoidal" (step acceleration / infinite jerk) or
                       "scurve" (7-segment jerk-limited smooth profile).
    """
    if abs(distance) < 1e-9:
        return np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1)

    sign = np.sign(distance)
    dist = abs(distance)

    if profile_type == "trapezoidal" or j_max is None:
        t_acc = v_max / a_max
        d_acc = 0.5 * a_max * t_acc**2

        if 2 * d_acc > dist:
            # Triangular velocity profile (distance too short to reach v_max)
            t_acc = np.sqrt(dist / a_max)
            t_flat = 0.0
        else:
            t_flat = (dist - 2 * d_acc) / v_max

        t_total = 2 * t_acc + t_flat
        t = np.arange(0, t_total + dt, dt)
        a = np.zeros_like(t)

        for i, ti in enumerate(t):
            if ti < t_acc:
                a[i] = a_max
            elif ti < t_acc + t_flat:
                a[i] = 0.0
            elif ti <= t_total:
                a[i] = -a_max

        v = np.cumsum(a) * dt
        v[-1] = 0.0
        s = np.cumsum(v) * dt

        # Normalize to guarantee exact target displacement
        if s[-1] > 0:
            scale = dist / s[-1]
            s *= scale
            v *= scale
            a *= scale
        j = np.gradient(a, dt)

    elif profile_type == "scurve":
        # 7-Segment Jerk-Limited S-Curve Profile
        t_j = a_max / j_max
        if v_max < a_max * t_j:
            t_j = np.sqrt(v_max / j_max)
            a_lim = j_max * t_j
            t_a = 2 * t_j
        else:
            a_lim = a_max
            t_a = t_j + v_max / a_lim

        v_lim = a_lim * (t_a - t_j)
        d_acc = 0.5 * v_lim * t_a

        if 2 * d_acc > dist:
            # Scale down time intervals if distance is shorter than acceleration distance
            ratio = (dist / (2 * d_acc)) ** (1/3)
            t_j *= ratio
            t_a *= ratio
            a_lim = j_max * t_j
            t_flat = 0.0
        else:
            t_flat = (dist - 2 * d_acc) / v_lim

        t_total = 2 * t_a + t_flat
        t = np.arange(0, t_total + dt, dt)
        j = np.zeros_like(t)

        t1 = t_j
        t2 = t_a - t_j
        t3 = t_a
        t4 = t_a + t_flat
        t5 = t4 + t_j
        t6 = t4 + t_a - t_j
        t7 = t_total

        for i, ti in enumerate(t):
            if ti < t1:
                j[i] = j_max
            elif ti < t2:
                j[i] = 0.0
            elif ti < t3:
                j[i] = -j_max
            elif ti < t4:
                j[i] = 0.0
            elif ti < t5:
                j[i] = -j_max
            elif ti < t6:
                j[i] = 0.0
            elif ti <= t7:
                j[i] = j_max

        a = np.cumsum(j) * dt
        v = np.cumsum(a) * dt
        v[v < 0] = 0.0
        v[-1] = 0.0
        s = np.cumsum(v) * dt

        if s[-1] > 0:
            scale = dist / s[-1]
            s *= scale
            v *= scale
            a *= scale
            j *= scale
    else:
        raise ValueError("profile_type must be either 'trapezoidal' or 'scurve'")

    return sign * s, sign * v, sign * a, sign * j


def build_waypoint_trajectory(waypoints, v_max=V_MAX_DEFAULT, a_max=A_MAX_DEFAULT,
                              j_max=J_MAX_DEFAULT, profile_type="scurve", dt=DT):
    """
    Connects a sequence of 3D waypoints [x, y, z] using exact-stop segments
    at each corner to deliberately excite sharp-corner belt vibrations.
    """
    waypoints = np.asarray(waypoints, dtype=float)
    pos_list, vel_list, acc_list, jerk_list = [], [], [], []
    current_pos = waypoints[0].copy()

    for idx in range(1, len(waypoints)):
        target = waypoints[idx]
        delta = target - current_pos
        length = np.linalg.norm(delta)
        if length < 1e-9:
            continue

        direction = delta / length
        s, v, a, j = generate_1d_profile(length, v_max, a_max, j_max, profile_type, dt)

        start_idx = 0 if idx == 1 else 1
        pos_list.append(current_pos + np.outer(s[start_idx:], direction))
        vel_list.append(np.outer(v[start_idx:], direction))
        acc_list.append(np.outer(a[start_idx:], direction))
        jerk_list.append(np.outer(j[start_idx:], direction))
        current_pos = target.copy()

    pos = np.vstack(pos_list)
    vel = np.vstack(vel_list)
    acc = np.vstack(acc_list)
    jerk = np.vstack(jerk_list)
    t = np.arange(len(pos)) * dt

    return {"t": t, "pos": pos, "vel": vel, "acc": acc, "jerk": jerk}


# ==============================================================================
# 4 BENCHMARK TRAJECTORY SCENARIOS
# ==============================================================================

def traj_square(side=0.10, z_height=0.05, profile_type="scurve", v_max=V_MAX_DEFAULT, a_max=A_MAX_DEFAULT):
    """Scenario 1: Square Perimeter (tests sharp 90-degree corner excitation)."""
    wps = [
        [0.0,  0.0,  z_height],
        [side, 0.0,  z_height],
        [side, side, z_height],
        [0.0,  side, z_height],
        [0.0,  0.0,  z_height],
    ]
    return build_waypoint_trajectory(wps, v_max=v_max, a_max=a_max, profile_type=profile_type)


def traj_circle(radius=0.05, z_height=0.05, v_max=0.25, a_max=4.0, profile_type="scurve", dt=DT):
    """Scenario 2: Circular Path (tests continuous multi-axis X-Y synchronization)."""
    circumference = 2 * np.pi * radius
    s, v, a, j = generate_1d_profile(circumference, v_max, a_max, J_MAX_DEFAULT, profile_type, dt)

    theta = s / radius
    omega = v / radius
    alpha = a / radius
    jerk_ang = j / radius

    N = len(s)
    pos = np.zeros((N, 3))
    vel = np.zeros((N, 3))
    acc = np.zeros((N, 3))
    jerk = np.zeros((N, 3))

    pos[:, 0] = radius * np.cos(theta)
    pos[:, 1] = radius * np.sin(theta)
    pos[:, 2] = z_height

    vel[:, 0] = -radius * np.sin(theta) * omega
    vel[:, 1] =  radius * np.cos(theta) * omega

    acc[:, 0] = -radius * (np.cos(theta) * omega**2 + np.sin(theta) * alpha)
    acc[:, 1] =  radius * (-np.sin(theta) * omega**2 + np.cos(theta) * alpha)

    jerk[:, 0] = -radius * (-np.sin(theta)*omega**3 + 3*np.cos(theta)*omega*alpha + np.sin(theta)*jerk_ang)
    jerk[:, 1] =  radius * (-np.cos(theta)*omega**3 - 3*np.sin(theta)*omega*alpha + np.cos(theta)*jerk_ang)

    t = np.arange(N) * dt
    return {"t": t, "pos": pos, "vel": vel, "acc": acc, "jerk": jerk}


def traj_zigzag(width=0.08, step_y=0.005, num_passes=8, z_height=0.05,
                profile_type="scurve", v_max=V_MAX_DEFAULT, a_max=A_MAX_DEFAULT):
    """Scenario 3: Infill Zigzag (rapid back-and-forth reversals typical in 3D printing)."""
    wps = [[0.0, 0.0, z_height]]
    y = 0.0
    for i in range(num_passes):
        x_target = width if i % 2 == 0 else 0.0
        wps.append([x_target, y, z_height])
        if i < num_passes - 1:
            y += step_y
            wps.append([x_target, y, z_height])
    return build_waypoint_trajectory(wps, v_max=v_max, a_max=a_max, profile_type=profile_type)


def traj_speed_sweep(distance=0.10, acc_levels=(1.0, 3.0, 6.0, 10.0),
                     v_levels=(0.15, 0.25, 0.35, 0.45), profile_type="trapezoidal"):
    """Scenario 4: Speed & Acceleration Sweep (escalating aggressiveness to find vibration limits)."""
    sweep_dict = {}
    for v_m, a_m in zip(v_levels, acc_levels):
        label = f"v={v_m}_a={a_m}"
        wps = [[0.0, 0.0, 0.05], [distance, 0.0, 0.05], [0.0, 0.0, 0.05]]
        sweep_dict[label] = build_waypoint_trajectory(wps, v_max=v_m, a_max=a_m, profile_type=profile_type)
    return sweep_dict


if __name__ == "__main__":
    sq_trap = traj_square(profile_type="trapezoidal")
    sq_scurve = traj_square(profile_type="scurve")

    fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axs[0].plot(sq_trap["t"], sq_trap["pos"][:, 0], label="Trapezoidal X")
    axs[0].plot(sq_scurve["t"], sq_scurve["pos"][:, 0], "--", label="S-Curve X")
    axs[0].set_ylabel("Position (m)")
    axs[0].legend()

    axs[1].plot(sq_trap["t"], sq_trap["acc"][:, 0], label="Trapezoidal Acc")
    axs[1].plot(sq_scurve["t"], sq_scurve["acc"][:, 0], "--", label="S-Curve Acc")
    axs[1].set_ylabel("Acc (m/s^2)")
    axs[1].legend()

    axs[2].plot(sq_trap["t"], sq_trap["jerk"][:, 0], label="Trapezoidal Jerk")
    axs[2].plot(sq_scurve["t"], sq_scurve["jerk"][:, 0], "--", label="S-Curve Jerk")
    axs[2].set_ylabel("Jerk (m/s^3)")
    axs[2].set_xlabel("Time (s)")
    axs[2].legend()

    plt.tight_layout()
    plt.savefig("profile_comparison.png", dpi=150)
    print("Successfully generated profile_comparison.png!")
    print(f"Total Square S-Curve steps: {len(sq_scurve['t'])} steps ({sq_scurve['t'][-1]:.2f} s)")
