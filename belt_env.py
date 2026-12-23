"""
Belt-axis simulator and RL environment.

Control law:  u = PID + feedforward + du,   du = policy output, |du| <= DU_MAX  (residual RL)

* Plant: two-mass belt model, one axis at a time (X and Y are decoupled).
* Integration: 0.2 ms steps. Controller: 1 ms. Policy: every 2 ms.
* Physical parameters come from the header of trajectories.py, PID gains and force limit
  from baselines.py, so there is one place to change each number.
* The policy only sees the motor encoder and the reference. The true nozzle position is used
  in the reward during training (simulation only), never in the observation.
* Observation "kf": motor and nozzle errors estimated by a steady-state Kalman filter that uses
  the NOMINAL model and the encoder. Observation "enc": last 4 encoder errors (ablation).
"""
import numpy as np
from scipy.linalg import expm, solve_discrete_are
import gymnasium as gym
from stable_baselines3.common.vec_env import VecEnv

import baselines as BL
import trajectories as TR

DT = TR.DT                    # controller period [s]
SUBSTEPS = 5                  # integration step = 0.2 ms
H = DT / SUBSTEPS
HOLD = 2                      # policy acts every HOLD controller steps (2 ms)
DU_MAX = 15.0                 # residual force limit [N]
ENC_RES = 0.040 / (200 * 16)  # encoder resolution [m] (40 mm/rev, 200 steps, 1/16)
V_FILT = 0.4                  # low-pass factor for the encoder velocity
PREVIEW = (0, 5, 10, 20, 30)  # reference preview [ms]
N_HIST = 4                    # past encoder errors in the observation
EP_LEN = 600                  # episode length [controller steps]
WINDOW = (-6, 0, 3, 6, 10, 15, 20, 30)   # reference samples for the "kf" observation [ms]
F_DIST = 3.0                  # Kalman process noise: random force on each mass [N]
PAD = max(PREVIEW) + 2
N_OBS = {"enc": 2 * N_HIST + 1 + 2 * len(PREVIEW), "kf": 5 + 2 * len(WINDOW)}

AXES = {
    "X": dict(i=0, mm=TR.M_MOTOR_X, mn=TR.M_NOZZLE_X, k=TR.K_BELT_X, c=TR.C_BELT_X, b=TR.B_MOTOR_X),
    "Y": dict(i=1, mm=TR.M_MOTOR_Y, mn=TR.M_NOZZLE_Y, k=TR.K_BELT_Y, c=TR.C_BELT_Y, b=TR.B_MOTOR_Y),
}


def random_reference(rng):
    """1-3 random point-to-point moves with pauses. Never uses the benchmark trajectories."""
    p, v, a, x = [], [], [], 0.0
    kind = "trapezoidal" if rng.random() < 0.6 else "scurve"
    vmax, amax = rng.uniform(0.10, 0.45), rng.uniform(2.0, 11.0)
    for _ in range(rng.integers(1, 4)):
        s, vv, aa, _ = TR.generate_1d_profile(
            rng.choice([-1, 1]) * rng.uniform(0.005, 0.10), vmax, amax, TR.J_MAX_DEFAULT, kind)
        w = int(rng.integers(0, 150))
        p += [x + s, np.full(w, x + s[-1])]
        v += [vv, np.zeros(w)]
        a += [aa, np.zeros(w)]
        x += s[-1]
    return np.concatenate(p), np.concatenate(v), np.concatenate(a)


def kalman_design(mm, mn, k, c, b):
    """Discrete model (1 ms) and steady-state Kalman gain, state [xm, vm, xn, vn], output xm."""
    A = np.array([[0, 1, 0, 0], [-k/mm, -(b+c)/mm, k/mm, c/mm], [0, 0, 0, 1], [k/mn, c/mn, -k/mn, -c/mn]])
    M = np.zeros((5, 5))
    M[:4, :4], M[1, 4] = A, 1 / mm
    M = expm(M * DT)
    Ad, Bd, C = M[:4, :4], M[:4, 4], np.array([[1.0, 0, 0, 0]])
    Q = np.diag([1e-14, (F_DIST / mm * DT) ** 2, 1e-14, (F_DIST / mn * DT) ** 2])
    R = np.array([[ENC_RES**2 / 12]])                   # quantisation noise variance
    P = solve_discrete_are(Ad.T, C.T, Q, R)
    return Ad, Bd, (P @ C.T / (C @ P @ C.T + R))[:, 0]


class BeltAxis:
    """n independent copies of one belt axis, with the PID+FF loop closed on the encoder."""

    def __init__(self, axis, n, length, obs_mode="kf"):
        q = AXES[axis]
        self.n, self.length = n, length
        self.mm, self.b = q["mm"], q["b"]
        self.mn0, self.k0, self.c0 = q["mn"], q["k"], q["c"]
        i = q["i"]
        self.kp, self.ki, self.kd = BL.KP[i], BL.KI[i], BL.KD[i]
        self.umax = BL.F_MAX[i]
        self.obs_mode = obs_mode
        self.Ad, self.Bd, self.L = kalman_design(self.mm, self.mn0, self.k0, self.c0, self.b)
        self.xh = np.zeros((n, 4))                   # Kalman prediction
        self.idx = np.arange(n)
        self.ref = np.zeros((n, 3, length + PAD))
        self.mn, self.k, self.c = np.full(n, self.mn0), np.full(n, self.k0), np.full(n, self.c0)
        self.x = np.zeros((n, 4))                    # xm, vm, xn, vn
        self.I, self.vf, self.y_last = np.zeros(n), np.zeros(n), np.zeros(n)
        self.du_last, self.u = np.zeros(n), np.zeros(n)
        self.he, self.hd = np.zeros((n, N_HIST)), np.zeros((n, N_HIST))
        self.t = np.zeros(n, int)

    def reset_one(self, i, reference, mn_scale=1.0, k_scale=1.0, c_scale=1.0):
        p, v, a = reference
        m = min(len(p), self.length + PAD)
        self.ref[i, 0], self.ref[i, 1:] = p[m - 1], 0.0
        self.ref[i, 0, :m], self.ref[i, 1, :m], self.ref[i, 2, :m] = p[:m], v[:m], a[:m]
        self.x[i] = self.xh[i] = (p[0], 0.0, p[0], 0.0)
        self.y_last[i] = np.round(p[0] / ENC_RES) * ENC_RES
        self.I[i] = self.vf[i] = self.du_last[i] = 0.0
        self.he[i] = self.hd[i] = 0.0
        self.t[i] = 0
        self.mn[i], self.k[i], self.c[i] = self.mn0 * mn_scale, self.k0 * k_scale, self.c0 * c_scale

    def encoder(self):
        return np.round(self.x[:, 0] / ENC_RES) * ENC_RES

    def estimate(self, y):
        return self.xh + np.outer(y - self.xh[:, 0], self.L)       # Kalman correction

    def step(self, du):
        """One controller step (1 ms). Returns true nozzle position and velocity error."""
        r = self.ref[self.idx, :, self.t]
        y = self.encoder()
        xf = self.estimate(y)
        self.vf += V_FILT * ((y - self.y_last) / DT - self.vf)
        self.y_last = y
        e, de = r[:, 0] - y, r[:, 1] - self.vf
        self.I += e * DT
        u = self.kp * e + self.ki * self.I + self.kd * de          # PID
        u += (self.mm + self.mn0) * r[:, 2] + self.b * r[:, 1]     # nominal feedforward
        self.u = np.clip(u + du, -self.umax, self.umax)
        self.xh = xf @ self.Ad.T + np.outer(self.u, self.Bd)       # Kalman prediction
        x = self.x
        for _ in range(SUBSTEPS):                                  # semi-implicit Euler
            f = self.k * (x[:, 0] - x[:, 2]) + self.c * (x[:, 1] - x[:, 3])
            x[:, 1] += H * (self.u - self.b * x[:, 1] - f) / self.mm
            x[:, 3] += H * f / self.mn
            x[:, 0] += H * x[:, 1]
            x[:, 2] += H * x[:, 3]
        self.he = np.roll(self.he, 1, 1)
        self.hd = np.roll(self.hd, 1, 1)
        self.he[:, 0], self.hd[:, 0] = e, de
        self.t += 1
        now = self.ref[self.idx, :, self.t]
        return now[:, 0] - x[:, 2], now[:, 1] - x[:, 3]

    def obs(self):
        if self.obs_mode == "kf":
            r, xf = self.ref[self.idx, :, self.t], self.estimate(self.encoder())
            parts = [np.stack([(r[:, 0] - xf[:, 0]) * 2e3, (r[:, 1] - xf[:, 1]) * 10,
                               (r[:, 0] - xf[:, 2]) * 2e3, (r[:, 1] - xf[:, 3]) * 10,
                               self.du_last / DU_MAX], 1)]
            for d in WINDOW:
                t = self.t + d
                parts.append(self.ref[self.idx, 1:, np.maximum(t, 0)] * (t >= 0)[:, None] * [3.0, 0.1])
            return np.concatenate(parts, 1).clip(-10, 10).astype(np.float32)
        parts = [self.he * 2e3, self.hd * 10.0, self.du_last[:, None] / DU_MAX]
        for d in PREVIEW:
            parts.append(self.ref[self.idx, 1:, self.t + d] * [3.0, 0.1])
        return np.concatenate(parts, 1).clip(-10, 10).astype(np.float32)


class BeltVecEnv(VecEnv):
    """Stable-Baselines3 vectorised environment (all copies in one numpy batch: fast on CPU)."""

    def __init__(self, axis="X", n_envs=64, seed=0, mass_range=0.3, stiff_range=0.2, damp_range=0.2, obs_mode="kf"):
        super().__init__(n_envs, gym.spaces.Box(-10, 10, (N_OBS[obs_mode],), np.float32),
                         gym.spaces.Box(-1, 1, (1,), np.float32))
        self.rng = np.random.default_rng(seed)
        self.ranges = (mass_range, stiff_range, damp_range)     # domain randomisation
        self.bank = [random_reference(self.rng) for _ in range(400)]
        self.ax = BeltAxis(axis, n_envs, EP_LEN, obs_mode)

    def _reset(self, i):
        s = [1 + self.rng.uniform(-r, r) for r in self.ranges]
        self.ax.reset_one(i, self.bank[self.rng.integers(len(self.bank))], *s)

    def reset(self):
        for i in range(self.num_envs):
            self._reset(i)
        return self.ax.obs()

    def step_async(self, actions):
        self.actions = np.clip(actions[:, 0], -1, 1)

    def step_wait(self):
        ax, du = self.ax, self.actions * DU_MAX
        reward = np.zeros(self.num_envs)
        for _ in range(HOLD):
            ep, ev = ax.step(du)
            ep = np.abs(ep) * 1e3                                       # [mm]
            reward -= (ep + 0.5 * np.minimum(ep**2, 9.0) + 2.0 * np.abs(ev)) / HOLD
        reward -= 0.02 * ((du - ax.du_last) / DU_MAX) ** 2 + 0.002 * self.actions**2
        ax.du_last = du
        done, obs = ax.t >= EP_LEN - 1, ax.obs()
        infos = [{} for _ in range(self.num_envs)]
        if done.any():
            for i in np.where(done)[0]:
                infos[i] = {"terminal_observation": obs[i].copy(), "TimeLimit.truncated": True}
                self._reset(i)
            obs = ax.obs()
        return obs, (0.1 * reward).astype(np.float32), done, infos

    def close(self): pass
    def get_attr(self, name, indices=None): return [getattr(self, name, None)] * self.num_envs
    def set_attr(self, name, value, indices=None): setattr(self, name, value)
    def env_method(self, name, *a, indices=None, **k): return [None] * self.num_envs
    def env_is_wrapped(self, wrapper, indices=None): return [False] * self.num_envs


def rollout(axis, reference, model=None, mn_scale=1.0, k_scale=1.0, c_scale=1.0, hold_s=0.3):
    """Closed-loop run of one axis. model=None gives plain PID+FF. Returns arrays per 1 ms step."""
    import time
    n = len(reference[0]) + int(hold_s / DT)
    enc = model is not None and model.observation_space.shape[0] == N_OBS["enc"]
    ax = BeltAxis(axis, 1, n, "enc" if enc else "kf")
    ax.reset_one(0, reference, mn_scale, k_scale, c_scale)
    du, out, ms = np.zeros(1), [], []
    for i in range(n):
        if model is not None and i % HOLD == 0:
            ax.du_last = du
            t0 = time.perf_counter()
            du = np.clip(model.predict(ax.obs(), deterministic=True)[0][:, 0], -1, 1) * DU_MAX
            ms.append(1e3 * (time.perf_counter() - t0))
        ax.step(du)
        out.append((ax.ref[0, 0, i + 1], ax.x[0, 2], ax.x[0, 0], ax.u[0], du[0]))
    ref, nozzle, motor, u, d = np.array(out).T
    return dict(ref=ref, nozzle=nozzle, motor=motor, u=u, du=d, ms=float(np.mean(ms)) if ms else 0.0)


if __name__ == "__main__":
    # Check against the MATLAB plant test: +30 N for 40 ms, then -30 N for 40 ms, axis X
    q, x, X = AXES["X"], np.zeros(4), []
    for i in range(1250):
        t = i * 2e-4
        u = 30.0 * (t < 0.04) - 30.0 * (0.04 <= t < 0.08)
        f = q["k"] * (x[0] - x[2]) + q["c"] * (x[1] - x[3])
        x[1] += 2e-4 * (u - q["b"] * x[1] - f) / q["mm"]
        x[3] += 2e-4 * f / q["mn"]
        x[0] += 2e-4 * x[1]
        x[2] += 2e-4 * x[3]
        X.append(x.copy())
    X = np.array(X) * 1e3
    print("nozzle peak %.1f mm at %.3f s, end %.1f mm | motor peak %.1f mm at %.3f s" % (
        X[:, 2].max(), X[:, 2].argmax() * 2e-4, X[-1, 2], X[:, 0].max(), X[:, 0].argmax() * 2e-4))
