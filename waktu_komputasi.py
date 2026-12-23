"""Waktu hitung MPC dan RL per langkah kontrol 1 ms (X + Y), satu proses, satu thread, di komputer yang sama.

RL dihitung dua kali: lewat Stable-Baselines3 dan sebagai perkalian matriks biasa (bobot yang sama)."""
import time
import numpy as np
import torch
from stable_baselines3 import PPO
import mpc_kalman as MPC
from belt_env import HOLD, BeltAxis
from eval_rl import TRAJ

torch.set_num_threads(1)
tr = TRAJ["square_aggressive"]
t = MPC.run_mpc_experiment(tr, None, hold=0.3)["t_comp"][20:] * 1e3
print("MPC+KF (X, Y, Z)            median %.3f ms  p99 %.3f ms" % (np.median(t), np.percentile(t, 99)))
model = {a: PPO.load(f"models/ppo_{a}_kf-dr_s0", device="cpu") for a in "XY"}
W = {a: [p.detach().numpy().astype(float) for p in (*m.policy.mlp_extractor.policy_net.parameters(), *m.policy.action_net.parameters())]
     for a, m in model.items()}


def maju(w, o):
    return np.tanh(np.tanh(o @ w[0].T + w[1]) @ w[2].T + w[3]) @ w[4].T + w[5]


for nama, f in (("Stable-Baselines3", lambda a, o: model[a].predict(o, deterministic=True)[0]), ("matriks biasa", lambda a, o: maju(W[a], o))):
    n, d = len(tr["t"]), []
    b = {a: BeltAxis(a, 1, n + 1) for a in "XY"}
    for i, a in enumerate("XY"):
        b[a].reset_one(0, tuple(tr[k][:, i] for k in ("pos", "vel", "acc")))
    for i in range(0, n - HOLD, HOLD):
        s, du = time.perf_counter(), {}
        for a in "XY":
            du[a] = np.clip(f(a, b[a].obs())[:, 0], -1, 1) * 15
        d.append(1e3 * (time.perf_counter() - s))
        for a in "XY":
            b[a].du_last = du[a]
            b[a].step(du[a]), b[a].step(du[a])
    d = np.array(d[20:])
    print("RL+KF, %-18s  median %.3f ms  p99 %.3f ms per 2 ms" % (nama, np.median(d), np.percentile(d, 99)))
