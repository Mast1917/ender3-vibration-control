"""Evaluasi akhir semua kontroler dengan metrik.py. Hasil di hasil_akhir/ (metrik_lengkap.csv, kekakuan.csv).

27 plant uji: massa 0,7 / 1 / 1,3, kekakuan 0,8 / 1 / 1,2, redaman 0,5 / 1 / 1,5 kali nilai nominal.
"(retuned)" memakai PID yang disetel ulang untuk Ender-3 V2 dan frekuensi shaper dari loop tertutupnya.
"""
import csv
import itertools
import os
import numpy as np
import torch
from stable_baselines3 import PPO
import mpc_kalman as MPC
from eval_rl import TRAJ
from metrik import PID_ASLI, PID_BARU, jalankan, nilai, perintah

PLANT27 = list(itertools.product((0.7, 1.0, 1.3), (0.8, 1.0, 1.2), (0.5, 1.0, 1.5)))
LENGKAP = ("square_nominal", "square_aggressive", "zigzag_aggressive", "circle")     # diuji pada 27 plant
KS = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 25, 30, 38.5]                   # kN/m
KLASIK = {"PID+FF": (None, PID_ASLI, False), "ZV": ("ZV", PID_ASLI, False), "ZVD": ("ZVD", PID_ASLI, False),
          "PID+FF (retuned)": (None, PID_BARU, True), "ZV (retuned)": ("ZV", PID_BARU, True),
          "ZVD (retuned)": ("ZVD", PID_BARU, True)}


def uji(traj, plants, policy):
    """Semua kontroler pada satu lintasan. Menghasilkan (nama, seed, plant, metrik)."""
    for nama, (mode, gain, baru) in KLASIK.items():
        cmd = perintah(traj, mode, gain if baru else None)
        o = [jalankan(ax, tuple(cmd[i]), plants, gain[ax]) for i, ax in enumerate("XY")]
        for j, pl in enumerate(plants):
            yield nama, 0, pl, nilai(traj, *(np.stack([o[0][q][:, j], o[1][q][:, j]], 1) for q in (0, 1)), len(cmd[0][0]))
    for pl in plants:
        r = MPC.run_mpc_experiment(traj, None, *pl, hold=0.3)
        yield "MPC+KF", 0, pl, nilai(traj, r["p_nozzle"][:, :2], r["force"][:, :2], len(traj["t"]))
    cmd = perintah(traj)
    for (nama, seed), m in policy.items():
        o = [jalankan(ax, tuple(cmd[i]), plants, None, m[ax]) for i, ax in enumerate("XY")]
        for j, pl in enumerate(plants):
            yield nama, seed, pl, nilai(traj, *(np.stack([o[0][q][:, j], o[1][q][:, j]], 1) for q in (0, 1)), len(traj["t"]))


def tulis(nama, rows):
    with open(f"hasil_akhir/{nama}", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.makedirs("hasil_akhir", exist_ok=True)
    policy = {(n, s): {ax: PPO.load(f"models/ppo_{ax}_{tag}_s{s}", device="cpu") for ax in "XY"}
              for n, tag in (("RL+KF", "kf-dr"), ("RL+KF no DR", "kf-nodr")) for s in range(3)}
    rows = []
    for tn, tr in TRAJ.items():
        for nama, seed, pl, m in uji(tr, PLANT27 if tn in LENGKAP else [(1.0, 1.0, 1.0)], policy):
            rows.append(dict(trajectory=tn, m_scale=pl[0], k_scale=pl[1], c_scale=pl[2], controller=nama, seed=seed,
                             **{k: round(float(v), 6) for k, v in m.items()}))
        print(tn, len(rows), flush=True)
    tulis("metrik_lengkap.csv", rows)
    sweep = [dict(k_kN_per_m=pl[1] * 8, controller=nama, seed=seed, **{k: round(float(v), 6) for k, v in m.items()})
             for nama, seed, pl, m in uji(TRAJ["square_aggressive"], [(1.0, k / 8, 1.0) for k in KS], policy)]
    tulis("kekakuan.csv", sweep)
    print("selesai", len(rows), len(sweep))
