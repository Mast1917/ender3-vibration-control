"""
Perbandingan PID+FF, ZV, ZVD, MPC+KF, dan RL+KF pada robot, sensor, lintasan, dan metrik yang sama.

Jalan : python bandingkan_kontroler.py
Hasil : hasil/perbandingan.csv, hasil/kekakuan.csv, hasil/ringkasan.txt, dan grafik di hasil/

Semua kontroler hanya membaca encoder motor (12,5 um). Galat dihitung terhadap lintasan asli.
RL memakai tiga model (seed 0, 1, 2), hasilnya rata-rata dan simpangan baku.
"""
import csv
import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import baselines as BL
import mpc_kalman as MPC
from belt_env import AXES, DT, rollout
from eval_rl import PLANTS, TRAJ, metrics

HOLD = 0.3                                      # waktu diam setelah lintasan selesai [s]
NAMES = ["PID+FF", "ZV", "ZVD", "MPC+KF", "RL+KF"]
KEYS = ["rmse_mm", "contour_rmse_mm", "contour_max_mm", "resid_vib_mm", "finish_s", "u_rms_N", "u_max_N"]
LABEL = {"nominal": "Nominal", "m+30_k-20": "Mass +30%, k -20%", "m-30_k+20": "Mass -30%, k +20%",
         "c-50": "Damping -50%", "k_38500": "k = 38.5 kN/m"}
COLOR = {"PID+FF": "#737373", "ZV": "#009E73", "ZVD": "#8C8C00", "MPC+KF": "#D55E00", "RL+KF": "#0072B2"}


def shaped(traj, mode):
    """Perintah setelah input shaping. Sumbu dengan jeda lebih pendek ditahan di nilai akhirnya."""
    tr = MPC.clean_traj(traj)
    cols = []
    for i, ax in enumerate("XY"):
        q = AXES[ax]
        s = BL.ZVInputShaper(q["mn"], q["k"], q["c"], DT, mode=mode)
        cols.append([s.shape_trajectory(tr[k][:, i]) for k in ("pos", "vel", "acc")])
    n = max(len(c[0]) for c in cols)
    return [[np.pad(x, (0, n - len(x)), mode="edge") for x in c] for c in cols]


def simulate(name, traj, plant, model=None):
    """Kembalikan dua dict (X, Y) berisi ref, nozzle, motor, u per 1 ms, dan panjang perintah."""
    m, k, c = plant
    if name == "MPC+KF":
        r = MPC.run_mpc_experiment(traj, None, m, k, c, hold=HOLD)
        return [dict(ref=r["p_cmd"][:, i], nozzle=r["p_nozzle"][:, i], motor=r["p_motor"][:, i],
                     u=r["force"][:, i], ms=0.0) for i in (0, 1)], len(traj["t"])
    if name in ("ZV", "ZVD"):
        cmd = shaped(traj, name)
    else:
        cmd = [[traj[k][:, i] for k in ("pos", "vel", "acc")] for i in (0, 1)]
    out = [rollout(ax, tuple(cmd[i]), model[ax] if model else None, m, k, c, hold_s=HOLD) for i, ax in enumerate("XY")]
    n = len(out[0]["ref"])                       # galat selalu terhadap lintasan asli
    for i in (0, 1):
        p = traj["pos"][:, i]
        out[i]["ref"] = np.pad(p[1:], (0, n - len(p) + 1), mode="edge")
    return out, len(cmd[0][0])


def score(traj, out, n_cmd):
    m = metrics(traj, out)
    noz = np.stack([o["nozzle"] for o in out], 1) * 1e3
    m["resid_vib_mm"] = np.ptp(noz[n_cmd + 50:], axis=0).max() / 2
    far = np.nonzero(np.linalg.norm(noz - traj["pos"][-1, :2] * 1e3, axis=1) > 0.05)[0]
    m["finish_s"] = (far[-1] + 1) * DT           # nozzle terakhir kali di luar 0,05 mm dari titik akhir
    if far[-1] == len(noz) - 1:
        m["finish_s"] = np.nan                   # belum tenang sampai simulasi selesai
    return {k: float(m[k]) for k in KEYS}


def load_policies():
    return [{ax: PPO.load(f"models/ppo_{ax}_kf-dr_s{s}", device="cpu") for ax in "XY"} for s in range(3)]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"hasil/{name}.png", dpi=200)
    fig.savefig(f"hasil/{name}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.makedirs("hasil", exist_ok=True)
    pol = load_policies()
    rows, keep, log = [], {}, []

    def say(s=""):
        print(s, flush=True)
        log.append(s)

    for tn, tr in TRAJ.items():
        for pn, plant in PLANTS.items():
            for name in NAMES:
                runs = [simulate(name, tr, plant, m) for m in (pol if name == "RL+KF" else [None])]
                sc = [score(tr, *r) for r in runs]
                rows.append(dict(trajectory=tn, plant=pn, controller=name,
                                 **{k: np.mean([s[k] for s in sc]) for k in KEYS},
                                 **{k + "_sd": np.std([s[k] for s in sc]) for k in KEYS}))
                if tn == "square_aggressive":
                    keep[pn, name] = runs[0][0]
    with open("hasil/perbandingan.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows([{k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])

    def get(t, p, c):
        return next(r for r in rows if (r["trajectory"], r["plant"], r["controller"]) == (t, p, c))

    say("Contour max / contour RMS / RMSE / residual vibration (mm), finish time (s), peak force (N)")
    for t in TRAJ:
        for p in PLANTS:
            if p == "nominal" or t in ("square_aggressive", "zigzag_aggressive", "circle"):
                say(f"\n{t} | {p}")
                for c in NAMES:
                    r = get(t, p, c)
                    say(f"  {c:7s}{r['contour_max_mm']:9.3f}{r['contour_rmse_mm']:9.3f}{r['rmse_mm']:9.3f}"
                        f"{r['resid_vib_mm']:9.3f}{r['finish_s']:9.3f}{r['u_max_N']:8.1f}")

    # Sweep kekakuan sabuk asli, model di dalam kontroler tetap 8000 N/m
    ks = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 18, 20, 25, 30, 38.5]
    sq, sweep = TRAJ["square_aggressive"], []
    for name in ("PID+FF", "ZV", "MPC+KF", "RL+KF"):
        for k in ks:
            v = [score(sq, *simulate(name, sq, (1.0, k / 8, 1.0), m))["contour_max_mm"]
                 for m in (pol if name == "RL+KF" else [None])]
            sweep.append((name, k, np.mean(v), np.std(v)))
    with open("hasil/kekakuan.csv", "w", newline="") as f:
        csv.writer(f).writerows([("controller", "k_kN_per_m", "contour_max_mm", "sd"), *sweep])
    say("\nBelt stiffness sweep, aggressive square, contour max (mm)")
    say("  k (kN/m)" + "".join(f"{k:8g}" for k in ks))
    for name in ("PID+FF", "ZV", "MPC+KF", "RL+KF"):
        say(f"  {name:8s}" + "".join(f"{s[2]:8.2f}" for s in sweep if s[0] == name))
    with open("hasil/ringkasan.txt", "w") as f:
        f.write("\n".join(log) + "\n")

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.4})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    for a, p in zip(axs, ("nominal", "m+30_k-20")):
        a.plot(sq["pos"][:, 0] * 1e3, sq["pos"][:, 1] * 1e3, "k-", lw=0.8, label="Reference")
        for c in NAMES:
            o = keep[p, c]
            a.plot(o[0]["nozzle"] * 1e3, o[1]["nozzle"] * 1e3, color=COLOR[c], lw=1.3, label=c)
        a.set(xlim=(97.5, 102), ylim=(-0.5, 6), xlabel="X (mm)", title=LABEL[p])
    axs[0].set_ylabel("Y (mm)")
    axs[0].legend(fontsize=8)
    save(fig, "sudut")

    fig, axs = plt.subplots(2, 1, figsize=(7.2, 5), sharex=True)
    for a, key, lab in zip(axs, ("contour_max_mm", "resid_vib_mm"), ("Max. contour error (mm)", "Residual vibration (mm)")):
        for j, c in enumerate(NAMES):
            r = [get("square_aggressive", p, c) for p in PLANTS]
            sd = [x[key + "_sd"] for x in r] if c == "RL+KF" else None
            a.bar(np.arange(len(PLANTS)) + (j - 2) * 0.16, [x[key] for x in r], 0.15, yerr=sd, color=COLOR[c], label=c, capsize=2)
        a.set_xticks(range(len(PLANTS)), [LABEL[p] for p in PLANTS], fontsize=8)
        a.set_ylabel(lab)
        a.set_yscale("log")
    axs[0].axhline(0.4, color="k", ls="--", lw=0.8)
    axs[0].legend(ncol=5, fontsize=8)
    save(fig, "ketahanan")

    fig, (a, b) = plt.subplots(2, 1, figsize=(3.5, 4.4), sharex=True)
    for name in ("PID+FF", "ZV", "MPC+KF", "RL+KF"):
        v = np.array([s[1:] for s in sweep if s[0] == name], float)
        a.errorbar(v[:, 0], v[:, 1], v[:, 2] if name == "RL+KF" else None, color=COLOR[name], marker="o", ms=3, capsize=2, label=name)
    a.axvline(8, color="k", ls="--", lw=0.8)
    a.set(ylabel="Max. contour error (mm)", yscale="log")
    a.legend(fontsize=7)
    kr, ctrl = np.linspace(4, 40, 73), MPC.MPCController()
    for i, ax in enumerate("XY"):
        b.plot(kr, [MPC.closed_loop_radius(i, 1.0, k / 8, ctrl) for k in kr], label=f"Axis {ax}")
    b.axhline(1, color="k", ls="--", lw=0.8, label="Stability limit")
    b.set(xlabel="True belt stiffness (kN/m), model: 8 kN/m", ylabel="MPC spectral radius")
    b.legend(fontsize=7)
    save(fig, "kekakuan")
