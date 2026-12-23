"""Evaluate PID+FF and the RL policies on the benchmark trajectories (test set only).

Writes hasil/rl_results.csv (one row per controller, seed, trajectory, plant) and the figures.
"""
import csv, glob, os
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import trajectories as TR
from belt_env import DT, rollout

NOM = dict(v_max=0.18, a_max=3.0)      # printer limits
AGG = dict(v_max=0.40, a_max=10.0)     # aggressive case used in baselines.py
TRAJ = {
    "square_nominal": TR.traj_square(profile_type="scurve", **NOM),
    "square_aggressive": TR.traj_square(profile_type="trapezoidal", **AGG),
    "zigzag_nominal": TR.traj_zigzag(profile_type="scurve", **NOM),
    "zigzag_aggressive": TR.traj_zigzag(profile_type="trapezoidal", **AGG),
    "circle": TR.traj_circle(),
}
for _name, _t in TR.traj_speed_sweep().items():
    TRAJ["sweep_" + _name] = _t
for _t in TRAJ.values():
    _t["acc"][-1] = 0.0                # the robot is at rest at the last sample
PLANTS = {                             # (mass, stiffness, damping) scale
    "nominal": (1.0, 1.0, 1.0),
    "m+30_k-20": (1.3, 0.8, 1.0),
    "m-30_k+20": (0.7, 1.2, 1.0),
    "c-50": (1.0, 1.0, 0.5),
    "k_38500": (1.0, 38500 / 8000, 1.0),   # stiffness for a 49.4 Hz ringing frequency
}
FIELDS = ["controller", "seed", "trajectory", "plant", "rmse_mm", "max_err_mm", "contour_rmse_mm",
          "contour_max_mm", "resid_vib_mm", "settle_ms", "motion_time_s", "u_rms_N", "u_max_N", "compute_ms"]


def run_xy(traj, models, plant):
    """Run X and Y (Z is constant in every scenario). models=None gives PID+FF."""
    out = []
    for i, ax in enumerate("XY"):
        r = tuple(traj[k][:, i] for k in ("pos", "vel", "acc"))
        out.append(rollout(ax, r, models[ax] if models else None, *PLANTS[plant]))
    return out


def metrics(traj, o):
    n = len(traj["t"])
    ref = np.stack([o[0]["ref"], o[1]["ref"]], 1) * 1e3
    noz = np.stack([o[0]["nozzle"], o[1]["nozzle"]], 1) * 1e3
    e = np.linalg.norm(ref - noz, axis=1)
    path = traj["pos"][:, :2] * 1e3                         # contour error: distance to the path
    a, d = path[:-1], np.diff(path, axis=0)
    L = np.maximum((d**2).sum(1), 1e-18)
    c = np.empty(len(noz))
    for j, p in enumerate(noz):
        s = np.clip(((p - a) * d).sum(1) / L, 0, 1)
        c[j] = np.sqrt((((a + s[:, None] * d) - p) ** 2).sum(1).min())
    tail = noz[n + 50:]                                     # 50 ms after the reference stops
    bad = np.where(e[n:] > 0.05)[0]
    u = np.stack([o[0]["u"], o[1]["u"]], 1)
    return dict(rmse_mm=np.sqrt((e**2).mean()), max_err_mm=e.max(), contour_rmse_mm=np.sqrt((c**2).mean()),
                contour_max_mm=c.max(), resid_vib_mm=np.ptp(tail, axis=0).max() / 2,
                settle_ms=(bad[-1] + 1) * DT * 1e3 if len(bad) else 0.0, motion_time_s=traj["t"][-1],
                u_rms_N=np.sqrt((u**2).mean()), u_max_N=np.abs(u).max(), compute_ms=o[0]["ms"] + o[1]["ms"])


# label -> model file tag. "enc" policies see encoder errors only (no Kalman filter): ablation
TAGS = {"RL+KF (DR)": "kf-dr", "RL+KF (no DR)": "kf-nodr", "RL encoder only (DR)": "enc-dr"}


def evaluate(job):
    import torch
    torch.set_num_threads(1)
    lab, s = job
    m = None if lab == "PID+FF" else {
        ax: PPO.load(f"models/ppo_{ax}_{TAGS[lab]}_s{s}", device="cpu") for ax in "XY"}
    rows, keep = [], {}
    for tn, tr in TRAJ.items():
        for pn in PLANTS:
            o = run_xy(tr, m, pn)
            rows.append(dict(controller=lab, seed=s, trajectory=tn, plant=pn, **metrics(tr, o)))
            if tn == "square_aggressive" and s == 0:
                keep[lab, pn] = o
    return rows, keep


if __name__ == "__main__":
    os.makedirs("hasil", exist_ok=True)
    jobs = [("PID+FF", 0)]
    for lab, tag in TAGS.items():
        jobs += [(lab, int(f.split("_s")[-1][:-4])) for f in sorted(glob.glob(f"models/ppo_X_{tag}_s*.zip"))]
    rows, keep = [], {}
    with Pool(2) as pool:
        for a, b in pool.map(evaluate, jobs, chunksize=1):
            rows += a
            keep.update(b)
    with open("hasil/rl_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows([{k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in rows])

    labs = [l for l in ("PID+FF", *TAGS) if any(r["controller"] == l for r in rows)]
    def ms(l, t, p, k):
        v = [r[k] for r in rows if (r["controller"], r["trajectory"], r["plant"]) == (l, t, p)]
        return np.mean(v), np.std(v)
    for k in ("rmse_mm", "contour_rmse_mm", "contour_max_mm", "resid_vib_mm", "settle_ms", "u_max_N", "compute_ms"):
        print("\n" + k)
        for t in TRAJ:
            for p in PLANTS:
                if p == "nominal" or t == "square_aggressive":
                    print(f"  {t:22s}{p:11s}" + " | ".join("%s %.3f+-%.3f" % (l, *ms(l, t, p, k)) for l in labs))

    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    col = dict(zip(("PID+FF", *TAGS), ("#777777", "#0072B2", "#D55E00", "#CC79A7")))
    def save(fig, n):
        fig.tight_layout()
        fig.savefig(f"hasil/{n}.png", dpi=250)
        fig.savefig(f"hasil/{n}.pdf")
        plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.4), sharey=True)      # training curves
    for a, ax in zip(axs, "XY"):
        for l, tag in list(TAGS.items())[:2]:
            cs = [np.loadtxt(f, delimiter=",", skiprows=1) for f in sorted(glob.glob(f"models/ppo_{ax}_{tag}_s*_curve.csv"))]
            if cs:
                v = np.array([c[:, 1] for c in cs])
                a.plot(cs[0][:, 0] / 1e6, v.mean(0), color=col[l], label=l)
                a.fill_between(cs[0][:, 0] / 1e6, v.min(0), v.max(0), color=col[l], alpha=0.2, lw=0)
        a.set(title=f"{ax} axis", xlabel="Environment steps (million)", yscale="log")
    axs[0].set_ylabel("Validation RMSE,\nall plants (mm)")
    axs[0].legend()
    save(fig, "fig_training")

    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.8))                   # corner and error in time
    sq = TRAJ["square_aggressive"]["pos"] * 1e3
    axs[0].plot(sq[:, 0], sq[:, 1], "k--", lw=1, label="Reference")
    for l in labs:
        o = keep[l, "nominal"]
        axs[0].plot(o[0]["nozzle"] * 1e3, o[1]["nozzle"] * 1e3, color=col[l], lw=1.2, label=l)
        e = np.hypot(o[0]["ref"] - o[0]["nozzle"], o[1]["ref"] - o[1]["nozzle"]) * 1e3
        axs[1].plot(np.arange(len(e)) * DT, e, color=col[l], lw=1)
    axs[0].set(xlim=(97, 101.5), ylim=(-0.5, 4), xlabel="X (mm)", ylabel="Y (mm)", title="Corner at (100, 0) mm")
    axs[0].legend()
    axs[1].set(xlabel="Time (s)", ylabel="Nozzle error (mm)", title="Aggressive square, nominal plant")
    save(fig, "fig_corner")

    fig, axs = plt.subplots(2, 1, figsize=(7.1, 4.4), sharex=True)       # robustness
    for a, key, yl in zip(axs, ("rmse_mm", "resid_vib_mm"), ("Nozzle RMSE (mm)", "Residual vibration (mm)")):
        for j, l in enumerate(labs):
            v = np.array([ms(l, "square_aggressive", p, key) for p in PLANTS])
            a.bar(np.arange(len(PLANTS)) + (j - (len(labs) - 1) / 2) * 0.2, v[:, 0], 0.18, yerr=v[:, 1],
                  color=col[l], label=l, capsize=2, error_kw=dict(lw=0.8))
        a.set_xticks(range(len(PLANTS)), PLANTS)
        a.set_ylabel(yl)
        a.grid(axis="x", visible=False)
    axs[0].set_title("Aggressive square under model mismatch (mean and s.d. over 3 seeds)")
    axs[0].set_ylim(0, 1.5)
    axs[0].legend(ncol=4, loc="upper center")
    save(fig, "fig_robustness")
