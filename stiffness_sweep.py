#kode untuk menguji seberapa besar galat RL ketika stiffness belt sebenarnya berbeda dari 8000 N/m yang dipakai saat latihan. 
#stiffness ini divariasikan dari 5000 sampai 38.500 N/m
import csv
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
import eval_rl as E

K0 = 8000.0
KS = [5000, 6000, 7000, 8000, 9000, 10000, 12000, 14000, 17000, 20000, 25000, 30000, 38500]

if __name__ == "__main__":
    torch.set_num_threads(1)
    tr = E.TRAJ["square_aggressive"]
    sets = {"PID+FF": [None]}
    for lab, tag in list(E.TAGS.items())[:2]:
        sets[lab] = [{a: PPO.load(f"models/ppo_{a}_{tag}_s{s}", device="cpu") for a in "XY"} for s in range(3)]
    rows, res = [], {}
    for lab, ms in sets.items():
        for k in KS:
            E.PLANTS["sweep"] = (1.0, k / K0, 1.0)
            v = [E.metrics(tr, E.run_xy(tr, m, "sweep"))["rmse_mm"] for m in ms]
            res.setdefault(lab, []).append((np.mean(v), np.std(v)))
            rows.append((lab, k, round(np.mean(v), 4), round(np.std(v), 4)))
            print(*rows[-1], flush=True)
    with open("hasil/stiffness_sweep.csv", "w", newline="") as f:
        csv.writer(f).writerows([("controller", "k_N_per_m", "rmse_mm_mean", "rmse_mm_sd"), *rows])
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "legend.frameon": False})
    fig, a = plt.subplots(figsize=(3.5, 2.5))
    a.axvspan(0.8 * K0 / 1e3, 1.2 * K0 / 1e3, color="#0072B2", alpha=0.12, lw=0, label="Training range")
    for lab, c in zip(res, ("#777777", "#0072B2", "#D55E00")):
        m, s = np.array(res[lab]).T
        a.errorbar(np.array(KS) / 1e3, m, s, color=c, marker="o", ms=3, lw=1.2, capsize=2, label=lab)
    a.set(xlabel="True belt stiffness (kN/m)", ylabel="Nozzle RMSE (mm)")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("hasil/fig_stiffness.png", dpi=250)
    fig.savefig("hasil/fig_stiffness.pdf")
