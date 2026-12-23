"""Metrik dan simulasi bersama untuk evaluasi akhir. Semua kontroler dinilai dengan fungsi yang sama.

contour_max_mm : jarak terjauh nozzle dari jalur yang diprogram
resid_vib_mm   : setengah ayunan puncak-ke-puncak, mulai 50 ms setelah PERINTAH selesai (setelah jeda shaper)
settle_ms      : lama setelah LINTASAN ASLI selesai sampai nozzle tetap dalam 0,05 mm (jeda shaper ikut dihitung)
"""
import numpy as np
import baselines as BL
import mpc_kalman as MPC
from belt_env import AXES, DT, DU_MAX, HOLD, BeltAxis

HOLD_MS = 300
# PID asli, dan PID yang disetel ulang untuk Ender-3 V2 (hasil penyetelan_pid.py)
PID_ASLI = {ax: (BL.KP[i], BL.KI[i], BL.KD[i]) for i, ax in enumerate("XY")}
PID_BARU = {"X": (7800.0, 50.0, 140.0), "Y": (4500.0, 50.0, 140.0)}


def mode_loop(axis, gain):
    """Frekuensi (rad/s) dan redaman mode terlambat dari loop tertutup PID + sabuk nominal."""
    from analysis import plant_step
    q, (kp, ki, kd) = AXES[axis], gain
    Ad, Bd = plant_step(q["mm"], q["mn"], q["k"], q["c"], q["b"])
    I7 = np.eye(7)                                    # xm vm xn vn, integral, kecepatan terfilter, encoder lama
    vf, itg = 0.6 * I7[5] + 0.4 / DT * (I7[0] - I7[6]), I7[4] - DT * I7[0]
    M = np.zeros((7, 7))
    M[:4, :4] = Ad
    M[:4] += np.outer(Bd, -kp * I7[0] + ki * itg - kd * vf)
    M[4], M[5], M[6] = itg, vf, I7[0]
    s = np.log(np.linalg.eigvals(M).astype(complex)) / DT
    s = min(s[s.imag > 1], key=abs)
    return abs(s), -s.real / abs(s)


def perintah(traj, shaper=None, gain=None):
    """Perintah [X, Y][pos, vel, acc]. gain=None: frekuensi shaper dari motor yang ditahan (rumus asli).
    gain diisi: frekuensi shaper dari mode loop tertutup PID tersebut."""
    tr = MPC.clean_traj(traj)
    cols = []
    for i, ax in enumerate("XY"):
        r = [tr[k][:, i] for k in ("pos", "vel", "acc")]
        if shaper:
            q = AXES[ax]
            m, k, c = q["mn"], q["k"], q["c"]
            if gain:
                w, z = mode_loop(ax, gain[ax])
                m, k, c = 1.0, w * w, 2 * z * w
            s = BL.ZVInputShaper(m, k, c, DT, mode=shaper)
            r = [s.shape_trajectory(x) for x in r]
        cols.append(r)
    n = max(len(r[0]) for r in cols)
    return [[np.pad(x, (0, n - len(x)), mode="edge") for x in r] for r in cols]


def jalankan(axis, ref, plants, gain=None, model=None, hold=HOLD_MS):
    """Satu sumbu pada banyak plant sekaligus. ref: satu referensi atau daftar referensi. Keluaran (waktu, plant)."""
    refs = ref if isinstance(ref, list) and len(ref) == len(plants) and np.ndim(ref[0][0]) else [ref] * len(plants)
    n = max(len(r[0]) for r in refs) + hold
    b = BeltAxis(axis, len(plants), n)
    if gain:
        b.kp, b.ki, b.kd = gain
    for j, pl in enumerate(plants):
        b.reset_one(j, refs[j], *pl)
    noz, u, du = np.empty((n, len(plants))), np.empty((n, len(plants))), np.zeros(len(plants))
    for i in range(n):
        if model is not None and i % HOLD == 0:
            b.du_last = du
            du = np.clip(model.predict(b.obs(), deterministic=True)[0][:, 0], -1, 1) * DU_MAX
        b.step(du)
        noz[i], u[i] = b.x[:, 2], b.u
    return noz, u


def nilai(traj, noz, u, n_cmd):
    """noz, u: (waktu, 2) untuk X dan Y dalam m dan N."""
    p, n = traj["pos"][:, :2] * 1e3, len(traj["t"])
    z = noz * 1e3
    ref = np.pad(p[1:], ((0, len(z) - n + 1), (0, 0)), mode="edge")
    path = p[np.append(True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-9)]
    a, d = path[:-1], np.diff(path, axis=0)
    L, con = (d**2).sum(1), []
    for q in np.array_split(z, 20):
        w = q[:, None] - a
        s = np.clip((w * d).sum(2) / L, 0, 1)
        con.append(np.sqrt(((w - s[..., None] * d) ** 2).sum(2).min(1)))
    con = np.concatenate(con)
    far = np.nonzero(np.linalg.norm(z - p[-1], axis=1) > 0.05)[0]
    last = far[-1] + 1 if len(far) else 0
    settle = np.nan if last == len(z) else max(0.0, (last + 1 - n) * DT * 1e3)
    return dict(contour_max_mm=con.max(), contour_rms_mm=np.sqrt((con**2).mean()),
                rmse_mm=np.sqrt(((ref - z) ** 2).sum(1).mean()), resid_vib_mm=np.ptp(z[n_cmd + 50:], axis=0).max() / 2,
                settle_ms=settle, u_rms_N=np.sqrt((u**2).mean()), u_max_N=np.abs(u).max())
