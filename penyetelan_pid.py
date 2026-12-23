"""Setel ulang Kp dan Kd PID+FF untuk parameter Ender-3 V2.

Gerakan dan plant validasinya sama dengan yang dipakai memilih policy RL (12 gerakan acak, bukan lintasan uji).
Ki tetap 50. Syarat: loop stabil sampai kekakuan 38,5 kN/m.
"""
import numpy as np
from metrik import PID_ASLI, jalankan
from train_rl import VAL

PL = [((1, 1, 1), (1.3, 0.8, 1), (0.7, 1.2, 1))[j % 3] for j in range(12)]


def rmse(axis, gain):
    noz, u = jalankan(axis, VAL, PL, gain, hold=100)
    e = []
    for j, r in enumerate(VAL):
        n = len(r[0]) + 100
        ref = np.pad(r[0][1:], (0, 101), mode="edge")
        e.append(np.sqrt(np.mean((ref - noz[:n, j]) ** 2)) * 1e3)
    k, _ = jalankan(axis, VAL[:1], [(1, 38500 / 8000, 1)], gain, hold=100)
    ok = np.isfinite(e).all() and np.abs(k).max() < 1 and np.ptp(k[-50:]) < 1e-3
    return np.mean(e) if ok else np.inf


if __name__ == "__main__":
    for ax in "XY":
        print(ax, "asli", PID_ASLI[ax], "RMSE validasi %.4f mm" % rmse(ax, PID_ASLI[ax]))
        lo, hi = np.log([1000, 30]), np.log([16000, 220])
        for putaran in range(3):                      # grid 7 x 7 yang diperhalus tiga kali
            grid = [np.exp([a, b]) for a in np.linspace(lo[0], hi[0], 7) for b in np.linspace(lo[1], hi[1], 7)]
            v = [rmse(ax, (kp, 50.0, kd)) for kp, kd in grid]
            c, w = np.log(grid[int(np.argmin(v))]), (hi - lo) / 5
            lo, hi = c - w / 2, c + w / 2
        kp, kd = grid[int(np.argmin(v))]
        g = (round(kp, -2), 50.0, round(kd, -1))
        print(ax, "baru", g, "RMSE validasi %.4f mm" % rmse(ax, g))
