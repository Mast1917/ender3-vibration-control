"""Mathematical analysis of the residual RL loop. Writes hasil/analysis.txt.

1. Two-mass model: natural frequencies and observability from the motor encoder.
2. The PID+FF loop as implemented (1 ms sampling, filtered encoder velocity) is a discrete linear
   system. Its spectral radius decides stability.
3. The residual du is a bounded input (|du| <= DU_MAX) of that loop. For a stable loop the extra nozzle
   motion is bounded by ||h||_1 * DU_MAX, with h the impulse response from du to the nozzle.
   This holds for ANY policy as long as the motor force does not saturate.
"""
import os
import numpy as np
import baselines as BL
from trajectories import DT

SUBSTEPS = 5                  # integration step = 0.2 ms, as in belt_env
H = DT / SUBSTEPS

PLANTS = {"nominal": (1, 1, 1), "m+30_k-20": (1.3, .8, 1), "m-30_k+20": (.7, 1.2, 1),
          "c-50": (1, 1, .5), "k_38500": (1, 38500 / 8000, 1)}


def plant_step(mm, mn, k, c, b):
    """Exact 1 ms map (x, u) -> x of the 5 semi-implicit Euler substeps used in belt_env."""
    M = np.eye(5)
    for _ in range(SUBSTEPS):
        S = np.eye(5)
        f = np.array([k, c, -k, -c, 0.0])                     # belt force
        S[1] += H / mm * (np.array([0, -b, 0, 0, 1.0]) - f)
        S[3] += H / mn * f
        S[0] += H * S[1]
        S[2] += H * S[3]
        M = S @ M
    return M[:4, :4], M[:4, 4]


def closed_loop(axis, plant):
    """State [xm vm xn vn, integral, filtered velocity, last encoder value], input du, zero reference."""
    from belt_env import AXES, V_FILT        # imported here so plant_step works without PyTorch
    q, (sm, sk, sc), i = AXES[axis], PLANTS[plant], AXES[axis]["i"]
    Ad, Bd = plant_step(q["mm"], q["mn"] * sm, q["k"] * sk, q["c"] * sc, q["b"])
    y = np.array([1.0, 0, 0, 0, 0, 0, 0])
    vf = (1 - V_FILT) * np.eye(7)[5] + V_FILT / DT * (y - np.eye(7)[6])
    integ = np.eye(7)[4] - DT * y
    u = -BL.KP[i] * y + BL.KI[i] * integ - BL.KD[i] * vf
    A = np.zeros((7, 7))
    A[:4, :4] = Ad
    A[:4] += np.outer(Bd, u)
    A[4], A[5], A[6] = integ, vf, y
    return A, np.r_[Bd, 0, 0, 0]


if __name__ == "__main__":
    from belt_env import AXES, DU_MAX, kalman_design
    os.makedirs("hasil", exist_ok=True)
    out = []
    for ax, q in AXES.items():
        mu = q["mm"] * q["mn"] / (q["mm"] + q["mn"])
        A = np.array([[0, 1, 0, 0], [-q["k"]/q["mm"], -(q["b"]+q["c"])/q["mm"], q["k"]/q["mm"], q["c"]/q["mm"]],
                      [0, 0, 0, 1], [q["k"]/q["mn"], q["c"]/q["mn"], -q["k"]/q["mn"], -q["c"]/q["mn"]]])
        O = np.vstack([np.array([1.0, 0, 0, 0]) @ np.linalg.matrix_power(A / 300, j) for j in range(4)])
        Ad, _, L = kalman_design(q["mm"], q["mn"], q["k"], q["c"], q["b"])
        rho = np.abs(np.linalg.eigvals(Ad @ (np.eye(4) - np.outer(L, [1, 0, 0, 0])))).max()
        out.append(f"Axis {ax}: free {np.sqrt(q['k']/mu)/2/np.pi:.1f} Hz, motor held {np.sqrt(q['k']/q['mn'])/2/np.pi:.1f} Hz, "
                   f"zeta {q['c']/2/np.sqrt(q['k']*mu):.3f}, observability rank {np.linalg.matrix_rank(O)}, "
                   f"Kalman error spectral radius {rho:.4f}")
        for p in PLANTS:
            A, B = closed_loop(ax, p)
            lam = np.linalg.eigvals(A)
            s = np.log(lam[np.abs(lam) > 1e-9].astype(complex)) / DT
            s = s[(s.imag > 1) & (s.imag < 600)]
            d = s[np.argmin(-s.real / abs(s))]
            x, l1 = B.copy(), 0.0
            for _ in range(20000):
                l1 += abs(x[2])
                x = A @ x
            out.append(f"  {p:10s} spectral radius {np.abs(lam).max():.5f} | least damped mode {abs(d)/2/np.pi:5.1f} Hz, "
                       f"zeta {-d.real/abs(d):.3f} | nozzle bound {l1*DU_MAX*1e3:.1f} mm for |du| <= {DU_MAX:.0f} N")
    n = 0
    for a, b in ((21, 64), (64, 64), (64, 1)):
        n += (a + 1) * b
    out.append(f"Actor: {n} parameters, one evaluation every 2 ms")
    print("\n".join(out))
    open("hasil/analysis.txt", "w").write("\n".join(out) + "\n")
