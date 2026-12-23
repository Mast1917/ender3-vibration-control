"""
MPC + Kalman filter untuk robot Cartesian 3-DOF bersabuk (Creality Ender-3 V2)

Jalan  : python mpc_kalman.py          -> waktu komputasi, uji batas gaya/kecepatan, kestabilan
         python mpc_kalman.py --tune   -> sweep horizon dan bobot
Pakai  : from mpc_kalman import run_mpc_experiment
Perbandingan dengan PID, ZV, ZVD, dan RL ada di bandingkan_kontroler.py
"""
import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm, solve_discrete_are
import osqp
import baselines as B
import trajectories as T

# Parameter plant diambil dari header trajectories.py, sama untuk semua kontroler.
DT = T.DT
SUBSTEPS = 5                                    # fisika 0,2 ms (sama dengan MATLAB), kontrol 1 ms
F_MAX = B.F_MAX                                 # [N] 60 N per sumbu
V_MAX = np.array([0.50, 0.50, 0.10])            # [m/s] batas kecepatan motor (asumsi)
ENC_RES = np.array([12.5e-6, 12.5e-6, 2.5e-6])  # [m] 40 mm/3200 (X, Y) dan 8 mm/3200 (Z)

# ================= TUNING MPC DAN KALMAN FILTER =================
N_HORIZON = 40                                  # langkah prediksi (40 ms)
WEIGHTS = dict(pos=1 / (50e-6) ** 2,            # galat posisi nozzle, skala 50 um
               vel=1 / (5e-3) ** 2,             # galat kecepatan nozzle, skala 5 mm/s
               osc=1 / (6.3e-3) ** 2,           # osilasi: kecepatan motor - nozzle, skala 6,3 mm/s
               u=1 / 0.8 ** 2,                  # simpangan gaya dari feedforward, skala 0,8 N
               du=1 / 0.25 ** 2)                # perubahan gaya per langkah, skala 0,25 N
SLACK_WEIGHT = 1e9                              # penalti pelanggaran batas kecepatan (kendala lunak)
KF_FORCE_STD = 0.09                             # [N] derau proses gaya motor
KF_NOZZLE_STD = 11.0                            # [N] derau proses gaya nozzle (ketidakpastian massa dan sabuk)
KF_DIST_STD = 0.14                              # [N/langkah] random walk gangguan gaya motor


class BeltPlant:
    """Simulator 3-DOF, API sama dengan DummyBeltRobotSim, dengan sub-langkah 0,2 ms."""

    def __init__(self, dt=DT, m_nozzle_scale=1.0, k_belt_scale=1.0, c_belt_scale=1.0):
        self.h = dt / SUBSTEPS
        self.m_m = np.array([T.M_MOTOR_X, T.M_MOTOR_Y, T.M_MOTOR_Z])
        self.m_n = np.array([T.M_NOZZLE_X, T.M_NOZZLE_Y, T.M_NOZZLE_Z]) * m_nozzle_scale
        self.b_m = np.array([T.B_MOTOR_X, T.B_MOTOR_Y, T.B_MOTOR_Z])
        self.k_b = np.array([T.K_BELT_X, T.K_BELT_Y]) * k_belt_scale
        self.c_b = np.array([T.C_BELT_X, T.C_BELT_Y]) * c_belt_scale
        self.reset()

    def reset(self, init_pos=None):
        p0 = np.zeros(3) if init_pos is None else np.array(init_pos, dtype=float)
        self.p_m, self.p_n = p0.copy(), p0.copy()
        self.v_m, self.v_n = np.zeros(3), np.zeros(3)
        return self.get_state()

    def get_state(self):
        return dict(p_motor=self.p_m.copy(), v_motor=self.v_m.copy(),
                    p_nozzle=self.p_n.copy(), v_nozzle=self.v_n.copy())

    def step(self, force_cmd):
        u = np.clip(force_cmd, -F_MAX, F_MAX)
        m_z = self.m_m[2] + self.m_n[2]
        for _ in range(SUBSTEPS):
            f = self.k_b * (self.p_m[:2] - self.p_n[:2]) + self.c_b * (self.v_m[:2] - self.v_n[:2])
            a_m = (u[:2] - self.b_m[:2] * self.v_m[:2] - f) / self.m_m[:2]
            a_z = (u[2] - self.b_m[2] * self.v_m[2]) / m_z - T.GRAVITY
            self.v_m += self.h * np.append(a_m, a_z)
            self.v_n[:2] += self.h * f / self.m_n[:2]
            self.v_n[2] = self.v_m[2]
            self.p_m += self.h * self.v_m
            self.p_n += self.h * self.v_n
        return self.get_state()


def axis_model(ax):
    """Model nominal satu sumbu, diskret ZOH: A, B (gaya motor), E (gaya di nozzle).
    State X/Y: [xm, vm, xn, vn]; state Z: [z, vz]."""
    mm = (T.M_MOTOR_X, T.M_MOTOR_Y, T.M_MOTOR_Z)[ax]
    mn = (T.M_NOZZLE_X, T.M_NOZZLE_Y, T.M_NOZZLE_Z)[ax]
    b = (T.B_MOTOR_X, T.B_MOTOR_Y, T.B_MOTOR_Z)[ax]
    if ax == 2:
        Ac = np.array([[0, 1], [0, -b / (mm + mn)]])
        Bc = np.array([0, 1 / (mm + mn)])
        defl = 0.0
    else:
        k, c = (T.K_BELT_X, T.K_BELT_Y)[ax], (T.C_BELT_X, T.C_BELT_Y)[ax]
        Ac = np.array([[0, 1, 0, 0],
                       [-k / mm, -(b + c) / mm, k / mm, c / mm],
                       [0, 0, 0, 1],
                       [k / mn, c / mn, -k / mn, -c / mn]])
        Bc = np.array([0, 1 / mm, 0, 0])
        defl = mn / k                            # regangan sabuk per satuan percepatan
    n = len(Bc)
    M = expm(np.block([[Ac, Bc[:, None]], [np.zeros((1, n + 1))]]) * DT)
    Bw = np.array([0, 1 / (mm + mn)]) if ax == 2 else np.array([0, 0, 0, 1 / mn])
    Mw = expm(np.block([[Ac, Bw[:, None]], [np.zeros((1, n + 1))]]) * DT)
    return M[:n, :n], M[:n, n], Mw[:n, n], dict(m=mm + mn, b=b, defl=defl, g=T.GRAVITY if ax == 2 else 0.0)


class KalmanFilter:
    """KF tunak dari encoder motor saja. State ditambah gangguan gaya d di motor untuk menyerap mismatch."""

    def __init__(self, A, Bd, Ed, enc_res):
        n = len(Bd)
        self.A = np.block([[A, Bd[:, None]], [np.zeros((1, n)), np.eye(1)]])
        self.B = np.append(Bd, 0.0)
        C = np.eye(1, n + 1)
        Q = KF_FORCE_STD ** 2 * np.outer(self.B, self.B) + 1e-14 * np.eye(n + 1)
        Q += KF_NOZZLE_STD ** 2 * np.outer(np.append(Ed, 0), np.append(Ed, 0))
        Q[n, n] = KF_DIST_STD ** 2
        R = np.array([[enc_res ** 2 / 12]])      # varians derau kuantisasi
        P = solve_discrete_are(self.A.T, C.T, Q, R)
        self.K = (P @ C.T / (C @ P @ C.T + R)).ravel()

    def reset(self, p0):
        self.x = np.zeros(len(self.B))
        self.x[:-1:2] = p0                       # semua posisi = p0, kecepatan = 0, d = 0

    def correct(self, y):
        self.x = self.x + self.K * (y - self.x[0])
        return self.x

    def predict(self, u):
        self.x = self.A @ self.x + self.B * u


class AxisMPC:
    """MPC linear satu sumbu: J = pos + vel + osilasi + u + du + biaya terminal,
    dengan |u| <= u_max (keras) dan |v_motor| <= v_max (lunak)."""

    def __init__(self, ax, N, w, always_qp=False):
        A, Bd, Ed, self.par = axis_model(ax)
        self.N, self.always_qp = N, always_qp
        self.umax, self.vmax = F_MAX[ax], V_MAX[ax]
        self.kf = KalmanFilter(A, Bd, Ed, ENC_RES[ax])
        n = self.n = len(Bd)
        ip, iv = n - 2, n - 1                    # indeks posisi dan kecepatan nozzle
        Q = np.zeros((n, n))
        Q[ip, ip], Q[iv, iv] = w["pos"], w["vel"]
        if n == 4:
            e = np.array([0, 1, 0, -1.0])
            Q += w["osc"] * np.outer(e, e)
        P = solve_discrete_are(A, Bd[:, None], Q, np.array([[w["u"] + w["du"]]]))

        # Prediksi terkondensasi: X = Phi x0 + Gam (U + d)
        Phi, Gam, Ai = np.zeros((N * n, n)), np.zeros((N * n, N)), np.eye(n)
        resp = np.zeros((N, n))
        for i in range(N):
            resp[i] = Ai @ Bd
            Ai = A @ Ai
            Phi[i * n:(i + 1) * n] = Ai
        for i in range(N):
            for j in range(i + 1):
                Gam[i * n:(i + 1) * n, j] = resp[i - j]
        Qb = np.kron(np.eye(N), Q)
        Qb[-n:, -n:] = P
        D = np.eye(N) - np.eye(N, k=-1)
        H = Gam.T @ Qb @ Gam + w["u"] * np.eye(N) + w["du"] * D.T @ D
        self.H = (H + H.T) / 2
        self.GQ, self.Phi, self.gd = Gam.T @ Qb, Phi, Gam.sum(axis=1)
        self.wu, self.wdu = w["u"], w["du"]
        self.Pv, self.Gv = Phi[1::n], Gam[1::n]  # prediksi kecepatan motor
        self.gvd = self.Gv.sum(axis=1)
        self.Hinv = np.linalg.inv(self.H)

        Hs = sp.block_diag([sp.csc_matrix(self.H), sp.csc_matrix([[SLACK_WEIGHT]])], format="csc")
        one = np.ones((N, 1))
        Ac = sp.csc_matrix(np.block([[np.eye(N), 0 * one], [self.Gv, -one], [self.Gv, one],
                                     [np.zeros((1, N)), np.ones((1, 1))]]))
        inf, lim_u, lim_v = np.full(N, np.inf), np.full(N, self.umax), np.full(N, self.vmax)
        self.lo = np.concatenate([-lim_u, -inf, -lim_v, [0]])
        self.hi = np.concatenate([lim_u, lim_v, inf, [np.inf]])
        self.qp = osqp.OSQP()
        self.qp.setup(sp.triu(Hs, format="csc"), np.zeros(N + 1), Ac, self.lo, self.hi, verbose=False,
                      eps_abs=1e-4, eps_rel=1e-4, max_iter=4000)

    def reset(self, p0):
        self.kf.reset(p0)
        self.u_prev = self.par["m"] * self.par["g"]
        self.n_qp = self.n_fail = 0

    def compute(self, y, p, v, a):
        """y: encoder motor; p, v, a: referensi untuk N langkah ke depan."""
        x = self.kf.correct(y)
        x0, d, par, n, N = x[:-1], x[-1], self.par, self.n, self.N
        grav = par["m"] * par["g"]               # u_total = u + grav
        Xr = np.empty(N * n)
        Xr[n - 2::n], Xr[n - 1::n] = p, v
        if n == 4:
            Xr[0::n], Xr[1::n] = p + par["defl"] * a, v
        uff = par["m"] * a + par["b"] * v - d
        f = self.GQ @ (self.Phi @ x0 + self.gd * d - Xr) - self.wu * uff
        f[0] -= self.wdu * (self.u_prev - grav)
        U = -self.Hinv @ f
        v0 = self.Pv @ x0 + self.gvd * d
        # Solusi tanpa kendala yang ternyata layak = solusi optimal QP, jadi QP hanya dipanggil bila perlu
        violated = (np.abs(U + grav).max() > self.umax) or (np.abs(v0 + self.Gv @ U).max() > self.vmax)
        if violated or self.always_qp:
            self.n_qp += 1
            self.lo[:N], self.hi[:N] = -self.umax - grav, self.umax - grav
            self.hi[N:2 * N], self.lo[2 * N:3 * N] = self.vmax - v0, -self.vmax - v0
            self.qp.update(q=np.append(f, 0.0), l=self.lo, u=self.hi)
            r = self.qp.solve()
            if r.info.status in ("solved", "solved inaccurate"):
                U = r.x[:N]
            else:
                self.n_fail += 1
        u = float(np.clip(U[0] + grav, -self.umax, self.umax))
        self.kf.predict(u - grav)
        self.u_prev = u
        return u


class MPCController:
    def __init__(self, N=N_HORIZON, weights=None, always_qp=False):
        w = {**WEIGHTS, **(weights or {})}
        self.N = N
        self.axes = [AxisMPC(ax, N, w, always_qp) for ax in range(3)]

    def reset(self, p0):
        for ax, c in enumerate(self.axes):
            c.reset(p0[ax])

    def compute(self, y_enc, p, v, a):
        return np.array([c.compute(y_enc[i], p[:, i], v[:, i], a[:, i]) for i, c in enumerate(self.axes)])

    def nozzle_estimate(self):
        return np.array([c.kf.x[c.n - 2] for c in self.axes])


def clean_traj(traj):
    """Percepatan sampel terakhir dibuat nol (robot sudah berhenti), supaya padding shaper benar."""
    out = {k: v.copy() for k, v in traj.items()}
    out["acc"][-1] = 0.0
    return out


def run_mpc_experiment(traj, ctrl=None, m_nozzle_scale=1.0, k_belt_scale=1.0, c_belt_scale=1.0, hold=0.2):
    traj, ctrl = clean_traj(traj), ctrl or MPCController()
    n_hold, N = int(round(hold / DT)), ctrl.N
    pad = lambda x, last: np.vstack([x, np.repeat(last[None], n_hold + N + 1, axis=0)])
    p, v, a = pad(traj["pos"], traj["pos"][-1]), pad(traj["vel"], np.zeros(3)), pad(traj["acc"], np.zeros(3))
    L = len(p) - N - 1
    sim = BeltPlant(DT, m_nozzle_scale, k_belt_scale, c_belt_scale)
    state = sim.reset(p[0])
    ctrl.reset(np.round(p[0] / ENC_RES) * ENC_RES)
    h = {k: np.zeros((L, 3)) for k in ("p_nozzle", "p_motor", "v_motor", "p_est", "force")}
    t_comp = np.zeros(L)
    for i in range(L):
        y = np.round(state["p_motor"] / ENC_RES) * ENC_RES       # hanya encoder motor yang dibaca
        t0 = time.perf_counter()
        j = slice(i + 1, i + 1 + N)                              # prediksi dimulai dari sampel berikutnya
        u = ctrl.compute(y, p[j], v[j], a[j])
        t_comp[i] = time.perf_counter() - t0
        state = sim.step(u)
        for k in ("p_nozzle", "p_motor", "v_motor"):
            h[k][i] = state[k]
        h["p_est"][i], h["force"][i] = ctrl.nozzle_estimate(), u  # prediksi KF untuk waktu yang sama
    return dict(t=np.arange(L) * DT, p_cmd=p[1:L + 1], t_comp=t_comp, **h)


NOMINAL, MISMATCH = {}, dict(m_nozzle_scale=1.3, k_belt_scale=0.8)


def metrics(res, traj, hold=0.2):
    """Galat kontur dan getaran sisa bidang XY terhadap lintasan asli, dalam mm."""
    pn, ref = res["p_nozzle"][:, :2], traj["pos"][:, :2]
    path = ref[np.append(True, np.linalg.norm(np.diff(ref, axis=0), axis=1) > 1e-9)]
    s0, seg = path[:-1], np.diff(path, axis=0)
    cont = np.zeros(len(pn))
    for i, q in enumerate(pn):                   # jarak terdekat ke lintasan (galat kontur)
        tt = np.clip(np.sum((q - s0) * seg, 1) / np.sum(seg ** 2, 1), 0, 1)
        cont[i] = np.sqrt(np.min(np.sum((q - s0 - tt[:, None] * seg) ** 2, 1))) * 1e3
    end = pn[len(pn) - int(round(hold / DT)) + 50:] * 1e3
    return dict(cont_max=cont.max(), resvib=np.max(np.ptp(end, axis=0)) / 2)


def closed_loop_radius(ax, m_scale=1.0, k_scale=1.0, ctrl=None):
    """Radius spektral loop tertutup MPC + KF tanpa kendala aktif, state [plant, estimasi, u sebelumnya].
    Nilai < 1 berarti stabil. Plant asli boleh berbeda dari model nominal di dalam MPC."""
    from analysis import plant_step
    c = (ctrl or MPCController()).axes[ax]
    mm, mn = (T.M_MOTOR_X, T.M_MOTOR_Y)[ax], (T.M_NOZZLE_X, T.M_NOZZLE_Y)[ax]
    k, cb, b = (T.K_BELT_X, T.K_BELT_Y)[ax], (T.C_BELT_X, T.C_BELT_Y)[ax], (T.B_MOTOR_X, T.B_MOTOR_Y)[ax]
    Ap, Bp = plant_step(mm, mn * m_scale, k * k_scale, cb, b)
    h, K = c.Hinv[0], c.kf.K
    gain = np.append(h @ (c.GQ @ c.Phi), h @ (c.GQ @ c.gd) + c.wu * h.sum())
    corr = np.zeros((5, 10))                     # estimasi terkoreksi sebagai fungsi state gabungan
    corr[:, 0], corr[:, 4:9] = K, np.eye(5)
    corr[:, 4] -= K
    u = -gain @ corr
    u[9] += c.wdu * h[0]
    Z = np.zeros((10, 10))
    Z[:4, :4] = Ap
    Z[:4] += np.outer(Bp, u)
    Z[4:9] = c.kf.A @ corr + np.outer(c.kf.B, u)
    Z[9] = u
    return np.abs(np.linalg.eigvals(Z)).max()


def stability():
    print("\nKestabilan loop tertutup MPC + KF (radius spektral, stabil bila < 1)")
    for ax, name in enumerate("XY"):
        val = {f"m x{m:g}, k x{k:g}": closed_loop_radius(ax, m, k) for m, k in
               ((1, 1), (1.3, 0.8), (0.7, 1.2), (1, 38500 / 8000))}
        lo, hi = 1.0, 38500 / 8000               # cari kekakuan saat loop mulai tidak stabil
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if closed_loop_radius(ax, 1, mid) < 1 else (lo, mid)
        print(f"Sumbu {name}: " + " | ".join(f"{a}: {b:.4f}" for a, b in val.items())
              + f" | batas kekakuan sekitar {lo * T.K_BELT_X:.0f} N/m")


def tune(tr):
    print(f"{'N':>4}{'bobot':>12}{'KonturMax nom':>15}{'KonturMax mis':>15}{'ResVib mis':>12}{'t median(us)':>14}")
    sets = [(N, {}) for N in (5, 10, 20, 30, 40, 60, 80)]
    sets += [(N_HORIZON, {k: WEIGHTS[k] * s}) for k in WEIGHTS for s in (0.1, 10)]
    for N, w in sets:
        r = [run_mpc_experiment(tr, MPCController(N, w), **mm) for mm in (NOMINAL, MISMATCH)]
        a, b = (metrics(x, tr) for x in r)
        lab = "dasar" if not w else f"{list(w)[0]} x{list(w.values())[0] / WEIGHTS[list(w)[0]]:g}"
        print(f"{N:4d}{lab:>12}{a['cont_max']:15.3f}{b['cont_max']:15.3f}{b['resvib']:12.4f}"
              f"{np.median(r[0]['t_comp']) * 1e6:14.0f}")


def timing(tr):
    print("\nWaktu komputasi per langkah kontrol, 3 sumbu + KF (batas real-time 1000 us)")
    for lab, always in (("QP bila perlu", False), ("QP tiap langkah", True)):
        c = MPCController(always_qp=always)
        t = run_mpc_experiment(tr, c)["t_comp"][20:] * 1e6
        print(f"{lab:16} median {np.median(t):5.0f} us | p99 {np.percentile(t, 99):5.0f} us | maks {t.max():5.0f} us "
              f"| QP gagal {sum(a.n_fail for a in c.axes)}")


def limits_test(tr):
    """Batas dibuat lebih ketat daripada kebutuhan lintasan untuk menguji kendala."""
    print("\nUji kendala")
    for lab, umax, vmax in (("normal", 60.0, 0.50), ("|F| <= 6 N", 6.0, 0.50), ("|v| <= 0,35 m/s", 60.0, 0.35)):
        c = MPCController()
        for a in c.axes[:2]:
            a.umax, a.vmax = umax, vmax
        r = run_mpc_experiment(tr, c)
        print(f"{lab:16} maks |F| {np.abs(r['force'][:, :2]).max():6.2f} N | maks |v motor| "
              f"{np.abs(r['v_motor'][:, :2]).max():.3f} m/s | langkah ber-QP {sum(a.n_qp for a in c.axes):4d} "
              f"| QP gagal {sum(a.n_fail for a in c.axes)} | galat akhir "
              f"{np.linalg.norm(r['p_nozzle'][-1] - tr['pos'][-1]) * 1e3:.3f} mm")


if __name__ == "__main__":
    square = T.traj_square(side=0.10, profile_type="trapezoidal", v_max=0.40, a_max=10.0)
    if "--tune" in sys.argv:
        tune(square)
    else:
        timing(square)
        limits_test(square)
        stability()
