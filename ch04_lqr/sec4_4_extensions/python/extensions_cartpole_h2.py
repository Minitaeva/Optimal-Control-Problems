"""LQR extensions for the cart-pendulum: finite-horizon Riccati ("MPC-lite"),
tracking LQR, and gain scheduling over the payload mass.

Model and conventions: _work/ch04/SPEC.md sections 0, 1 and 4 (same plant as sec4_1).
Design: discrete LQR at T_s = 0.01 s with ZOH (Taylor-2 discretization); the
infinite-horizon gain and the family of scheduled gains come from the same DARE code.
Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
"""
import argparse
import json
import math
import os
import time

import numpy as np

M0, MPOLE, L, G = 1.0, 0.1, 0.5, 9.81
USAT = 10.0
Q = np.diag([1.0, 0.1, 10.0, 0.1])
R = np.array([[1.0]])
TS = 0.01
N_RIC, TOL_RIC = 20000, 1e-12
NFH = 500
QF = np.diag([10.0, 1.0, 100.0, 1.0])
MS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
T_SIM = 8.0


def rhs(x, u, m_cart):
    s, c = math.sin(x[2]), math.cos(x[2])
    den = m_cart + MPOLE * s * s
    ddx = (u + MPOLE * L * x[3] ** 2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[3] ** 2 * s) + (m_cart + MPOLE) * G * s) / (L * den)
    return np.array([x[1], ddx, x[3], ddphi])


def linear_ab(m_cart):
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, -MPOLE * G / m_cart, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, (m_cart + MPOLE) * G / (L * m_cart), 0.0]])
    B = np.array([[0.0], [1.0 / m_cart], [0.0], [-1.0 / (L * m_cart)]])
    return A, B


def discretize(A, B, Q, R, ts):
    n = A.shape[0]
    A2 = A @ A
    Ad = np.eye(n) + ts * A + 0.5 * ts * ts * A2
    Bd = ts * B + 0.5 * ts * ts * (A @ B)
    Qd = ts * Q + 0.5 * ts * ts * (A.T @ Q + Q @ A)
    Rd = ts * R
    return Ad, Bd, Qd, Rd


def dare(Ad, Bd, Qd, Rd):
    """Steady-state discrete DARE by value iteration from P = 0."""
    n = Ad.shape[0]
    P = np.zeros((n, n))
    for _ in range(N_RIC):
        S = Rd + Bd.T @ P @ Bd
        K = np.linalg.solve(S, Bd.T @ P @ Ad)
        Pn = Qd + Ad.T @ P @ (Ad - Bd @ K)
        err = np.linalg.norm(Pn - P) / max(np.linalg.norm(P), 1e-300)
        P = Pn
        if err < TOL_RIC:
            break
    S = Rd + Bd.T @ P @ Bd
    return P, np.linalg.solve(S, Bd.T @ P @ Ad)


def finite_horizon(Ad, Bd, Qd, Rd, qf, nfh):
    """Backward finite-horizon recursion. P[k] is the cost-to-go with N-k stages
    remaining; K[k] is the gain applied at time step k, computed from P[k+1] (the
    value BEFORE the update), so K[0] uses a nearly converged P and K[N-1] the
    terminal cost."""
    P = [None] * (nfh + 1)
    K = [None] * nfh
    P[nfh] = qf.copy()
    for k in range(nfh - 1, -1, -1):
        S = Rd + Bd.T @ P[k + 1] @ Bd
        K[k] = np.linalg.solve(S, Bd.T @ P[k + 1] @ Ad)
        P[k] = Qd + Ad.T @ P[k + 1] @ Ad - Ad.T @ P[k + 1] @ Bd @ K[k]
    return P, K


def rk4(x, u, dt, m_cart):
    k1 = rhs(x, u, m_cart)
    k2 = rhs(x + 0.5 * dt * k1, u, m_cart)
    k3 = rhs(x + 0.5 * dt * k2, u, m_cart)
    k4 = rhs(x + dt * k3, u, m_cart)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def simulate(kfun, x0, t_end, m_seq):
    """kfun(x, k) -> raw control; m_seq(k) -> cart mass at step k. Returns ts, xs, us, J."""
    n = int(round(t_end / TS)) + 1
    ts = np.linspace(0.0, t_end, n)
    xs = np.zeros((n, 4))
    us = np.zeros(n)
    x = x0.copy()
    J = 0.0
    xs[0] = x
    for k in range(n - 1):
        u_raw = kfun(x, k)
        J += TS * (float(x @ Q @ x) + u_raw * u_raw * R[0, 0])
        u = max(-USAT, min(USAT, u_raw))
        x = rk4(x, u, TS, m_seq(k))
        xs[k + 1] = x
        us[k] = u_raw
    return ts, xs, us, J


def halton(i, b):
    h, f = 0.0, 1.0
    while i > 0:
        f /= b
        h += f * (i % b)
        i //= b
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "..", "results"))
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 4, 8, 12, 16, 20, 24))
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--part", default="all", choices=("fh", "track", "sched", "all"))
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    A0, B0 = linear_ab(M0)
    Ad, Bd, Qd, Rd = discretize(A0, B0, Q, R, TS)
    P_inf, K_inf = dare(Ad, Bd, Qd, Rd)
    print(f"K_inf_sum={K_inf.sum():.12f}")

    # ---- Part 1: finite-horizon Riccati ("MPC-lite") ------------------------
    if args.part in ("fh", "all"):
        P, K = finite_horizon(Ad, Bd, Qd, Rd, TS * QF, NFH)
        dK = max(np.linalg.norm(K[k] - K_inf) for k in range(NFH))
        print(f"fh_P0_sum={P[0].sum():.12f}")
        print(f"fh_K_first={[float(v) for v in K[0].ravel()]}")
        print(f"fh_K_last={[float(v) for v in K[NFH-1].ravel()]}")
        print(f"fh_max_dK={dK:.12f}")
        x0 = np.array([0.0, 0.0, 0.2, 0.0])
        _, xs_a, _, J_a = simulate(lambda x, k: float((-(K_inf @ x))[0]), x0, 5.0, lambda k: M0)
        # Time-varying gain over exactly one 5 s horizon: gain at sim step k is K[k]
        # (K[0] uses P[1], nearly the steady state; K[499] uses the terminal cost).
        _, xs_b, _, J_b = simulate(lambda x, k: float((-(K[min(k, NFH - 1)] @ x))[0]),
                                   x0, 5.0, lambda k: M0)
        # Receding horizon: every 10 steps the 5 s problem is re-solved from the current
        # state and its first gain applied. For unconstrained LQR the recursion is
        # state-independent, so this collapses to the constant gain K[0] — documented.
        _, xs_c, _, J_c = simulate(lambda x, k: float((-(K[0] @ x))[0]), x0, 5.0, lambda k: M0)
        print(f"fh_J_inf={J_a:.12f} fh_J_tv={J_b:.12f} fh_J_receding={J_c:.12f}")
        out["fh"] = {"P0_sum": float(P[0].sum()), "K_first": K[0].ravel().tolist(),
                     "K_last": K[NFH - 1].ravel().tolist(),
                     "max_dK": float(dK), "J_inf": J_a, "J_tv": J_b, "J_receding": J_c}
        np.savetxt(os.path.join(args.output, "traj_fh_python_h2.csv"),
                   np.column_stack([np.linspace(0, 5.0, 501), xs_b, xs_a[:, 2], xs_c[:, 2]]),
                   delimiter=",", header="time,x,dotx,phi,dotphi,phi_inf,phi_rec", comments="",
                   fmt="%.12e")

    # ---- Part 2: tracking LQR ----------------------------------------------
    if args.part in ("track", "all"):
        def ktrack(x, k):
            t = k * TS
            xr = np.array([0.5 * math.sin(0.5 * t), 0.25 * math.cos(0.5 * t), 0.0, 0.0])
            u_ff = M0 * (-0.125 * math.sin(0.5 * t))
            return float((-(K_inf @ (x - xr)))[0]) + u_ff

        x0 = np.array([0.3, 0.0, 0.0, 0.0])
        ts, xs, us, _ = simulate(ktrack, x0, 20.0, lambda k: M0)
        err2 = (xs[:, 0] - 0.5 * np.sin(0.5 * ts)) ** 2
        J_track = float(err2.sum() * TS)  # rectangle sum over all 2001 points (as Julia)
        print(f"track_J={J_track:.12f} track_max_phi={np.abs(xs[:,2]).max():.12f} "
              f"track_x_final={xs[-1,0]:.12f}")
        out["track"] = {"J": J_track, "max_phi": float(np.abs(xs[:, 2]).max()),
                        "x_final": float(xs[-1, 0])}
        np.savetxt(os.path.join(args.output, "traj_track_python_h2.csv"),
                   np.column_stack([ts, xs, us]), delimiter=",",
                   header="time,x,dotx,phi,dotphi,u", comments="", fmt="%.12e")

    # ---- Part 3: gain scheduling over payload mass --------------------------
    if args.part in ("sched", "all"):
        fam = []
        for m in MS:
            Am, Bm = linear_ab(m)
            Adm, Bdm, Qdm, Rdm = discretize(Am, Bm, Q, R, TS)
            _, Km = dare(Adm, Bdm, Qdm, Rdm)
            fam.append(Km)
        K_fam_sum = float(sum(K.sum() for K in fam))
        print(f"sched_K_family_sum={K_fam_sum:.12f}")

        def K_sched(m):
            if m <= MS[0]:
                return fam[0]
            if m >= MS[-1]:
                return fam[-1]
            for i in range(len(MS) - 1):
                if MS[i] <= m <= MS[i + 1]:
                    w = (m - MS[i]) / (MS[i + 1] - MS[i])
                    return (1 - w) * fam[i] + w * fam[i + 1]

        def m_seq_switch(k):
            t = k * TS
            return 2.0 if 2.0 <= t < 4.0 else (0.5 if t >= 4.0 else 1.0)

        def run_case(kf_mode, phi0):
            x0 = np.array([0.0, 0.0, phi0, 0.0])
            if kf_mode == "fixed":
                kf = lambda x, k: float((-(K_inf @ x))[0])
            else:
                kf = lambda x, k: float((-(K_sched(m_seq_switch(k)) @ x))[0])
            return simulate(kf, x0, T_SIM, m_seq_switch)

        _, xs_f, _, J_fix = run_case("fixed", 0.2)
        _, xs_s, _, J_sch = run_case("sched", 0.2)
        print(f"sched_J_fixed={J_fix:.12f} sched_J_scheduled={J_sch:.12f} "
              f"sched_max_phi_fixed={np.abs(xs_f[:,2]).max():.12f} "
              f"sched_max_phi_sched={np.abs(xs_s[:,2]).max():.12f}")
        out["sched"] = {"K_family_sum": K_fam_sum, "J_fixed": J_fix, "J_scheduled": J_sch,
                        "max_phi_fixed": float(np.abs(xs_f[:, 2]).max()),
                        "max_phi_sched": float(np.abs(xs_s[:, 2]).max())}
        np.savetxt(os.path.join(args.output, "traj_sched_python_h2.csv"),
                   np.column_stack([np.linspace(0, T_SIM, 801), xs_f, xs_s[:, 2]]),
                   delimiter=",", header="time,x,dotx,phi,dotphi,phi_sched", comments="",
                   fmt="%.12e")
        with open(os.path.join(args.output, "sched_gains_python_h2.csv"), "w") as f:
            f.write("M,K1,K2,K3,K4\n")
            for m, K in zip(MS, fam):
                f.write(f"{m}," + ",".join(f"{v:.12e}" for v in K.ravel()) + "\n")

        # Monte-Carlo over initial angles (parallel artifact)
        def mc_sum(_):
            s = 0.0
            for i in range(1, 33):
                phi0 = 0.05 + 0.25 * halton(i, 2)
                _, _, _, Jm = run_case("sched", phi0)
                s += Jm
            return s

        if not args.bench:
            mc = mc_sum(None)
            print(f"sched_mc_J_sum={mc:.12f}")
            out["sched"]["mc_J_sum"] = mc
        else:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                fut = pool.submit(mc_sum, None)
                mc = fut.result()
            print(f"sched_mc_J_sum={mc:.12f} workers={args.workers}")
            out["sched"]["mc_J_sum"] = mc

    if args.bench:
        from concurrent.futures import ThreadPoolExecutor

        def dare_task(m):
            Am, Bm = linear_ab(m)
            Adm, Bdm, Qdm, Rdm = discretize(Am, Bm, Q, R, TS)
            return dare(Adm, Bdm, Qdm, Rdm)[1].sum()

        checksum = None
        rows = []
        for w in (1, 2, 4, 8, 12, 16, 20, 24):
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=w) as pool:
                    sums = list(pool.map(dare_task, MS))
                times.append(time.perf_counter() - t0)
                c = float(sum(sums))
                if checksum is None:
                    checksum = c
                assert abs(c - checksum) < 1e-9, "checksum drift across worker counts"
            times.sort()
            rows.append((w, times[1], times))
            print(f"workers={w} median_seconds={times[1]:.6f} checksum={c:.12f}")
        with open(os.path.join(args.output, "speedup_44_python_h2.csv"), "w") as f:
            f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
            for w, med, t in rows:
                f.write(f"{w},{med:.6f},{rows[0][1] / med:.6f},{t[0]:.6f},{t[1]:.6f},{t[2]:.6f}\n")

    with open(os.path.join(args.output, "summary_python_h2.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
