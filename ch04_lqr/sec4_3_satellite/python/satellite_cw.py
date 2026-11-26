"""LQR stabilization of relative orbital motion (Hill-Clohessy-Wiltshire): closed-loop RK4.

Model (single source of truth: _work/ch04/SPEC.md section 3.2, book exercise):
    Chief: circular orbit r0 = 7000 km, mu = 3.986004418e14 m^3/s^2, n = sqrt(mu/r0^3).
    LVLH relative state z = [x, y, z, dx, dy, dz] (m, m/s; x radial, y along-track,
    z cross-track); thrust acceleration a in R^3, |a_i| <= 0.1 m/s^2 (simulation only):
        x_dd = 3 n^2 x + 2 n dy + a_x
        y_dd = -2 n dx + a_y
        z_dd = -n^2 z + a_z
    A_cw = [[0,0,0,1,0,0],[0,0,0,0,1,0],[0,0,0,0,0,1],
            [3n^2,0,0,0,2n,0],[0,0,0,-2n,0,0],[0,0,-n^2,0,0,0]],  B_cw = [[0_3],[I_3]].
    Q_cw = diag(1,1,1,100,100,100), R_cw = 1e4*I_3, T_s = 1.0 s (Taylor-2 ZOH design).
    IC z0 = [50, -30, 20, 0.05, -0.02, 0.01]; T_sim = 2 orbital periods (T_orb = 2*pi/n).
Discrete DARE by value iteration (N=20000, tol 1e-12 relative) as in sec 4.1.
"""
import argparse
import json
import math
import os
import time

import numpy as np

MU = 3.986004418e14          # m^3/s^2
R0 = 7.0e6                   # m
N_ORB = math.sqrt(MU / R0 ** 3)   # mean motion, rad/s
T_ORB = 2.0 * math.pi / N_ORB     # s
ASAT = 0.1                   # m/s^2, simulation-only saturation
Q_CW = np.diag([1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
R_CW = 1e4 * np.eye(3)
DT_RIC, N_RIC, TOL_RIC = 1.0, 20000, 1e-12
DT_SIM = 1.0
N_STEPS = int(round(2.0 * T_ORB / DT_SIM))   # 2 orbital periods
Z0 = np.array([50.0, -30.0, 20.0, 0.05, -0.02, 0.01])


def cw_ab():
    """Continuous CW matrices A (6x6), B (6x3)."""
    n2 = N_ORB * N_ORB
    A = np.zeros((6, 6))
    A[0, 3] = 1.0
    A[1, 4] = 1.0
    A[2, 5] = 1.0
    A[3, 0] = 3.0 * n2
    A[3, 4] = 2.0 * N_ORB
    A[4, 3] = -2.0 * N_ORB
    A[5, 2] = -n2
    B = np.zeros((6, 3))
    B[3, 0] = 1.0
    B[4, 1] = 1.0
    B[5, 2] = 1.0
    return A, B


def discretize(A, B, Q, R, ts):
    """ZOH discretization by the 2nd-order Taylor truncation (fixed design formulas,
    identical on all platforms): Ad = I + ts*A + ts^2/2*A^2, Bd = ts*B + ts^2/2*A*B,
    Qd = ts*Q + ts^2/2*(A'Q + Q A), Rd = ts*R."""
    n = A.shape[0]
    A2 = A @ A
    Ad = np.eye(n) + ts * A + 0.5 * ts * ts * A2
    Bd = ts * B + 0.5 * ts * ts * (A @ B)
    Qd = ts * Q + 0.5 * ts * ts * (A.T @ Q + Q @ A)
    Rd = ts * R
    return Ad, Bd, Qd, Rd


def dare(Ad, Bd, Qd, Rd):
    """Discrete DARE by value iteration from P=0; returns (P, K, iters) with K the ZOH
    gain applied at each period. Converges monotonically to the stabilizing solution
    provided (Ad,Bd) is stabilizable and (Ad, Qd**0.5) detectable; callers verify the
    tolerance, the DARE residual, and rho(Ad - Bd K) for every parameter set. The
    discrete criterion J_d = sum T_s*(z'Qz + a'Ra) is a self-standing formulation
    (the exact continuous-criterion ZOH discretization adds a state-control cross
    term, neglected at T_s = 1 s with n*T_s ~ 1e-3)."""
    P = np.zeros((Ad.shape[0], Ad.shape[0]))
    iters = 0
    for _ in range(N_RIC):
        iters += 1
        S = Rd + Bd.T @ P @ Bd
        K = np.linalg.solve(S, Bd.T @ P @ Ad)
        Pn = Qd + Ad.T @ P @ (Ad - Bd @ K)
        err = np.linalg.norm(Pn - P) / max(np.linalg.norm(P), 1e-300)
        P = Pn
        if err < TOL_RIC:
            break
    S = Rd + Bd.T @ P @ Bd
    K = np.linalg.solve(S, Bd.T @ P @ Ad)
    return P, K, iters


def riccati_residual(Ad, Bd, Qd, Rd, P, K):
    """V2: Frobenius norm of the discrete algebraic Riccati residual."""
    return float(np.linalg.norm(Qd + Ad.T @ P @ Ad - P - Ad.T @ P @ Bd @ K))


def rk4_cw(z, u, dt):
    """One RK4 step of the (linear) CW plant with ZOH acceleration."""
    k1 = rhs_cw(z, u)
    k2 = rhs_cw(z + 0.5 * dt * k1, u)
    k3 = rhs_cw(z + 0.5 * dt * k2, u)
    k4 = rhs_cw(z + dt * k3, u)
    return z + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def rhs_cw(z, u):
    """CW right-hand side f(z, a)."""
    n2 = N_ORB * N_ORB
    return np.array([z[3], z[4], z[5],
                     3.0 * n2 * z[0] + 2.0 * N_ORB * z[4] + u[0],
                     -2.0 * N_ORB * z[3] + u[1],
                     -n2 * z[2] + u[2]])


def rollout(K, z0):
    """Closed-loop CW trajectory; returns (zs, us, J). a stored/costed pre-saturation,
    J = running-cost rectangle sum."""
    zs = np.zeros((N_STEPS + 1, 6))
    us = np.zeros((N_STEPS + 1, 3))
    z = z0.copy()
    zs[0] = z
    J = 0.0
    for k in range(N_STEPS):
        u_raw = -(K @ z)
        J += DT_SIM * (float(z @ Q_CW @ z) + float(u_raw @ R_CW @ u_raw))
        u = np.maximum(-ASAT, np.minimum(ASAT, u_raw))
        z = rk4_cw(z, u, DT_SIM)
        zs[k + 1] = z
        us[k] = u_raw
    us[N_STEPS] = -(K @ z)
    return zs, us, J


def save_summary(output, part):
    """Merge this part's checksums into results/summary.json (both parts share the file)."""
    path = os.path.join(output, "summary.json")
    data = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    data.update(part)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    print(f"n_orbital={N_ORB:.12e} T_orb={T_ORB:.12f} n_steps={N_STEPS}")

    # Design: ZOH discretization at T_s = 1 s, discrete DARE.
    A, B = cw_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, Q_CW, R_CW, DT_RIC)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = riccati_residual(Ad, Bd, Qd, Rd, P, K)
    v3 = float(max(abs(np.linalg.eigvals(Ad - Bd @ K))))
    assert iters < N_RIC, "DARE tolerance not reached within N iterations"
    assert v3 < 1.0, "closed loop unstable: rho(Ad - Bd K) >= 1"
    print(f"dare_tol_reached={1 if iters < N_RIC else 0}")
    print(f"V2_riccati_residual={v2:.3e}")
    print(f"V3_spectral_radius={v3:.12f}")
    print(f"riccati_iters={iters}")
    out["checks"] = {"dare_tol_reached": iters < N_RIC, "V2": v2, "V3": v3,
                     "riccati_iters": iters}
    out["K"] = K.ravel().tolist()
    out["P_sum"] = float(P.sum())

    t0 = time.perf_counter()
    zs, us, J = rollout(K, Z0)
    t1 = time.perf_counter()
    print(f"K_sum={K.sum():.12f} P_sum={P.sum():.12f} J_cost={J:.12f}")
    print(f"z_final=[{zs[-1,0]:.12f},{zs[-1,1]:.12f},{zs[-1,2]:.12f},"
          f"{zs[-1,3]:.12f},{zs[-1,4]:.12f},{zs[-1,5]:.12f}]")
    print(f"a_max_abs={np.abs(us).max():.12f} rollout_seconds={t1 - t0:.6f}")
    out["K_sum"] = float(K.sum())
    out["J_cost"] = J
    out["z_final"] = zs[-1].tolist()
    out["a_max_abs"] = float(np.abs(us).max())

    traj = np.column_stack([np.arange(N_STEPS + 1) * DT_SIM, zs, us])
    np.savetxt(os.path.join(args.output, "traj_cw_python.csv"), traj, delimiter=",",
               header="time,x,y,z,dotx,doty,dotz,ax,ay,az", comments="", fmt="%.12e")

    save_summary(args.output, {"cw": out})


if __name__ == "__main__":
    main()
