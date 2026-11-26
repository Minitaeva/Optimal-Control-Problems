"""LQR attitude control of a rigid satellite: rest-to-rest slew, closed-loop RK4.

Model (single source of truth: _work/ch04/SPEC.md section 3.1):
    Rigid body in principal axes, J = diag(200,150,100) kg m^2, reaction wheels u in R^3,
    |u_i| <= 2 N m (saturation in simulation only):
        J*w_dot = u - w x (J w)              (Euler dynamics, body frame)
        q_dot   = 0.5 * q (x) [0; w]         (quaternion, scalar-first, body->inertial)
    Design state X = [2*qv; w] (linearization at q = identity, w = 0):
        A = [[0_3, I_3],[0_3, 0_3]],  B = [[0_3],[J^-1]]
    Q_att = diag(10,10,10,1,1,1), R_att = I_3, T_s = 0.01 s (A^2 = 0 => Taylor-2 ZOH EXACT).
    Discrete DARE by value iteration (N=20000, tol 1e-12 relative) as in sec 4.1.
Feedback on the NONLINEAR quaternion plant: u = -K @ [2*sign(q0)*qv; w], clipped to +-2 N m.
Maneuver: slew from rotation by 0.3 rad about a = (1,1,1)/sqrt(3) to identity, dt = 0.01, T = 40 s.
Parallel artifact: ensemble of 16 slews (4 angles x 4 axes), speedup vs worker count.
Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

JD = (200.0, 150.0, 100.0)          # principal inertias, kg m^2
USAT = 2.0                          # N m, simulation-only saturation
Q_ATT = np.diag([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
R_ATT = np.eye(3)
DT_RIC, N_RIC, TOL_RIC = 0.01, 20000, 1e-12
DT_SIM, T_SIM = 0.01, 40.0
N_STEPS = int(round(T_SIM / DT_SIM))          # 4000
THETA0 = 0.3                                   # rad, nominal slew
AXIS0 = (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
THETAS = (0.1, 0.2, 0.3, 0.4)                  # ensemble angles, rad
AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
        (1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)))

_K = None  # gain shared with pool workers


def qmul(a, b):
    """Quaternion product a (x) b, scalar-first convention."""
    return np.array([
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]])


def design_ab():
    """Linear design model at q = identity, w = 0: A (6x6), B (6x3)."""
    A = np.zeros((6, 6))
    A[0:3, 3:6] = np.eye(3)
    B = np.zeros((6, 3))
    B[3, 0] = 1.0 / JD[0]
    B[4, 1] = 1.0 / JD[1]
    B[5, 2] = 1.0 / JD[2]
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
    discrete criterion J_d = sum T_s*(x'Qx + u'Ru) is a self-standing formulation
    (the exact continuous-criterion ZOH discretization adds a state-control cross
    term, neglected at T_s = 0.01 s)."""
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


def rhs_att(q, w, u):
    """Nonlinear right-hand side f((q, w), u): q_dot = 0.5*q (x) [0; w], J*w_dot = u - w x (J w)."""
    qd = 0.5 * qmul(q, np.array([0.0, w[0], w[1], w[2]]))
    jw = (JD[0] * w[0], JD[1] * w[1], JD[2] * w[2])
    wd = ((u[0] - (w[1] * jw[2] - w[2] * jw[1])) / JD[0],
          (u[1] - (w[2] * jw[0] - w[0] * jw[2])) / JD[1],
          (u[2] - (w[0] * jw[1] - w[1] * jw[0])) / JD[2])
    return qd, np.array(wd)


def rk4_att(q, w, u, dt):
    """One RK4 step of the nonlinear attitude plant with ZOH control; quaternion is
    normalized AFTER the full step (fixed order of operations on all platforms)."""
    q1, w1 = rhs_att(q, w, u)
    q2, w2 = rhs_att(q + 0.5 * dt * q1, w + 0.5 * dt * w1, u)
    q3, w3 = rhs_att(q + 0.5 * dt * q2, w + 0.5 * dt * w2, u)
    q4, w4 = rhs_att(q + dt * q3, w + dt * w3, u)
    qn = q + dt * (q1 + 2.0 * q2 + 2.0 * q3 + q4) / 6.0
    wn = w + dt * (w1 + 2.0 * w2 + 2.0 * w3 + w4) / 6.0
    qn = qn / math.sqrt(qn[0] * qn[0] + qn[1] * qn[1] + qn[2] * qn[2] + qn[3] * qn[3])
    return qn, wn


def design_state(q, w):
    """X = [2*sign(q0)*qv; w]: the error attitude kept in the nearest hemisphere."""
    s = 1.0 if q[0] >= 0.0 else -1.0
    return np.array([2.0 * s * q[1], 2.0 * s * q[2], 2.0 * s * q[3], w[0], w[1], w[2]])


def rollout(K, q0, w0):
    """Closed-loop slew; returns (qs, ws, us, J). u stored/costed pre-saturation,
    J = running-cost rectangle sum with X from the current (q, w)."""
    qs = np.zeros((N_STEPS + 1, 4))
    ws = np.zeros((N_STEPS + 1, 3))
    us = np.zeros((N_STEPS + 1, 3))
    q, w = q0.copy(), w0.copy()
    qs[0], ws[0] = q, w
    J = 0.0
    for k in range(N_STEPS):
        X = design_state(q, w)
        u_raw = -(K @ X)
        J += DT_SIM * (float(X @ Q_ATT @ X) + float(u_raw @ R_ATT @ u_raw))
        u = np.maximum(-USAT, np.minimum(USAT, u_raw))
        q, w = rk4_att(q, w, u, DT_SIM)
        qs[k + 1], ws[k + 1] = q, w
        us[k] = u_raw
    us[N_STEPS] = -(K @ design_state(q, w))
    return qs, ws, us, J


def v1_quat_angle(qs):
    """V1 consistency check: max over the trajectory of |2*acos(|q0|) - ||2 qv|||,
    i.e. the gap between the true rotation angle and the small-angle design state."""
    m = 0.0
    for q in qs:
        c = min(1.0, abs(q[0]))
        m = max(m, abs(2.0 * math.acos(c) - 2.0 * math.sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3])))
    return m


def _init_worker(K):
    global _K
    _K = K


def ensemble_task(task):
    """Worker: closed-loop slew for one (theta0, axis) pair; returns J of the maneuver."""
    theta, axis = task
    q0 = np.array([math.cos(0.5 * theta), axis[0] * math.sin(0.5 * theta),
                   axis[1] * math.sin(0.5 * theta), axis[2] * math.sin(0.5 * theta)])
    _, _, _, J = rollout(_K, q0, np.zeros(3))
    return J


def save_summary(output, part):
    """Merge this part's checksums into results/summary_h2.json (both parts share the file)."""
    path = os.path.join(output, "summary_h2.json")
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
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 4, 8, 12, 16, 20, 24))
    ap.add_argument("--bench", action="store_true", help="parallel speedup benchmark (all worker counts)")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    # Design: linear model, ZOH discretization, discrete DARE.
    A, B = design_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, Q_ATT, R_ATT, DT_RIC)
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

    # Nominal rest-to-rest slew, 0.3 rad about (1,1,1)/sqrt(3).
    q0 = np.array([math.cos(0.5 * THETA0)] + [a * math.sin(0.5 * THETA0) for a in AXIS0])
    t0 = time.perf_counter()
    qs, ws, us, J = rollout(K, q0, np.zeros(3))
    t1 = time.perf_counter()
    v1 = v1_quat_angle(qs)
    print(f"V1_quat_angle_max={v1:.3e}")
    out["checks"]["V1"] = v1
    print(f"K_sum={K.sum():.12f} P_sum={P.sum():.12f} J_cost={J:.12f}")
    print(f"q_final=[{qs[-1,0]:.12f},{qs[-1,1]:.12f},{qs[-1,2]:.12f},{qs[-1,3]:.12f}]")
    print(f"w_final=[{ws[-1,0]:.12f},{ws[-1,1]:.12f},{ws[-1,2]:.12f}]")
    print(f"u_max_abs={np.abs(us).max():.12f} rollout_seconds={t1 - t0:.6f}")
    out["K_sum"] = float(K.sum())
    out["J_cost"] = J
    out["q_final"] = qs[-1].tolist()
    out["w_final"] = ws[-1].tolist()
    out["u_max_abs"] = float(np.abs(us).max())

    traj = np.column_stack([np.arange(N_STEPS + 1) * DT_SIM, qs, ws, us])
    np.savetxt(os.path.join(args.output, "traj_attitude_python_h2.csv"), traj, delimiter=",",
               header="time,q0,q1,q2,q3,w1,w2,w3,u1,u2,u3", comments="", fmt="%.12e")

    # Parallel artifact: ensemble of 16 slews, sequential reference first.
    global _K
    _K = K
    tasks = [(th, ax) for th in THETAS for ax in AXES]
    js = [ensemble_task(t) for t in tasks]
    ens_sum = float(sum(js))
    print(f"ens_J_sum={ens_sum:.12f}")
    out["ens_J_sum"] = ens_sum

    if args.bench:
        reps = 3
        rows = {}
        for wcount in (1, 2, 4, 8, 12, 16, 20, 24):
            times = []
            for _ in range(reps):
                t0 = time.perf_counter()
                with ProcessPoolExecutor(max_workers=wcount, initializer=_init_worker,
                                         initargs=(K,)) as pool:
                    js_par = list(pool.map(ensemble_task, tasks))
                times.append(time.perf_counter() - t0)
            s = float(sum(js_par))
            if abs(s - ens_sum) > 1e-9 * max(1.0, abs(ens_sum)):
                raise SystemExit(f"checksum mismatch at workers={wcount}: {s} vs {ens_sum}")
            rows[wcount] = sorted(times)
            print(f"workers={wcount} median_seconds={rows[wcount][1]:.6f} "
                  f"samples={[f'{x:.6f}' for x in rows[wcount]]}")
        base = rows[1][1]
        path = os.path.join(args.output, "speedup_43_python_h2.csv")
        with open(path, "w", encoding="utf-8") as f:
            f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
            for wcount in (1, 2, 4, 8, 12, 16, 20, 24):
                med = rows[wcount][1]
                f.write(f"{wcount},{med:.6f},{base / med:.6f},"
                        f"{rows[wcount][0]:.6f},{rows[wcount][1]:.6f},{rows[wcount][2]:.6f}\n")
        out["bench"] = {str(w): {"median_seconds": rows[w][1], "samples": rows[w]}
                        for w in rows}

    save_summary(args.output, {"attitude": out})


if __name__ == "__main__":
    main()
