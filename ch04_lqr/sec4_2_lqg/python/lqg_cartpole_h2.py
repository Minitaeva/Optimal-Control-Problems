"""LQG control of a cart-pendulum: Kalman filter, EKF, stochastic closed loop.

Model (single source of truth: _work/ch04/SPEC.md sections 0, 1, 2):
    x = [x, dx, phi, dphi], phi measured from the UPRIGHT (phi=0 upright),
    ddx   = (u + d + m*l*dphi^2*sin(phi) - m*g*sin(phi)*cos(phi)) / (M + m*sin(phi)^2)
    ddphi = (-cos(phi)*(u + d + m*l*dphi^2*sin(phi)) + (M+m)*g*sin(phi)) / (l*(M + m*sin(phi)^2))
Force disturbance d(t) (N) enters the cart exactly like the control; the plant input is
u_total = u + d with u = -K xhat (baseline discrete LQR gain from the sec4_1 path:
ZOH Taylor-2 discretization at T_s = 0.01 s + DARE value iteration, Q=diag(1,0.1,10,0.1), R=1).
Measurements: y = [x, phi] + v, both noises read from SHARED CSV files (python/gen_noise.py),
so all platforms simulate identical noise realizations and there is no run-time randomness.

Estimators (period T_s = dt = 0.01 s, both start from xhat0 = 0, P0 = I4):
    KF  : predict xhat- = Ad xhat + Bd u_applied; P- = Ad P Ad' + W_d,
          W_d = sig_d^2 * Ts * (Gd Gd'), Gd = Ts*G + Ts^2/2 * A G, G = B (disturbance
          enters like the control); standard update with C = [[1,0,0,0],[0,0,1,0]],
          R_kf = diag(sig_x^2, sig_phi^2).
    EKF : state prediction through the nonlinear rhs by RK4 (ZOH control, dt = 0.01);
          Jacobian F = df/dx by central differences (h = 1e-6) AT THE PREDICTED state;
          discrete transition Fd = I + Ts*F + Ts^2/2 * F F (same Taylor-2 convention);
          P- = Fd P Fd' + W_d; update identical to the KF.
The estimator is fed the APPLIED (post-saturation) control; the disturbance d is unknown to it.

Per-run metrics: rmse_x, rmse_phi (estimation error of the POST-UPDATE estimate vs the true
state over t >= 1 s), J_cost (rectangle sum of x'Qx + u'Ru along the TRUE trajectory with
u = pre-saturation -K xhat). The cost J_cost is the SELF-STANDING DISCRETE criterion
J_d = sum_k T_s (x'Qx + u'Ru) (rectangle sum); exact ZOH discretization of the continuous
criterion would add an x-u cross term, negligible at T_s = 0.01 s. Aggregates over the
32-run ensemble + V4 covariance checks (max|P-P'| and min eigenvalue of P sampled at
t = 1, 5, 10 s).
Parallel artifact: the parallel unit is ONE FULL 32-run ensemble (--bench, workers
1/2/4/8/12/16/20/24, median of 3 reps, aggregate checksums asserted identical across worker counts).
Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

M, MPOLE, L, G = 1.0, 0.1, 0.5, 9.81
USAT = 10.0
Q = np.diag([1.0, 0.1, 10.0, 0.1])
R = np.array([[1.0]])
DT_RIC, N_RIC = 0.01, 20000
TOL_RIC = 1e-12
TS, T_SIM = 0.01, 10.0
N_STEPS = int(round(T_SIM / TS))          # 1000
M_RUNS = 32
X0_TRUE = np.array([0.0, 0.0, 0.2, 0.0])  # true initial state, every run
XHAT0 = np.zeros(4)
P0 = np.eye(4)
SIG_D, SIG_X, SIG_PHI = 0.5, 0.01, 0.01
SEED = 20260704                           # only documentary here; noise comes from files
RMSE_T0 = 1.0                             # estimation RMSE over t >= 1 s
K_RMSE = int(round(RMSE_T0 / TS))         # first sample index (k+1 >= 100)
P_SAMPLES = (100, 500, 1000)              # V4 sample indices (t = 1, 5, 10 s)


def rhs(x, u):
    """Nonlinear right-hand side f(x,u) with u the TOTAL cart force (control + disturbance)."""
    s, c = math.sin(x[2]), math.cos(x[2])
    den = M + MPOLE * s * s
    ddx = (u + MPOLE * L * x[3] ** 2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[3] ** 2 * s) + (M + MPOLE) * G * s) / (L * den)
    return np.array([x[1], ddx, x[3], ddphi])


def linear_ab():
    """Analytic linearization at the upright equilibrium (same as sec4_1)."""
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, -MPOLE * G / M, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, (M + MPOLE) * G / (L * M), 0.0]])
    B = np.array([[0.0], [1.0 / M], [0.0], [-1.0 / (L * M)]])
    return A, B


def jac_numeric(x, u, h=1e-6):
    """Central-difference Jacobians of rhs at (x, u); used by the EKF (and check V1)."""
    n = len(x)
    A = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        A[:, j] = (rhs(x + e, u) - rhs(x - e, u)) / (2 * h)
    return A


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
    tolerance (iters < N_RIC), the DARE residual (V2), and rho(Ad - Bd K) (V3)."""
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
    """V2: matrix of the discrete algebraic Riccati residual."""
    return Qd + Ad.T @ P @ Ad - P - Ad.T @ P @ Bd @ K


def rk4(x, u, dt):
    """One fixed-step RK4 step with ZOH control (u held constant over the step)."""
    k1 = rhs(x, u)
    k2 = rhs(x + 0.5 * dt * k1, u)
    k3 = rhs(x + 0.5 * dt * k2, u)
    k4 = rhs(x + dt * k3, u)
    return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def inv2(S):
    """Analytic 2x2 inverse (identical formula on all platforms; NOT a library call)."""
    det = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
    return np.array([[S[1, 1], -S[0, 1]], [-S[1, 0], S[0, 0]]]) / det


def kf_update(xhat, P, y):
    """Standard KF/EKF measurement update with the fixed C and R_kf; returns (xhat, P, asym)."""
    C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    Rkf = np.array([[SIG_X * SIG_X, 0.0], [0.0, SIG_PHI * SIG_PHI]])
    S2 = C @ P @ C.T + Rkf
    Kg = P @ C.T @ inv2(S2)                       # 4x2 Kalman gain
    innov = np.array([y[0] - (C @ xhat)[0], y[1] - (C @ xhat)[1]])
    xhat = xhat + Kg @ innov
    P = (np.eye(4) - Kg @ C) @ P
    asym = float(np.abs(P - P.T).max())
    return xhat, P, asym


def min_eig(P):
    """Minimal eigenvalue of a symmetric 4x4 matrix."""
    return float(np.linalg.eigvalsh(P).min())


def simulate_run(dist, xn, phin, Ad, Bd, K, Wd):
    """One Monte-Carlo run: true plant + KF loop + EKF loop on identical noise.
    Returns per-run metrics (KF and EKF) and the V4 covariance samples."""
    C = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    out = {}
    for est in ("kf", "ekf"):
        x = X0_TRUE.copy()
        xhat = XHAT0.copy()
        P = P0.copy()
        J = 0.0
        sx = sph = 0.0
        nrm = 0
        asym_max = 0.0
        mineig_min = math.inf
        trace_min = math.inf
        for k in range(N_STEPS):
            u_raw = float((-(K @ xhat))[0])
            J += TS * (float(x @ Q @ x) + u_raw * R[0, 0] * u_raw)
            u = max(-USAT, min(USAT, u_raw))       # applied control (post-saturation)
            x = rk4(x, u + dist[k], TS)            # true plant with the disturbance
            y = (x[0] + xn[k], x[2] + phin[k])     # noisy measurement of x and phi
            if est == "kf":
                xhat_m = Ad @ xhat + Bd.ravel() * u
                Pm = Ad @ P @ Ad.T + Wd
            else:
                xhat_m = rk4(xhat, u, TS)          # nonlinear prediction, ZOH control
                F = jac_numeric(xhat_m, u)         # Jacobian AT THE PREDICTED state
                Fd = np.eye(4) + TS * F + 0.5 * TS * TS * (F @ F)
                Pm = Fd @ P @ Fd.T + Wd
            xhat, P, asym = kf_update(xhat_m, Pm, y)
            asym_max = max(asym_max, asym)
            if k + 1 in P_SAMPLES:
                mineig_min = min(mineig_min, min_eig(P))
                trace_min = min(trace_min, float(np.trace(P)))
            if k + 1 >= K_RMSE:                    # estimation error over t >= 1 s
                ex = x[0] - xhat[0]
                eph = x[2] - xhat[2]
                sx += ex * ex
                sph += eph * eph
                nrm += 1
        out[est] = (math.sqrt(sx / nrm), math.sqrt(sph / nrm), J,
                    asym_max, mineig_min, trace_min)
    return out


def run_ensemble(noise, Ad, Bd, K, Wd, workers=1, pool_kind="thread"):
    """The parallel unit: one full 32-run ensemble. Deterministic for any worker count."""
    tasks = [(noise[r - 1][0], noise[r - 1][1], noise[r - 1][2])
             for r in range(1, M_RUNS + 1)]
    fixed = (Ad, Bd, K, Wd)
    if workers == 1:
        rows = [simulate_run(*t, *fixed) for t in tasks]
    elif pool_kind == "process":
        from multiprocessing import get_context
        ctx = get_context("spawn") if os.name == "nt" else None
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            rows = list(pool.map(_worker, tasks, [fixed] * M_RUNS))
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(_worker, tasks, [fixed] * M_RUNS))
    return rows


def _worker(t, fixed):
    Ad, Bd, K, Wd = fixed
    return simulate_run(t[0], t[1], t[2], Ad, Bd, K, Wd)


def aggregate(rows):
    """Checksums/aggregates over the ensemble (sums and means in run order)."""
    agg = {}
    for est in ("kf", "ekf"):
        rx = [r[est][0] for r in rows]
        rp = [r[est][1] for r in rows]
        Js = [r[est][2] for r in rows]
        agg[f"rmse_x_sum_{est}"] = float(sum(rx))
        agg[f"rmse_x_mean_{est}"] = float(np.mean(rx))
        agg[f"rmse_x_std_{est}"] = float(np.std(rx, ddof=0))
        agg[f"rmse_phi_sum_{est}"] = float(sum(rp))
        agg[f"rmse_phi_mean_{est}"] = float(np.mean(rp))
        agg[f"rmse_phi_std_{est}"] = float(np.std(rp, ddof=0))
        agg[f"J_mean_{est}"] = float(sum(Js) / M_RUNS)
        agg[f"asym_max_{est}"] = max(r[est][3] for r in rows)
        agg[f"mineig_min_{est}"] = min(r[est][4] for r in rows)
        agg[f"trace_min_{est}"] = min(r[est][5] for r in rows)
    return agg


def print_checksums(agg):
    """Print the checksum lines key=value in the fixed platform-shared format."""
    for key in ("rmse_x_sum_kf", "rmse_phi_sum_kf", "J_mean_kf",
                "rmse_x_sum_ekf", "rmse_phi_sum_ekf", "J_mean_ekf",
                "rmse_x_mean_kf", "rmse_x_std_kf", "rmse_phi_mean_kf", "rmse_phi_std_kf",
                "rmse_x_mean_ekf", "rmse_x_std_ekf", "rmse_phi_mean_ekf", "rmse_phi_std_ekf",
                "asym_max_kf", "asym_max_ekf", "mineig_min_kf", "mineig_min_ekf"):
        val = agg[key]
        if key.startswith(("asym", "mineig")):
            print(f"{key}={val:.3e}")
        else:
            print(f"{key}={val:.12f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="results")
    ap.add_argument("--noise", default=None, help="noise dir (default <output>/noise)")
    ap.add_argument("--workers", type=int, default=1, choices=(1, 2, 4, 8, 12, 16, 20, 24))
    ap.add_argument("--bench", action="store_true", help="parallel speedup benchmark")
    args = ap.parse_args()
    noise_dir = args.noise or os.path.join(args.output, "noise")
    os.makedirs(args.output, exist_ok=True)
    out = {}

    # Design path identical to sec4_1: analytic linearization -> Taylor-2 ZOH -> DARE.
    A, B = linear_ab()
    v1 = float(np.abs(A - jac_numeric(np.zeros(4), 0.0)).max())
    Ad, Bd, Qd, Rd = discretize(A, B, Q, R, TS)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = float(np.linalg.norm(riccati_residual(Ad, Bd, Qd, Rd, P, K)))
    v3 = float(max(abs(np.linalg.eigvals(Ad - Bd @ K))))
    print(f"V1_linearization_max={v1:.3e}")
    print(f"V2_riccati_residual={v2:.3e}")
    print(f"V3_spectral_radius={v3:.12f}")
    print(f"riccati_iters={iters}")
    print(f"dare_tol_reached={str(iters < N_RIC).lower()}")
    print(f"K_sum={K.sum():.12f} P_sum={P.sum():.12f}")
    out["checks"] = {"V1": v1, "V2": v2, "V3": v3, "riccati_iters": iters}
    out["K_baseline"] = K.ravel().tolist()
    out["K_sum"] = float(K.sum())
    out["P_sum"] = float(P.sum())

    # Disturbance input matrix G enters exactly like the control (G = B here):
    Gd = TS * B + 0.5 * TS * TS * (A @ B)
    Wd = SIG_D * SIG_D * TS * (Gd @ Gd.T)

    # Shared noise realizations from the CSV files (generated once by gen_noise.py).
    noise = []
    for r in range(1, M_RUNS + 1):
        dist = np.loadtxt(os.path.join(noise_dir, f"run{r:02d}_dist.csv"), skiprows=1)
        meas = np.loadtxt(os.path.join(noise_dir, f"run{r:02d}_meas.csv"),
                          skiprows=1, delimiter=",")
        noise.append((dist, meas[:, 0], meas[:, 1]))

    rows = run_ensemble(noise, Ad, Bd, K, Wd, workers=args.workers)
    agg = aggregate(rows)
    print_checksums(agg)
    out.update(agg)
    out["per_run"] = [{"run": r + 1,
                       "rmse_x_kf": rows[r]["kf"][0], "rmse_phi_kf": rows[r]["kf"][1],
                       "J_kf": rows[r]["kf"][2],
                       "rmse_x_ekf": rows[r]["ekf"][0], "rmse_phi_ekf": rows[r]["ekf"][1],
                       "J_ekf": rows[r]["ekf"][2]} for r in range(M_RUNS)]

    with open(os.path.join(args.output, "lqg_python_h2.csv"), "w") as f:
        f.write("run,rmse_x_kf,rmse_phi_kf,J_kf,rmse_x_ekf,rmse_phi_ekf,J_ekf\n")
        for r in range(M_RUNS):
            kf, ekf = rows[r]["kf"], rows[r]["ekf"]
            f.write(f"{r + 1},{kf[0]:.12e},{kf[1]:.12e},{kf[2]:.12e},"
                    f"{ekf[0]:.12e},{ekf[1]:.12e},{ekf[2]:.12e}\n")

    if args.bench:
        bench(out, noise, Ad, Bd, K, Wd, args.output)

    with open(os.path.join(args.output, "summary_h2.json"), "w") as f:
        json.dump(out, f, indent=2)


def bench(out, noise, Ad, Bd, K, Wd, output):
    """Speedup benchmark: the parallel unit is one full 32-run ensemble;
    workers in {1,2,4,8,12,16,20,24}, median of 3 reps, aggregate checksums asserted identical
    across worker counts (bitwise, since every run is deterministic and independent)."""
    ref = aggregate(run_ensemble(noise, Ad, Bd, K, Wd, workers=1))
    ref_key = (ref["rmse_x_sum_kf"], ref["rmse_x_sum_ekf"], ref["J_mean_kf"], ref["J_mean_ekf"])
    results = []  # (workers, median, samples)
    for workers in (1, 2, 4, 8, 12, 16, 20, 24):
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            rows = run_ensemble(noise, Ad, Bd, K, Wd, workers=workers,
                                pool_kind="process")
            samples.append(time.perf_counter() - t0)
            agg = aggregate(rows)
            got = (agg["rmse_x_sum_kf"], agg["rmse_x_sum_ekf"],
                   agg["J_mean_kf"], agg["J_mean_ekf"])
            assert all(a == b for a, b in zip(got, ref_key)), \
                f"checksum mismatch at workers={workers}"
        med = sorted(samples)[1]
        results.append((workers, med, samples))
        print(f"bench workers={workers} median_seconds={med:.6f}")
    med1 = results[0][1]
    path = os.path.join(output, "speedup_42_python_h2.csv")
    with open(path, "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for workers, med, s in results:
            f.write(f"{workers},{med:.6f},{med1 / med:.6f},"
                    f"{s[0]:.6f},{s[1]:.6f},{s[2]:.6f}\n")
    out["bench"] = {str(w): m for w, m, _ in results}


if __name__ == "__main__":
    main()
