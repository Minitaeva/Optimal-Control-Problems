"""GPU variant of the sec4_2 LQG Monte-Carlo ensemble: all 32 runs batched.

The host-1 benchmark parallelizes at the RUN level (32 independent KF/EKF
closed loops over 1000 steps each, noise from the frozen shared CSV files).
The GPU variant carries all 32 runs as one batch: states (32,4), covariances
(32,4,4), the batched nonlinear plant RK4, the analytic 2x2 Kalman gain
inverse, and the batched central-difference EKF Jacobian (8 rhs evaluations
per step). The same deterministic noise files feed both, so the GPU ensemble
is the same experiment; GPU floating-point rounding shifts the aggregate
checksums by last-ulp amounts -- recorded, not asserted (frozen host-1 values
in speedup_42 logs: rmse_x_sum_kf etc.).

Protocol: one warmup pass + three timed repetitions of the full 32x1000-step
batched loop, median, torch.cuda.synchronize() brackets.

Run:  python gpu_lqg.py
Writes results/gpu_42_python.csv (dtype,seconds_median,seconds_s1,seconds_s2,
seconds_s3,rmse_x_sum_kf,rmse_x_sum_ekf,J_mean_kf,J_mean_ekf,asym_max_kf,
asym_max_ekf,mineig_min_kf,mineig_min_ekf).
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lqg_cartpole as ref   # constants, DARE design, noise file layout

DEV = "cuda"


def load_noise():
    """The frozen shared noise files: returns dist (32,1000), xn (32,1000), phin (32,1000)."""
    ndir = Path(__file__).resolve().parents[1] / "results" / "noise"
    dists, xns, phins = [], [], []
    for r in range(1, ref.M_RUNS + 1):
        d = np.loadtxt(ndir / f"run{r:02d}_dist.csv", skiprows=1)
        m = np.loadtxt(ndir / f"run{r:02d}_meas.csv", skiprows=1, delimiter=",")
        dists.append(d)
        xns.append(m[:, 0])
        phins.append(m[:, 1])
    return (np.stack(dists), np.stack(xns), np.stack(phins))


def rhs_batch(X, u):
    """X: (B,4), u: (B,) -> (B,4); the sec4_2 nonlinear plant with total force."""
    s, c = torch.sin(X[:, 2]), torch.cos(X[:, 2])
    den = ref.M + ref.MPOLE * s * s
    ddx = (u + ref.MPOLE * ref.L * X[:, 3] ** 2 * s - ref.MPOLE * ref.G * s * c) / den
    ddphi = (-c * (u + ref.MPOLE * ref.L * X[:, 3] ** 2 * s)
             + (ref.M + ref.MPOLE) * ref.G * s) / (ref.L * den)
    return torch.stack([X[:, 1], ddx, X[:, 3], ddphi], dim=1)


def rk4_batch(X, u, dt):
    k1 = rhs_batch(X, u)
    k2 = rhs_batch(X + 0.5 * dt * k1, u)
    k3 = rhs_batch(X + 0.5 * dt * k2, u)
    k4 = rhs_batch(X + dt * k3, u)
    return X + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0


def run_ensemble_gpu(dist, xn, phin, Ad, Bd_vec, Kvec, Wd):
    """All 32 runs as one batch; returns the aggregate checksums as floats."""
    B = ref.M_RUNS
    N = ref.N_STEPS
    dt = ref.TS
    C = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
                     dtype=torch.float64, device=DEV)
    Rkf = torch.diag(torch.tensor([ref.SIG_X * ref.SIG_X, ref.SIG_PHI * ref.SIG_PHI],
                                  dtype=torch.float64, device=DEV))
    I4 = torch.eye(4, dtype=torch.float64, device=DEV)
    Ad_t = torch.tensor(Ad, dtype=torch.float64, device=DEV)
    Wd_t = torch.tensor(Wd, dtype=torch.float64, device=DEV)
    Qd_t = torch.tensor(ref.Q, dtype=torch.float64, device=DEV)
    dist_t = torch.tensor(dist, dtype=torch.float64, device=DEV)
    xn_t = torch.tensor(xn, dtype=torch.float64, device=DEV)
    phin_t = torch.tensor(phin, dtype=torch.float64, device=DEV)
    K_rmse = ref.K_RMSE

    agg = {}
    for est in ("kf", "ekf"):
        x = torch.tensor(ref.X0_TRUE, dtype=torch.float64, device=DEV).repeat(B, 1)
        xhat = torch.zeros(B, 4, dtype=torch.float64, device=DEV)
        P = I4.repeat(B, 1, 1)
        J = torch.zeros(B, dtype=torch.float64, device=DEV)
        sx = torch.zeros(B, dtype=torch.float64, device=DEV)
        sph = torch.zeros(B, dtype=torch.float64, device=DEV)
        asym_max = torch.zeros(B, dtype=torch.float64, device=DEV)
        mineig_min = torch.full((B,), 1e300, dtype=torch.float64, device=DEV)
        trace_min = torch.full((B,), 1e300, dtype=torch.float64, device=DEV)
        for k in range(N):
            u_raw = -(xhat @ Kvec)                       # (B,)
            qx = (x @ Qd_t * x).sum(dim=1)
            J = J + dt * (qx + u_raw * ref.R[0, 0] * u_raw)
            u = u_raw.clamp(-ref.USAT, ref.USAT)
            x = rk4_batch(x, u + dist_t[:, k], dt)
            y = torch.stack([x[:, 0] + xn_t[:, k], x[:, 2] + phin_t[:, k]], dim=1)
            if est == "kf":
                xhat_m = xhat @ Ad_t.T + Bd_vec[None, :] * u[:, None]
                Pm = (Ad_t @ P) @ Ad_t.T + Wd_t
            else:
                xhat_m = rk4_batch(xhat, u, dt)
                # batched central-difference Jacobian of rhs at the predicted state
                h = 1e-6
                cols = []
                for j in range(4):
                    e = torch.zeros(B, 4, dtype=torch.float64, device=DEV)
                    e[:, j] = h
                    cols.append((rhs_batch(xhat_m + e, u) - rhs_batch(xhat_m - e, u)) / (2 * h))
                F = torch.stack(cols, dim=2)             # (B,4,4)
                Fd = I4[None] + dt * F + 0.5 * dt * dt * torch.bmm(F, F)
                Pm = torch.bmm(Fd, torch.bmm(P, Fd.transpose(1, 2))) + Wd_t
            # batched kf_update with the analytic 2x2 inverse
            S2 = (C @ Pm) @ C.T + Rkf                    # (B,2,2)
            det = S2[:, 0, 0] * S2[:, 1, 1] - S2[:, 0, 1] * S2[:, 1, 0]
            inv = torch.zeros_like(S2)
            inv[:, 0, 0] = S2[:, 1, 1]
            inv[:, 0, 1] = -S2[:, 0, 1]
            inv[:, 1, 0] = -S2[:, 1, 0]
            inv[:, 1, 1] = S2[:, 0, 0]
            inv = inv / det[:, None, None]
            Ct = C.T[None]                               # (1,4,2)
            Kg = torch.bmm(Pm @ Ct, inv)                 # (B,4,2)
            innov = y - (xhat_m @ C.T)
            xhat = xhat_m + torch.bmm(Kg, innov[:, :, None])[:, :, 0]
            P = torch.bmm(I4[None] - Kg @ C[None], Pm)
            asym = (P - P.transpose(1, 2)).abs().reshape(B, -1).max(dim=1).values
            asym_max = torch.maximum(asym_max, asym)
            if (k + 1) in ref.P_SAMPLES:
                mineig = torch.linalg.eigvalsh(P).min(dim=1).values
                mineig_min = torch.minimum(mineig_min, mineig)
                trace_min = torch.minimum(trace_min, P.diagonal(dim1=1, dim2=2).sum(dim=1))
            if k + 1 >= K_rmse:
                ex = x[:, 0] - xhat[:, 0]
                eph = x[:, 2] - xhat[:, 2]
                sx = sx + ex * ex
                sph = sph + eph * eph
        rmse_x = torch.sqrt(sx / (N - K_rmse + 1))
        rmse_phi = torch.sqrt(sph / (N - K_rmse + 1))
        agg[f"rmse_x_sum_{est}"] = float(rmse_x.sum().item())
        agg[f"rmse_phi_sum_{est}"] = float(rmse_phi.sum().item())
        agg[f"J_mean_{est}"] = float(J.sum().item() / B)
        agg[f"asym_max_{est}"] = float(asym_max.max().item())
        agg[f"mineig_min_{est}"] = float(mineig_min.min().item())
        agg[f"trace_min_{est}"] = float(trace_min.min().item())
    return agg


def main():
    assert torch.cuda.is_available()
    dist, xn, phin = load_noise()
    Ad, Bd, Qd, Rd = ref.discretize(*ref.linear_ab(), ref.Q, ref.R, ref.TS)
    P_dare, K, _iters = ref.dare(Ad, Bd, Qd, Rd)
    # Wd exactly as the host-1 main() builds it: disturbance input matrix from
    # the CONTINUOUS linearization, Gd = TS*B + TS^2/2*(A B); Wd = SIG_D^2*TS*Gd Gd^T
    A_c, B_c = ref.linear_ab()
    Gd = ref.TS * B_c + 0.5 * ref.TS * ref.TS * (A_c @ B_c)
    Wd = ref.SIG_D * ref.SIG_D * ref.TS * (Gd @ Gd.T)
    Kvec = torch.tensor(K[0], dtype=torch.float64, device=DEV)
    Bd_vec = torch.tensor(Bd.ravel(), dtype=torch.float64, device=DEV)

    agg = run_ensemble_gpu(dist, xn, phin, Ad, Bd_vec, Kvec, Wd)
    print("GPU aggregate checksums:")
    for k in ("rmse_x_sum_kf", "rmse_x_sum_ekf", "J_mean_kf", "J_mean_ekf"):
        print(f"  {k} = {agg[k]:.12f}")

    times = []
    for rep in range(4):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run_ensemble_gpu(dist, xn, phin, Ad, Bd_vec, Kvec, Wd)
        torch.cuda.synchronize()
        dtm = time.perf_counter() - t0
        if rep == 0:
            continue  # warmup
        times.append(dtm)
    med = statistics.median(times)

    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gpu_42_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("dtype", "seconds_median", "seconds_s1", "seconds_s2", "seconds_s3",
                    "rmse_x_sum_kf", "rmse_x_sum_ekf", "J_mean_kf", "J_mean_ekf",
                    "asym_max_kf", "asym_max_ekf", "mineig_min_kf", "mineig_min_ekf"))
        w.writerow(("fp64", f"{med:.4f}", *(f"{t:.4f}" for t in times),
                    *[f"{agg[k]:.12f}" for k in ("rmse_x_sum_kf", "rmse_x_sum_ekf",
                                                 "J_mean_kf", "J_mean_ekf",
                                                 "asym_max_kf", "asym_max_ekf",
                                                 "mineig_min_kf", "mineig_min_ekf")]))
    print(f"GPU batched ensemble (32 runs x 1000 steps): median {med:.3f} s")
    print("wrote", dest / "gpu_42_python.csv")


if __name__ == "__main__":
    main()
