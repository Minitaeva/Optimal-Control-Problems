"""GPU variant of the sec5_3 parallel Jacobian-assembly kernel (N = 160).

The trapezoid defect Jacobian assembly -- the kernel whose host-1 parallel
table famously runs BELOW unity on the contended two-core host -- vectorized
into a handful of whole-tensor operations on the CUDA GPU: the analytic
rhs/rhs_jac of the cart-pole dynamics are evaluated batched over all N
segments, and the three block families of Jf are written with three vectorized
index_put calls (defect block on the left node, on the right node, and the
control column), so the assembly has no per-segment Python loop at all.

The float64 entries use the same analytic formulas; GPU transcendental ulps
may shift the Frobenius-norm checksum, which is therefore recorded (the frozen
host-1 value is 3.616198605542e+01).

Protocol: one warmup + three timed repetitions, median,
torch.cuda.synchronize() brackets.

Run:  python gpu_53.py
Writes results/gpu_53_python.csv (dtype,seconds_median,seconds_s1,seconds_s2,
seconds_s3,checksum,nodes).
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ip_newton as ref   # build_trapezoid + constants (TF, X0, XF, M, MPOLE, L, G)

DEV = "cuda"


def rhs_batch(X, u):
    """X: (K,4) tensor, u: (K,) tensor -> (K,4)."""
    s, c = torch.sin(X[:, 2]), torch.cos(X[:, 2])
    den = ref.M + ref.MPOLE * s * s
    ddx = (u + ref.MPOLE * ref.L * X[:, 3] ** 2 * s - ref.MPOLE * ref.G * s * c) / den
    ddphi = (-c * (u + ref.MPOLE * ref.L * X[:, 3] ** 2 * s)
             + (ref.M + ref.MPOLE) * ref.G * s) / (ref.L * den)
    return torch.stack([X[:, 1], ddx, X[:, 3], ddphi], dim=1)


def rhs_jac_batch(X, u):
    """Batched analytic Jacobians: returns Jx (K,4,4), Ju (K,4)."""
    s, c = torch.sin(X[:, 2]), torch.cos(X[:, 2])
    dphi = X[:, 3]
    den = ref.M + ref.MPOLE * s * s
    dden = 2.0 * ref.MPOLE * s * c
    A1 = u + ref.MPOLE * ref.L * dphi ** 2 * s - ref.MPOLE * ref.G * s * c
    dA1_dphi = ref.MPOLE * ref.L * dphi ** 2 * c - ref.MPOLE * ref.G * (c * c - s * s)
    dA1_ddphi = 2.0 * ref.MPOLE * ref.L * dphi * s
    A2 = -c * (u + ref.MPOLE * ref.L * dphi ** 2 * s) + (ref.M + ref.MPOLE) * ref.G * s
    dA2_dphi = (s * (u + ref.MPOLE * ref.L * dphi ** 2 * s)
                - c * (ref.MPOLE * ref.L * dphi ** 2 * c)
                + (ref.M + ref.MPOLE) * ref.G * c)
    dA2_ddphi = -c * 2.0 * ref.MPOLE * ref.L * dphi * s
    K = X.shape[0]
    Jx = torch.zeros(K, 4, 4, dtype=torch.float64, device=DEV)
    Ju = torch.zeros(K, 4, dtype=torch.float64, device=DEV)
    Jx[:, 0, 1] = 1.0
    Jx[:, 1, 2] = (dA1_dphi * den - A1 * dden) / (den * den)
    Jx[:, 1, 3] = dA1_ddphi / den
    Ju[:, 1] = 1.0 / den
    Jx[:, 2, 3] = 1.0
    Jx[:, 3, 2] = (dA2_dphi * den - A2 * dden) / (ref.L * den * den)
    Jx[:, 3, 3] = dA2_ddphi / (ref.L * den)
    Ju[:, 3] = -c / (ref.L * den)
    return Jx, Ju


def assemble_gpu(N, dt, xs_t, us_t, n, mE, nx1):
    """One vectorized assembly: returns (Jf, res) as GPU tensors."""
    K = N
    fk = rhs_batch(xs_t[:N], us_t)             # f(x_k, u_k)
    fk1 = rhs_batch(xs_t[1:], us_t)            # f(x_{k+1}, u_k)
    Jxk, Juk = rhs_jac_batch(xs_t[:N], us_t)
    Jxk1, Juk1 = rhs_jac_batch(xs_t[1:], us_t)

    I4 = torch.eye(4, dtype=torch.float64, device=DEV)
    blk1 = -I4[None] - 0.5 * dt * Jxk          # (N,4,4)
    blk2 = I4[None] - 0.5 * dt * Jxk1
    col3 = -0.5 * dt * (Juk + Juk1)            # (N,4)

    Jf = torch.zeros(mE, n, dtype=torch.float64, device=DEV)
    # flat scatter indices: row-major (mE, n) matrix
    k = torch.arange(K, device=DEV)
    i = torch.arange(4, device=DEV)
    rows = 4 * k[:, None] + i[None, :]                 # (N,4) block rows
    cols_l = 4 * k[:, None, None] + i[None, None, :]   # (N,1,4) left-node cols
    cols_r = 4 * (k + 1)[:, None, None] + i[None, None, :]
    idx1 = rows[:, :, None] * n + cols_l               # (N,4,4)
    idx2 = rows[:, :, None] * n + cols_r
    idx3 = rows * n + (4 * nx1 + k)[:, None]           # (N,4)
    Jf.view(-1)[idx1.reshape(-1)] = blk1.reshape(-1)
    Jf.view(-1)[idx2.reshape(-1)] = blk2.reshape(-1)
    Jf.view(-1)[idx3.reshape(-1)] = col3.reshape(-1)
    Jf[4 * N:4 * N + 4, 0:4] = I4
    Jf[4 * N + 4:, 4 * nx1 - 4:4 * nx1] = I4

    res = torch.zeros(mE, dtype=torch.float64, device=DEV)
    res[:4 * N] = (xs_t[1:] - xs_t[:N] - 0.5 * dt * (fk + fk1)).reshape(-1)
    res[4 * N:4 * N + 4] = xs_t[0] - torch.tensor(ref.X0, dtype=torch.float64, device=DEV)
    res[4 * N + 4:] = xs_t[N] - torch.tensor(ref.XF, dtype=torch.float64, device=DEV)
    return Jf, res


def main():
    assert torch.cuda.is_available()
    N = 160
    P = ref.build_trapezoid(N)
    z = P["z0"]()
    nx1 = N + 1
    xs = z[:4 * nx1].reshape(nx1, 4)
    us = z[4 * nx1:]
    n, mE = P["n"], P["mE"]
    dt = ref.TF / N

    xs_t = torch.tensor(xs, dtype=torch.float64, device=DEV)
    us_t = torch.tensor(us, dtype=torch.float64, device=DEV)
    Jf_cpu, res_cpu = P["gE_jac"](z), P["gE"](z)     # frozen reference assembly
    Jf, res = assemble_gpu(N, dt, xs_t, us_t, n, mE, nx1)
    dev_max = float((Jf.cpu() - torch.from_numpy(Jf_cpu)).abs().max().item())
    res_max = float((res.cpu() - torch.from_numpy(res_cpu)).abs().max().item())
    print(f"GPU assembly vs frozen reference: max|dJf|={dev_max:.3e}, max|dres|={res_max:.3e}")

    times = []
    for rep in range(4):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        Jf, res = assemble_gpu(N, dt, xs_t, us_t, n, mE, nx1)
        torch.cuda.synchronize()
        dtm = time.perf_counter() - t0
        if rep == 0:
            continue  # warmup
        times.append(dtm)
    med = statistics.median(times)
    chk = float(torch.linalg.norm(Jf).item())

    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gpu_53_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("dtype", "seconds_median", "seconds_s1", "seconds_s2",
                    "seconds_s3", "checksum", "nodes"))
        w.writerow(("fp64", f"{med:.6f}", *(f"{t:.6f}" for t in times),
                    f"{chk:.12e}", N))
    print(f"GPU assembly N={N}: median {med:.4f} s, Frobenius norm {chk:.12e}")
    print("wrote", dest / "gpu_53_python.csv")


if __name__ == "__main__":
    main()
