"""GPU variant of the sec6_2 fleet MPC: 32 condensed box-QPs solved in one
batched interior-point loop.

The host-1 benchmark solves each perturbed closed loop serially (or over
workers); the controller inside every step is the own Goldfarb-Idnani dual
active-set QP -- branchy, host-sequential, inherently hard to batch. The GPU
variant keeps the same 32 condensed QP instances (one per perturbed initial
state of the bench ensemble, N = 20, terminal P = DARE, box |u| <= USAT) and
solves the WHOLE FLEET as one batched primal barrier interior-point loop:
Newton systems share the condensed Hessian H and differ only in the diagonal
barrier term, so each iteration is one torch.linalg.solve over a (32, N, N)
batch. Solutions are verified per instance against the CPU active-set solver
(max |du| recorded); the checksum is the sum of the 32 fleet first-controls.

Protocol: CPU serial reference timed once (warmup + 3 reps, median); GPU
batched loop warmup + 3 reps, median, torch.cuda.synchronize() brackets.

Run:  python gpu_62.py
Writes results/gpu_62_python.csv (n_fleet,seconds_cpu_serial,seconds_gpu,
seconds_gpu_s1,seconds_gpu_s2,seconds_gpu_s3,checksum_first_controls,
max_du_vs_gi,ipm_iters).
"""
import csv
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cartpole_mpc as ref   # condensed QP construction + Goldfarb-Idnani solver

DEV = "cuda"
N = 20
USAT = ref.USAT
NFLEET = 32


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def ipm_fleet(H, G, mu0=1e-2, mu_factor=0.3, mu_targets=16, inner=5):
    """Batched primal barrier IPM for min 0.5 u'Hu + g'u s.t. |u| <= USAT.
    G: (F, N) fleet linear terms; H: (N, N) shared. For each barrier parameter
    mu the loop takes up to `inner` Newton steps with a global per-instance
    fraction-to-boundary step. mu floors at 1e-9: the barrier optimum then sits
    ~mu/multiplier away from the active bound, well inside printed precision.
    Returns (U, total_newton_steps)."""
    F = G.shape[0]
    lo = G.new_full((F, N), -USAT)
    hi = G.new_full((F, N), USAT)
    U = torch.zeros(F, N, dtype=torch.float64, device=DEV)
    Hb = H[None]
    used = 0
    mu = mu0
    for _mu_it in range(mu_targets):
        for _inner in range(inner):
            used += 1
            s_lo = (U - lo).clamp(min=1e-280)
            s_hi = (hi - U).clamp(min=1e-280)
            grad = U @ H.t() + G - mu / s_lo + mu / s_hi
            D = mu / s_lo ** 2 + mu / s_hi ** 2        # (F, N)
            K = Hb + torch.diag_embed(D)
            du = -torch.linalg.solve(K, grad)
            with torch.no_grad():
                ratio_lo = torch.where(du < 0, 0.99 * (lo - U) / du.clamp(max=-1e-300),
                                       torch.ones_like(du))
                ratio_hi = torch.where(du > 0, 0.99 * (hi - U) / du.clamp(min=1e-300),
                                       torch.ones_like(du))
            a = torch.minimum(ratio_lo, ratio_hi).reshape(F, -1).min(dim=1).values \
                .clamp(max=1.0)                        # one step length per instance
            U = U + a[:, None] * du
            if float(torch.abs(du).max()) < 1e-13:
                return U, used
        mu = max(mu * mu_factor, 1e-9)
    return U, used


def main():
    assert torch.cuda.is_available()
    A, B = ref.linear_ab()
    # the bench ensemble setting: N = 20, ts = 0.01, terminal P = DARE
    ts = 0.01
    Ad, Bd, Qd, Rd = ref.discretize(A, B, ts)
    P, Klqr = ref.dare(Ad, Bd, Qd, Rd)
    H, T, Sfree, Qbar, Rbar = ref.build_condensed(Ad, Bd, Qd, Rd, P, N)
    T_t = torch.tensor(T, dtype=torch.float64, device=DEV)
    Qb_t = torch.tensor(Qbar, dtype=torch.float64, device=DEV)
    Sf_t = torch.tensor(Sfree, dtype=torch.float64, device=DEV)
    H_t = torch.tensor(H, dtype=torch.float64, device=DEV)
    Cbox = np.vstack([np.eye(N), -np.eye(N)])
    dbox = np.full(2 * N, USAT)

    # fleet of 32 perturbed initial states (the bench perturbation)
    x0s = np.array([[0.0, 0.0, 0.5 + 5e-3 * (halton(i, 2) - 0.5), 0.0]
                    for i in range(1, NFLEET + 1)])
    Gs = np.stack([T.T @ Qbar @ (Sfree @ x0) for x0 in x0s])

    # CPU serial reference: 32 Goldfarb-Idnani solves
    u_cpu = []
    t_cpu = []
    for rep in range(4):
        t0 = time.perf_counter()
        us = []
        for g_vec in Gs:
            u, _nact, ok = ref.gi_qp(H, g_vec, Cbox, dbox)
            assert ok
            us.append(u)
        t_cpu.append(time.perf_counter() - t0)
        if rep == 0:
            u_cpu = us  # first pass also the reference solutions
    cpu_med = statistics.median(t_cpu[1:])

    G_t = torch.tensor(Gs, dtype=torch.float64, device=DEV)
    U, iters = ipm_fleet(H_t, G_t)  # warmup
    times = []
    for rep in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        U, iters = ipm_fleet(H_t, G_t)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    gpu_med = statistics.median(times)
    u_gpu = U.cpu().numpy()
    max_du = float(np.max(np.abs(u_gpu - np.stack(u_cpu))))
    chk = float(u_gpu[:, 0].sum())

    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gpu_62_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("n_fleet", "seconds_cpu_serial", "seconds_gpu", "seconds_gpu_s1",
                    "seconds_gpu_s2", "seconds_gpu_s3", "checksum_first_controls",
                    "max_du_vs_gi", "ipm_iters"))
        w.writerow((NFLEET, f"{cpu_med:.6f}", f"{gpu_med:.6f}",
                    *(f"{t:.6f}" for t in times), f"{chk:.12f}",
                    f"{max_du:.3e}", iters))
    print(f"fleet QP: CPU serial (32 x GI) median {cpu_med * 1000:.2f} ms; "
          f"GPU batched IPM median {gpu_med * 1000:.2f} ms ({iters} iters); "
          f"max|du| vs GI = {max_du:.3e}; checksum(first controls) = {chk:.12f}")
    print("wrote", dest / "gpu_62_python.csv")


if __name__ == "__main__":
    main()
