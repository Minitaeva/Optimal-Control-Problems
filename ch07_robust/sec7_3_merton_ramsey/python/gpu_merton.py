"""GPU variant of the sec7_3 Merton Monte Carlo (optimized-parameterized policy).

Same deterministic kernel as merton.py -- Euler-Maruyama wealth/volatility
paths under the frozen theta_star Chebyshev policy, normals from per-path
SplitMix64 streams -- evaluated as batched tensor computations on the CUDA
GPU. The integer streams run in torch int64 with logical right shifts; the
GPU transcendental results differ from libm by ulps and the wealth path
integrates those ulps (the documented C# cross-platform precedent), so the
checksum is recorded, not asserted.

Protocol per ensemble: one warmup + three timed repetitions, median,
torch.cuda.synchronize() brackets. The ensemble is the frozen 32 blocks x
NPMT//32 = 128 paths (checksum comparable to the host-1 row), then scaled
path counts -- the GPU buys sample size, not per-path speed.

Run:  python gpu_merton.py
Writes results/gpu_73_python.csv (npath_per_block,dtype,seconds_median,
seconds_s1,seconds_s2,seconds_s3,checksum,total_paths).
"""
import csv
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
RES = HERE / ".." / "results"

R, MU, RHO = 0.02, 0.08, 0.05
SIG0, SBAR, THETA, XI = 0.25, 0.25, 2.0, 0.05
AMAX = 3.0
NMCT, NPMT, DTMC = 20.0, 4096, 0.005
NBLOCKS = 32

DEV = "cuda"
M64 = -1
GOLD = 0x9E3779B97F4A7C15
M1C = 0xBF58476D1CE4E5B9
M2C = 0x94D049BB133111EB

STEPS = int(NMCT / DTMC)
SQ = float(np.sqrt(DTMC))


def _shr(x, k):
    return (x >> k) & ((1 << (64 - k)) - 1)


def two_uniforms(s):
    """Two chained SplitMix64 rounds: returns advanced states and both uniforms."""
    s1 = (s + GOLD) & M64
    z1 = s1
    z1 = (z1 ^ _shr(z1, 30)) * M1C & M64
    z1 = (z1 ^ _shr(z1, 27)) * M2C & M64
    z1 = z1 ^ _shr(z1, 31)
    s2 = (s1 + GOLD) & M64
    z2 = s2
    z2 = (z2 ^ _shr(z2, 30)) * M1C & M64
    z2 = (z2 ^ _shr(z2, 27)) * M2C & M64
    z2 = z2 ^ _shr(z2, 31)
    u1 = (torch.bitwise_right_shift(z1, 11) & ((1 << 53) - 1)).to(torch.float64) / 2.0**53
    u2 = (torch.bitwise_right_shift(z2, 11) & ((1 << 53) - 1)).to(torch.float64) / 2.0**53
    return s2, u1.clamp(max=1.0 - 1e-16), u2.clamp(max=1.0 - 1e-16)


class Policy:
    """alpha(sigma) = clip(cheb(theta_a), 0, AMAX); c/w = exp(clip(cheb(theta_c), -7, 1))."""

    def __init__(self, theta, deg):
        self.ta = torch.tensor(theta[:deg + 1], dtype=torch.float64, device=DEV)
        self.tc = torch.tensor(theta[deg + 1:2 * (deg + 1)], dtype=torch.float64, device=DEV)

    def _cheb(self, s):
        z = (2.0 * (s - SIG_LO) / (SIG_HI - SIG_LO) - 1.0)
        terms = self.ta.shape[0]
        acc = torch.zeros_like(z)
        t_prev = torch.ones_like(z)
        t_cur = z
        for i in range(terms):
            if i == 0:
                acc = acc + self.ta[i] * torch.ones_like(z)
                accc = self.tc[i] * torch.ones_like(z)
            elif i == 1:
                acc = acc + self.ta[i] * t_cur
                accc = accc + self.tc[i] * t_cur
            else:
                t_prev, t_cur = t_cur, 2.0 * z * t_cur - t_prev
                acc = acc + self.ta[i] * t_cur
                accc = accc + self.tc[i] * t_cur
        return acc, accc

    def alpha(self, sig):
        return self._cheb(sig)[0].clamp(0.0, AMAX)

    def cw(self, sig):
        return torch.exp(self._cheb(sig)[1].clamp(-7.0, 1.0))


SIG_LO = 0.05     # SGRID[0] of the host-1 design
SIG_HI = 0.80     # SGRID[-1]


def ensemble_paths(policy, npath, dtype):
    """Euler-Maruyama for all 32 blocks batched into one tensor; returns the
    checksum with the host-1 reduction semantics: per-block sums of log(W)
    accumulated in block order (sum of the 32 per-block sums)."""
    odd = torch.arange(1, 2 * npath + 1, 2, dtype=torch.int64, device=DEV)
    seeds = torch.arange(NBLOCKS, dtype=torch.int64, device=DEV) + 9000
    bases = (seeds * (1 << 32)) & M64
    states = (bases[:, None] + odd[None, :]).reshape(-1) & M64
    B = NBLOCKS * npath
    W = torch.ones(B, dtype=dtype, device=DEV)
    S = torch.full((B,), SIG0, dtype=dtype, device=DEV)
    U = torch.zeros(B, dtype=dtype, device=DEV)
    for k in range(STEPS):
        states, u1, u2 = two_uniforms(states)
        u1 = u1.to(dtype)
        u2 = u2.to(dtype)
        r = torch.sqrt(-2.0 * torch.log(u1))
        n1 = r * torch.cos(2.0 * torch.pi * u2)
        n2 = r * torch.sin(2.0 * torch.pi * u2)
        a = policy.alpha(S).to(dtype)
        c = (policy.cw(S) * W).to(dtype)
        disc = float(np.exp(-RHO * k * DTMC))
        U = U + disc * torch.log(c.clamp(min=1e-300)) * DTMC
        W = W + ((R + a * (MU - R)) * W - c) * DTMC + a * S * W * (SQ * n1)
        S = S + THETA * (SBAR - S) * DTMC + XI * (SQ * n2)
        S = S.clamp(0.02, 1.5)
    U = U + float(np.exp(-RHO * NMCT)) * torch.log(W.clamp(min=1e-300))
    lw = torch.log(W.clamp(min=1e-300)).reshape(NBLOCKS, npath).sum(dim=1)
    return lw.sum().item(), float(U.mean().item())


def main():
    assert torch.cuda.is_available()
    theta_file = RES / "theta_star.csv"
    if not theta_file.exists():
        theta_file = RES / "theta_star_julia.csv"
    theta_star = np.loadtxt(theta_file)
    deg = (len(theta_star) // 2) - 1
    policy = Policy(theta_star, deg)
    print(f"policy: theta_star deg={deg}, {NBLOCKS} blocks, {STEPS} Euler steps")

    dest = RES
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for npath in (NPMT // NBLOCKS, 4096, 16384, 65536):
        times = []
        chk = None
        for rep in range(4):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            total, _u = ensemble_paths(policy, npath, torch.float64)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if rep == 0:
                continue  # warmup
            times.append(dt)
            chk = total
        med = statistics.median(times)
        rows.append((npath, "fp64", f"{med:.3f}", *(f"{t:.3f}" for t in times),
                     f"{chk:.10f}", npath * NBLOCKS))
        print(f"  npath/block={npath:6d} ({npath * NBLOCKS:>8d} paths): median {med:.2f} s, "
              f"checksum {chk:.10f}")
    with (dest / "gpu_73_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("npath_per_block", "dtype", "seconds_median", "seconds_s1",
                    "seconds_s2", "seconds_s3", "checksum", "total_paths"))
        w.writerows(rows)
    print("wrote", dest / "gpu_73_python.csv")


if __name__ == "__main__":
    main()
