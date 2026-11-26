"""GPU variant of the chapter-9 CBO benchmark: the whole run ensemble batched.

The CPU benchmark parallelizes at the RUN level (448 independent programs).
The GPU variant parallelizes at the PARTICLE level: all R=32 runs of one
(problem, dim) CBO cell -- 32 x 50 = 1600 particles -- evolve as a single
(32, 50, dim) tensor through the 300 consensus iterations; the per-iteration
weighted-mean reduction becomes one batched reduction instead of 32 sequential
per-run loops. The Box-Muller noise tensors z[run, particle, iter, comp] are
precomputed on the CPU with the ORIGINAL uint64 SplitMix64 streams (imported
from cbo_benchmarks), so the random streams are bit-identical to the frozen
runs; only the float dynamics move to the GPU, where the batched reduction
order and GPU transcendentals shift the checksum -- recorded, not asserted.

Protocol per (problem, dim): one warmup + three timed repetitions of the full
2 x 32-run cell sweep, median, torch.cuda.synchronize() brackets.

Run:  python gpu_cbo.py
Writes results/gpu_91_python.csv (problem,dim,seconds_median,seconds_s1,
seconds_s2,seconds_s3,checksum,runs,particles).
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
import cbo_benchmarks as ref   # constants, uint64 streams, halton inits

DEV = "cuda"
M64 = -1
GOLD = 0x9E3779B97F4A7C15
M1C = 0xBF58476D1CE4E5B9
M2C = 0x94D049BB133111EB


def cbo_cell_gpu(fname, dim):
    """All 32 runs of one (problem, dim) CBO cell as a (32, 50, dim) tensor.

    Halton initial particles and the precomputed Box-Muller noise tensor are
    produced on the CPU with the original uint64 SplitMix64 functions (bit-
    identical streams); the GPU carries the float dynamics only."""
    lo, hi = ref.PROBLEMS[fname]
    X = np.stack([
        np.stack([ref.halton(ref.NPAR, ref.BASES[c], start=r * ref.NPAR)
                  for c in range(dim)], axis=1)
        for r in range(ref.R)])
    Xt = lo + (hi - lo) * torch.tensor(X, dtype=torch.float64, device=DEV)
    z = np.stack([ref.normals_run(r, ref.NPAR, ref.NITER, dim) for r in range(ref.R)])
    zt = torch.tensor(z, dtype=torch.float64, device=DEV)
    sqdt = math.sqrt(ref.DT)

    def cost(P):
        if fname == "rastrigin":
            return 10.0 * dim + (P ** 2 - 10.0 * torch.cos(2.0 * torch.pi * P)).sum(dim=-1)
        s1 = torch.sqrt((P ** 2).sum(dim=-1) / dim)
        s2 = torch.cos(2.0 * torch.pi * P).sum(dim=-1) / dim
        return 20.0 - 20.0 * torch.exp(-0.2 * s1) + math.e - torch.exp(s2)

    best = torch.full((ref.R,), math.inf, dtype=torch.float64, device=DEV)
    for it in range(ref.NITER):
        J = cost(Xt)
        best = torch.minimum(best, J.min(dim=1).values)
        beta = ref.BETA0 * (1.0 + it)
        sig = ref.SIG0 / math.sqrt(1.0 + it)
        wi = torch.exp(-beta * (J - J.min(dim=1, keepdim=True).values))
        vg = (wi[:, :, None] * Xt).sum(dim=1) / wi.sum(dim=1, keepdim=True)
        Xt = Xt - ref.LAM * ref.DT * (Xt - vg[:, None, :]) + (sig * sqdt) * zt[:, :, it, :]
        Xt = Xt.clamp(lo, hi)
    return float(np.sum(best.cpu().numpy()))


def main():
    assert torch.cuda.is_available()
    cells = [("rastrigin", 2), ("ackley", 2)]
    rows = []
    for fname, dim in cells:
        times = []
        chk = None
        for rep in range(4):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            chk = float(cbo_cell_gpu(fname, dim))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if rep == 0:
                continue  # warmup
            times.append(dt)
        med = statistics.median(times)
        rows.append((fname, dim, f"{med:.4f}", *(f"{t:.4f}" for t in times),
                     f"{chk:.10f}", ref.R, ref.NPAR))
        print(f"  {fname} {dim}D: median {med:.3f} s, checksum {chk:.10f}")
    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gpu_91_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("problem", "dim", "seconds_median", "seconds_s1", "seconds_s2",
                    "seconds_s3", "checksum", "runs", "particles"))
        w.writerows(rows)
    print("wrote", dest / "gpu_91_python.csv")


if __name__ == "__main__":
    main()
