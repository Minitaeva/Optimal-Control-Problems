"""Parallel speedup benchmark (parallel artifact, _work/ch05/SPEC.md 0/2).

The parallel unit is the ensemble of 32 perturbed Goddard NLPs: q_max scaled
by 1 + 0.02*(Halton(i,2) - 0.5), i = 1..32, each solved with scipy SLSQP
(trapezoid collocation, free tf). Workers 1/2/4/8, median of 3; checksum =
sum of h(tf) over the 32 problems, asserted identical across worker counts.

Honest notes:
  - the ensemble is solved at the REDUCED size N = 120 (production N = 400)
    so the full 12-rep benchmark fits the 2-core machine;
  - threads, not processes: a process pool failed on this Windows box in the
    ch3 precedent (WinError 5), and sec5_1 followed the ch4 precedent of a
    ThreadPoolExecutor with an honest (GIL-bound) result. The SLSQP Fortran
    kernel may release the GIL; the measured speedups are reported as measured.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goddard_cstr as G

N_BENCH = 120


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def solve_goddard_h(N, qmax, z0):
    P = G.build_goddard(N, qmax=qmax)
    cons = [{"type": "eq", "fun": P["gE"], "jac": P["gE_jac"]},
            {"type": "ineq", "fun": P["gI"], "jac": P["gI_jac"]}]
    r = minimize(P["f_val"], z0, jac=P["f_grad"], constraints=cons,
                 bounds=P.get("bounds"), method="SLSQP",
                 options={"maxiter": 1000, "ftol": 1e-12})
    if not r.success:
        raise RuntimeError(f"goddard bench solve failed: {r.message}")
    return -P["f_val"](r.x)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    ap.add_argument("--N", type=int, default=N_BENCH)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    N = args.N
    qmaxs = [G.Q_MAX * (1.0 + 0.02 * (halton(i, 2) - 0.5)) for i in range(1, 33)]
    z0s = [G.build_goddard(N, qmax=q)["z0"]() for q in qmaxs]
    hs0 = [solve_goddard_h(N, qmaxs[i], z0s[i]) for i in range(32)]
    checksum0 = float(sum(hs0))
    print(f"reference checksum sum_h={checksum0:.12f}")

    def run_ensemble(w):
        with ThreadPoolExecutor(max_workers=w) as pool:
            hs = list(pool.map(solve_goddard_h,
                               [N] * 32, qmaxs, z0s))
        return float(sum(hs))

    rows = []
    for w in (1, 2, 4, 8):
        times = []
        chk = None
        for _ in range(3):
            t0 = time.perf_counter()
            c = run_ensemble(w)
            times.append(time.perf_counter() - t0)
            chk = c
            assert abs(c - checksum0) < 1e-9 * (1.0 + abs(checksum0)), \
                "checksum drift across worker counts"
        times.sort()
        rows.append((w, times[1], times))
        print(f"workers={w} median_seconds={times[1]:.6f} checksum={chk:.12f}")
    with open(os.path.join(args.output, "speedup_52_python.csv"), "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for w, med, t in rows:
            f.write(f"{w},{med:.6f},{rows[0][1] / med:.6f},"
                    f"{t[0]:.6f},{t[1]:.6f},{t[2]:.6f}\n")
    print(f"wrote speedup_52_python.csv (N={N})")


if __name__ == "__main__":
    main()
