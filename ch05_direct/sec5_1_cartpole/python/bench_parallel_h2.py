"""Parallel speedup benchmark for sec5_1: an ensemble of 32 rollouts under the
recorded optimal control profile (Ipopt trapezoid solution), initial states perturbed
by 1e-3*(Halton(i,2)-0.5) on phi. The parallel unit = one full 32-rollout ensemble.
Writes results/speedup_41_python_h2.csv (columns workers,median_seconds,speedup,sample1..3)
and prints the checksum sum(final phi) asserted identical across worker counts.
Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid
1..24). Protocol otherwise identical to the host-1 benchmark.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cartpole_swingup as C


def halton(i, b):
    h, f = 0.0, 1.0
    while i > 0:
        f /= b
        h += f * (i % b)
        i //= b
    return h


def rollout(phi0, ts, us):
    x = np.array([0.0, 0.0, phi0, 0.0])
    dt = ts[1] - ts[0]
    for k in range(len(ts) - 1):
        x = C.rk4(x, us[k], dt)
    return x


def ensemble_sum(phis):
    d = np.loadtxt(os.path.join(HERE, "..", "results", "ipopt_trapezoid.csv"),
                   delimiter=",", skiprows=1)
    ts, us = d[:, 0], d[:, 5]
    total = 0.0
    for phi0 in phis:
        xf = rollout(phi0, ts, us)
        total += xf[2]
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    phis = [math.pi + 1e-3 * (halton(i, 2) - 0.5) for i in range(1, 33)]
    checksum_ref = None
    rows = []
    workers_list = (args.workers,) if args.workers else (1, 2, 4, 8, 12, 16, 20, 24)
    for w in workers_list:
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            if w == 1:
                csum = ensemble_sum(phis)
            else:
                chunks = [phis[i::w] for i in range(w)]
                with ThreadPoolExecutor(max_workers=w) as pool:
                    parts = list(pool.map(ensemble_sum, chunks))
                csum = sum(parts)
            times.append(time.perf_counter() - t0)
            if checksum_ref is None:
                checksum_ref = csum
            assert abs(csum - checksum_ref) < 1e-9, "checksum drift"
        times.sort()
        rows.append((w, times[1], times))
        print(f"workers={w} median_seconds={times[1]:.6f} checksum={csum:.12f}")
    if not args.workers:
        out = os.path.join(HERE, "..", "results", "speedup_41_python_h2.csv")
        with open(out, "w") as f:
            f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
            for w, med, t in rows:
                f.write(f"{w},{med:.6f},{rows[0][1] / med:.6f},{t[0]:.6f},{t[1]:.6f},{t[2]:.6f}\n")
        print("wrote", out)


if __name__ == "__main__":
    main()
