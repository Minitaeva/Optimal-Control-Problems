"""Parallel ensemble benchmark for sec6_1 (_work/ch06/SPEC.md 0/1, "Parallel
artifact"). The parallel unit is one 32-run ensemble of the MYOPIC
ceiling-riding scenario (N = 3, Q = diag(500, 1), R = 0.05) truncated to the
FIRST 10 closed-loop steps: perturbed initial states
    x0 = (0.9, 1.0) + 1e-2*(Halton(i,2)-0.5, Halton(i,3)-0.5),  i = 1..32
(deterministic Halton, standard radical inversion, bases 2 and 3). Each run:
Ts = 0.1, RK4 with 4 substeps per control period, the deterministic two-start
protocol of SPEC 0 (implemented inside cstr_mpc.mpc_step: the warm guess and
the full-heat guess u = +USAT, lower objective wins; on the first step the
warm guess is zeros), plant = prediction (nominal). Checksum = sum over the
ensemble of c after step 10, printed with %.12f; it is invariant to the
worker count because pool.map returns results in index order and the
reduction is a sequential sum. Workers = 1, 2, 4, 8, 12, 16, 20, 24 through a
spawn-context multiprocessing Pool; spawned worker processes import this module
independently (the __main__ guard prevents recursion), so the worker function
lives at top level.

Run:  python bench_parallel_h2.py <workers>
The row of the given worker count in ../results/speedup_61_python_h2.csv is
created/updated (header written on first creation); the speedup column is
recomputed against the stored workers = 1 median, so run workers = 1 first.
Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
grid 1..24). Protocol otherwise identical to the host-1 benchmark.
"""
import os
import sys
import time
from multiprocessing import Pool, get_context

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cstr_mpc as C      # main guarded by __name__ == "__main__"; safe to import

NBENCH_N = 3              # myopic scenario horizon
NBENCH_QW = np.array([500.0, 1.0])   # Q = diag(500, 1), R = 0.05 hardcoded in mpc_step
NBENCH_STEPS = 10         # closed-loop steps per run


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def bench_x0(i):
    return (0.9 + 1e-2 * (halton(i, 2) - 0.5), 1.0 + 1e-2 * (halton(i, 3) - 0.5))


def run_myopic_10(i):
    """Top-level worker: one perturbed run -- the first 10 closed-loop steps
    of the myopic scenario; returns c after the last (10th) step."""
    x = np.array(bench_x0(i), float)
    us = np.zeros(NBENCH_N)               # first-step warm guess = zeros
    for k in range(NBENCH_STEPS):
        res = C.mpc_step(x, us, NBENCH_N, NBENCH_QW)   # two-start protocol inside
        uv = list(res.x)
        us = np.array(uv[1:] + [uv[-1]])  # warm start: shift by one
        x = C.rk4(x, uv[0], C.TS, C.NSUB)              # plant = prediction (nominal)
    return float(x[0])


def write_speedup_row(path, w, med, s1, s2, s3):
    """Create/update the row of worker count w; the speedup column is
    recomputed for all rows against the stored workers = 1 median."""
    rows = {}
    if os.path.isfile(path):
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
        for l in lines[1:]:
            p = l.split(",")
            rows[int(p[0])] = (float(p[1]), float(p[3]), float(p[4]), float(p[5]))
    rows[w] = (med, s1, s2, s3)
    base = rows.get(1, (0.0, 0.0, 0.0, 0.0))[0]
    if w != 1 and base <= 0.0:
        raise SystemExit("no workers=1 baseline in %s; run `python bench_parallel_h2.py 1` first" % path)
    with open(path, "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for wv in sorted(rows):
            medv, a, b, c = rows[wv]
            sp = 1.0 if wv == 1 else base / medv
            f.write("%d,%.6f,%.6f,%.6f,%.6f,%.6f\n" % (wv, medv, sp, a, b, c))


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python bench_parallel_h2.py <workers>")
    w = int(sys.argv[1])
    if w not in (1, 2, 4, 8, 12, 16, 20, 24):
        raise SystemExit("workers must be one of 1, 2, 4, 8, 12, 16, 20, 24 (got %d)" % w)
    outdir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(outdir, exist_ok=True)

    # sequential reference ensemble: the checksum source (also warms imports)
    ref = 0.0
    for i in range(1, 33):
        ref += run_myopic_10(i)
    print("reference checksum sum_c10=%.12f" % ref)

    times = []
    ctx = get_context("spawn")
    pool = ctx.Pool(processes=w)          # one pool per worker count, reused over reps
    try:
        for rep in range(3):
            t0 = time.perf_counter()
            cs = pool.map(run_myopic_10, list(range(1, 33)))   # index-ordered results
            times.append(time.perf_counter() - t0)
            chk = float(sum(cs))          # sequential reduction over index-ordered results
            if abs(chk - ref) > 1e-9 * (1.0 + abs(ref)):
                raise RuntimeError("checksum drift across reps/worker counts: %r vs %r" % (chk, ref))
            print("workers=%d rep=%d checksum=%.12f seconds=%.6f" % (w, rep + 1, chk, times[-1]))
    finally:
        pool.close()
        pool.join()
    times.sort()
    write_speedup_row(os.path.join(outdir, "speedup_61_python_h2.csv"),
                      w, times[1], times[0], times[1], times[2])
    print("wrote speedup_61_python_h2.csv (workers=%d)" % w)


if __name__ == "__main__":
    main()
