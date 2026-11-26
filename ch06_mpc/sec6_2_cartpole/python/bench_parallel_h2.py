"""Parallel ensemble benchmark for sec6_2 (_work/ch06/SPEC.md 0/2/2b,
"Parallel artifact"). The parallel unit is one 32-run ensemble of the
bound-riding terminal-P design: perturbed initial angles
    phi0 = 0.5 + 5e-3*(Halton(i,2)-0.5),  i = 1..32
(deterministic Halton, standard radical inversion, base 2; x0 = (0, 0, phi0, 0)),
each run = the FIRST 100 closed-loop steps of the baseline setting
(N = 20, Ts = 0.01, terminal weight P = DARE solution, plant = nonlinear RK4
one step per period). The condensed QP matrices (build_condensed with P from
dare) are built inside every worker task -- dare and build_condensed are
cheap, and each task stays fully independent. Checksum = sum over the
ensemble of phi after step 100, printed with %.12f; it is invariant to the
worker count because pool.map returns results in index order and the
reduction is a sequential sum. Workers = 1, 2, 4, 8, 12, 16, 20, 24 through a
spawn-context multiprocessing Pool; spawned worker processes import this module
independently (the __main__ guard prevents recursion), so the worker function
lives at top level.

Run:  python bench_parallel_h2.py <workers>
The row of the given worker count in ../results/speedup_62_python_h2.csv is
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
import cartpole_mpc as C  # main guarded by __name__ == "__main__"; safe to import

NBENCH_N = 20             # baseline setting horizon
NBENCH_TS = 0.01          # baseline setting control period
NBENCH_STEPS = 100        # closed-loop steps per run


def halton(i, b):
    f, r = 1.0, 0.0
    while i > 0:
        f /= b
        r += f * (i % b)
        i //= b
    return r


def bench_phi0(i):
    return 0.5 + 5e-3 * (halton(i, 2) - 0.5)   # 0.5 = the bound-riding start (SPEC 2b)


def run_phi100(i):
    """Top-level worker: one perturbed run -- the first 100 closed-loop steps
    of the baseline setting; returns phi after the last (100th) step. The
    condensed design is rebuilt per task (dare + build_condensed are cheap)."""
    N, ts = NBENCH_N, NBENCH_TS
    A, B = C.linear_ab()
    Ad, Bd, Qd, Rd = C.discretize(A, B, ts)
    P, _K = C.dare(Ad, Bd, Qd, Rd)             # terminal weight = DARE solution
    H, T, Sfree, Qbar, _Rbar = C.build_condensed(Ad, Bd, Qd, Rd, P, N)
    Cm = np.vstack([np.eye(N), -np.eye(N)])
    d = np.full(2 * N, C.USAT)
    x = np.array([0.0, 0.0, bench_phi0(i), 0.0])
    for k in range(NBENCH_STEPS):
        g = T.T @ Qbar @ (Sfree @ x)
        u, _nact, ok = C.gi_qp(H, g, Cm, d)
        if not ok:
            raise RuntimeError("bench QP failed at step %d for i=%d" % (k, i))
        u1 = min(max(u[0], -C.USAT), C.USAT)   # defensive clip (QP respects the bound)
        x = C.rk4(x, u1, ts)                   # plant = nonlinear RK4, one step per period
    return float(x[2])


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
        ref += run_phi100(i)
    print("reference checksum sum_phi100=%.12f" % ref)

    times = []
    ctx = get_context("spawn")
    pool = ctx.Pool(processes=w)          # one pool per worker count, reused over reps
    try:
        for rep in range(3):
            t0 = time.perf_counter()
            ps = pool.map(run_phi100, list(range(1, 33)))   # index-ordered results
            times.append(time.perf_counter() - t0)
            chk = float(sum(ps))          # sequential reduction over index-ordered results
            if abs(chk - ref) > 1e-9 * (1.0 + abs(ref)):
                raise RuntimeError("checksum drift across reps/worker counts: %r vs %r" % (chk, ref))
            print("workers=%d rep=%d checksum=%.12f seconds=%.6f" % (w, rep + 1, chk, times[-1]))
    finally:
        pool.close()
        pool.join()
    times.sort()
    write_speedup_row(os.path.join(outdir, "speedup_62_python_h2.csv"),
                      w, times[1], times[0], times[1], times[2])
    print("wrote speedup_62_python_h2.csv (workers=%d)" % w)


if __name__ == "__main__":
    main()
