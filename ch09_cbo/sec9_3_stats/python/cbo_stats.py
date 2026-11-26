# -*- coding: utf-8 -*-
"""Statistics of success for CBO / PSO / SA on the 5-D benchmarks.

M = 100 runs per method per problem; per-run final best-so-far J (box-plot
data), success rates at the section-9.1 tolerances, and a CBO budget study on
5-D Rastrigin (NITER in {50, 100, 200, 400}, M = 100 independent runs each).
The deterministic kit is the sec9_1 one (SplitMix64 + Box-Muller normals,
Halton inits at radical-inverse index run*NPAR); the same constants
(SIG0 = 2.5, ALPHA = 0.5, BETA0 = GAMMA = 1, DT = 0.05, LAM = 1, NPAR = 50)
are reused unchanged -- no per-problem tuning.

PORT CONTRACT for C#/Julia: identical to python/cbo_benchmarks.py (elementwise
arithmetic in the same order, sequential weighted-mean reductions, first strict
minimum).  Python = C# bitwise; Julia within ~1e-9 relative (openlibm).
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20260704
NPAR, NITER, DT, LAM = 50, 300, 0.05, 1.0
SIG0, ALPHA = 2.5, 0.5
BETA0, GAMMA = 1.0, 1.0
M = 100
DIM = 5
BUDGETS = (50, 100, 200, 400)
TOL = {"rastrigin": 0.5, "ackley": 1e-2}
BASES = (2, 3, 5, 7, 11, 13, 17, 19)
W_PSO, C1, C2 = 0.729844, 1.496180, 1.496180
T0_SA, RHO_SA = 1.0, 0.99

_M64 = np.uint64((1 << 64) - 1)
_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1C = np.uint64(0xBF58476D1CE4E5B9)
_M2C = np.uint64(0x94D049BB133111EB)


def seed_base(seed):
    return np.uint64((seed * 2**32) % (1 << 64))


def splitmix_uniforms(states):
    s1 = (states + _GOLD) & _M64
    z1 = (s1 ^ (s1 >> np.uint64(30))) * _M1C & _M64
    z1 = (z1 ^ (z1 >> np.uint64(27))) * _M2C & _M64
    z1 = z1 ^ (z1 >> np.uint64(31))
    u1 = (z1 >> np.uint64(11)).astype(np.float64) / 2.0**53
    return np.minimum(u1, 1.0 - 1e-16)


def box_muller(u1, u2):
    u1 = np.clip(u1, 1e-300, 1.0)
    r = np.sqrt(-2.0 * np.log(u1))
    return r * np.cos(2.0 * np.pi * u2), r * np.sin(2.0 * np.pi * u2)


def halton(n, base, start=0):
    out = np.zeros(n)
    for i in range(start, start + n):
        f, r, k = 1.0, 0.0, i + 1
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        out[i - start] = r
    return out


def normals_run(run, npar, niter, dim):
    npair = (dim + 1) // 2
    states = seed_base(SEED + 10**9 * run) + np.arange(
        np.uint64(1), np.uint64(2 * npar * niter * npair + 1), dtype=np.uint64)
    u = splitmix_uniforms(states)
    zc, zs = box_muller(u[0::2], u[1::2])
    out = np.empty((npar, niter, dim))
    out[:, :, 0::2] = zc.reshape(npar, niter, npair)
    out[:, :, 1::2] = zs.reshape(npar, niter, npair)[:, :, :dim // 2]
    return out


def rastrigin(X):
    n = X.shape[-1]
    return 10.0 * n + (X**2 - 10.0 * np.cos(2.0 * np.pi * X)).sum(axis=-1)


def ackley(X):
    n = X.shape[-1]
    s1 = np.sqrt((X**2).sum(axis=-1) / n)
    s2 = np.cos(2.0 * np.pi * X).sum(axis=-1) / n
    return 20.0 - 20.0 * np.exp(-0.2 * s1) + math.e - np.exp(s2)


PROBLEMS = {"rastrigin": (-5.12, 5.12), "ackley": (-32.768, 32.768)}


def init_particles(run, fname, dim, npar):
    lo, hi = PROBLEMS[fname]
    return lo + (hi - lo) * np.stack(
        [halton(npar, BASES[c], start=run * npar) for c in range(dim)], axis=1)


def cbo_run(run, fname, niter=NITER):
    f = rastrigin if fname == "rastrigin" else ackley
    lo, hi = PROBLEMS[fname]
    X = init_particles(run, fname, DIM, NPAR)
    z = normals_run(run, NPAR, niter, DIM)
    SQDT = math.sqrt(DT)
    best = math.inf
    for it in range(niter):
        J = f(X)
        jm = float(J.min())
        if jm < best:
            best = jm
        beta = BETA0 * (1.0 + it)             # GAMMA = 1: exact, no libm pow
        sig = SIG0 / math.sqrt(1.0 + it)      # ALPHA = 1/2: IEEE-exact sqrt
        w_sum = 0.0
        vg = np.zeros(DIM)
        for i in range(NPAR):
            wi = math.exp(-beta * (float(J[i]) - jm))
            w_sum += wi
            vg += wi * X[i]
        vg /= w_sum
        X = X - LAM * DT * (X - vg) + (sig * SQDT) * z[:, it, :]
        np.clip(X, lo, hi, out=X)
    return best


def pso_run(run, fname):
    f = rastrigin if fname == "rastrigin" else ackley
    lo, hi = PROBLEMS[fname]
    X = init_particles(run, fname, DIM, NPAR)
    V = np.zeros((NPAR, DIM))
    p = X.copy()
    pJ = f(X)
    gJ = float(pJ.min())
    g = p[int(np.argmin(pJ))].copy()
    best = gJ
    for it in range(NITER):
        ntot = 2 * NPAR * DIM
        states = seed_base(SEED + 2 * 10**9 * run + 10**5 * it) + np.arange(
            np.uint64(1), np.uint64(ntot + 1), dtype=np.uint64)
        u = splitmix_uniforms(states)
        r1 = u[: NPAR * DIM].reshape(NPAR, DIM)
        r2 = u[NPAR * DIM:].reshape(NPAR, DIM)
        V = W_PSO * V + C1 * r1 * (p - X) + C2 * r2 * (g - X)
        X = X + V
        np.clip(X, lo, hi, out=X)
        J = f(X)
        msk = J < pJ
        p[msk] = X[msk]
        pJ[msk] = J[msk]
        if float(pJ.min()) < gJ:
            gJ = float(pJ.min())
            g = p[int(np.argmin(pJ))].copy()
        best = min(best, gJ)
    return best


def sa_run(run, fname):
    f = rastrigin if fname == "rastrigin" else ackley
    lo, hi = PROBLEMS[fname]
    x = lo + (hi - lo) * np.array(
        [halton(1, BASES[c], start=run)[0] for c in range(DIM)])
    J = float(f(x[None, :])[0])
    best = J
    T = T0_SA
    npair = (DIM + 1) // 2
    for it in range(NITER):
        states = seed_base(SEED + 3 * 10**9 * run) + np.arange(
            2 * it * npair + 1, 2 * (it + 1) * npair + 1, dtype=np.uint64)
        u = splitmix_uniforms(states)
        zc, zs = box_muller(u[0::2], u[1::2])
        z = np.empty(DIM)
        z[0::2] = zc
        z[1::2] = zs[: DIM // 2]
        xp = np.clip(x + T * z, lo, hi)
        Jp = float(f(xp[None, :])[0])
        d = Jp - J
        if d <= 0.0:
            x, J = xp, Jp
        else:
            states_a = seed_base(SEED + 4 * 10**9 * run + it) + np.uint64(1)
            acc = float(splitmix_uniforms(states_a[None])[0])
            if acc < math.exp(-d / T):
                x, J = xp, Jp
        best = min(best, J)
        T *= RHO_SA
    return best


METHODS = {"cbo": cbo_run, "pso": pso_run, "sa": sa_run}


def run_one(task):
    meth, fname, run = task
    return (meth, fname, run, METHODS[meth](run, fname))


def run_budget(task):
    b, run = task
    return (b, run, cbo_run(run, "rastrigin", niter=BUDGETS[b]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=0)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    tasks = [(m, p, r) for m in ("cbo", "pso", "sa")
             for p in ("rastrigin", "ackley") for r in range(M)]
    t0 = time.perf_counter()
    if args.parallel:
        with ProcessPoolExecutor(max_workers=args.parallel) as ex:
            res = list(ex.map(run_one, tasks))
    else:
        res = [run_one(t) for t in tasks]
    seconds = time.perf_counter() - t0
    if args.bench:
        print("%.3f" % seconds)
        return

    # budget study (serial; the ensemble benchmark above is the measured one)
    bres = [run_budget(t) for t in ((b, r) for b in range(len(BUDGETS))
                                    for r in range(M))]

    resdir = os.path.join(args.dir, "..", "results")
    with open(os.path.join(resdir, "stats_runs.csv"), "w") as fh:
        fh.write("method,problem,run,final_j\n")
        for meth, fname, run, best in sorted(res):
            fh.write("%s,%s,%d,%.17g\n" % (meth, fname, run, best))
    with open(os.path.join(resdir, "budget_study.csv"), "w") as fh:
        fh.write("niter,run,final_j\n")
        for b, run, best in sorted(bres):
            fh.write("%d,%d,%.17g\n" % (BUDGETS[b], run, best))

    summary = {"seed": SEED, "M": M, "dim": DIM, "npar": NPAR,
               "sig0": SIG0, "alpha": ALPHA, "seconds": seconds,
               "problems": {}, "budget": {}}
    for meth in ("cbo", "pso", "sa"):
        for fname in ("rastrigin", "ackley"):
            vals = [best for m, f, r, best in sorted(res)
                    if m == meth and f == fname]
            tol = TOL[fname]
            checksum = 0.0
            for v in vals:
                checksum += v
            summary["problems"].setdefault(
                "%s_%dd" % (fname, DIM), {})[meth] = {
                "mean": sum(vals) / len(vals),
                "median": sorted(vals)[len(vals) // 2],
                "best": min(vals),
                "worst": max(vals),
                "success": sum(1 for v in vals if v <= tol),
                "checksum": checksum,
            }
    for b in range(len(BUDGETS)):
        vals = [best for bb, r, best in sorted(bres) if bb == b]
        checksum = 0.0
        for v in vals:
            checksum += v
        summary["budget"][str(BUDGETS[b])] = {
            "mean": sum(vals) / len(vals),
            "success": sum(1 for v in vals if v <= TOL["rastrigin"]),
            "checksum": checksum,
        }
    out = os.path.join(resdir, "summary_python.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary["problems"], indent=1))
    print(json.dumps(summary["budget"], indent=1))
    print("seconds %.1f -> %s" % (seconds, out))


if __name__ == "__main__":
    main()
