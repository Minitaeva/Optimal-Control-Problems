# -*- coding: utf-8 -*-
"""Consensus-based optimization on the Rastrigin and Ackley benchmarks.

CBO is tested for globality against three deterministic baselines (PSO,
simulated annealing, multistart gradient descent) on the two classic
multimodal benchmarks, in 2-D (pictures) and 5-D (statistics).

All stochastic ingredients are DETERMINISTIC streams shared by the three
platforms (Python / C# / Julia), so the run ensembles are common random
numbers in the sense of chapter 7:

- uniforms: SplitMix64, state(j) = ((seed * 2^32 mod 2^64) + j + 1) mod 2^64,
  u = mix(state) >> 11 / 2^53 clipped to <= 1 - 1e-16 (chapter-8 formula);
- normals: Box-Muller on the pairs (u[2m], u[2m+1]), z_even = r cos(2 pi u2),
  z_odd = r sin(2 pi u2), pairs interleaved into components 0,1,2,...;
  a prototype lesson (documented in the text): the same construction on
  Halton pairs (vdc2, vdc3 of one stride-multiplied index) is badly biased
  and drives the consensus cloud out of the box in 5-D;
- initial particles: Halton (bases 2,3,5,7,11,13,17,19), run r starts at
  radical-inverse index r*NPAR (distinct inits per run);
- stream seeds: CBO noise SEED + 10^9*run; PSO r1/r2 SEED + 2*10^9*run +
  10^5*it (first npar*dim states -> r1, next -> r2); SA proposals
  SEED + 3*10^9*run (2*npair states per iteration block); SA acceptance
  SEED + 4*10^9*run + it (one state).

PORT CONTRACT for C#/Julia: every per-particle arithmetic expression below is
elementwise and written in the same order; the two weighted-mean reductions
(over particles) are sequential loops in particle order; min/argmin take the
FIRST strict minimum.  Expected agreement: Python = C# bitwise (same Windows
libm), Julia within ~1e-9 relative (openlibm last-ulp differences), checksums
reported for all three.

Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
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
R = 32                                    # runs per (problem, dim, method)
TOL = {"rastrigin": 0.5, "ackley": 1e-2}  # success thresholds (SPEC)
MSTART = 16                               # multistart gradient starts
FD_H, GD_STEP0, GD_DECAY = 1e-6, 0.05, 0.999

BASES = (2, 3, 5, 7, 11, 13, 17, 19)
PROBLEMS = {
    "rastrigin": (-5.12, 5.12),
    "ackley": (-32.768, 32.768),
}
W_PSO, C1, C2 = 0.729844, 1.496180, 1.496180   # Clerc-Kennedy constriction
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
    """CBO noise for one run: z[particle, iter, comp]; pair index
    m = particle*niter*npair + iter*npair + pair."""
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


def cbo_run(run, fname, dim, want_hist=False, want_snap=False):
    f = rastrigin if fname == "rastrigin" else ackley
    lo, hi = PROBLEMS[fname]
    X = lo + (hi - lo) * np.stack(
        [halton(NPAR, BASES[c], start=run * NPAR) for c in range(dim)], axis=1)
    z = normals_run(run, NPAR, NITER, dim)
    SQDT = math.sqrt(DT)
    best = math.inf
    hist = np.empty(NITER) if want_hist else None
    snap_iters = (0, 5, 20, 80, 299)
    snaps = []
    for it in range(NITER):
        J = f(X)
        jm = float(J.min())
        if jm < best:
            best = jm
        if want_hist:
            hist[it] = best
        if want_snap and it in snap_iters:
            snaps.append((it, X.copy()))
        beta = BETA0 * (1.0 + it)             # GAMMA = 1: exact, no libm pow
        sig = SIG0 / math.sqrt(1.0 + it)      # ALPHA = 1/2: IEEE-exact sqrt
        # sequential weighted mean over particles (port contract)
        w_sum = 0.0
        vg = np.zeros(dim)
        for i in range(NPAR):
            wi = math.exp(-beta * (float(J[i]) - jm))
            w_sum += wi
            vg += wi * X[i]
        vg /= w_sum
        X = X - LAM * DT * (X - vg) + (sig * SQDT) * z[:, it, :]
        np.clip(X, lo, hi, out=X)
    return best, hist, snaps


def pso_run(run, fname, dim):
    f = rastrigin if fname == "rastrigin" else ackley
    lo, hi = PROBLEMS[fname]
    X = lo + (hi - lo) * np.stack(
        [halton(NPAR, BASES[c], start=run * NPAR) for c in range(dim)], axis=1)
    V = np.zeros((NPAR, dim))
    p = X.copy()
    pJ = f(X)
    gJ = float(pJ.min())
    g = p[int(np.argmin(pJ))].copy()
    best = gJ
    for it in range(NITER):
        ntot = 2 * NPAR * dim
        states = seed_base(SEED + 2 * 10**9 * run + 10**5 * it) + np.arange(
            np.uint64(1), np.uint64(ntot + 1), dtype=np.uint64)
        u = splitmix_uniforms(states)
        r1 = u[: NPAR * dim].reshape(NPAR, dim)
        r2 = u[NPAR * dim:].reshape(NPAR, dim)
        V = W_PSO * V + C1 * r1 * (p - X) + C2 * r2 * (g - X)
        X = X + V
        np.clip(X, lo, hi, out=X)
        J = f(X)
        m = J < pJ
        p[m] = X[m]
        pJ[m] = J[m]
        if float(pJ.min()) < gJ:
            gJ = float(pJ.min())
            g = p[int(np.argmin(pJ))].copy()
        best = min(best, gJ)
    return best, None, []


def sa_run(run, fname, dim):
    f = rastrigin if fname == "rastrigin" else ackley
    lo, hi = PROBLEMS[fname]
    x = lo + (hi - lo) * np.array(
        [halton(1, BASES[c], start=run)[0] for c in range(dim)])
    J = float(f(x[None, :])[0])
    best = J
    T = T0_SA
    npair = (dim + 1) // 2
    for it in range(NITER):
        states = seed_base(SEED + 3 * 10**9 * run) + np.arange(
            2 * it * npair + 1, 2 * (it + 1) * npair + 1, dtype=np.uint64)
        u = splitmix_uniforms(states)
        zc, zs = box_muller(u[0::2], u[1::2])
        z = np.empty(dim)
        z[0::2] = zc
        z[1::2] = zs[: dim // 2]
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
    return best, None, []


def grad_point(x, f, lo, hi, dim):
    g = np.empty(dim)
    for c in range(dim):
        e = np.zeros(dim)
        e[c] = FD_H
        xp = np.clip(x + e, lo, hi)
        xm = np.clip(x - e, lo, hi)
        g[c] = (float(f(xp[None, :])[0]) - float(f(xm[None, :])[0])) / (2.0 * FD_H)
    return g


def multistart_run(fname, dim):
    """Deterministic baseline: 16 Halton starts, finite-difference descent."""
    f = rastrigin if fname == "rastrigin" else ackley
    lo, hi = PROBLEMS[fname]
    best = math.inf
    for s in range(MSTART):
        x = lo + (hi - lo) * np.array(
            [halton(1, BASES[c], start=s)[0] for c in range(dim)])
        step = GD_STEP0
        for it in range(NITER):
            x = np.clip(x - step * grad_point(x, f, lo, hi, dim), lo, hi)
            step *= GD_DECAY
        best = min(best, float(f(x[None, :])[0]))
    return best, None, []


METHODS = {"cbo": cbo_run, "pso": pso_run, "sa": sa_run, "grad": multistart_run}


def run_one(task):
    meth, fname, dim, run = task
    if meth == "grad":
        best, _, _ = METHODS[meth](fname, dim)
    else:
        best, _, _ = METHODS[meth](run, fname, dim)
    return (meth, fname, dim, run, best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=0,
                    help="worker processes (0 = serial)")
    ap.add_argument("--bench", action="store_true",
                    help="timed benchmark for the speedup table (quiet)")
    ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    tasks = []
    for meth in ("cbo", "pso", "sa", "grad"):
        for fname in PROBLEMS:
            for dim in (2, 5):
                if meth == "grad" and dim != 2:
                    continue          # 5-D gradient multistart not part of the suite
                for run in range(R):
                    tasks.append((meth, fname, dim, run))

    t0 = time.perf_counter()
    if args.parallel:
        with ProcessPoolExecutor(max_workers=args.parallel) as ex:
            res = list(ex.map(run_one, tasks))
    else:
        res = [run_one(t) for t in tasks]
    seconds = time.perf_counter() - t0

    if args.bench:
        # benchmark protocol of chapters 4-7: the pass above is the warmup,
        # then 3 timed repetitions (one reusable worker pool); median reported
        ex = ProcessPoolExecutor(max_workers=args.parallel) if args.parallel else None
        samples = []
        for rep in range(3):
            t1 = time.perf_counter()
            if ex is not None:
                list(ex.map(run_one, tasks))
            else:
                for t in tasks:
                    run_one(t)
            samples.append(time.perf_counter() - t1)
        if ex is not None:
            ex.shutdown()
        samples.sort()
        print("%.3f %.3f %.3f %.3f" % (samples[1], samples[0], samples[1],
                                       samples[2]))
        return

    final = {}
    hist_avg = {}
    snaps = None
    for meth, fname, dim, run, best in res:
        final.setdefault((meth, fname, dim), []).append((run, best))
    summary = {"seed": SEED, "npar": NPAR, "niter": NITER, "dt": DT,
               "lam": LAM, "sig0": SIG0, "alpha": ALPHA,
               "beta0": BETA0, "gamma": GAMMA, "R": R, "seconds": seconds,
               "problems": {}}
    for (meth, fname, dim), lst in sorted(final.items()):
        lst.sort()
        vals = [b for _, b in lst]
        tol = TOL[fname]
        key = "%s_%dd" % (fname, dim)
        slot = summary["problems"].setdefault(key, {})
        checksum = 0.0
        for v in vals:                       # fixed-order checksum (port contract)
            checksum += v
        slot[meth] = {
            "mean": sum(vals) / len(vals),
            "median": sorted(vals)[len(vals) // 2],
            "best": min(vals),
            "worst": max(vals),
            "success": sum(1 for v in vals if v <= tol),
            "checksum": checksum,
        }
        if meth in ("cbo", "pso", "sa") and dim == 2:
            hist_avg[(meth, fname)] = []

    # best-so-far curves and snapshots need the full CBO runs (rerun cheaply)
    for fname in ("rastrigin", "ackley"):
        acc = np.zeros(NITER)
        for run in range(R):
            best, hist, _ = cbo_run(run, fname, 2, want_hist=True)
            acc += hist
        hist_avg[("cbo", fname)] = (acc / R).tolist()
    _, _, snaps = cbo_run(0, "rastrigin", 2, want_snap=True)

    with open(os.path.join(args.dir, "..", "results", "convergence_curves_h2.csv"), "w") as fh:
        fh.write("method,problem,iter,mean_best\n")
        for (meth, fname), curve in sorted(hist_avg.items()):
            for it, v in enumerate(curve):
                fh.write("%s,%s,%d,%.17g\n" % (meth, fname, it, v))
    with open(os.path.join(args.dir, "..", "results", "snapshots_2d_h2.csv"), "w") as fh:
        fh.write("iter,particle,x,y\n")
        for it, X in snaps:
            for i in range(NPAR):
                fh.write("%d,%d,%.17g,%.17g\n" % (it, i, X[i, 0], X[i, 1]))

    out = os.path.join(args.dir, "..", "results", "summary_python_h2.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary["problems"], indent=1))
    print("seconds %.1f -> %s" % (seconds, out))


if __name__ == "__main__":
    main()
