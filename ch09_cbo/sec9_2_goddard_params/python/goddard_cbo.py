# -*- coding: utf-8 -*-
"""CBO on a polynomial thrust parameterization of the Goddard ascent.

The ch2 Goddard benchmark (Bryson/COPS normalization) with the final time
FROZEN at the shooting value tf* = 0.19885626210374738 and the thrust program
parameterized as an degree-7 polynomial T(tau) = sum_k theta_k tau^k on
tau = t/tf, clipped to [0, 3.5].  The apogee terminal condition v(tf) = 0 and
the fuel constraint m(tf) >= 0.6 enter as quadratic penalties:

    J(theta) = -h(tf) + 1e3 max(0, 0.6 - m(tf))^2 + 1e2 v(tf)^2.

The dynamics are integrated by own fixed-step RK4 (800 steps over [0, tf]),
same rhs as ch2: D = 310 v^2 exp(-500 (h-1)), g = 1/h^2, c = 0.5,
h(0) = 1, v(0) = 0, m(0) = 1.  The exp argument is clamped at 700 so that
nonsensical particles (h << 1) produce huge-but-finite drag and are rejected
by the optimizer instead of poisoning the consensus weights with NaN.

CBO uses the section-9.1 deterministic kit unchanged (SplitMix64 + Box-Muller
normals, Halton initial particles in the box [-10, 10]^8, annealing
beta = (1+t), sigma_t = 2.5/sqrt(1+t), dt = 0.05, LAM = 1, NPAR = 50).

Reference values (FROZEN, quoted not recomputed): ch2 three-arc shooting
h* = 1.0128369183192143 (t1 = 0.0235097, t2 = 0.0726707); ch5 collocation
h_tf = 1.012816770904 (Ipopt, N = 30).  A degree-7 polynomial cannot
reproduce the bang-singular-coast structure; the honest gap is reported.

PORT CONTRACT: identical to python/cbo_benchmarks.py (elementwise arithmetic
in the same order, sequential weighted-mean reductions, first strict minimum).
Python = C# bitwise; Julia within ~1e-9 relative (openlibm exp/cos).
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

SEED = 20260704
TF = 0.19885626210374738
NSTEPS = 800
HDT = TF / NSTEPS
DC, KK, CC, TMAX, MF = 310.0, 500.0, 0.5, 3.5, 0.6
NDIM = 8
THLO, THHI = -10.0, 10.0
NPAR, NITER, DT, LAM = 50, 400, 0.05, 1.0
BETA0 = 1.0                                  # beta_t = BETA0 * (1 + t)  (GAMMA = 1)
SIG0 = 2.5                                   # sigma_t = SIG0 / sqrt(1 + t)
MU_M, MU_V = 1e3, 1e2
R = 16
BASES = (2, 3, 5, 7, 11, 13, 17, 19)
HSTAR = 1.0128369183192143                   # ch2 shooting ethalon (quoted)
T1_CH2, T2_CH2 = 0.023509684042974734, 0.0726707434412696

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


def thrust_vec(theta, tau):
    """T(tau) per particle row; sequential power accumulation (port contract)."""
    s = np.zeros(theta.shape[0])
    p = np.ones(theta.shape[0])
    for k in range(theta.shape[1]):
        s = s + theta[:, k] * p
        p = p * tau
    return np.clip(s, 0.0, TMAX)


def rhs(hh, vv, mm, TT):
    a = np.minimum(-KK * (hh - 1.0), 700.0)   # overflow guard (identical everywhere)
    D = DC * vv * vv * np.exp(a)
    g = 1.0 / (hh * hh)
    return vv, (TT - D) / mm - g, -TT / CC


def integrate(theta, want_traj=False):
    """RK4 over [0, TF]; theta (n, 8) -> (h, v, m) at tf; optional dense trace."""
    n = theta.shape[0]
    h = np.ones(n)
    v = np.zeros(n)
    m = np.ones(n)
    traj = []
    for step in range(NSTEPS):
        t = step * HDT
        T1 = thrust_vec(theta, t / TF)
        T2 = thrust_vec(theta, (t + HDT / 2.0) / TF)
        T4 = thrust_vec(theta, (t + HDT) / TF)
        a = rhs(h, v, m, T1)
        b = rhs(h + HDT / 2.0 * a[0], v + HDT / 2.0 * a[1],
                m + HDT / 2.0 * a[2], T2)
        c = rhs(h + HDT / 2.0 * b[0], v + HDT / 2.0 * b[1],
                m + HDT / 2.0 * b[2], T2)
        d = rhs(h + HDT * c[0], v + HDT * c[1], m + HDT * c[2], T4)
        if want_traj:
            traj.append((t, float(h[0]), float(v[0]), float(m[0]), float(T1[0])))
        h = h + HDT * (a[0] + 2.0 * b[0] + 2.0 * c[0] + d[0]) / 6.0
        v = v + HDT * (a[1] + 2.0 * b[1] + 2.0 * c[1] + d[1]) / 6.0
        m = m + HDT * (a[2] + 2.0 * b[2] + 2.0 * c[2] + d[2]) / 6.0
    if want_traj:
        traj.append((TF, float(h[0]), float(v[0]), float(m[0]),
                     float(thrust_vec(theta, 1.0)[0])))
    return h, v, m, (np.array(traj) if want_traj else None)


def objective(theta):
    h, v, m, _ = integrate(theta)
    return -h + MU_M * np.maximum(0.0, MF - m) ** 2 + MU_V * v * v


SNAP_ITERS = (0, 25, 100, 250, 399)


def cbo_run(run, want_trace=False):
    theta = THLO + (THHI - THLO) * np.stack(
        [halton(NPAR, BASES[c], start=run * NPAR) for c in range(NDIM)], axis=1)
    z = normals_run(run, NPAR, NITER, NDIM)
    SQDT = math.sqrt(DT)
    best = math.inf
    theta_best = None
    trace = np.empty(NITER) if want_trace else None
    snaps = []
    for it in range(NITER):
        J = objective(theta)
        jm = float(J.min())
        if jm < best:
            best = jm
            theta_best = theta[int(np.argmin(J))].copy()
        if want_trace:
            trace[it] = best
        if want_trace and it in SNAP_ITERS:
            snaps.append((it, theta.copy()))
        beta = BETA0 * (1.0 + it)                              # GAMMA = 1: exact
        sig = SIG0 / math.sqrt(1.0 + it)                       # ALPHA = 1/2: exact
        w_sum = 0.0
        vg = np.zeros(NDIM)
        for i in range(NPAR):
            wi = math.exp(-beta * (float(J[i]) - jm))
            w_sum += wi
            vg += wi * theta[i]
        vg /= w_sum
        theta = theta - LAM * DT * (theta - vg) + (sig * SQDT) * z[:, it, :]
        np.clip(theta, THLO, THHI, out=theta)
    return best, theta_best, trace, snaps


def run_one(run):
    best, _, _, _ = cbo_run(run)
    return run, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel", type=int, default=0)
    ap.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    t0 = time.perf_counter()
    if args.parallel:
        with ProcessPoolExecutor(max_workers=args.parallel) as ex:
            res = list(ex.map(run_one, range(R)))
    else:
        res = [run_one(r) for r in range(R)]
    seconds = time.perf_counter() - t0
    res.sort()

    # frozen best run (python writes the figure inputs; C#/Julia verify sums)
    best, theta_best, trace, snaps = cbo_run(0, want_trace=True)
    bestrun = min(res, key=lambda rb: rb[1])
    if bestrun[0] != 0:
        best, theta_best, trace, snaps = cbo_run(bestrun[0], want_trace=True)

    resdir = os.path.join(args.dir, "..", "results")

    checksum = 0.0
    for _, b in res:
        checksum += b
    hs = [-b for _, b in res]
    summary = {
        "seed": SEED, "ndim": NDIM, "npar": NPAR, "niter": NITER,
        "dt": DT, "lam": LAM, "sig0": SIG0, "R": R,
        "tf": TF, "nsteps": NSTEPS, "mu_m": MU_M, "mu_v": MU_V,
        "hstar_ch2": HSTAR, "t1_ch2": T1_CH2, "t2_ch2": T2_CH2,
        "h_final_mean": sum(hs) / len(hs),
        "h_final_best": max(hs),
        "h_final_worst": min(hs),
        "success_5e-4": sum(1 for x in hs if x >= HSTAR - 5e-4),
        "checksum": checksum,
        "seconds": seconds,
    }
    out = os.path.join(resdir, "summary_python.json")
    with open(out, "w") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))

    h, v, m, traj = integrate(theta_best[None, :], want_traj=True)
    with open(os.path.join(resdir, "thrust_evolution.csv"), "w") as fh:
        fh.write("iter,particle,k,theta\n")
        for it, th in snaps:
            for i in range(NPAR):
                for k in range(NDIM):
                    fh.write("%d,%d,%d,%.17g\n" % (it, i, k, th[i, k]))
    with open(os.path.join(resdir, "traj_best.csv"), "w") as fh:
        fh.write("t,h,v,m,T\n")
        for row in traj:
            fh.write("%.17g,%.17g,%.17g,%.17g,%.17g\n" % tuple(row))
    tt = np.linspace(0.0, 1.0, 201)
    with open(os.path.join(resdir, "thrust_compare.csv"), "w") as fh:
        fh.write("tau,T_cbo,T_ch2\n")
        tr = np.loadtxt(os.path.join(
            args.dir, "..", "..", "..", "..", "Repository", "ch02_indirect",
            "sec2_3_goddard", "python", "trajectory.csv"),
            delimiter=",", skiprows=1)
        for tau in tt:
            fh.write("%.17g,%.17g,%.17g\n" % (
                tau, float(thrust_vec(theta_best[None, :], tau)[0]),
                float(np.interp(tau * TF, tr[:, 0], tr[:, 4]))))
    with open(os.path.join(resdir, "cbo_trace.csv"), "w") as fh:
        fh.write("iter,best_j\n")
        for it in range(NITER):
            fh.write("%d,%.17g\n" % (it, trace[it]))


if __name__ == "__main__":
    main()
