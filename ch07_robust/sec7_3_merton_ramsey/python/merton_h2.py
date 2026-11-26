# Merton portfolio problem (ch7 sec7.3, layers A-B).
#
# Wealth dynamics (log utility, CRRA gamma = 1):
#     dw = ((r + alpha (mu - r)) w - c) dt + alpha sigma w dW,
# constant sigma = 0.25 (layer A), then the OU stochastic volatility
#     d sigma = theta (sbar - sigma) dt + xi dW2            (layer B).
#
# The CRRA homogeneity reduces the value function exactly:
#     V(w, sigma) = ln(w)/rho + g(sigma),
# and the optimal policy follows from the HJB first-order conditions with
# V_w = 1/(rho w):  c* = rho w  and  alpha* = clip((mu - r)/sigma^2, 0, amax).
# With log utility the POLICY is volatility-blind even under OU sigma; the volatility
# enters the VALUE through g only. This is derived in the book and verified here.
#
# Layer A: constant sigma - closed-form policy and value; verified by an Euler-Maruyama
# Monte Carlo of the SDE under the analytic policy.
# Layer B: (i) g(sigma) by discounted value iteration on a sigma grid (the HJB reduces
# to a linear recursion for g; the source is s(sigma) = ln(rho) + (r + a(sig)(mu-r)
# - a(sig)^2 sigma^2/2 - rho)/rho with the FOC investment a(sig)); verified against a
# Feynman-Kac Monte Carlo of the same recursion.  (ii) policy parameterization
# alpha(sigma) = clip(cheb(sigma), 0, amax), c/w = exp(q(sigma)) optimized by an OWN
# deterministic Nelder-Mead on the CRN Monte Carlo objective
#     J(theta) = E[ int_0^T e^{-rho t} ln c dt + e^{-rho T} ln w_T ],
# T = 20 y, 4096 paths, dt = 0.005 - the parameterized policy rediscovers the analytic
# rule without using the homogeneity reduction.
#
# Outputs (results/): g_sigma.csv, policies.csv, nm_progress.csv, wealth_dist.csv,
# summary_merton.json, speedup_73_python.csv (--bench: 32 path blocks in parallel).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

R, MU, RHO = 0.02, 0.08, 0.05
SIG0, SBAR, THETA, XI = 0.25, 0.25, 2.0, 0.05
AMAX = 3.0
NS = 201
SGRID = np.linspace(0.05, 0.80, NS)
DT = 0.01
XG = np.array([-2.8569700342, -1.3556262383, 0.0, 1.3556262383, 2.8569700342])
WG = np.array([0.0112574113, 0.2220759220, 0.5333333333, 0.2220759220, 0.0112574113])
NMCT, NPMT, DTMC = 20.0, 4096, 0.005

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def invest_foc(sig):
    """FOC investment share with the leverage cap."""
    return np.clip((MU - R) / np.asarray(sig) ** 2, 0.0, AMAX)


def drift_term(sig):
    a = invest_foc(sig)
    return R + a * (MU - R) - a ** 2 * np.asarray(sig) ** 2 / 2.0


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


def value_iteration_g():
    src = np.log(RHO) + (drift_term(SGRID) - RHO) / RHO
    Sm = SGRID[:, None]
    SP = np.clip(Sm + THETA * (SBAR - Sm) * DT + XI * np.sqrt(DT) * XG[None, :],
                 SGRID[0], SGRID[-1])
    step = SGRID[1] - SGRID[0]
    idx = np.clip(((SP - SGRID[0]) / step).astype(int), 0, NS - 2)
    frac = (SP - SGRID[idx]) / step
    disc = np.exp(-RHO * DT)
    g = np.zeros(NS)
    M = np.zeros((NS, NS))
    rows = np.repeat(np.arange(NS), 5)
    # linear interpolation weights: (1 - frac) to the lower node, frac to the upper
    np.add.at(M, (rows, idx.ravel()), (WG[None, :] * (1 - frac)).ravel())
    np.add.at(M, (rows, (idx + 1).ravel()), (WG[None, :] * frac).ravel())
    for _ in range(60000):
        g = src * DT + disc * (M @ g)
    return g, src


def feynman_kac_mc(g, src):
    npt, tmc, dtmc = 20000, 60.0, 0.005
    steps = int(tmc / dtmc)
    sq = np.sqrt(dtmc)
    chunk = 500
    acc_total, acc2_total = 0.0, 0.0
    for c0 in range(0, npt, chunk):
        n = min(chunk, npt - c0)
        u2 = halton_block(n, steps, 2, c0)
        u3 = halton_block(n, steps, 3, c0)
        _, n2 = box_muller(u2, u3)
        S = np.full(n, SBAR)
        acc = np.zeros(n)
        for k in range(steps):
            acc += np.exp(-RHO * k * dtmc) * np.interp(S, SGRID, src) * dtmc
            S = S + THETA * (SBAR - S) * dtmc + XI * sq * n2[:, k]
            S = np.clip(S, 0.02, 1.5)
        acc += np.exp(-RHO * tmc) * np.interp(S, SGRID, g)
        acc_total += acc.sum()
        acc2_total += ((acc - acc.mean()) ** 2).sum()
    m = acc_total / npt
    sd = np.sqrt(acc2_total / npt)
    return float(m), float(1.96 * sd / np.sqrt(npt))


STRIDE = 7919   # prime stride on the flat (path, step) index: consecutive Halton
                # indices are digit-correlated, so adjacent steps and adjacent paths
                # must not use adjacent stream positions
def halton_block(npath, steps, base, start=0):
    """Halton uniforms for one path block: index = start + STRIDE*(path*steps + step + 1).
    Vectorized radical-inverse (digit loop over the whole block at once)."""
    n = npath * steps
    k = start + STRIDE * (np.arange(1, n + 1, dtype=np.int64))
    out = np.zeros(n)
    f = 1.0 / base
    while np.any(k > 0):
        out += f * (k % base)
        k //= base
        f /= base
    return out.reshape(npath, steps)


def box_muller(u1, u2):
    """Deterministic standard normals from uniform pairs (identical everywhere)."""
    u1 = np.clip(u1, 1e-300, 1.0)
    r = np.sqrt(-2.0 * np.log(u1))
    return r * np.cos(2.0 * np.pi * u2), r * np.sin(2.0 * np.pi * u2)


_M64 = np.uint64((1 << 64) - 1)
_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1C = np.uint64(0xBF58476D1CE4E5B9)
_M2C = np.uint64(0x94D049BB133111EB)


def splitmix_normals(states):
    """Two SplitMix64 rounds per state (vectorized uint64, wraps like hardware);
    returns the advanced states and two 53-bit uniforms per state."""
    s1 = (states + _GOLD) & _M64
    z1 = s1
    z1 = (z1 ^ (z1 >> np.uint64(30))) * _M1C & _M64
    z1 = (z1 ^ (z1 >> np.uint64(27))) * _M2C & _M64
    z1 = z1 ^ (z1 >> np.uint64(31))
    s2 = (s1 + _GOLD) & _M64
    z2 = s2
    z2 = (z2 ^ (z2 >> np.uint64(30))) * _M1C & _M64
    z2 = (z2 ^ (z2 >> np.uint64(27))) * _M2C & _M64
    z2 = z2 ^ (z2 >> np.uint64(31))
    u1 = (z1 >> np.uint64(11)).astype(np.float64) / 2.0**53
    u2 = (z2 >> np.uint64(11)).astype(np.float64) / 2.0**53
    return s2, np.minimum(u1, 1.0 - 1e-16), np.minimum(u2, 1.0 - 1e-16)


def mc_paths(policy_alpha, policy_cw, seed, npath, sig_stoch=True):
    """Euler-Maruyama paths; normals from the per-path SplitMix64 streams
    (vectorized uint64 arithmetic: exact integer ops, identical bits on all
    platforms; cos/sin agree across libms to ~1 ulp -- the measured agreement
    is reported in the chapter)."""
    steps = int(NMCT / DTMC)
    sq = float(np.sqrt(DTMC))
    states = (np.uint64(seed) * np.uint64(2**32) +
              np.arange(np.uint64(1), np.uint64(2 * npath + 1), np.uint64(2), dtype=np.uint64))
    W = np.ones(npath)
    S = np.full(npath, float(SIG0))
    U = np.zeros(npath)
    for k in range(steps):
        states, u1, u2 = splitmix_normals(states)
        r = np.sqrt(-2.0 * np.log(u1))
        n1 = r * np.cos(2.0 * np.pi * u2)
        n2v = r * np.sin(2.0 * np.pi * u2)
        a = policy_alpha(S)
        c = policy_cw(S) * W
        U += np.exp(-RHO * k * DTMC) * np.log(np.maximum(c, 1e-300)) * DTMC
        W = W + ((R + a * (MU - R)) * W - c) * DTMC + a * S * W * sq * n1
        if sig_stoch:
            S = S + THETA * (SBAR - S) * DTMC + XI * sq * n2v
            S = np.clip(S, 0.02, 1.5)
    U += np.exp(-RHO * NMCT) * np.log(np.maximum(W, 1e-300))
    return U, W


def cheb_design_matrix(sig, deg):
    z = (2.0 * (sig - SGRID[0]) / (SGRID[-1] - SGRID[0]) - 1.0)
    T = [np.ones_like(z), z]
    for i in range(2, deg + 1):
        T.append(2.0 * z * T[-1] - T[-2])
    return np.column_stack(T[:deg + 1])


def own_nelder_mead(f, x0, step=0.05, tol=1e-7, max_iter=250):
    """Deterministic textbook Nelder-Mead (identical implementation on all platforms)."""
    n = len(x0)
    xs = [np.array(x0, float)]
    for i in range(n):
        p = np.array(x0, float)
        p[i] += step
        xs.append(p)
    vals = [f(x) for x in xs]
    for it in range(max_iter):
        order = sorted(range(n + 1), key=lambda i: vals[i])
        xs = [xs[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol:
            break
        centroid = np.mean(xs[:-1], axis=0)
        xr = centroid + (centroid - xs[-1])
        fr = f(xr)
        if fr < vals[0]:
            xe = centroid + 2.0 * (centroid - xs[-1])
            fe = f(xe)
            if fe < fr:
                xs[-1], vals[-1] = xe, fe
            else:
                xs[-1], vals[-1] = xr, fr
        elif fr < vals[-2]:
            xs[-1], vals[-1] = xr, fr
        else:
            xc = centroid + 0.5 * (xs[-1] - centroid)
            fc = f(xc)
            if fc < vals[-1]:
                xs[-1], vals[-1] = xc, fc
            else:
                for i in range(1, n + 1):
                    xs[i] = xs[0] + 0.5 * (xs[i] - xs[0])
                    vals[i] = f(xs[i])
    order = sorted(range(n + 1), key=lambda i: vals[i])
    return xs[order[0]], vals[order[0]], it


def build_policy(theta, deg):
    """alpha(sigma) = clip(cheb(theta_a), 0, AMAX); c/w = exp(cheb(theta_c))."""
    na = deg + 1
    theta_a = theta[:na]
    theta_c = theta[na:2 * na]
    A = cheb_design_matrix(SGRID, deg)

    def alpha_of(sig):
        s = np.atleast_1d(np.asarray(sig, float))
        z = (2.0 * (s - SGRID[0]) / (SGRID[-1] - SGRID[0]) - 1.0)
        T = [np.ones_like(z), z]
        for i in range(2, deg + 1):
            T.append(2.0 * z * T[-1] - T[-2])
        val = sum(t * theta_a[i] for i, t in enumerate(T))
        return np.clip(val, 0.0, AMAX)

    def cw_of(sig):
        s = np.atleast_1d(np.asarray(sig, float))
        z = (2.0 * (s - SGRID[0]) / (SGRID[-1] - SGRID[0]) - 1.0)
        T = [np.ones_like(z), z]
        for i in range(2, deg + 1):
            T.append(2.0 * z * T[-1] - T[-2])
        val = sum(t * theta_c[i] for i, t in enumerate(T))
        return np.exp(np.clip(val, -7.0, 1.0))

    return alpha_of, cw_of


def crn_objective(theta, deg, npath=512):
    """Expected discounted utility on the CRN ensemble (negated for minimization)."""
    alpha_of, cw_of = build_policy(theta, deg)
    U, _ = mc_paths(alpha_of, cw_of, 7, npath)
    return -float(U.mean())


def one_block(args):
    """MC evaluation of one policy on one path block (parallel unit)."""
    theta, deg, seed, npath = args
    alpha_of, cw_of = build_policy(theta, deg)
    U, W = mc_paths(alpha_of, cw_of, seed, npath)
    return (float(U.mean()), float(np.sum(np.log(np.maximum(W, 1e-300)))), float(W[0]))


def bench(theta_star, deg):
    rows = ["workers,median_s,checksum"]
    tasks = [(theta_star, deg, 9000 + i, NPMT // 32) for i in range(32)]
    ref = None
    for workers in (1, 2, 4, 8, 12, 16, 20, 24):
        times = []
        chk = None
        for _ in range(3):
            t0 = time.perf_counter()
            if workers == 1:
                res = [one_block(t) for t in tasks]
            else:
                with Pool(workers) as p:
                    res = p.map(one_block, tasks)
            times.append(time.perf_counter() - t0)
            chk = "%.10f" % sum(r[1] for r in res)
        if ref is None:
            ref = chk
        assert chk == ref, "checksum changed with worker count"
        med = sorted(times)[1]
        rows.append(f"{workers},{med:.3f},{chk}")
        print(f"  workers={workers}: median {med:.2f} s checksum {chk}")
    return rows


def main():
    os.makedirs(RES, exist_ok=True)
    if "--bench" in sys.argv:
        tf = os.path.join(RES, "theta_star.csv")
        if not os.path.exists(tf):
            tf = os.path.join(RES, "theta_star_julia.csv")
        theta_star = np.loadtxt(tf)
        deg = (len(theta_star) // 2) - 1      # infer the policy degree from the file
        rows = bench(theta_star, deg)
        with open(os.path.join(RES, "speedup_73_python_h2.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        return
    t0 = time.perf_counter()
    summary = {"section": "sec7_3_merton_ramsey (Merton)",
               "platform": "python", "params": dict(r=R, mu=MU, sigma0=SIG0, rho=RHO,
                                                    sbar=SBAR, theta=THETA, xi=XI,
                                                    amax=AMAX)}

    # ---------------- layer A: constant sigma ----------------
    a_star = (MU - R) / SIG0 ** 2
    summary["layerA"] = dict(alpha_star=a_star, c_over_w=RHO)
    print(f"layer A: alpha* = {a_star:.6f} (analytic), c/w = rho = {RHO}")
    # MC verification of the analytic policy (constant sigma)
    U, W = mc_paths(lambda s: np.full_like(np.atleast_1d(s), a_star),
                    lambda s: np.full_like(np.atleast_1d(s), RHO),
                    20260704, 4096, sig_stoch=False)
    # implied investment share from terminal statistics
    summary["layerA"]["mc_mean_U"] = float(U.mean())
    summary["layerA"]["mc_w_median"] = float(np.median(W))
    # analytic infinite-horizon value at w = 1: ln(1)/rho + g0
    g0 = (np.log(RHO) + (R + a_star * (MU - R) - a_star ** 2 * SIG0 ** 2 / 2.0 - RHO) / RHO) / RHO
    summary["layerA"]["V_analytic_w1"] = float(g0)
    print(f"layer A: V(1) analytic = {g0:.4f}, MC finite-horizon U = {U.mean():.4f}")

    # ---------------- layer B i: g(sigma) grid VI + Feynman-Kac MC ----------------
    g, src = value_iteration_g()
    fk_mean, fk_ci = feynman_kac_mc(g, src)
    np.savetxt(os.path.join(RES, "g_sigma_h2.csv"),
               np.column_stack([SGRID, g]), delimiter=",", header="sigma,g",
               comments="", fmt="%.12e")
    summary["layerB_vi"] = dict(g_at_sbar=float(np.interp(SBAR, SGRID, g)),
                                g_frozen=float(np.interp(SBAR, SGRID,
                                                         (np.log(RHO) + (drift_term(SGRID) - RHO) / RHO) / RHO)),
                                feynman_kac=fk_mean, feynman_kac_ci=fk_ci,
                                vi_iters=60000, dt=DT, n_grid=NS)
    print(f"layer B: g(sbar) = {np.interp(SBAR, SGRID, g):.4f}, "
          f"Feynman-Kac MC = {fk_mean:.4f} +- {fk_ci:.4f}")

    # ---------------- layer B ii: policy parameterization + own Nelder-Mead ----------------
    deg = 1   # linear-in-z policy class: smooth, cannot overfit the CRN sample
    theta0 = np.zeros(2 * (deg + 1))
    theta0[0] = (MU - R) / SBAR ** 2        # warm start: FOC share at sbar
    theta0[deg + 1] = np.log(RHO)           # warm start: c/w = rho
    progress = []

    def obj_record(theta):
        v = crn_objective(theta, deg)
        progress.append(v)
        return v

    theta_star, val_star, nit = own_nelder_mead(obj_record, theta0, step=0.02)
    np.save(os.path.join(RES, "theta_star_h2.npy"), theta_star)
    with open(os.path.join(RES, "nm_progress_h2.csv"), "w") as f:
        f.write("iter,objective\n")
        for i, v in enumerate(progress):
            f.write("%d,%.10f\n" % (i, v))
    alpha_of, cw_of = build_policy(theta_star, deg)
    print(f"layer B: Nelder-Mead {nit} iters, CRN objective {-val_star:.4f}")
    sels = [0, 50, 100, 150, 200]
    policies = np.column_stack([
        SGRID[sels],
        invest_foc(SGRID[sels]),
        alpha_of(SGRID[sels].astype(float)),
        np.full(len(sels), RHO),
        cw_of(SGRID[sels].astype(float)),
    ])
    np.savetxt(os.path.join(RES, "policies_h2.csv"), policies, delimiter=",",
               header="sigma,alpha_foc,alpha_poly,cw_foc,cw_poly", comments="",
               fmt="%.12e")
    err_alpha = float(np.max(np.abs(policies[:, 1] - policies[:, 2])))
    err_cw = float(np.max(np.abs(policies[:, 3] - policies[:, 4])))
    summary["layerB_nm"] = dict(deg=deg, iters=int(nit),
                                objective=float(-val_star),
                                alpha_max_err=err_alpha, cw_max_err=err_cw,
                                theta=list(map(float, theta_star)))
    print(f"layer B: policy agreement alpha {err_alpha:.4f}, c/w {err_cw:.4f}")

    # wealth distributions under three policies (analytic / parameterized / all-bond)
    rng_seeds = [11 + i for i in range(4)]
    dists = {}
    for name, pa, pc in (
            ("analytic", lambda s: invest_foc(s), lambda s: np.full_like(np.atleast_1d(s), RHO)),
            ("parameterized", lambda s: alpha_of(np.asarray(s, float)),
             lambda s: cw_of(np.asarray(s, float))),
            ("allbond", lambda s: np.zeros_like(np.atleast_1d(s)),
             lambda s: np.full_like(np.atleast_1d(s), RHO))):
        ws = []
        for sd in rng_seeds:
            _, W = mc_paths(pa, pc, sd, NPMT // 4)
            ws.append(W)
        ws = np.concatenate(ws)
        qs = np.percentile(ws, [5, 25, 50, 75, 95])
        dists[name] = [float(v) for v in qs]
        print(f"wealth[{name}]: q5={qs[0]:.3f} q50={qs[2]:.3f} q95={qs[4]:.3f}")
    np.savetxt(os.path.join(RES, "wealth_dist_h2.csv"),
               np.array([[float(v) for v in dists[k]] for k in
                         ("analytic", "parameterized", "allbond")]),
               delimiter=",", header="analytic,parameterized,allbond", comments="",
               fmt="%.12e")
    summary["wealth_percentiles"] = dists
    summary["z_sum"] = "%.12f" % float(np.sum(SGRID * g))
    summary["wall_s"] = time.perf_counter() - t0
    with open(os.path.join(RES, "summary_merton_h2.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("z_sum=%.12f done in %.1f s" % (summary["z_sum"], summary["wall_s"]))


if __name__ == "__main__":
    main()
