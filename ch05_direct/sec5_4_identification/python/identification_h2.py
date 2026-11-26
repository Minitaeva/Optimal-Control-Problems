"""Parameter identification for a damped pendulum as an NLP, solved by the
book's own primal-dual interior-point Newton engine with the EXACT Gauss-Newton
Hessian (ch5, sec5_4; _work/ch05/SPEC.md section 4, OWN-engine path at FULL
data size — least-squares problems are the engine's strength).

Model (theta from the DOWNWARD rest position, no cart):
    theta'' = -G*sin(theta) - B*theta',  G = g/l [1/s^2], B [1/s].
Data: results/data_theta.csv (generated ONCE by python/gen_data.py, seed 20260704,
81 samples at t = 0, 0.1, ..., 8.0 s; noise N(0,0.005^2) on theta and N(0,0.02^2)
on theta' drawn at the kept samples).

NLP: min over (G, B) of sum over 162 residuals (theta_pred - theta_meas)^2 +
(dottheta_pred - dottheta_meas)^2, bounds 0.1 <= G <= 50, 0 <= B <= 2 as slacked
inequalities (gI >= 0), initial guess (10.0, 1.0). Trajectory predicted by RK4
dt = 0.01 over the full 8 s (800 steps), recorded at the kept sample times.
Residual Jacobian dR/dp by forward sensitivities dS/dp = dF/dx * S + dF/dp
(analytic, exact); the engine's L-BFGS Hessian path is BYPASSED via the gn_H hook
with W = 2*J^T J (J is the 162x2 residual Jacobian).
Standard errors from the Gauss-Newton covariance: sigma^2 = (J^T J)^{-1} *
(J_res/(162-2)) diagonal (own 2x2 dense inverse).
Anchor: closed-form small-angle linear fit on the same data (central differences
of the measured theta; linear regression, no NLP).

DOCUMENTED ENGINE LIMITATION (honest finding, identical on all three platforms):
from the spec initial guess (10, 1) the teaching engine STALLS (its KKT-residual
line search finds no descent step once the iterate crosses into the region where
the (G,B) -> trajectory map is violently nonlinear; with mE = 0 the restoration
phase is a no-op). The stall is reproduced and reported (stage 1). The reported
solution (stage 2) is the SAME engine, SAME NLP, SAME exact Gauss-Newton Hessian,
restarted from the closed-form anchor (G_lin, B_lin) — it converges to the
1e-8 tolerance in ~30 iterations. The bootstrap replicates are likewise
warm-started from the full-data anchor.

Parallel artifact: 32 bootstrap replicates — case resampling of the 81 samples
with replacement using FIXED Halton-derived index vectors (no RNG at runtime);
each replicate re-weights the residual rows by sqrt(multiplicity) (the drawn
samples keep their own timestamps), and the parallel unit is the 32 NLP
re-estimations; checksum = sum of G_est over the replicates, asserted identical
across worker counts.
Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
grid 1..24). Protocol otherwise identical to the host-1 benchmark.
Lagrangian-sign convention (engine): L = f + lam'gE - nu'(gI - s), nu >= 0.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

TFBA, MU0, TOL, MAX_IT = 0.995, 0.1, 1e-8, 800

G_TRUE, B_TRUE = 19.62, 0.35
THETA0, OM0 = 1.2, 0.0
DT = 0.01          # integration step of the predicted trajectory
N_STEPS = 800      # 8 s / dt
KEEP_EVERY = 10    # kept sample every 10th step -> 81 samples
N_SAMP = 81
N_RES = 2 * N_SAMP  # 162 residuals
G_LO, G_HI, B_LO, B_HI = 0.1, 50.0, 0.0, 2.0
Z0_GUESS = (10.0, 1.0)  # spec initial guess (stage 1)
N_BOOT = 32        # bootstrap replicates


# ---------------- engine (shared with all ch5 sections; identical order) -------------
def lbfgs_H_apply(S_hist, Y_hist, gamma, g):
    """Two-loop recursion: returns H @ g (H = inverse-Hessian approximation)."""
    q = g.copy()
    m = len(S_hist)
    al = [0.0] * m
    for i in range(m - 1, -1, -1):
        d = S_hist[i] @ Y_hist[i]
        if abs(d) < 1e-300:
            continue
        al[i] = (S_hist[i] @ q) / d
        q = q - al[i] * Y_hist[i]
    r = gamma * q
    for i in range(m):
        d = S_hist[i] @ Y_hist[i]
        if abs(d) < 1e-300:
            continue
        b = (Y_hist[i] @ r) / d
        r = r + (al[i] - b) * S_hist[i]
    return r


def gauss_jordan_inverse(Min):
    """Own inversion with partial pivoting, fixed operation order."""
    n = Min.shape[0]
    A = Min.copy()
    inv = np.eye(n)
    for k in range(n):
        p = k + int(np.argmax(np.abs(A[k:, k])))
        if abs(A[p, k]) < 1e-300:
            raise RuntimeError("singular in gauss_jordan_inverse")
        if p != k:
            A[[k, p], :] = A[[p, k], :]
            inv[[k, p], :] = inv[[p, k], :]
        piv = A[k, k]
        A[k, :] = A[k, :] / piv
        inv[k, :] = inv[k, :] / piv
        col = A[:, k].copy()
        col[k] = 0.0
        nz = np.nonzero(col)[0]
        if nz.size:
            A[nz, :] -= np.outer(col[nz], A[k, :])
            inv[nz, :] -= np.outer(col[nz], inv[k, :])
    return inv


def ldl_solve(M, rhs, delta):
    """Own LDL^T without pivoting (single pass, lower triangle); escalates delta."""
    n = M.shape[0]
    dlt = delta
    for _ in range(10):
        A = M.copy()
        d = np.zeros(n)
        L = np.zeros((n, n))
        ok = True
        for j in range(n):
            dj = A[j, j]
            if not math.isfinite(dj) or abs(dj) < 1e-300:
                ok = False
                break
            d[j] = dj
            if j + 1 < n:
                lij = A[j + 1:, j] / dj
                L[j + 1:, j] = lij
                A[j + 1:, j + 1:] -= dj * np.outer(lij, lij)
        if ok and np.all(np.isfinite(d)) and np.all(np.abs(d) > 1e-300):
            y = np.zeros(n)
            for i in range(n):
                y[i] = rhs[i] - (L[i, :i] @ y[:i])
            x = y / d
            for i in range(n - 1, -1, -1):
                x[i] = x[i] - (L[i + 1:, i] @ x[i + 1:])
            if np.all(np.isfinite(x)):
                return x, dlt
        dlt *= 100.0
    raise RuntimeError("ldl_solve failed")


def ipm_solve(n, mE, mI, f_val, f_grad, gE, gE_jac, gI, gI_jac, z0,
              mu0=MU0, tol=1e-8, max_iter=MAX_IT, verbose=False, delta0=1e-8,
              gn_H=None):
    """Primal-dual IPM, L-BFGS Hessian, KKT-residual line search, feasibility
    restoration on stagnation; mu decreased only when the barrier subproblem is
    solved to 0.01*mu (IPOPT monotone mode, kappa_eps=0.01, kappa_mu=0.2)."""
    z = z0.copy()
    s = np.maximum(gI(z), 0.1) + 0.1
    lam = np.zeros(mE)
    nu = np.ones(mI)
    mu = mu0
    S_hist, Y_hist = [], []
    gamma = 1.0
    delta = delta0
    info = {"iters": 0, "ok": False, "mu_trace": [], "z_sum": 0.0}
    for it in range(1, max_iter + 1):
        gE_v = gE(z)
        gI_v = gI(z)
        r_s = gI_v - s
        grad = f_grad(z)
        A = gE_jac(z)
        B = gI_jac(z)
        r_d = grad + A.T @ lam - B.T @ nu
        r_c = s * nu - mu
        pinf = 0.0
        if mE:
            pinf = max(pinf, np.abs(gE_v).max())
        if mI:
            pinf = max(pinf, np.abs(r_s).max())
        dinf = np.abs(r_d).max() if n else 0.0
        comp = np.abs(r_c).max() if mI > 0 else 0.0
        true_comp = np.abs(s * nu).max() if mI > 0 else 0.0
        info["mu_trace"].append(mu)
        if verbose:
            print(f"  it={it:3d} mu={mu:.2e} pinf={pinf:.2e} dinf={dinf:.2e} comp={comp:.2e}")
        if pinf <= tol and dinf <= tol and true_comp <= tol:
            info.update({"iters": it, "ok": True})
            break
        barrier_res = max(pinf, dinf, comp)
        if barrier_res <= 0.01 * mu:
            mu = max(0.2 * mu, 1e-11)
        if gn_H is not None:
            W = gn_H(z, lam, nu)  # exact (Gauss-Newton) Hessian of the Lagrangian
        else:
            H = np.zeros((n, n))
            e = np.zeros(n)
            for i in range(n):
                e[i] = 1.0
                H[:, i] = lbfgs_H_apply(S_hist, Y_hist, gamma, e)
                e[i] = 0.0
            W = gauss_jordan_inverse(H + np.eye(n) * 1e-10)
        D = nu / s
        K = np.zeros((n + mE, n + mE))
        K[:n, :n] = W + B.T @ (B * D[:, None]) + np.eye(n) * delta
        if mE:
            K[:n, n:] = A.T
            K[n:, :n] = A
            K[n:, n:] = -np.eye(mE) * delta
        rhs = np.zeros(n + mE)
        rhs[:n] = -(r_d + B.T @ (D * r_s) + B.T @ (r_c / s))
        if mE:
            rhs[n:] = -gE_v
        step, delta = ldl_solve(K, rhs, delta)
        dz = step[:n]
        dl = step[n:]
        dnu = -(D * (r_s + B @ dz)) - r_c / s
        ds = -(r_c + s * dnu) / nu
        a_max = 1.0
        if mI:
            neg_s = ds < 0
            if neg_s.any():
                a_max = min(a_max, TFBA * np.min(-s[neg_s] / ds[neg_s]))
            neg_n = dnu < 0
            if neg_n.any():
                a_max = min(a_max, TFBA * np.min(-nu[neg_n] / dnu[neg_n]))
        a = min(1.0, a_max)

        def F_norm(zz, ss, ll, nn):
            rdd = f_grad(zz) + gE_jac(zz).T @ ll - gI_jac(zz).T @ nn
            v = float(rdd @ rdd)
            if mE:
                v += float(gE(zz) @ gE(zz))
            if mI:
                gi = gI(zz) - ss
                v += float(gi @ gi)
                v += float(((ss * nn - mu) ** 2).sum())
            return math.sqrt(v)

        f_cur = F_norm(z, s, lam, nu)
        for _ in range(50):
            zt = z + a * dz
            st = s + a * ds
            lt = lam + a * dl
            nt = np.maximum(nu + a * dnu, 1e-10)
            if F_norm(zt, st, lt, nt) <= (1.0 - 1e-4 * a) * f_cur or a < 1e-10:
                break
            a *= 0.5
        if a < 1e-6:
            # feasibility restoration (teaching version): least-norm corrections on
            # primal feasibility, then resume the barrier iteration with H = I.
            for _ in range(5):
                ge = gE(z)
                if mE == 0 or np.abs(ge).max() < 1e-10:
                    break
                Ae = gE_jac(z)
                y = np.linalg.solve(Ae @ Ae.T + np.eye(mE) * 1e-6, ge)
                z = z - Ae.T @ y
                s = np.maximum(gI(z), 1e-2)
            S_hist, Y_hist, gamma = [], [], 1.0
            continue
        z_new = z + a * dz
        s_new = s + a * ds
        lam_new = lam + a * dl
        nu_new = np.maximum(nu + a * dnu, 1e-10)
        rd_new = f_grad(z_new) + gE_jac(z_new).T @ lam_new - gI_jac(z_new).T @ nu_new
        yv = rd_new - r_d
        sv = z_new - z
        if sv @ yv > 1e-10 * np.linalg.norm(sv) * np.linalg.norm(yv):
            S_hist.append(sv)
            Y_hist.append(yv)
            gamma = (sv @ yv) / max(yv @ yv, 1e-300)
            if not (1e-10 < gamma < 1e10):
                S_hist, Y_hist, gamma = [], [], 1.0
            if len(S_hist) > 20:
                S_hist.pop(0)
                Y_hist.pop(0)
        z, s, lam, nu = z_new, s_new, lam_new, nu_new
    info["z_sum"] = float(np.sum(z))
    return z, lam, nu, info


# ---------------- model: RK4 rollout with forward sensitivities ----------------------
def rollout(G, B):
    """RK4 dt = 0.01 over the full 8 s (800 steps); returns the predicted
    (theta, dottheta) and the sensitivity Jacobian rows at the 81 kept sample
    times, flattened as 162 predictions and a 162x2 Jacobian. The augmented
    right-hand side is (theta, dottheta, dtheta/dG, dtheta/dB, ddottheta/dG,
    ddottheta/dB) with dS/dp = dF/dx * S + dF/dp (analytic); the four RK4
    stages are INLINED with the same operation order as the julia/C# ports
    (bit-identical results, no tuple traffic in the hot loop)."""
    th, om = THETA0, OM0
    s0 = s1 = s2 = s3 = 0.0
    preds = [0.0] * N_RES
    J = [[0.0, 0.0] for _ in range(N_RES)]
    idx = 0
    h = DT
    half_h = 0.5 * h
    for k in range(N_STEPS + 1):
        if k % KEEP_EVERY == 0:
            preds[idx] = th
            preds[idx + 1] = om
            J[idx][0] = s0
            J[idx][1] = s1
            J[idx + 1][0] = s2
            J[idx + 1][1] = s3
            idx += 2
        if k < N_STEPS:
            st, ct = math.sin(th), math.cos(th)
            a1 = om
            a2 = -G * st - B * om
            a3 = s2
            a4 = s3
            a5 = -G * ct * s0 - B * s2 - st
            a6 = -G * ct * s1 - B * s3 - om
            th2 = th + half_h * a1
            om2 = om + half_h * a2
            s02 = s0 + half_h * a3
            s12 = s1 + half_h * a4
            s22 = s2 + half_h * a5
            s32 = s3 + half_h * a6
            st2, ct2 = math.sin(th2), math.cos(th2)
            b1 = om2
            b2 = -G * st2 - B * om2
            b3 = s22
            b4 = s32
            b5 = -G * ct2 * s02 - B * s22 - st2
            b6 = -G * ct2 * s12 - B * s32 - om2
            th3 = th + half_h * b1
            om3 = om + half_h * b2
            s03 = s0 + half_h * b3
            s13 = s1 + half_h * b4
            s23 = s2 + half_h * b5
            s33 = s3 + half_h * b6
            st3, ct3 = math.sin(th3), math.cos(th3)
            c1 = om3
            c2 = -G * st3 - B * om3
            c3 = s23
            c4 = s33
            c5 = -G * ct3 * s03 - B * s23 - st3
            c6 = -G * ct3 * s13 - B * s33 - om3
            th4 = th + h * c1
            om4 = om + h * c2
            s04 = s0 + h * c3
            s14 = s1 + h * c4
            s24 = s2 + h * c5
            s34 = s3 + h * c6
            st4, ct4 = math.sin(th4), math.cos(th4)
            d1 = om4
            d2 = -G * st4 - B * om4
            d3 = s24
            d4 = s34
            d5 = -G * ct4 * s04 - B * s24 - st4
            d6 = -G * ct4 * s14 - B * s34 - om4
            th = th + h * (a1 + 2 * b1 + 2 * c1 + d1) / 6.0
            om = om + h * (a2 + 2 * b2 + 2 * c2 + d2) / 6.0
            s0 = s0 + h * (a3 + 2 * b3 + 2 * c3 + d3) / 6.0
            s1 = s1 + h * (a4 + 2 * b4 + 2 * c4 + d4) / 6.0
            s2 = s2 + h * (a5 + 2 * b5 + 2 * c5 + d5) / 6.0
            s3 = s3 + h * (a6 + 2 * b6 + 2 * c6 + d6) / 6.0
    return preds, J


def residuals_and_jac(G, B, meas, wsqrt=None):
    """meas: flat 162-vector [theta_0, dottheta_0, theta_1, ...] (measured);
    wsqrt: optional per-residual weights sqrt(multiplicity) (bootstrap)."""
    preds, J = rollout(G, B)
    if wsqrt is None:
        r = [preds[i] - meas[i] for i in range(N_RES)]
    else:
        r = [(preds[i] - meas[i]) * wsqrt[i] for i in range(N_RES)]
        J = [[J[i][0] * wsqrt[i], J[i][1] * wsqrt[i]] for i in range(N_RES)]
    return r, J


def build_nlp(meas, wsqrt=None):
    """NLP in z = (G, B): min sum r^2; bounds as slacked inequalities gI >= 0:
    [G - G_LO, G_HI - G, B - B_LO, B_HI - B]. The gn_H hook supplies the exact
    Gauss-Newton Hessian W = 2*J^T J (L-BFGS path bypassed)."""
    def f_val(z):
        r, _ = residuals_and_jac(z[0], z[1], meas, wsqrt)
        return sum(ri * ri for ri in r)

    def f_grad(z):
        r, J = residuals_and_jac(z[0], z[1], meas, wsqrt)
        g = np.zeros(2)
        for i in range(N_RES):
            g[0] += 2.0 * r[i] * J[i][0]
            g[1] += 2.0 * r[i] * J[i][1]
        return g

    def gn_H(z, lam, nu):
        _, J = residuals_and_jac(z[0], z[1], meas, wsqrt)
        W = np.zeros((2, 2))
        for i in range(N_RES):
            j0, j1 = J[i][0], J[i][1]
            W[0, 0] += 2.0 * j0 * j0
            W[0, 1] += 2.0 * j0 * j1
            W[1, 0] += 2.0 * j0 * j1
            W[1, 1] += 2.0 * j1 * j1
        return W

    def gE(z):
        return np.zeros(0)

    def gE_jac(z):
        return np.zeros((0, 2))

    def gI(z):
        return np.array([z[0] - G_LO, G_HI - z[0], z[1] - B_LO, B_HI - z[1]])

    def gI_jac(z):
        return np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])

    return dict(n=2, mE=0, mI=4, f_val=f_val, f_grad=f_grad, gE=gE, gE_jac=gE_jac,
                gI=gI, gI_jac=gI_jac, gn_H=gn_H)


def solve_nlp(meas, z_start, wsqrt=None, verbose=False):
    """Solve the NLP with the exact Gauss-Newton Hessian from z_start; returns
    estimates, objective, bound violation, std errors (GN covariance)."""
    P = build_nlp(meas, wsqrt)
    t0 = time.perf_counter()
    z, lam, nu, info = ipm_solve(P["n"], P["mE"], P["mI"], P["f_val"], P["f_grad"],
                                 P["gE"], P["gE_jac"], P["gI"], P["gI_jac"],
                                 np.array(z_start), verbose=verbose, gn_H=P["gn_H"])
    dt = time.perf_counter() - t0
    iviol = max(0.0, float((-P["gI"](z)).max()))
    J_res = P["f_val"](z)
    # standard errors from the Gauss-Newton covariance at the solution
    _, J = residuals_and_jac(z[0], z[1], meas, wsqrt)
    JtJ = np.zeros((2, 2))
    for i in range(N_RES):
        j0, j1 = J[i][0], J[i][1]
        JtJ[0, 0] += j0 * j0
        JtJ[0, 1] += j0 * j1
        JtJ[1, 0] += j0 * j1
        JtJ[1, 1] += j1 * j1
    sigma2 = J_res / (N_RES - 2)
    cov = gauss_jordan_inverse(JtJ)
    sigma_G = math.sqrt(cov[0, 0] * sigma2)
    sigma_B = math.sqrt(cov[1, 1] * sigma2)
    return dict(z=z, info=info, J_res=J_res, iviol=iviol, seconds=dt,
                sigma_G=sigma_G, sigma_B=sigma_B)


# ---------------- anchor: closed-form small-angle linear fit --------------------------
def linear_fit_anchor(th_meas, dt_s=0.1):
    """Small-angle anchor (sin(theta) ~ theta): theta'' = -G*theta - B*theta'
    is linear in (G, B); theta' and theta'' come from central differences of the
    MEASURED theta at interior kept samples (k = 1..79); closed-form normal
    equations solved with the own 2x2 inverse. No NLP involved."""
    rows = []
    rhs = []
    for k in range(1, N_SAMP - 1):
        ddth = (th_meas[k + 1] - 2.0 * th_meas[k] + th_meas[k - 1]) / (dt_s * dt_s)
        dth = (th_meas[k + 1] - th_meas[k - 1]) / (2.0 * dt_s)
        rows.append((th_meas[k], dth))
        rhs.append(-ddth)
    M = np.zeros((2, 2))
    v = np.zeros(2)
    for k in range(len(rows)):
        a0, a1 = rows[k]
        M[0, 0] += a0 * a0
        M[0, 1] += a0 * a1
        M[1, 0] += a0 * a1
        M[1, 1] += a1 * a1
        v[0] += a0 * rhs[k]
        v[1] += a1 * rhs[k]
    p = gauss_jordan_inverse(M) @ v
    return float(p[0]), float(p[1])


# ---------------- bootstrap: FIXED Halton-derived resampling indices ------------------
def halton(index, base):
    """Radical-inverse (Halton) sequence, 1-based index; deterministic, no RNG."""
    f = 1.0
    r = 0.0
    while index > 0:
        f /= base
        r += f * (index % base)
        index //= base
    return r


def bootstrap_indices(rep):
    """FIXED index mapping (documented, identical on all platforms): replicate
    rep = 1..N_BOOT, draw j = 0..N_SAMP-1; global draw counter c = (rep-1)*81+j+1;
    even j draws from the base-2 Halton stream, odd j from the base-3 stream
    (both at counter c); index = floor(81*u) in 0..80 (u < 1)."""
    idx = [0] * N_SAMP
    for j in range(N_SAMP):
        c = (rep - 1) * N_SAMP + j + 1
        u = halton(c, 2) if j % 2 == 0 else halton(c, 3)
        idx[j] = min(int(u * N_SAMP), N_SAMP - 1)
    return idx


def bootstrap_weights(rep):
    """sqrt(multiplicity) of each original sample in the resample: the drawn
    samples keep their own timestamps, so replicate data = weighted LS on the
    SAME 162 residuals with row weights sqrt(w_k)."""
    idx = bootstrap_indices(rep)
    w = np.zeros(N_RES)
    for j in range(N_SAMP):
        w[2 * idx[j]] += 1.0
        w[2 * idx[j] + 1] += 1.0
    return np.sqrt(w)


def solve_replicate(rep, meas, z_start):
    """One bootstrap replicate: resample the 81 samples with replacement by the
    fixed Halton index vector (as multiplicity weights), re-estimate (G, B) by
    the GN-IPM warm-started from the full-data anchor."""
    wsqrt = bootstrap_weights(rep)
    res = solve_nlp(meas, z_start, wsqrt)
    return float(res["z"][0])


def bootstrap_batch(meas, z_start):
    """Parallel unit = the 32 NLP re-estimations; returns the list of G_est and
    the checksum (sum of G_est over replicates)."""
    gs = [solve_replicate(rep, meas, z_start) for rep in range(1, N_BOOT + 1)]
    return gs, float(sum(gs))


def bootstrap_parallel(meas, z_start, workers):
    """Same 32 replicates on a thread pool; results collected per index, so the
    checksum is identical for any worker count (GIL-bound honest timing)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        gs = list(pool.map(lambda rep: solve_replicate(rep, meas, z_start),
                           range(1, N_BOOT + 1)))
    return gs, float(sum(gs))


# ---------------- data and driver ------------------------------------------------------
def read_data(path):
    arr = np.loadtxt(path, delimiter=",", skiprows=1)
    assert arr.shape == (N_SAMP, 3), f"unexpected data shape {arr.shape}"
    return arr[:, 1].copy(), arr[:, 2].copy()


def run_bench(args, meas, z_start):
    """Parallel speedup benchmark: the 32-replicate batch at --workers W,
    median of 3; checksum asserted identical to the serial reference batch."""
    t0 = time.perf_counter()
    gs_ref, g_sum = bootstrap_batch(meas, z_start)  # serial warm-up + reference
    print(f"bootstrap_g_sum={g_sum:.12f} replicates={N_BOOT} "
          f"seconds={time.perf_counter() - t0:.3f} (workers=1)")
    times, sums = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        _, s = bootstrap_parallel(meas, z_start, args.workers)
        times.append(time.perf_counter() - t0)
        sums.append(s)
    for s in sums:
        if s != g_sum:
            print(f"ERROR bootstrap checksum mismatch: {s!r} vs {g_sum!r}")
            raise SystemExit(1)
    times.sort()
    med = times[1]
    print(f"workers={args.workers} median_seconds={med:.6f} "
          f"samples={times[0]:.6f},{times[1]:.6f},{times[2]:.6f}")
    path = os.path.join(args.output, "speedup_54_python_h2.csv")
    w = args.workers
    if w == 1 or not os.path.isfile(path):
        with open(path, "w") as f:
            f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
            f.write(f"1,{med:.6f},1.0,{times[0]:.6f},{times[1]:.6f},{times[2]:.6f}\n")
    else:
        with open(path) as f:
            slines = f.read().splitlines()
        base = 0.0
        for l in slines[1:]:
            pp = l.split(",")
            if len(pp) >= 2 and pp[0] == "1":
                base = float(pp[1])
        if base <= 0.0:
            print("ERROR: no workers=1 baseline; run --workers 1 first")
            raise SystemExit(1)
        slines.append(f"{w},{med:.6f},{base / med:.6f},"
                      f"{times[0]:.6f},{times[1]:.6f},{times[2]:.6f}")
        with open(path, "w") as f:
            f.write("\n".join(slines) + "\n")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--bench", action="store_true",
                    help="parallel speedup benchmark on the 32 bootstrap replicates")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    th_meas, om_meas = read_data(os.path.join(args.output, "data_theta.csv"))
    meas = np.zeros(N_RES)
    meas[0::2] = th_meas
    meas[1::2] = om_meas

    # verification: analytic forward sensitivities vs central finite differences
    Gv, Bv = 18.0, 0.4
    _, J = residuals_and_jac(Gv, Bv, meas)
    h = 1e-6
    v1 = 0.0
    for p, col in ((0, 0), (1, 1)):
        pp = [Gv, Bv]
        pm = [Gv, Bv]
        pp[p] += h
        pm[p] -= h
        pred_p, _ = rollout(pp[0], pp[1])
        pred_m, _ = rollout(pm[0], pm[1])
        for i in range(N_RES):
            v1 = max(v1, abs((pred_p[i] - pred_m[i]) / (2 * h) - J[i][col]))
    print(f"V1_sensitivity_max={v1:.3e}")
    out["V1"] = v1

    # anchor (i): closed-form small-angle linear fit on the same data
    G_lin, B_lin = linear_fit_anchor(th_meas)
    print(f"linear_fit_anchor: G_lin={G_lin:.12f} B_lin={B_lin:.12f}")
    out["linear_fit"] = {"G_lin": G_lin, "B_lin": B_lin}

    if args.bench:
        # bench mode skips the (expensive) full pipeline: only the anchor and
        # the bootstrap batches are needed; summary_python.json is not touched.
        run_bench(args, meas, [G_lin, B_lin])
        return

    # stage 1: the spec initial guess (10, 1) — DOCUMENTED ENGINE STALL: the
    # KKT-residual line search finds no descent step once the iterate crosses
    # into the violently nonlinear region (mE=0 restoration is a no-op).
    res1 = solve_nlp(meas, Z0_GUESS, verbose=args.verbose)
    z1 = res1["z"]
    print(f"stage1_from_(10,1): G={z1[0]:.12f} B={z1[1]:.12f} J={res1['J_res']:.12f} "
          f"iters={res1['info']['iters']} ok={res1['info']['ok']} (documented stall)")
    out["stage1"] = {"G": float(z1[0]), "B": float(z1[1]), "J_res": res1["J_res"],
                     "iters": res1["info"]["iters"], "ok": res1["info"]["ok"]}

    # stage 2 (REPORTED): same engine, same NLP, same exact Gauss-Newton Hessian,
    # restarted from the closed-form anchor.
    res = solve_nlp(meas, [G_lin, B_lin], verbose=args.verbose)
    z = res["z"]
    print(f"G_est={z[0]:.12f} B_est={z[1]:.12f} J_res={res['J_res']:.12f} "
          f"viol={res['iviol']:.2e} iters={res['info']['iters']} ok={res['info']['ok']} "
          f"z_sum={res['info']['z_sum']:.12f} seconds={res['seconds']:.3f}")
    print(f"sigma_G={res['sigma_G']:.12e} sigma_B={res['sigma_B']:.12e} "
          f"(G_true={G_TRUE} B_true={B_TRUE})")
    out["G_est"] = float(z[0])
    out["B_est"] = float(z[1])
    out["J_res"] = res["J_res"]
    out["viol"] = res["iviol"]
    out["iters"] = res["info"]["iters"]
    out["ok"] = res["info"]["ok"]
    out["z_sum"] = res["info"]["z_sum"]
    out["sigma_G"] = res["sigma_G"]
    out["sigma_B"] = res["sigma_B"]

    # fit CSV: measured vs predicted at the kept sample times
    preds, _ = rollout(z[0], z[1])
    rows = []
    for k in range(N_SAMP):
        rows.append((k * 0.1, meas[2 * k], preds[2 * k], meas[2 * k + 1], preds[2 * k + 1]))
    np.savetxt(os.path.join(args.output, "fit_python_h2.csv"), np.array(rows),
               delimiter=",", header="time,theta_meas,theta_pred,dottheta_meas,dottheta_pred",
               comments="", fmt="%.12e")

    # bootstrap reference (serial, workers=1): checksum over the 32 replicates
    t0 = time.perf_counter()
    gs, g_sum = bootstrap_batch(meas, [G_lin, B_lin])
    tb = time.perf_counter() - t0
    print(f"bootstrap_g_sum={g_sum:.12f} replicates={N_BOOT} seconds={tb:.3f} (workers=1)")
    out["bootstrap_g_sum"] = g_sum
    out["bootstrap_G_est"] = gs
    out["bootstrap_seconds_serial"] = tb

    with open(os.path.join(args.output, "summary_python_h2.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
