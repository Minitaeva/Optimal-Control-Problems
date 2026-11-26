# -*- coding: utf-8 -*-
"""Goddard ascent, 3-arc indirect shooting (book section 2.3).

Problem (Bryson/COPS/CTFlows normalization).  States x = (h, v, m); maximize
h(tf) with free final time tf:

    h' = v
    v' = (T - D(h,v))/m - g(h)
    m' = -T/c
    0 <= T <= T_max
    D(h,v) = D_c v^2 exp(-k(h-1)),  D_c = 310, k = 500
    g(h)   = 1/h^2
    c = 0.5, T_max = 3.5
    h(0)=1, v(0)=0, m(0)=1, m(tf) = m_f = 0.6, v(tf) = 0 (apogee, from H(tf)=0)

Structure (3 arcs): [0,t1] bang T = T_max; [t1,t2] singular T = T_s(h,v,m)
(state feedback, closed form); [t2,tf] coast T = 0 from fuel exhaustion
m(t2) = m_f.  Junctions: sigma(t1) = 0 AND sigma_dot(t1) = 0 (tangential);
t2 is FORCED by m(t2) = m_f.  Costates continuous; H === 0 along the solution.

Switching function (min J = -h(tf); p_h(tf) = -1, p_v(tf) = 0):
    sigma     = p_v/m - p_m/c
    sigma_dot = -p_h/m + p_v D_v/m^2 + p_v D/(c m^2),  D_v = 2 D_c v exp(-k(h-1))

This is a PRODUCTION PORT of the verified reference implementation
(goddard_proto.py, see SPEC.md): identical formulas, step counts, Newton
logic and guards.  The prototype's drag-homotopy ladder is obsolete; the
FROZEN single deterministic start z0 = (-1.0, -0.2, 0.0, 0.03, 0.075, 0.19)
is used (wide basin, verified).  Shooting system (FROZEN, 6x6):
unknowns z = (p_h0, p_v0, p_m0, t1, t2, tf), arc-by-arc fixed-step RK4
(steps_per_unit = 4000, deterministic), residuals
    R1 = sigma(t1);  R2 = sigma_dot(t1);  R3 = m(t2) - 0.6;
    R4 = p_h(tf) + 1;  R5 = p_v(tf);  R6 = v(tf)
Newton: central FD eps = 1e-6, backtracking (reject worse/non-finite, max 12
halvings), tol max|R| < 1e-10, max 60 iterations, Gaussian elimination with
partial pivoting and an exact zero-pivot guard.

The M = 64 Halton ensemble re-solves the system from perturbed starts
z* + 1e-3 (halton(i,j) - 0.5), bases (2,3,5,7,11,13); non-converged members
retry from the exact z* (deterministic fallback).  The checksum
sum_i (t1 + t2 + tf + h(tf)) must be bit-identical for any worker count P;
wall time is measured for P in {1,2,4,8} (warmup + 3 repetitions, median),
mirroring section 2.2's Pool protocol.
"""

import csv
import json
import math
import os
import time
from statistics import median

import numpy as np

# ----------------------------- problem constants -----------------------------
DC, K, C, TMAX, MF = 310.0, 500.0, 0.5, 3.5, 0.6
SPU = 4000                     # steps per unit for the shooting arcs (FROZEN)
SPU_TRACE = 10000              # denser sampling for trajectory.csv (~2000 rows)
Z0 = (-1.0, -0.2, 0.0, 0.03, 0.075, 0.19)   # FROZEN single deterministic start
M = 64                         # ensemble size (SPEC)
HALTON_BASES = (2, 3, 5, 7, 11, 13)

FD_EPS = 1e-6                  # central-difference step (SPEC)
TOL = 1e-10                    # Newton residual tolerance, max|R| (SPEC)
MAXITER = 60                   # Newton iteration cap (SPEC)
MAXHALV = 12                   # max backtracking halvings (SPEC)

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")


# ----------------------------- model (port of the prototype, lam == 1) -----------------------------
def drag(h, v):
    e = math.exp(min(600.0, -K * (h - 1.0)))   # guard Newton wanderings below h = 1
    return DC * v * v * e


def grav(h):
    return 1.0 / (h * h)


def dphi(h, v):
    """D_h, D_v, D_vv, D_hv, g'(h) -- safe at v = 0 (D ~ v^2)."""
    e = math.exp(min(600.0, -K * (h - 1.0)))
    return (-K * DC * v * v * e, 2.0 * DC * v * e, 2.0 * DC * e,
            -2.0 * K * DC * v * e, -2.0 / (h ** 3))


def T_singular(h, v, m):
    """Closed-form singular thrust (SPEC; keeps sigma ~ 1e-11 on the arc).
    Uses v^2/D = exp(k(h-1))/D_c (exact, safe at v = 0)."""
    D = drag(h, v)
    r = math.exp(K * (h - 1.0)) / DC          # = v^2 / D
    B = 125.0 * m * v * v + 250.0 * m * v ** 3 + 0.5 * m / (h * h) \
        + m * v / (h * h) - 0.5 * m * m * r / (h ** 3)
    return D + B / (v * v + 2.0 * v + 0.5)


def rhs(x, p, u):
    h, v, m = x
    D = drag(h, v)
    Dh, Dv, _, _, gp = dphi(h, v)
    g = grav(h)
    dx = (v, (u - D) / m - g, -u / C)
    dp = (p[1] * Dh / m + p[1] * gp,
          -p[0] + p[1] * Dv / m,
          p[1] * (u - D) / (m * m))
    return dx, dp


def rk4_arc(x0, p0, t0, t1, ufun, steps):
    """Integrate one arc.  ufun(x) -> control (state feedback)."""
    x = list(x0)
    p = list(p0)
    dt = (t1 - t0) / steps
    t = t0
    for _ in range(steps):
        def f(xt, pt):
            u = ufun(xt)
            return rhs(xt, pt, u)
        k1x, k1p = f(x, p)
        k2x, k2p = f([x[i] + dt / 2 * k1x[i] for i in range(3)],
                     [p[i] + dt / 2 * k1p[i] for i in range(3)])
        k3x, k3p = f([x[i] + dt / 2 * k2x[i] for i in range(3)],
                     [p[i] + dt / 2 * k2p[i] for i in range(3)])
        k4x, k4p = f([x[i] + dt * k3x[i] for i in range(3)],
                     [p[i] + dt * k3p[i] for i in range(3)])
        x = [x[i] + dt / 6 * (k1x[i] + 2 * k2x[i] + 2 * k3x[i] + k4x[i]) for i in range(3)]
        p = [p[i] + dt / 6 * (k1p[i] + 2 * k2p[i] + 2 * k3p[i] + k4p[i]) for i in range(3)]
        t += dt
    return x, p


def sigma(x, p):
    return p[1] / x[2] - p[2] / C


def sigma_dot(x, p):
    h, v, m = x
    _, Dv, _, _, _ = dphi(h, v)
    D = drag(h, v)
    return -p[0] / m + p[1] * Dv / (m * m) + p[1] * D / (C * m * m)


def H_value(x, p, u):
    h, v, m = x
    D = drag(h, v)
    return p[0] * v + p[1] * ((u - D) / m - grav(h)) + p[2] * (-u / C)


# ----------------------------- shooting residual + Newton (6x6, FROZEN) -----------------------------
def residual(z):
    ph0, pv0, pm0, t1, t2, tf = z
    # ordering guard: arcs must have positive length
    if not (1e-6 < t1 < t2 - 1e-6 and t2 < tf - 1e-6 and tf < 10.0):
        big = 1e3 * (1.0 + sum(abs(zz) for zz in z))
        return [big] * 6, None
    x0 = (1.0, 0.0, 1.0)
    p0 = (ph0, pv0, pm0)
    try:
        x1, p1 = rk4_arc(x0, p0, 0.0, t1, lambda x: TMAX, max(1, int(t1 * SPU)))
        x2, p2 = rk4_arc(x1, p1, t1, t2, lambda x: T_singular(*x),
                         max(1, int((t2 - t1) * SPU)))
        x3, p3 = rk4_arc(x2, p2, t2, tf, lambda x: 0.0, max(1, int((tf - t2) * SPU)))
    except (OverflowError, ZeroDivisionError):
        return [1e3 * (1.0 + sum(abs(zz) for zz in z))] * 6, None
    xs = (x1, x2, x3)
    if any(not all(math.isfinite(xx) for xx in x) for x in xs):
        return [1e3 * (1.0 + sum(abs(zz) for zz in z))] * 6, None
    return [sigma(x1, p1),
            sigma_dot(x1, p1),
            x2[2] - MF,
            p3[0] + 1.0,
            p3[1],
            x3[1]], ((x1, p1), (x2, p2), (x3, p3))


def _solve6(J, b):
    """J dz = b by Gaussian elimination with partial pivoting.
    Returns (dz, True) or (None, False) on an exact zero pivot."""
    A = [J[i][:] + [b[i]] for i in range(6)]
    for col in range(6):
        piv = max(range(col, 6), key=lambda r: abs(A[r][col]))
        A[col], A[piv] = A[piv], A[col]
        if A[col][col] == 0.0:
            return None, False
        for r in range(col + 1, 6):
            f = A[r][col] / A[col][col]
            for c2 in range(col, 7):
                A[r][c2] -= f * A[col][c2]
    dz = [0.0] * 6
    for r in range(5, -1, -1):
        s = A[r][6] - sum(A[r][c2] * dz[c2] for c2 in range(r + 1, 6))
        dz[r] = s / A[r][r]
    return dz, True


def newton(z0, tol=TOL, maxit=MAXITER, eps=FD_EPS):
    """FROZEN Newton: central FD Jacobian, backtracking <= 12 halvings
    (reject worse/non-finite), stop at max|R| < tol, max 60 iterations.
    Returns (z, R, n, ok); ok = converged."""
    z = list(z0)
    R, _ = residual(z)
    n = 0
    while max(abs(r) for r in R) > tol and n < maxit:
        n += 1
        J = [[0.0] * 6 for _ in range(6)]
        for j in range(6):
            zp = list(z)
            zp[j] += eps
            Rp, _ = residual(zp)
            zm = list(z)
            zm[j] -= eps
            Rm, _ = residual(zm)
            for i in range(6):
                J[i][j] = (Rp[i] - Rm[i]) / (2 * eps)
        dz, ok = _solve6(J, [-r for r in R])
        if not ok:
            return z, R, n, False
        # backtracking: halve the step while the trial is worse or non-finite
        cur = max(abs(r) for r in R)
        accepted = False
        a = 1.0
        for _ in range(MAXHALV + 1):
            zn = [z[i] + a * dz[i] for i in range(6)]
            Rn, _ = residual(zn)
            nn = max(abs(r) for r in Rn)
            if math.isfinite(nn) and nn < cur:
                accepted = True
                break
            a *= 0.5
        if not accepted:
            return z, R, n, False
        z = zn
        R = Rn
    return z, R, n, max(abs(r) for r in R) <= tol


# ----------------------------- Halton ensemble (vectorized batch; same formulas/order) -----------------------------
def radical_inverse(i, base):
    """Radical inverse of i in the given base (deterministic, no RNG)."""
    f = 1.0 / base
    r = 0.0
    while i > 0:
        r += f * (i % base)
        i //= base
        f /= base
    return r


def ensemble_seeds(zstar, m=M):
    """SPEC: member i starts at z* + 1e-3 (halton(i,j) - 0.5), j = 1..6."""
    return [[zstar[j] + 1e-3 * (radical_inverse(i, HALTON_BASES[j]) - 0.5)
             for j in range(6)] for i in range(1, m + 1)]


def _u_batch(h, v, m, mode):
    """Batched arc control: 0 = bang (T_max), 1 = singular, 2 = coast (0)."""
    if mode == 0:
        return np.full_like(h, TMAX)
    if mode == 2:
        return np.zeros_like(h)
    e = np.exp(np.minimum(600.0, -K * (h - 1.0)))
    D = DC * v * v * e
    r = np.exp(K * (h - 1.0)) / DC              # = v^2 / D (exact, safe at v = 0)
    B = (125.0 * m * v * v + 250.0 * m * v ** 3 + 0.5 * m / (h * h)
         + m * v / (h * h) - 0.5 * m * m * r / (h ** 3))
    return D + B / (v * v + 2.0 * v + 0.5)


def _rhs_batch(h, v, m, pa, pb, pc, u):
    e = np.exp(np.minimum(600.0, -K * (h - 1.0)))
    D = DC * v * v * e
    Dh = -K * DC * v * v * e
    Dv = 2.0 * DC * v * e
    gp = -2.0 / (h ** 3)
    g = 1.0 / (h * h)
    dx0 = v
    dx1 = (u - D) / m - g
    dx2 = -u / C
    dp0 = pb * Dh / m + pb * gp
    dp1 = -pa + pb * Dv / m
    dp2 = pb * (u - D) / (m * m)
    return dx0, dx1, dx2, dp0, dp1, dp2


def _arc_batch(h, v, m, pa, pb, pc, t0, t1, mode, ok, spu=SPU):
    """Batched RK4 arc, one step per member per iteration (same arithmetic
    order as the scalar prototype).  Members failing `ok` are frozen.  The
    bang/coast controls are constant, so no per-stage control evaluation is
    needed there; the singular control is state feedback at each RK4 stage."""
    steps = np.maximum(1, ((t1 - t0) * spu).astype(int))
    dt = (t1 - t0) / steps
    nmax = int(steps.max())
    const_u = TMAX if mode == 0 else (0.0 if mode == 2 else None)
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        for k in range(nmax):
            act = ok & (k < steps)
            if not act.any():
                break
            dtk = dt
            if const_u is None:
                u1 = _u_batch(h, v, m, mode)
                a = _rhs_batch(h, v, m, pa, pb, pc, u1)
                h2 = h + 0.5 * dtk * a[0]
                v2 = v + 0.5 * dtk * a[1]
                m2 = m + 0.5 * dtk * a[2]
                p2a = pa + 0.5 * dtk * a[3]
                p2b = pb + 0.5 * dtk * a[4]
                p2c = pc + 0.5 * dtk * a[5]
                u2 = _u_batch(h2, v2, m2, mode)
                b = _rhs_batch(h2, v2, m2, p2a, p2b, p2c, u2)
                h3 = h + 0.5 * dtk * b[0]
                v3 = v + 0.5 * dtk * b[1]
                m3 = m + 0.5 * dtk * b[2]
                p3a = pa + 0.5 * dtk * b[3]
                p3b = pb + 0.5 * dtk * b[4]
                p3c = pc + 0.5 * dtk * b[5]
                u3 = _u_batch(h3, v3, m3, mode)
                cc = _rhs_batch(h3, v3, m3, p3a, p3b, p3c, u3)
                h4 = h + dtk * cc[0]
                v4 = v + dtk * cc[1]
                m4 = m + dtk * cc[2]
                p4a = pa + dtk * cc[3]
                p4b = pb + dtk * cc[4]
                p4c = pc + dtk * cc[5]
                u4 = _u_batch(h4, v4, m4, mode)
                d = _rhs_batch(h4, v4, m4, p4a, p4b, p4c, u4)
            else:
                a = _rhs_batch(h, v, m, pa, pb, pc, const_u)
                h2 = h + 0.5 * dtk * a[0]
                v2 = v + 0.5 * dtk * a[1]
                m2 = m + 0.5 * dtk * a[2]
                p2a = pa + 0.5 * dtk * a[3]
                p2b = pb + 0.5 * dtk * a[4]
                p2c = pc + 0.5 * dtk * a[5]
                b = _rhs_batch(h2, v2, m2, p2a, p2b, p2c, const_u)
                h3 = h + 0.5 * dtk * b[0]
                v3 = v + 0.5 * dtk * b[1]
                m3 = m + 0.5 * dtk * b[2]
                p3a = pa + 0.5 * dtk * b[3]
                p3b = pb + 0.5 * dtk * b[4]
                p3c = pc + 0.5 * dtk * b[5]
                cc = _rhs_batch(h3, v3, m3, p3a, p3b, p3c, const_u)
                h4 = h + dtk * cc[0]
                v4 = v + dtk * cc[1]
                m4 = m + dtk * cc[2]
                p4a = pa + dtk * cc[3]
                p4b = pb + dtk * cc[4]
                p4c = pc + dtk * cc[5]
                d = _rhs_batch(h4, v4, m4, p4a, p4b, p4c, const_u)
            nh = h + dtk / 6.0 * (a[0] + 2.0 * b[0] + 2.0 * cc[0] + d[0])
            nv = v + dtk / 6.0 * (a[1] + 2.0 * b[1] + 2.0 * cc[1] + d[1])
            nm = m + dtk / 6.0 * (a[2] + 2.0 * b[2] + 2.0 * cc[2] + d[2])
            na = pa + dtk / 6.0 * (a[3] + 2.0 * b[3] + 2.0 * cc[3] + d[3])
            nb = pb + dtk / 6.0 * (a[4] + 2.0 * b[4] + 2.0 * cc[4] + d[4])
            nc = pc + dtk / 6.0 * (a[5] + 2.0 * b[5] + 2.0 * cc[5] + d[5])
            h = np.where(act, nh, h)
            v = np.where(act, nv, v)
            m = np.where(act, nm, m)
            pa = np.where(act, na, pa)
            pb = np.where(act, nb, pb)
            pc = np.where(act, nc, pc)
    return h, v, m, pa, pb, pc


def batch_residual(Z, with_states=False):
    """Batched 6-residual for unknowns Z (m,6) -- identical formulas, order
    and guards as the scalar `residual`.  With with_states, also returns the
    final h(tf) per member (same integration)."""
    Z = np.asarray(Z, dtype=np.float64)
    ph0, pv0, pm0, t1, t2, tf = [Z[:, i].copy() for i in range(6)]
    ok = (1e-6 < t1) & (t1 < t2 - 1e-6) & (t2 < tf - 1e-6) & (tf < 10.0)
    big = 1e3 * (1.0 + np.abs(Z).sum(axis=1))
    m = Z.shape[0]
    h = np.ones(m)
    v = np.zeros(m)
    mm = np.ones(m)
    pa = ph0.copy()
    pb = pv0.copy()
    pc = pm0.copy()
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        h, v, mm, pa, pb, pc = _arc_batch(h, v, mm, pa, pb, pc, np.zeros(m), t1, 0, ok)
        x1 = (h.copy(), v.copy(), mm.copy())
        p1 = (pa.copy(), pb.copy(), pc.copy())
        h, v, mm, pa, pb, pc = _arc_batch(h, v, mm, pa, pb, pc, t1, t2, 1, ok)
        x2 = (h.copy(), v.copy(), mm.copy())
        h, v, mm, pa, pb, pc = _arc_batch(h, v, mm, pa, pb, pc, t2, tf, 2, ok)
        x3 = (h.copy(), v.copy(), mm.copy())
    states = (x1, x2, x3)
    finite = np.ones(m, dtype=bool)
    for x in states:
        for q in x:
            finite &= np.isfinite(q)
    good = ok & finite
    R = np.empty((m, 6))
    e1 = np.exp(np.minimum(600.0, -K * (x1[0] - 1.0)))
    D1 = DC * x1[1] * x1[1] * e1
    Dv1 = 2.0 * DC * x1[1] * e1
    R[:, 0] = p1[1] / x1[2] - p1[2] / C                                  # sigma(t1)
    R[:, 1] = -p1[0] / x1[2] + p1[1] * Dv1 / (x1[2] ** 2) \
        + p1[1] * D1 / (C * x1[2] ** 2)                                  # sigma_dot(t1)
    R[:, 2] = x2[2] - MF
    R[:, 3] = pa + 1.0
    R[:, 4] = pb
    R[:, 5] = x3[1]
    R[~good] = big[~good, None]
    if with_states:
        return R, np.where(good, h, np.nan)
    return R


def batch_newton(Z0):
    """Batched FROZEN Newton: same logic as `newton` per member.
    Returns (Z, conv)."""
    Z = np.array(Z0, dtype=np.float64, copy=True)
    m = Z.shape[0]
    conv = np.zeros(m, dtype=bool)
    dead = np.zeros(m, dtype=bool)
    for _ in range(MAXITER):
        act = ~conv & ~dead
        if not act.any():
            break
        wid = np.where(act)[0]
        Zw = Z[wid]
        R = batch_residual(Zw)
        nrm = np.max(np.abs(R), axis=1)
        newly = nrm < TOL
        if newly.any():
            conv[wid[newly]] = True
        work = ~newly
        if not work.any():
            continue
        Zw = Zw[work]
        Rw = R[work]
        nw = nrm[work]
        wid = wid[work]
        mw = Zw.shape[0]
        # --- stacked central-difference probes: 12 rows per member, one call ---
        P = np.repeat(Zw, 12, axis=0)
        rows = np.arange(mw) * 12
        for j in range(6):
            P[rows + 2 * j, j] += FD_EPS
            P[rows + 2 * j + 1, j] -= FD_EPS
        RP = batch_residual(P)
        Rr = RP.reshape(mw, 6, 2, 6)
        J = np.empty((mw, 6, 6))
        for i in range(mw):
            for j in range(6):
                for k in range(6):
                    J[i, k, j] = (Rr[i, j, 0, k] - Rr[i, j, 1, k]) / (2.0 * FD_EPS)
        # --- per-member Gaussian elimination with partial pivoting ---
        delta = np.zeros((mw, 6))
        failed = np.zeros(mw, dtype=bool)
        for i in range(mw):
            dz, oksolve = _solve6(J[i].tolist(), [-r for r in Rw[i]])
            if not oksolve:
                failed[i] = True
            else:
                delta[i] = dz
        # --- vectorized backtracking: accept per member on strict decrease ---
        cur = Zw.copy()
        curn = nw.copy()
        acc = np.zeros(mw, dtype=bool)
        alpha = 1.0
        for _lev in range(MAXHALV + 1):
            rem = ~acc
            if not rem.any():
                break
            cand = cur.copy()
            cand[rem] = cur[rem] + alpha * delta[rem]
            Rc = batch_residual(cand[rem])
            nc = np.max(np.abs(Rc), axis=1)
            good = np.isfinite(nc) & (nc < curn[rem])
            gidx = np.where(rem)[0][good]
            if gidx.size:
                cur[gidx] = cand[gidx]
                curn[gidx] = nc[good]
                acc[gidx] = True
            alpha *= 0.5
        Z[wid] = cur
        stuck = ~acc | failed
        dead[wid[stuck]] = True
    return Z, conv


SPU_REF = 16000                  # refined sampling for reported h(tf)


def batch_h_refined(Z):
    """h(tf) per member by batched re-integration at SPU_REF (converged to
    12 digits; the FROZEN h* was measured at this accuracy)."""
    Z = np.asarray(Z, dtype=np.float64)
    m = Z.shape[0]
    ph0, pv0, pm0, t1, t2, tf = [Z[:, i].copy() for i in range(6)]
    ok = (1e-6 < t1) & (t1 < t2 - 1e-6) & (t2 < tf - 1e-6) & (tf < 10.0)
    h = np.ones(m)
    v = np.zeros(m)
    mm = np.ones(m)
    pa = ph0.copy()
    pb = pv0.copy()
    pc = pm0.copy()
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        h, v, mm, pa, pb, pc = _arc_batch(h, v, mm, pa, pb, pc, np.zeros(m), t1, 0, ok, SPU_REF)
        h, v, mm, pa, pb, pc = _arc_batch(h, v, mm, pa, pb, pc, t1, t2, 1, ok, SPU_REF)
        h, v, mm, pa, pb, pc = _arc_batch(h, v, mm, pa, pb, pc, t2, tf, 2, ok, SPU_REF)
    return h


def solve_chunk(args):
    """Pool worker: solve a chunk of ensemble members; non-converged members
    retry from the exact z* (deterministic fallback, SPEC).  Returns the
    per-member results [(t1, t2, tf, h(tf)), ...] in chunk order."""
    zstar = np.array(args["zstar"], dtype=np.float64)
    Z0 = np.array(args["seeds"], dtype=np.float64)
    Z, conv = batch_newton(Z0)
    if not conv.all():
        idx = np.where(~conv)[0]
        Zf, convf = batch_newton(np.repeat(zstar[None, :], len(idx), axis=0))
        if not convf.all():
            raise RuntimeError("ensemble member did not converge even from z*")
        Z[idx] = Zf
    hf = batch_h_refined(Z)
    out = []
    for i in range(Z.shape[0]):
        out.append((float(Z[i, 3]), float(Z[i, 4]), float(Z[i, 5]), float(hf[i])))
    return out


# ----------------------------- diagnostics -----------------------------
def dense_diagnostics(arcs, z):
    """max|H| and per-arc max|sigma| by dense re-integration at SPU
    (every RK4 step of every arc is sampled)."""
    ph0, pv0, pm0, t1, t2, tf = z
    (x1, p1), (x2, p2), (x3, p3) = arcs
    maxH = 0.0
    max_sig = [0.0, 0.0, 0.0]

    def scan(x0, p0, ta, tb, ufun, iarc):
        nonlocal maxH
        steps = max(1, int((tb - ta) * SPU))
        x = list(x0)
        p = list(p0)
        dt = (tb - ta) / steps
        for _ in range(steps):
            u = ufun(x)
            maxH = max(maxH, abs(H_value(x, p, u)))
            max_sig[iarc] = max(max_sig[iarc], abs(sigma(x, p)))
            x, p = rk4_arc(x, p, 0.0, dt, ufun, 1)
        return x, p

    scan((1.0, 0.0, 1.0), (ph0, pv0, pm0), 0.0, t1, lambda x: TMAX, 0)
    scan(x1, p1, t1, t2, lambda x: T_singular(*x), 1)
    scan(x2, p2, t2, tf, lambda x: 0.0, 2)
    return maxH, max_sig


def dense_trace(z, spu=SPU_TRACE):
    """Uniform dense sample of the converged solution for trajectory.csv and
    figures: (t, h, v, m, T, sigma, sigma_dot) at every step end (plus t=0)."""
    ph0, pv0, pm0, t1, t2, tf = z
    rows = [(0.0, 1.0, 0.0, 1.0, TMAX, sigma((1.0, 0.0, 1.0), (ph0, pv0, pm0)),
             sigma_dot((1.0, 0.0, 1.0), (ph0, pv0, pm0)))]
    t = 0.0
    x = [1.0, 0.0, 1.0]
    p = [ph0, pv0, pm0]
    for ta, tb, ufun in ((0.0, t1, lambda xx: TMAX),
                         (t1, t2, lambda xx: T_singular(*xx)),
                         (t2, tf, lambda xx: 0.0)):
        steps = max(1, int((tb - ta) * spu))
        dt = (tb - ta) / steps
        for _ in range(steps):
            u = ufun(x)          # control applied on this step (left endpoint)
            x, p = rk4_arc(x, p, 0.0, dt, ufun, 1)
            t += dt
            rows.append((t, x[0], x[1], x[2], u, sigma(x, p), sigma_dot(x, p)))
    return rows


# ----------------------------- naive-vs-canonical demos -----------------------------
def _coast_to_apogee(x_start, t_start):
    """Coast (T = 0) from x_start until v = 0; apogee altitude by bisection on
    the final partial step (deterministic dense event location)."""
    x = list(x_start)
    t = t_start
    dt = 1.0 / SPU
    while True:
        xn, _ = rk4_arc(x, [0.0, 0.0, 0.0], 0.0, dt, lambda xx: 0.0, 1)
        if xn[1] <= 0.0:
            break
        x = xn
        t += dt
    # bisect the last step [t, t + dt] on the sign of v
    lo, hi = 0.0, dt
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        xm, _ = rk4_arc(x, [0.0, 0.0, 0.0], 0.0, mid, lambda xx: 0.0, 1)
        if xm[1] > 0.0:
            lo = mid
        else:
            hi = mid
    xf, _ = rk4_arc(x, [0.0, 0.0, 0.0], 0.0, lo, lambda xx: 0.0, 1)
    return xf[0]


def naive_demos(z, h_star):
    """FROZEN book demos.  (1) wrong switch: a sign detector fires at the
    tangential touch t1, coast from t1 (0.23543 fuel stranded).  (2) bang-coast
    to fuel exhaustion (misses the singular arc entirely).  Returns
    (h_wrong, loss_wrong, h_bc, loss_bc) with losses h* - h."""
    t1 = z[3]
    # (1) wrong switch: bang to t1, then coast from t1 to apogee
    xw, _ = rk4_arc((1.0, 0.0, 1.0), (z[0], z[1], z[2]), 0.0, t1, lambda x: TMAX,
                    max(1, int(t1 * SPU)))
    h_wrong = _coast_to_apogee(xw, t1)
    # (2) bang-coast: max thrust until m = m_f, then coast to apogee
    tb = (1.0 - MF) * C / TMAX
    xb, _ = rk4_arc((1.0, 0.0, 1.0), (z[0], z[1], z[2]), 0.0, tb, lambda x: TMAX,
                    max(1, int(tb * SPU)))
    h_bc = _coast_to_apogee(xb, tb)
    return h_wrong, h_star - h_wrong, h_bc, h_star - h_bc


# ----------------------------- main -----------------------------
def main():
    # ---- main solve from the FROZEN start ----
    z, R, n, ok = newton(Z0)
    assert ok, "Newton did not converge from the frozen start"
    Rr, arcs = residual(z)
    (x1, p1), (x2, p2), (x3, p3) = arcs
    # reported h* at refined sampling (FROZEN accuracy; 4000-spu value is 2e-12 low)
    h_star = float(batch_h_refined(np.array([z], dtype=np.float64))[0])
    t1, t2, tf = z[3], z[4], z[5]

    # ---- diagnostics by dense re-integration ----
    maxH, max_sig = dense_diagnostics(arcs, z)
    assert maxH < 1e-9, "max|H| out of frozen magnitude"
    assert max_sig[1] < 1e-9, "singular-arc sigma out of frozen magnitude"
    v_burnout = x2[1]
    Ts_entry = T_singular(*x1)
    Ts_exit = T_singular(*x2)

    # ---- naive-vs-canonical demos ----
    h_wrong, loss_wrong, h_bc, loss_bc = naive_demos(z, h_star)

    # ---- stdout labels (exact SPEC formats) ----
    print("T_star       = %.12f" % h_star)
    print("t1           = %.12f" % t1)
    print("t2           = %.12f" % t2)
    print("tf           = %.12f" % tf)
    print("v_burnout    = %.12f" % v_burnout)
    print("Ts_entry     = %.12f" % Ts_entry)
    print("Ts_exit      = %.12f" % Ts_exit)
    print("max_H        = %.3e" % maxH)
    print("max_sigma_bang  = %.3e" % max_sig[0])
    print("max_sigma_sing  = %.3e" % max_sig[1])
    print("max_sigma_coast = %.3e" % max_sig[2])

    # ---- ensemble + Pool speedup (mirrors section 2.2's protocol) ----
    from multiprocessing import Pool
    seeds = ensemble_seeds(z, M)

    def chunks_for(P):
        bounds = np.linspace(0, len(seeds), P + 1).astype(int)
        return [{"zstar": list(z), "seeds": seeds[bounds[i]:bounds[i + 1]]}
                for i in range(P)]

    timings = []
    checksum_ref = None
    t_ref = None
    for P in (1, 2, 4, 8):
        with Pool(P) as pool:
            chunks = chunks_for(P)
            pool.map(solve_chunk, chunks)      # warmup (SPEC: warmup + 3 reps)
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                out = pool.map(solve_chunk, chunks)
                ts.append(time.perf_counter() - t0)
        t = median(ts)
        flat = [r for chunk in out for r in chunk]
        cks = 0.0
        for (a1, a2, a3, hh) in flat:
            cks += a1 + a2 + a3 + hh
        if checksum_ref is None:
            checksum_ref = cks
            t_ref = t
        else:
            assert cks == checksum_ref, "checksum not bit-identical across P"
        timings.append((P, t, t_ref / t))

    print("checksum     = %.11f" % checksum_ref)
    print("naive_wrong_switch_loss = %.6e" % loss_wrong)
    print("naive_bangcoast_loss    = %.6e" % loss_bc)
    for (P, t, sp) in timings:
        print("P=%d  t=%.3fs  speedup=%.2fx" % (P, t, sp))

    # ---- trajectory.csv (~2000 rows) ----
    rows = dense_trace(z, SPU_TRACE)
    with open(os.path.join(HERE, "trajectory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "h", "v", "m", "T", "sigma"])
        for (t, h, vv, m, u, sg, _) in rows:
            w.writerow(["%.10f" % t, "%.12f" % h, "%.12f" % vv,
                        "%.12f" % m, "%.12f" % u, "%.6e" % sg])

    # ---- summary.json ----
    summary = {
        "h_star": h_star,
        "t1": t1,
        "t2": t2,
        "tf": tf,
        "p0": [z[0], z[1], z[2]],
        "v_burnout": v_burnout,
        "Ts_entry": Ts_entry,
        "Ts_exit": Ts_exit,
        "max_H": maxH,
        "max_sigma_bang": max_sig[0],
        "max_sigma_sing": max_sig[1],
        "max_sigma_coast": max_sig[2],
        "checksum": checksum_ref,
        "speedup": {str(P): t for (P, t, _) in timings},
    }
    with open(os.path.join(HERE, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
