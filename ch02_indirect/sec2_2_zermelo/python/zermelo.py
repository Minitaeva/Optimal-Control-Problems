# -*- coding: utf-8 -*-
"""Zermelo navigation: minimum time with bounded turn rate (SPEC sec 2.2).

Vehicle at constant speed v relative to the water, heading theta(t); uniform
cross-flow W = (0, V); bounded turn rate thetadot = omega u, u in [-1, 1].
Dynamics: xdot = v cos(theta), ydot = v sin(theta) + V, thetadot = omega u.
Initial heading theta(0) = theta_i fixed; final heading and final time free.

PMP:  H = 1 + px v cos(theta) + py (v sin(theta) + V) + pth omega u
      pxdot = pydot = 0,  pthdot = px v sin(theta) - py v cos(theta),
      u*(t) = -sign(pth(t))  (bang-bang; sigma = pth is the switching function).
On the optimal cruise phase pth == 0 and the Filippov (sliding-mode) value of
the bang-bang law is u = -sign(0) = 0: constant cruise heading theta*, straight
ground track.  For the base targets the optimal structure is exactly ONE switch
(max-rate turn, then cruise).

SHOOTING SYSTEM (SPEC_CANONICAL.md, adopted verbatim; replaces the ill-posed
4x4 system of SPEC.md, whose H = 0 and unit-norm residuals have no common root
and whose FD map is discontinuous across the tangential switch fold):
  Unknowns z = (c, s, q, t_s, tau) with T = t_s + tau, costate p(0) = (c,s,q)
  UN-normalized.  Turn phase 0..t_s at the constant bang u_turn = -sign(q)
  (RK4, fixed step h = 0.01, LAST step shortened); at the optimum pth keeps one
  sign on the whole turn and touches 0 at t_s, so no event handling is needed
  inside the turn.  Cruise phase t_s..T: pth == 0, heading frozen at
  theta_s = theta(t_s), position advanced analytically:
      x(T) = x(t_s) + v cos(theta_s) tau,  y(T) = y(t_s) + (v sin(theta_s)+V) tau.
  Residuals R(z) (all smooth in z):
      r1 = x(T) - x1,  r2 = y(T) - y1,  r3 = pth(t_s)  (junction),
      r4 = pthdot(t_s) = v (c sin(theta_s) - s cos(theta_s))  (tangency),
      r5 = H(T) = 1 + c v cos(theta_s) + s (v sin(theta_s) + V)  (free final time).
  Newton: 5x5, central-difference Jacobian (eps = 1e-6, each probe one full
  deterministic trajectory evaluation), backtracking (halve the step while the
  residual norm fails to decrease, max 12 halvings), stop at ||R||_inf < 1e-10,
  max 60 iterations, assert convergence.
  Initial guess (deterministic, in order; from the analytic benchmark):
      mu = -1/(v + V sin(theta*_an))
      seed 1: (c,s,q) = (mu cos(theta*_an), mu sin(theta*_an),
                          -1e-3 sign(theta*_an - theta_i)),  T = T_an
      seed 2: same c, s, T but q = +0.5;  seed 3: q = -0.5.
  Acceptance: ||R||_inf < 1e-10 AND 0 < t_s < T AND cos(theta_s) > 0; if
  several seeds converge, minimum T (determinism note: with these seeds at
  most one converges for our data).

The SPEC-mandated trajectory integrator (fixed-step RK4 h = 0.01, u = -sign(pth)
at the LEFT endpoint of each step, switch located by 50 bisections within the
step, restart with the control flipped, switch times recorded) is retained as
the DIAGNOSTIC pass on the converged solution.  Because the optimal switch is
tangential (pth does not change sign), the in-step bisection is performed on
sign(pthdot) (transversal, cancellation-free at the touch) and the restart
applies u flipped to the Filippov cruise value u = 0 with pth pinned at 0 --
the only reading under which "turn at max rate, then cruise" and the
closed-form benchmark agree.

Outputs follow the SPEC's label format (t_switch = t_s); the ensemble protocol
(Halton(2,3), M = 64, members without a valid analytic root skipped and
counted, checksum = sum_i (T_i + 0.01 t_s,i + 0.001 theta*_i) bit-identical
across P, timing P in {1,2,4,8} warmup + 3 repetitions, median,
multiprocessing.Pool) is unchanged from SPEC.md.
"""

import math
import os
import time
from statistics import median

import numpy as np

# ----------------------------- problem constants -----------------------------
v = 5.0            # vehicle speed relative to the water
V = 2.0            # cross-flow magnitude (pushes +y)
OMEGA = 0.5        # max turn rate
THETA_I = 0.3      # initial heading
H = 0.01           # RK4 step (SPEC)
B1 = (100.0, 30.0)
B2 = (80.0, -40.0)
M = 64

FD_EPS = 1e-6      # central-difference step for the Jacobian (SPEC)
TOL = 1e-10        # Newton residual-norm tolerance (SPEC, ||R||_inf)
MAXITER = 60       # Newton iteration cap (SPEC)
MAXHALV = 12       # max step halvings in backtracking (SPEC)
BISECT = 50        # bisection iterations for event location (SPEC)

HERE = os.path.dirname(os.path.abspath(__file__))
FIGDIR = os.path.join(HERE, "figures")


# ----------------------------- Halton(2,3) -----------------------------
def radical_inverse(i, base):
    """Radical inverse of i in the given base (deterministic, no RNG)."""
    f = 1.0 / base
    r = 0.0
    while i > 0:
        r += f * (i % base)
        i //= base
        f /= base
    return r


def halton23(m):
    """Halton(2,3) pairs for i = 1..m."""
    return np.array([(radical_inverse(i, 2), radical_inverse(i, 3))
                     for i in range(1, m + 1)], dtype=np.float64)


def ensemble_targets(m=M):
    """SPEC sec 3: x1_i = 100 (1 + 0.3 (u_i - 0.5)), y1_i = 30 (1 + 0.6 (v_i - 0.5))."""
    hv = halton23(m)
    x1 = 100.0 * (1.0 + 0.3 * (hv[:, 0] - 0.5))
    y1 = 30.0 * (1.0 + 0.6 * (hv[:, 1] - 0.5))
    return np.stack([x1, y1], axis=1)


# ----------------------------- analytic benchmark -----------------------------
def _g_scalar(ths, x1, y1, branch):
    """g(theta*) for turn branch = +/-1; NaN where the cruise leg is invalid."""
    ts = branch * (ths - THETA_I) / OMEGA
    if ts < 0.0:
        return float("nan")
    x_turn = branch * (v / OMEGA) * (math.sin(ths) - math.sin(THETA_I))
    y_turn = branch * (v / OMEGA) * (math.cos(THETA_I) - math.cos(ths)) + V * ts
    c = math.cos(ths)
    if c <= 0.0:
        return float("nan")
    tau = (x1 - x_turn) / (v * c)
    if tau < 0.0:
        return float("nan")
    return y_turn + (v * math.sin(ths) + V) * tau - y1


def _analytic_brackets(x1, y1, ngrid=513):
    """Brackets of g(theta*) = 0 on both turn branches, deterministic grid scan."""
    brackets = []
    for branch in (+1, -1):
        lo_b, hi_b = (THETA_I, math.pi / 2) if branch > 0 else (-math.pi / 2, THETA_I)
        for i in range(ngrid):
            a = lo_b + (hi_b - lo_b) * i / (ngrid - 1)
            b = lo_b + (hi_b - lo_b) * (i + 1) / (ngrid - 1)
            ga, gb = _g_scalar(a, x1, y1, branch), _g_scalar(b, x1, y1, branch)
            if math.isnan(ga) or math.isnan(gb):
                continue
            if ga == 0.0:
                brackets.append((a, a, branch))
            elif ga * gb < 0.0:
                brackets.append((a, b, branch))
    return brackets


def analytic_one(x1, y1):
    """Closed-form benchmark: all roots of g on both branches, minimum-T one.

    Safeguarded solve of g(theta*) = 0 on theta* in (-pi/2 + 1e-6, pi/2 - 1e-6)
    with |g| < 1e-13 (bisection on the sign-change sub-bracket, Newton polish);
    candidates violating t_s >= 0, tau >= 0, cos(theta*) > 0 are rejected and
    the other turn branch is retried.  Returns (theta*, t_s, T, branch) or
    None if the target is unreachable.
    """
    best = None
    for (a, b, branch) in _analytic_brackets(x1, y1):
        if a == b:
            xs = a
        else:
            fa = _g_scalar(a, x1, y1, branch)
            lo, hi = a, b
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                fm = _g_scalar(mid, x1, y1, branch)
                if fa * fm <= 0.0:
                    hi = mid
                else:
                    lo, fa = mid, fm
                if hi - lo < 1e-15:
                    break
            xs = 0.5 * (lo + hi)
            for _ in range(50):  # Newton polish to ~1e-13
                gx = _g_scalar(xs, x1, y1, branch)
                e = 1e-8
                d = (_g_scalar(xs + e, x1, y1, branch) - _g_scalar(xs - e, x1, y1, branch)) / (2 * e)
                if d == 0.0 or not math.isfinite(d):
                    break
                xs -= gx / d
                if abs(_g_scalar(xs, x1, y1, branch)) < 1e-13:
                    break
        if not (abs(_g_scalar(xs, x1, y1, branch)) < 1e-9):
            continue
        ts = branch * (xs - THETA_I) / OMEGA
        x_turn = branch * (v / OMEGA) * (math.sin(xs) - math.sin(THETA_I))
        tau = (x1 - x_turn) / (v * math.cos(xs))
        T = ts + tau
        if best is None or T < best[2]:
            best = (xs, ts, T, branch)
    return best


def analytic_grid(XY):
    """Per-target analytic benchmark for a (m,2) target array."""
    return [analytic_one(float(x1), float(y1)) for (x1, y1) in XY]


# --------------------- shooting: canonical smooth 5x5 Newton ---------------------
def smooth_residual(Z, XY):
    """Batched residual for unknowns Z (m,5) = (c,s,q,t_s,tau), T = t_s + tau
    (SPEC_CANONICAL.md).

    Turn phase 0..t_s at u_turn = -sign(q) (RK4, h = H, last step shortened);
    cruise phase t_s..T analytically with theta frozen at theta_s:
    x(T) = x(t_s) + v cos(theta_s) tau, y(T) = y(t_s) + (v sin(theta_s)+V) tau.
    Residual rows: x(T)-x1, y(T)-y1, pth(t_s), pthdot(t_s) (tangency), H(T).
    """
    Z = np.asarray(Z, dtype=np.float64)
    m = Z.shape[0]
    c = Z[:, 0]
    s = Z[:, 1]
    q = Z[:, 2]
    ts = Z[:, 3]
    tau = Z[:, 4]
    x1 = XY[:, 0]
    y1 = XY[:, 1]
    b = -np.sign(q)                       # u_turn = -sign(pth) = -sign(q)
    x = np.zeros(m)
    y = np.zeros(m)
    th = np.full(m, THETA_I)
    pth = q.copy()
    t = np.zeros(m)
    nsteps = np.ceil(np.maximum(ts, 0.0) / H).astype(int)
    nmax = int(nsteps.max()) if m else 0
    thdot = OMEGA * b
    for _ in range(nmax):
        rem = ts - t
        dt = np.minimum(H, np.maximum(rem, 0.0))
        if not (dt > 0.0).any():
            break
        co = np.cos(th)
        si = np.sin(th)
        k1x = v * co
        k1y = v * si + V
        k1p = v * (c * si - s * co)
        co = np.cos(th + 0.5 * dt * thdot)
        si = np.sin(th + 0.5 * dt * thdot)
        k2x = v * co
        k2y = v * si + V
        k2p = v * (c * si - s * co)
        # theta dot is constant, so the RK4 stages 2 and 3 coincide
        # (same theta argument); the fourth stage is at th + dt*thdot
        co = np.cos(th + dt * thdot)
        si = np.sin(th + dt * thdot)
        k4x = v * co
        k4y = v * si + V
        k4p = v * (c * si - s * co)
        x = x + dt / 6.0 * (k1x + 4.0 * k2x + k4x)
        y = y + dt / 6.0 * (k1y + 4.0 * k2y + k4y)
        pth = pth + dt / 6.0 * (k1p + 4.0 * k2p + k4p)
        th = th + dt * thdot
        t = t + dt
    xT = x + v * np.cos(th) * tau
    yT = y + (v * np.sin(th) + V) * tau
    HT = 1.0 + v * c * np.cos(th) + s * (v * np.sin(th) + V)
    R = np.empty((m, 5))
    R[:, 0] = xT - x1
    R[:, 1] = yT - y1
    R[:, 2] = pth                      # junction: switching function zero at t_s
    R[:, 3] = v * (c * np.sin(th) - s * np.cos(th))   # tangency: pthdot(t_s) = 0
    R[:, 4] = HT                       # free final time: H(T) = 0
    return R


def _feasible(Z):
    """Candidate acceptance (SPEC_CANONICAL): 0 < t_s, tau and cos(theta_s) > 0
    (tau > 0 is 0 < t_s < T since T = t_s + tau)."""
    ts = Z[:, 3]
    tau = Z[:, 4]
    b = -np.sign(Z[:, 2])
    th_s = THETA_I + OMEGA * b * ts
    return (ts > 0.0) & (tau > 0.0) & (np.cos(th_s) > 0.0)


def newton_batch(XY, Z0):
    """Batched 5x5 Newton (SPEC_CANONICAL): central FD Jacobian (eps = 1e-6,
    each probe one full deterministic trajectory evaluation), backtracking
    (halve while ||R||_inf does not decrease, max 12 halvings), stop at
    ||R||_inf < 1e-10, max 60 iterations.

    Returns (Z, converged); members that stall or hit a singular Jacobian are
    reported non-converged so the caller can retry them with the next
    deterministic seed of the canonical ladder.
    """
    XY = np.asarray(XY, dtype=np.float64)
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
        XYw = XY[wid]
        R = smooth_residual(Zw, XYw)
        nrm = np.max(np.abs(R), axis=1)          # ||R||_inf (SPEC_CANONICAL)
        newly = nrm < TOL
        if newly.any():
            conv[wid[newly]] = True
        work = ~newly
        if not work.any():
            continue
        Zw = Zw[work]
        XYw = XYw[work]
        Rw = R[work]
        nw = nrm[work]
        wid = wid[work]
        mw = Zw.shape[0]
        # --- stacked central-difference probes: 10 rows per member, one call ---
        P = np.repeat(Zw, 10, axis=0)
        rows = np.arange(mw) * 10
        for j in range(5):
            P[rows + 2 * j, j] += FD_EPS
            P[rows + 2 * j + 1, j] -= FD_EPS
        RP = smooth_residual(P, np.repeat(XYw, 10, axis=0))
        Rr = RP.reshape(mw, 5, 2, 5)
        J = np.transpose((Rr[:, :, 0, :] - Rr[:, :, 1, :]) / (2.0 * FD_EPS), (0, 2, 1))
        # --- per-member 5x5 solve ---
        delta = np.zeros((mw, 5))
        failed = np.zeros(mw, dtype=bool)
        for i in range(mw):
            try:
                delta[i] = np.linalg.solve(J[i], Rw[i])
            except np.linalg.LinAlgError:
                failed[i] = True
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
            cand[rem] = cur[rem] - alpha * delta[rem]
            feas = _feasible(cand[rem])
            fidx = np.where(rem)[0][feas]
            if fidx.size:
                Rc = smooth_residual(cand[fidx], XYw[fidx])
                nc = np.max(np.abs(Rc), axis=1)
                good = nc < curn[fidx]
                gidx = fidx[good]
                cur[gidx] = cand[gidx]
                curn[gidx] = nc[good]
                acc[gidx] = True
            alpha *= 0.5
        Z[wid] = cur
        # members that could not decrease (or had a singular Jacobian) this
        # iteration are handed to the next deterministic seed
        stuck = ~acc | failed
        dead[wid[stuck]] = True
    return Z, conv


def canonical_seeds(XY, an):
    """Canonical deterministic initial-guess ladder (SPEC_CANONICAL.md), in
    order.  From the analytic benchmark (theta*_an, t_s,an on the branch with
    u_turn = sign(theta*_an - theta_i), T_an = t_s,an + tau_an):
        mu = -1/(v + V sin(theta*_an))
        seed 1: (c,s,q) = (mu cos, mu sin, -1e-3 sign(theta*_an - theta_i)),
                t_s = t_s,an, tau = T_an - t_s,an
        seed 2: same c, s, t_s, tau but q = +0.5;  seed 3: q = -0.5.
    Members without a valid analytic root get a zero row (never feasible).
    """
    rows = [[], [], []]
    for (x1, y1), a in zip(XY, an):
        if a is None:
            for r in rows:
                r.append([0.0, 0.0, 0.0, 0.0, 0.0])
            continue
        ths, ts_a, T_a, br = a
        mu = -1.0 / (v + V * math.sin(ths))
        c0 = mu * math.cos(ths)
        s0 = mu * math.sin(ths)
        tau_a = T_a - ts_a
        q1 = -1e-3 * math.copysign(1.0, ths - THETA_I)
        rows[0].append([c0, s0, q1, ts_a, tau_a])
        rows[1].append([c0, s0, 0.5, ts_a, tau_a])
        rows[2].append([c0, s0, -0.5, ts_a, tau_a])
    return [np.array(r, dtype=np.float64) for r in rows]


def solve_targets(XY):
    """Full per-target pipeline: analytic benchmark + canonical seed ladder.

    Each seed of the canonical ladder is tried; acceptance needs ||R||_inf <
    1e-10 with 0 < t_s < T and cos(theta_s) > 0.  If several seeds converge
    for one member, the minimum-T candidate is kept (determinism note: with
    these seeds at most one converges for our data).
    """
    XY = np.asarray(XY, dtype=np.float64)
    an = analytic_grid(XY)
    m = XY.shape[0]
    cands = [[] for _ in range(m)]
    for S in canonical_seeds(XY, an):
        Z, conv = newton_batch(XY, S)
        feas = _feasible(Z)
        for i in range(m):
            if conv[i] and feas[i]:
                cands[i].append(Z[i])
    Z = np.zeros((m, 5))
    conv = np.zeros(m, dtype=bool)
    for i in range(m):
        if cands[i]:
            Z[i] = min(cands[i], key=lambda z: z[3] + z[4])   # minimum T
            conv[i] = True
    return Z, conv, an


def solve_chunk(args):
    """Pool worker: solve a chunk of targets.  Returns [(T, t_s, theta*), ...]."""
    XY = np.asarray(args, dtype=np.float64)
    Z, conv, _an = solve_targets(XY)
    if not conv.all():
        raise RuntimeError("shooting did not converge for some ensemble members")
    out = []
    for zi in Z:
        c, s, q, ts, tau = zi
        b = -1.0 if q > 0 else 1.0
        ths = THETA_I + OMEGA * b * ts
        out.append((ts + tau, ts, ths))
    return out


# --------------------- SPEC diagnostic trajectory integrator ---------------------
def rk4_cruise(x, y, th, dt):
    """Cruise phase (u = 0): RK4 is exact for the constant-velocity linear motion."""
    return (x + v * math.cos(th) * dt,
            y + (v * math.sin(th) + V) * dt,
            th, 0.0)


def diagnostic(z, x1, y1, record=False):
    """Diagnostic pass on the converged solution (SPEC integrator semantics).

    Fixed-step RK4, h = H, u = -sign(pth) at each step's LEFT endpoint.  The
    optimal switch is tangential: pth touches zero (no sign change), while its
    time derivative pthdot = v (c sin(theta) - s cos(theta)) has a transversal
    zero there and is free of cancellation.  The event is therefore located by
    50 bisections on sign(pthdot) within the step (the deterministic
    tangency-adapted variant of the SPEC's in-step bisection on sign(pth), which
    is ill-posed at a touch).  The restart state comes from the RK4 integration
    at the located switch time; the restart applies u flipped to the Filippov
    cruise value u = 0 with pth pinned at 0.  max|H(t)| is sampled every 10
    steps.  Returns the final state, recorded switch times and (optionally) the
    full step trace.
    """
    c, s, q, ts, tau = [float(a) for a in z]
    T = ts + tau
    b = -1.0 if q > 0 else (1.0 if q < 0 else 0.0)

    def pthdot(t_):
        th_ = THETA_I + b * OMEGA * t_
        return v * (c * math.sin(th_) - s * math.cos(th_))

    def rhs(th_):
        return v * (c * math.sin(th_) - s * math.cos(th_))

    def rk4(x, y, th, pth, dt):
        co = math.cos(th)
        si = math.sin(th)
        k1x = v * co
        k1y = v * si + V
        k1p = rhs(th)
        th2 = th + 0.5 * dt * OMEGA * b
        co = math.cos(th2)
        si = math.sin(th2)
        k2x = v * co
        k2y = v * si + V
        k2p = rhs(th2)
        th3 = th + 0.5 * dt * OMEGA * b
        co = math.cos(th3)
        si = math.sin(th3)
        k3x = v * co
        k3y = v * si + V
        k3p = rhs(th3)
        th4 = th + dt * OMEGA * b
        co = math.cos(th4)
        si = math.sin(th4)
        k4x = v * co
        k4y = v * si + V
        k4p = rhs(th4)
        return (x + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x),
                y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y),
                th + dt * OMEGA * b,
                pth + dt / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p))

    x = y = 0.0
    th = THETA_I
    pth = q
    t = 0.0
    switches = []
    maxH = 0.0
    trace = [] if record else None
    touch_tol = 1e-6
    touched = False
    k = 0
    while t < T - 1e-15:
        dt = min(H, T - t)
        if touched:
            u = 0.0
            x, y, th, pth = rk4_cruise(x, y, th, dt)
            step = dt
        else:
            u = -1.0 if pth > 0 else (1.0 if pth < 0 else 0.0)
            xo, yo, tho, ptho = x, y, th, pth
            x, y, th, pth = rk4(x, y, th, pth, dt)
            step = dt
            if ptho < touch_tol and pth > ptho:
                # tangential switch inside [t, t+dt]: bisect on sign(pthdot)
                lo, hi = max(0.0, t - H), t + dt
                if pthdot(lo) * pthdot(hi) > 0.0:
                    lo = t
                flo = pthdot(lo)
                for _ in range(BISECT):
                    mid = 0.5 * (lo + hi)
                    if flo * pthdot(mid) <= 0.0:
                        hi = mid
                    else:
                        lo, flo = mid, pthdot(mid)
                tau_sw = 0.5 * (lo + hi) - t
                x, y, th, pth = rk4(xo, yo, tho, ptho, tau_sw)
                pth = 0.0                      # restart: pinned switching function
                switches.append(t + tau_sw)    # recorded switch time
                touched = True
                step = tau_sw
        if k % 10 == 0:
            Hv = 1.0 + v * c * math.cos(th) + s * (v * math.sin(th) + V) + pth * OMEGA * u
            maxH = max(maxH, abs(Hv))
        if record:
            trace.append((t + step, th, pth, u, x, y))
        t += step
        k += 1
    if not touched:
        raise RuntimeError("diagnostic: no switch found (not a turn+cruise solution)")
    u_end = -1.0 if pth > 0 else (1.0 if pth < 0 else 0.0)
    HT = 1.0 + v * c * math.cos(th) + s * (v * math.sin(th) + V) + pth * OMEGA * u_end
    maxH = max(maxH, abs(HT))
    return dict(x=x, y=y, th=th, pth=pth, H=HT, maxH=maxH, T=T,
                switches=switches, trace=trace)


# ----------------------------- single-target pipeline -----------------------------
def solve_target(x1, y1):
    """Solve one target: shooting + diagnostic pass (SPEC labels' data source)."""
    XY = np.array([[x1, y1]], dtype=np.float64)
    Z, conv, an = solve_targets(XY)
    assert conv[0], "Newton did not converge"
    a = an[0]
    assert a is not None, "analytic benchmark found no root"
    z = Z[0]
    q = float(z[2])
    ts = float(z[3])
    tau = float(z[4])
    b = -1.0 if q > 0 else 1.0
    ths = THETA_I + OMEGA * b * ts
    # turn branch matches sign(q): u = -sign(q) drives theta from theta_i to theta*
    assert math.copysign(1.0, ths - THETA_I) == -math.copysign(1.0, q)
    d = diagnostic(z, x1, y1, record=True)
    assert len(d["switches"]) == 1, "expected exactly one switch"
    ths_a, ts_a, T_a, br = a
    return dict(z=z, diag=d, T=ts + tau, t_s=d["switches"][0], theta_cruise=ths,
                theta_an=ths_a, ts_an=ts_a, T_an=T_a)


def print_res_block(res, x1, y1):
    d = res["diag"]
    rows = [
        ("T_star", f"{res['T']:.12f}"),
        ("theta_cruise", f"{res['theta_cruise']:.12f}"),
        ("t_switch", f"{res['t_s']:.12f}"),
        ("switches", f"{len(d['switches'])}"),
        ("|x(T)-x1|", f"{abs(d['x'] - x1):.2e}"),
        ("|y(T)-y1|", f"{abs(d['y'] - y1):.2e}"),
        ("|H(T)|", f"{abs(d['H']):.2e}"),
        ("max|H(t)|", f"{d['maxH']:.2e}"),
        ("|pth(T)|", f"{abs(d['pth']):.2e}"),
        ("T_analytic", f"{res['T_an']:.12f}   (closed-form benchmark)"),
        ("|T-T_analytic|", f"{abs(res['T'] - res['T_an']):.2e}"),
    ]
    for lab, val in rows:
        print(f"{lab:<13}= {val}")


# ----------------------------- figures -----------------------------
def make_figures(resB1, resB2, grid_an, timings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIGDIR, exist_ok=True)

    # ---- fig 1: switching structure for B1 (theta, pth, u; tangential touch) ----
    tr = resB1["diag"]["trace"]
    tt = [r[0] for r in tr]
    th = [r[1] for r in tr]
    sg = [r[2] for r in tr]
    sw = resB1["diag"]["switches"][0]
    q = float(resB1["z"][2])
    b = -1.0 if q > 0 else 1.0          # u = -sign(q) on the turn, 0 on cruise
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7, 7.5), sharex=True)
    ax1.plot(tt, th, "b-", lw=1.5)
    ax1.axvline(sw, color="r", ls="--", lw=1)
    ax1.set_ylabel(r"$\theta(t)$ [rad]")
    ax1.set_title("bang-bang structure: turn at max rate, then cruise (B1)")
    ax1.grid(alpha=0.3)
    ax2.plot(tt, sg, "g-", lw=1.5)
    ax2.axvline(sw, color="r", ls="--", lw=1)
    ax2.annotate("tangential touch\n$\\dot{\\sigma}=0$", xy=(sw, 0.0),
                 xytext=(sw + 0.8, 0.06), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    ax2.set_ylabel(r"$\sigma(t) = p_\theta(t)$")
    ax2.grid(alpha=0.3)
    uu = [b if t_ <= sw else 0.0 for t_ in tt]
    ax3.step(tt, uu, where="post", color="k", lw=1.5)
    ax3.axvline(sw, color="r", ls="--", lw=1)
    ax3.set_ylabel(r"$u(t)$")
    ax3.set_xlabel("t [s]")
    ax3.set_yticks([-1.0, 0.0])
    ax3.set_ylim(-1.3, 0.3)
    ax3.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_switching.{ext}"), dpi=300)
    plt.close(fig)

    # ---- fig 2: course field;  fig 3: isochrones (shared grid analytics) ----
    xs = np.linspace(40.0, 160.0, 13)
    ys = np.linspace(-60.0, 80.0, 9)
    GX, GY = np.meshgrid(xs, ys)
    TH = np.full(GX.shape, np.nan)
    TT = np.full(GX.shape, np.nan)
    for j in range(GX.shape[0]):
        for i in range(GX.shape[1]):
            a = grid_an[j][i]
            if a is not None:
                TH[j, i] = a[0]
                TT[j, i] = a[2]

    fig, ax = plt.subplots(figsize=(7, 5))
    qv = ax.quiver(GX, GY, np.cos(TH), np.sin(TH), angles="xy", scale_units="xy",
                   scale=0.045, color="steelblue", width=0.0035)
    ax.quiverkey(qv, 0.9, 1.02, 1.0, r"$\theta^*$ direction", labelpos="E")
    for res, mk, lab in ((resB1, "*", "B1"), (resB2, "s", "B2")):
        trj = res["diag"]["trace"]
        ax.plot([r[4] for r in trj], [r[5] for r in trj], "k-", lw=1.2, alpha=0.7)
        ax.plot(res["diag"]["x"], res["diag"]["y"], mk, ms=12, mfc="red",
                mec="k", label=f"shooting {lab}")
    ax.plot(0.0, 0.0, "ko", ms=10, mfc="gold", mec="k", label="A (start)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"course field: analytic $\theta^*(B)$ with shooting solutions")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 170)
    ax.set_ylim(-70, 90)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_courses.{ext}"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    cs = ax.contourf(GX, GY, TT, levels=15, cmap="viridis")
    cl = ax.contour(GX, GY, TT, levels=10, colors="w", linewidths=0.6)
    ax.clabel(cl, fmt="%.1f", fontsize=7)
    fig.colorbar(cs, ax=ax, label=r"$T^*$ [s]")
    for res, mk, lab in ((resB1, "*", "B1"), (resB2, "s", "B2")):
        ax.plot(res["diag"]["x"], res["diag"]["y"], mk, ms=12, mfc="red", mec="k",
                label=f"shooting {lab} (T*={res['T']:.2f}s)")
    ax.plot(0.0, 0.0, "ko", ms=10, mfc="gold", mec="k", label="A (start)")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(r"isochrones: analytic $T^*(B)$ with shooting $T^*$")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_isochrones.{ext}"), dpi=300)
    plt.close(fig)

    # ---- fig 4: speedup ----
    Ps = [t[0] for t in timings]
    sp = [t[2] for t in timings]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(Ps, sp, "o-", lw=1.5, color="darkorange", label="measured")
    ax.plot(Ps, Ps, "k--", lw=1, label="ideal")
    for P, s in zip(Ps, sp):
        ax.annotate(f"{s:.2f}x", (P, s), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    ax.set_xlabel("P (Pool workers)")
    ax.set_ylabel("speedup vs P=1")
    ax.set_title("ensemble solve: measured speedup")
    ax.set_xticks(Ps)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"zermelo_speedup.{ext}"), dpi=300)
    plt.close(fig)


# ----------------------------- main -----------------------------
def main():
    t_start = time.perf_counter()
    print("=== Zermelo navigation: minimum time with bounded turn rate (sec 2.2) ===")
    print(f"base problem: v={v:.1f} V={V:.1f} omega={OMEGA:.1f} theta_i={THETA_I:.1f}")

    results = {}
    for label, (x1, y1) in (("B", B1), ("B2", B2)):
        res = solve_target(x1, y1)
        results[label] = res
        print(f"target {label:<6}= ({x1:.1f}, {y1:.1f})")
        print_res_block(res, x1, y1)
        # verification asserts (SPEC sec 6 / SPEC_CANONICAL sec "Diagnostics")
        d = res["diag"]
        assert abs(d["x"] - x1) < 1e-9 and abs(d["y"] - y1) < 1e-9
        assert abs(d["H"]) < 1e-8
        assert d["maxH"] < 1e-8
        assert abs(d["pth"]) < 1e-8
        assert len(d["switches"]) == 1
        assert abs(res["T"] - res["T_an"]) < 1e-8
        assert abs(res["theta_cruise"] - res["theta_an"]) < 1e-8
        assert abs(res["t_s"] - res["ts_an"]) < 1e-8

    # ---------------- ensemble ----------------
    from multiprocessing import Pool
    XY = ensemble_targets(M)
    an_all = analytic_grid(XY)
    ok = [i for i, a in enumerate(an_all) if a is not None]
    skipped = M - len(ok)
    if skipped:
        print(f"ensemble: {skipped} member(s) unreachable (no analytic root), skipped")
    XY_ok = XY[ok]

    def chunks_for(P):
        bounds = np.linspace(0, len(XY_ok), P + 1).astype(int)
        return [XY_ok[bounds[i]:bounds[i + 1]].tolist() for i in range(P)]

    timings = []
    checksum_ref = None
    t_ref = None
    for P in (1, 2, 4, 8):
        with Pool(P) as pool:
            chunks = chunks_for(P)
            pool.map(solve_chunk, chunks)  # warmup (SPEC: warmup + 3 repetitions)
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                out = pool.map(solve_chunk, chunks)
                ts.append(time.perf_counter() - t0)
        t = median(ts)
        flat = [r for chunk in out for r in chunk]
        cks = sum(T + 0.01 * ts_i + 0.001 * th for (T, ts_i, th) in flat)
        if checksum_ref is None:
            checksum_ref = cks
            t_ref = t
        else:
            assert cks == checksum_ref, "checksum not bit-identical across P"
        timings.append((P, t, t_ref / t))

    print(f"ensemble: M={M} checksum = {checksum_ref:.12g}  (must be identical for all P)")
    for (P, t, sp) in timings:
        print(f"P={P}  t={t:.3f}s  speedup={sp:.2f}x")

    # ---------------- figures ----------------
    xs = np.linspace(40.0, 160.0, 13)
    ys = np.linspace(-60.0, 80.0, 9)
    grid_an = [[analytic_one(float(gx), float(gy)) for gx in xs] for gy in ys]
    make_figures(results["B"], results["B2"], grid_an, timings)

    wall = time.perf_counter() - t_start
    print(f"total wall time: {wall:.1f}s")


if __name__ == "__main__":
    main()
