"""Goddard ascent + CSTR with state constraints in the NLP (ch5 sec5_2).

Models (exactly as the chapter sources; _work/ch05/SPEC.md section 2):
  Goddard (ch2 sec2_3, Bryson/COPS dimensionless): x = (h, v, m);
      h' = v;  v' = (T - D)/m - 1/h^2;  m' = -T/0.5;
      D = 310*v^2*exp(-500*(h-1));  0 <= T <= 3.5;
      h(0)=1, v(0)=0, m(0)=1, m(tf)=0.6; maximize h(tf); free tf.
      NEW state constraint: q(h,v) = 0.5*310*v^2*exp(-500*(h-1))*1e-3 <= q_max.
  CSTR (ch3 sec3_3, dimensionless): c' = 1 - c - r;  T' = 1 - T + 0.5*r + u;
      r = (3/7)*c*exp(3*(1/1.15 - 1/T));  (c,T)(0) = (0.9,1.0) -> (0.63,1.20);
      tf = 4 fixed;  |u| <= 0.4;  T(t) <= 1.35 (ACTIVE on an arc);  J = 0.05*int u^2 dt.
      (Reformulation history, verified with Ipopt: (a) the original ch3-style
      target (0.7,1.15) is the stable uncontrolled equilibrium -> optimal u ~ 0,
      constraint inactive; (b) the coordinator's (0.7,1.15) -> (0.78,1.30) at
      tf = 4 (and 6) is LOCALLY_INFEASIBLE - during any heat-up toward T = 1.30
      c falls at ~0.2/s while c is capped by the low-T equilibrium, so the
      terminal pair is unreachable; moreover from (0.7,1.15) the T <= 1.35
      ceiling can never be active (the c-equilibrium at T = 1.35 is c = 0.695,
      i.e. c cannot be burned DOWN within the ceiling); (c) the adopted target
      (0.63,1.20) keeps tf = 4, N = 120, the same bounds and objective, and
      requires a saturated heat-up that RIDES the T = 1.35 ceiling (active arc).)

This module holds the own IPM engine (copied from sec5_1, sections are
self-contained), analytic Jacobians, and the trapezoidal NLP builders used by
both the own-engine demo (CSTR at reduced N=30, hybrid protocol SPEC 0) and
the scipy production driver (solve_scipy.py). The Goddard q_max constant is
computed ONCE from the ch2 shooting trajectory (see q_max constant below).
Lagrangian-sign convention: L = f + lam'gE - nu'(gI - s), nu >= 0.
"""
import argparse
import json
import math
import os
import time

import numpy as np

# ---------------- Goddard constants ------------------------------------------
# q_max computed ONCE from Repository/ch02_indirect/sec2_3_goddard/python/
# trajectory.csv (column h, v): max_t q = 3.73461370691811e-4, and
# q_max = 0.95 * max_t q:
Q_MAX = 3.5478830215722045e-4
TSAT = 3.5          # thrust bound
C_PROP = 0.5        # propellant exhaust parameter c = 0.5
H0, V0, M0, MF = 1.0, 0.0, 1.0, 0.6

# ---------------- CSTR constants ---------------------------------------------
C0, T0S, CF, TF_S = 0.9, 1.0, 0.63, 1.20
TF_CSTR = 4.0
USAT = 0.4
TMAX = 1.35

# ---------------- engine (shared with all ch5 sections; identical order) ------
TFBA, MU0, TOL, MAX_IT = 0.995, 1e-3, 1e-8, 800
KAPPA_EPS, KAPPA_MU = 0.1, 0.2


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
              mu0=MU0, tol=1e-8, max_iter=800, verbose=False, delta0=1e-8,
              gn_H=None):
    """Primal-dual IPM, L-BFGS Hessian, KKT-residual line search, feasibility
    restoration on stagnation; mu decreased only when the barrier subproblem is
    solved to kappa_eps*mu (IPOPT monotone mode, kappa_eps, kappa_mu)."""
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
        if barrier_res <= KAPPA_EPS * mu:
            mu = max(KAPPA_MU * mu, 1e-11)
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
    # honest reporting: final residual norms when the KKT tolerance was NOT reached
    info["res_final"] = (pinf, dinf, true_comp)
    info["z_sum"] = float(np.sum(z))
    return z, lam, nu, info


# ---------------- Goddard plant and analytic Jacobian --------------------------
def goddard_rhs(x, T):
    """x = (h, v, m); returns (h', v', m')."""
    h, v, m = x
    E = math.exp(-500.0 * (h - 1.0))
    D = 310.0 * v * v * E
    return np.array([v, (T - D) / m - 1.0 / (h * h), -T / C_PROP])


def goddard_rhs_jac(x, T):
    """Returns (Jx 3x3, JT 3)."""
    h, v, m = x
    E = math.exp(-500.0 * (h - 1.0))
    D = 310.0 * v * v * E
    Jx = np.zeros((3, 3))
    JT = np.zeros(3)
    Jx[0, 1] = 1.0
    Jx[1, 0] = 310.0 * 500.0 * v * v * E / m + 2.0 / (h * h * h)
    Jx[1, 1] = -310.0 * 2.0 * v * E / m
    Jx[1, 2] = -(T - D) / (m * m)
    JT[1] = 1.0 / m
    JT[2] = -1.0 / C_PROP
    return Jx, JT


def goddard_q(x):
    """Dynamic pressure with the 1e-3 conditioning scale: q = 0.155*v^2*exp(-500(h-1))."""
    h, v = x[0], x[1]
    return 0.155 * v * v * math.exp(-500.0 * (h - 1.0))


def goddard_q_jac(x):
    h, v = x[0], x[1]
    E = math.exp(-500.0 * (h - 1.0))
    return np.array([-500.0 * 0.155 * v * v * E, 2.0 * 0.155 * v * E, 0.0])


def goddard_guess(N):
    """Initial guess from the ch2 shooting trajectory (interp onto the knots);
    tf is the shooting tf* = 0.1988562621."""
    sec = os.path.dirname(os.path.abspath(__file__))
    csv = os.path.join(sec, "..", "..", "..", "ch02_indirect",
                       "sec2_3_goddard", "python", "trajectory.csv")
    d = np.loadtxt(csv, delimiter=",", skiprows=1)
    t, h, v, m, T = d[:, 0], d[:, 1], d[:, 2], d[:, 3], d[:, 4]
    tf0 = float(t[-1])
    tk = np.linspace(0.0, tf0, N + 1)
    xs = np.stack([np.interp(tk, t, h), np.interp(tk, t, v),
                   np.interp(tk, t, m), np.interp(tk, t, T)], axis=1)
    return xs, tf0


# ---------------- Goddard trapezoid NLP (free tf) ------------------------------
def build_goddard(N, qmax=Q_MAX):
    """z = [x_0..x_N (3 each), T_0..T_{N-1}, tf]; min -h(tf); trapezoid defects
    scaled by 1/dt (dt = tf/N is a variable); q <= q_max path constraint
    (qmax=None -> unconstrained cross-check variant)."""
    nx1 = N + 1
    n = 3 * nx1 + N + 1
    mE = 3 * N + 4
    mI = (nx1 if qmax is not None else 0) + 2 * N
    offT = 3 * nx1

    def split(z):
        return z[:3 * nx1].reshape(nx1, 3), z[offT:offT + N], z[n - 1]

    def f_val(z):
        xs, _, _ = split(z)
        return -xs[N, 0]

    def f_grad(z):
        g = np.zeros(n)
        g[3 * N] = -1.0
        return g

    def gE(z):
        xs, Ts, tf = split(z)
        dt = tf / N
        out = np.zeros(mE)
        for k in range(N):
            fk = goddard_rhs(xs[k], Ts[k])
            fk1 = goddard_rhs(xs[k + 1], Ts[k])
            out[3 * k:3 * k + 3] = (xs[k + 1] - xs[k]) / dt - 0.5 * (fk + fk1)
        out[3 * N:3 * N + 3] = xs[0] - np.array([H0, V0, M0])
        out[3 * N + 3] = xs[N, 2] - MF
        return out

    def gE_jac(z):
        xs, Ts, tf = split(z)
        dt = tf / N
        J = np.zeros((mE, n))
        for k in range(N):
            Jxk, JTk = goddard_rhs_jac(xs[k], Ts[k])
            Jxk1, JTk1 = goddard_rhs_jac(xs[k + 1], Ts[k])
            dx = xs[k + 1] - xs[k]
            for i in range(3):
                r = 3 * k + i
                ek = np.zeros(3)
                ek[i] = -1.0 / dt
                J[r, 3 * k:3 * k + 3] = ek - 0.5 * Jxk[i]
                ek1 = np.zeros(3)
                ek1[i] = 1.0 / dt
                J[r, 3 * (k + 1):3 * (k + 1) + 3] = ek1 - 0.5 * Jxk1[i]
                J[r, offT + k] = -0.5 * (JTk[i] + JTk1[i])
                J[r, n - 1] = -dx[i] / (N * dt * dt)
        for i in range(3):
            J[3 * N + i, i] = 1.0
        J[3 * N + 3, 3 * N + 2] = 1.0
        return J

    def gI(z):
        xs, Ts, tf = split(z)
        parts = []
        if qmax is not None:
            parts.append(np.array([qmax - goddard_q(xs[k]) for k in range(nx1)]))
        parts.append(TSAT - Ts)
        parts.append(Ts)
        return np.concatenate(parts)

    def gI_jac(z):
        xs, Ts, tf = split(z)
        J = np.zeros((mI, n))
        r = 0
        if qmax is not None:
            for k in range(nx1):
                jq = goddard_q_jac(xs[k])
                J[k, 3 * k:3 * k + 3] = -jq
            r = nx1
        for k in range(N):
            J[r + k, offT + k] = -1.0
            J[r + N + k, offT + k] = 1.0
        return J

    def z0():
        gxs, tf0 = goddard_guess(N)
        z = np.zeros(n)
        z[:3 * nx1] = gxs[:, :3].ravel()
        z[offT:offT + N] = gxs[:N, 3]
        z[n - 1] = tf0
        return z

    # explicit tf bounds (sec5_1 lesson: a free tf must be boxed to keep the NLP
    # provably bounded against the time-reversed-trajectory pathology)
    bounds = [(None, None)] * (n - 1) + [(0.01, 5.0)]

    return dict(n=n, mE=mE, mI=mI, f_val=f_val, f_grad=f_grad, gE=gE, gE_jac=gE_jac,
                gI=gI, gI_jac=gI_jac, z0=z0, N=N, kind="goddard", qmax=qmax,
                bounds=bounds)


# ---------------- CSTR plant and analytic Jacobian -----------------------------
def cstr_rhs(x, u):
    """x = (c, T); r = (3/7)*c*exp(3*(1/1.15 - 1/T)); returns (c', T')."""
    c, T = x
    r = (3.0 / 7.0) * c * math.exp(3.0 * (1.0 / 1.15 - 1.0 / T))
    return np.array([1.0 - c - r, 1.0 - T + 0.5 * r + u])


def cstr_rhs_jac(x, u):
    c, T = x
    E = math.exp(3.0 * (1.0 / 1.15 - 1.0 / T))
    rc = 3.0 / 7.0 * E
    rT = 3.0 / 7.0 * c * E * 3.0 / (T * T)
    Jx = np.array([[-1.0 - rc, -rT], [0.5 * rc, -1.0 + 0.5 * rT]])
    Ju = np.array([0.0, 1.0])
    return Jx, Ju


# ---------------- CSTR trapezoid NLP (tf = 6 fixed) ----------------------------
def build_cstr(N):
    """z = [x_0..x_N (2 each), u_0..u_{N-1}]; min 0.05*dt*sum u^2; defects +
    initial + terminal equalities; T <= 1.35 and |u| <= 0.4 path constraints."""
    nx1 = N + 1
    n = 2 * nx1 + N
    mE = 2 * N + 4
    mI = nx1 + 2 * N
    dt = TF_CSTR / N
    offU = 2 * nx1

    def split(z):
        return z[:2 * nx1].reshape(nx1, 2), z[offU:offU + N]

    def f_val(z):
        _, us = split(z)
        return 0.05 * dt * float(us @ us)

    def f_grad(z):
        g = np.zeros(n)
        g[offU:] = 0.1 * dt * z[offU:]
        return g

    def gE(z):
        xs, us = split(z)
        out = np.zeros(mE)
        for k in range(N):
            fk = cstr_rhs(xs[k], us[k])
            fk1 = cstr_rhs(xs[k + 1], us[k])
            out[2 * k:2 * k + 2] = xs[k + 1] - xs[k] - 0.5 * dt * (fk + fk1)
        out[2 * N:2 * N + 2] = xs[0] - np.array([C0, T0S])
        out[2 * N + 2:] = xs[N] - np.array([CF, TF_S])
        return out

    def gE_jac(z):
        xs, us = split(z)
        J = np.zeros((mE, n))
        for k in range(N):
            Jxk, Juk = cstr_rhs_jac(xs[k], us[k])
            Jxk1, Juk1 = cstr_rhs_jac(xs[k + 1], us[k])
            r = 2 * k
            J[r:r + 2, 2 * k:2 * k + 2] = -np.eye(2) - 0.5 * dt * Jxk
            J[r:r + 2, 2 * (k + 1):2 * (k + 1) + 2] = np.eye(2) - 0.5 * dt * Jxk1
            J[r:r + 2, offU + k] = -0.5 * dt * (Juk + Juk1)
        J[2 * N:2 * N + 2, 0:2] = np.eye(2)
        J[2 * N + 2:, 2 * N:2 * nx1] = np.eye(2)
        return J

    def gI(z):
        xs, us = split(z)
        return np.concatenate([TMAX - xs[:, 1], USAT - us, us + USAT])

    def gI_jac(z):
        J = np.zeros((mI, n))
        for k in range(nx1):
            J[k, 2 * k + 1] = -1.0
        for k in range(N):
            J[nx1 + k, offU + k] = -1.0
            J[nx1 + N + k, offU + k] = 1.0
        return J

    def z0():
        """Linear-interpolation guess for (c, T), u = 0 (documented initial guess)."""
        z = np.zeros(n)
        for k in range(nx1):
            w = k / N
            z[2 * k] = C0 + (CF - C0) * w
            z[2 * k + 1] = T0S + (TF_S - T0S) * w
        return z

    return dict(n=n, mE=mE, mI=mI, f_val=f_val, f_grad=f_grad, gE=gE, gE_jac=gE_jac,
                gI=gI, gI_jac=gI_jac, z0=z0, N=N, kind="cstr")


# ---------------- driver: own-engine CSTR demo at reduced N ---------------------
def solve_problem(P, verbose=False, max_iter=MAX_IT):
    t0 = time.perf_counter()
    z, lam, nu, info = ipm_solve(P["n"], P["mE"], P["mI"], P["f_val"], P["f_grad"],
                                 P["gE"], P["gE_jac"], P["gI"], P["gI_jac"], P["z0"](),
                                 verbose=verbose, max_iter=max_iter)
    dt = time.perf_counter() - t0
    viol = float(np.abs(P["gE"](z)).max()) if P["mE"] else 0.0
    iviol = max(0.0, float((-P["gI"](z)).max())) if P["mI"] else 0.0
    J = P["f_val"](z)
    rf = info.get("res_final")
    print(f"{P['kind']}: J={J:.12f} iters={info['iters']} ok={info['ok']} "
          f"viol={viol:.2e} iviol={iviol:.2e} z_sum={info['z_sum']:.12f} seconds={dt:.3f}"
          + (f" res_final(pin,dinf,comp)={rf[0]:.2e}/{rf[1]:.2e}/{rf[2]:.2e}" if rf else ""))
    return dict(z=z, lam=lam, nu=nu, info=info, J=J, viol=viol, iviol=iviol,
                seconds=dt, P=P)


def save_traj_cstr(z, path):
    N = (len(z) - 2) // 3  # n = 2*(N+1) + N  ->  N = (n-2)/3
    dt = TF_CSTR / N
    xs = z[:2 * (N + 1)].reshape(N + 1, 2)
    us = z[2 * (N + 1):]
    rows = [(k * dt, xs[k, 0], xs[k, 1], us[k]) for k in range(N)]
    rows.append((TF_CSTR, xs[N, 0], xs[N, 1], us[N - 1]))
    arr = np.array(rows)
    np.savetxt(path, arr, delimiter=",", header="time,c,T,u", comments="", fmt="%.12e")
    return arr


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    # V1: analytic Jacobian check against central finite differences; the step
    # h = 1e-8 balances roundoff against the huge curvature of exp(-500(h-1))
    xv = np.array([0.85, 1.08])
    Jx_a, Ju_a = cstr_rhs_jac(xv, 0.1)
    h = 1e-8
    Jx_n = np.zeros((2, 2))
    for j in range(2):
        e = np.zeros(2)
        e[j] = h
        Jx_n[:, j] = (cstr_rhs(xv + e, 0.1) - cstr_rhs(xv - e, 0.1)) / (2 * h)
    Ju_n = (cstr_rhs(xv, 0.1 + h) - cstr_rhs(xv, 0.1 - h)) / (2 * h)
    xg = np.array([1.004, 0.6, 0.9])
    Jxg_a, JgT_a = goddard_rhs_jac(xg, 3.0)
    Jxg_n = np.zeros((3, 3))
    for j in range(3):
        e = np.zeros(3)
        e[j] = h
        Jxg_n[:, j] = (goddard_rhs(xg + e, 3.0) - goddard_rhs(xg - e, 3.0)) / (2 * h)
    JgT_n = (goddard_rhs(xg, 3.0 + h) - goddard_rhs(xg, 3.0 - h)) / (2 * h)
    qg_a = goddard_q_jac(np.array([1.004, 0.6]))
    qg_n = np.array([
        (goddard_q(np.array([1.004 + h, 0.6])) - goddard_q(np.array([1.004 - h, 0.6]))) / (2 * h),
        (goddard_q(np.array([1.004, 0.6 + h])) - goddard_q(np.array([1.004, 0.6 - h]))) / (2 * h),
    ])
    v1 = max(float(np.abs(Jx_n - Jx_a).max()), float(np.abs(Ju_n - Ju_a).max()),
             float(np.abs(Jxg_n - Jxg_a).max()), float(np.abs(JgT_n - JgT_a).max()),
             float(np.abs(qg_n - qg_a[:2]).max()))
    print(f"V1_jacobian_max={v1:.3e}")
    out["V1"] = v1

    # own-engine reduced-size instance (hybrid protocol SPEC 0): the CSTR NLP at
    # N = 30; production instances are solved by scipy/Ipopt (solve_scipy.py /
    # julia/solve_ipopt.jl).
    res = solve_problem(build_cstr(30), verbose=args.verbose)
    arr = save_traj_cstr(res["z"], os.path.join(args.output, "traj_cstr_python.csv"))
    # multipliers of the active constraints: T <= 1.35 (nu[0..N]) and u bounds
    nu_T = res["nu"][:31]
    np.savetxt(os.path.join(args.output, "own_cstr_Tmult_python.csv"),
               np.stack([np.linspace(0.0, TF_CSTR, 31), nu_T], axis=1),
               delimiter=",", header="time,lambda_T", comments="", fmt="%.12e")
    out["cstr"] = {"J": res["J"], "iters": res["info"]["iters"], "ok": res["info"]["ok"],
                   "viol": res["viol"], "iviol": res["iviol"], "z_sum": res["info"]["z_sum"],
                   "res_final_pinf_dinf_comp": res["info"].get("res_final"),
                   "T_max": float(arr[:, 2].max()), "seconds": res["seconds"]}

    with open(os.path.join(args.output, "summary_python.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)


if __name__ == "__main__":
    main()
