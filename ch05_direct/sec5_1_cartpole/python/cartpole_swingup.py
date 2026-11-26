"""Cart-pendulum swing-up by direct collocation, solved by the book's own
primal-dual interior-point Newton engine (ch5).

Plant (identical to ch4 sec4_1, _work/ch05/SPEC.md section 1):
    x = [x, dx, phi, dphi], phi measured from the UPRIGHT (phi = pi hanging),
    pole = point mass m on a massless rod of length l, force u on the cart (N).
    ddx   = (u + m*l*dphi^2*sin(phi) - m*g*sin(phi)*cos(phi)) / (M + m*sin(phi)^2)
    ddphi = (-cos(phi)*(u + m*l*dphi^2*sin(phi)) + (M+m)*g*sin(phi)) / (l*(M + m*sin(phi)^2))
Problem (fixed tf = 4 s): minimum-energy swing-up from x(0)=(0,0,pi,0) to
x(tf)=(0,0,0,0), |u|<=10 N; minimum TIME estimated by feasibility bisection.
Lagrangian-sign convention: L = f + lam'gE - nu'(gI - s), nu >= 0.
"""
import argparse
import json
import math
import os
import time

import numpy as np

M, MPOLE, L, G = 1.0, 0.1, 0.5, 9.81
USAT = 10.0
X0 = np.array([0.0, 0.0, math.pi, 0.0])
XF = np.zeros(4)
TF = 4.0
TFBA, MU0, TOL, MAX_IT = 0.995, 0.1, 1e-8, 800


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
              mu0=MU0, tol=1e-8, max_iter=800, verbose=False, delta0=1e-8,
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
        try:
            step, delta = ldl_solve(K, rhs, delta)
        except RuntimeError:
            # factorization failed even at escalated regularization (slack collapsed):
            # treat like a failed line search and enter the restoration phase.
            for _ in range(5):
                ge = gE(z)
                if mE == 0 or np.abs(ge).max() < 1e-10:
                    break
                Ae = gE_jac(z)
                if not np.all(np.isfinite(Ae)) or not np.all(np.isfinite(ge)):
                    break
                y = np.linalg.solve(Ae @ Ae.T + np.eye(mE) * 1e-6, ge)
                cand = z - Ae.T @ y
                if not np.all(np.isfinite(cand)):
                    break
                z = np.clip(cand, -1e6, 1e6)
                s = np.maximum(gI(z), 1e-2)
            S_hist, Y_hist, gamma = [], [], 1.0
            delta = delta0
            continue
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
                if not np.all(np.isfinite(Ae)) or not np.all(np.isfinite(ge)):
                    break
                y = np.linalg.solve(Ae @ Ae.T + np.eye(mE) * 1e-6, ge)
                cand = z - Ae.T @ y
                if not np.all(np.isfinite(cand)):
                    break
                z = np.clip(cand, -1e6, 1e6)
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
        s = np.maximum(s, 1e-10)
    info["z_sum"] = float(np.sum(z))
    return z, lam, nu, info


# ---------------- plant and analytic Jacobian ----------------------------------------
def rhs(x, u):
    s, c = math.sin(x[2]), math.cos(x[2])
    den = M + MPOLE * s * s
    ddx = (u + MPOLE * L * x[3] ** 2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[3] ** 2 * s) + (M + MPOLE) * G * s) / (L * den)
    return np.array([x[1], ddx, x[3], ddphi])


def rhs_jac(x, u):
    s, c = math.sin(x[2]), math.cos(x[2])
    dphi = x[3]
    den = M + MPOLE * s * s
    dden = 2.0 * MPOLE * s * c
    A1 = u + MPOLE * L * dphi ** 2 * s - MPOLE * G * s * c
    dA1_dphi = MPOLE * L * dphi ** 2 * c - MPOLE * G * (c * c - s * s)
    dA1_ddphi = 2.0 * MPOLE * L * dphi * s
    A2 = -c * (u + MPOLE * L * dphi ** 2 * s) + (M + MPOLE) * G * s
    dA2_dphi = s * (u + MPOLE * L * dphi ** 2 * s) - c * (MPOLE * L * dphi ** 2 * c) \
        + (M + MPOLE) * G * c
    dA2_ddphi = -c * 2.0 * MPOLE * L * dphi * s
    Jx = np.zeros((4, 4))
    Ju = np.zeros(4)
    Jx[0, 1] = 1.0
    Jx[1, 2] = (dA1_dphi * den - A1 * dden) / (den * den)
    Jx[1, 3] = dA1_ddphi / den
    Ju[1] = 1.0 / den
    Jx[2, 3] = 1.0
    Jx[3, 2] = (dA2_dphi * den - A2 * dden) / (L * den * den)
    Jx[3, 3] = dA2_ddphi / (L * den)
    Ju[3] = -c / (L * den)
    return Jx, Ju


def rk4(x, u, dt, nsub=1):
    h = dt / nsub
    for _ in range(nsub):
        k1 = rhs(x, u)
        k2 = rhs(x + 0.5 * h * k1, u)
        k3 = rhs(x + 0.5 * h * k2, u)
        k4 = rhs(x + h * k3, u)
        x = x + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return x


def pumping_guess_states(N, nper=8):
    """Labeled energy-pumping guess: bang-bang +10/-10 N with period 0.8 s simulated
    forward; states recorded at knots (defects small by construction)."""
    us = np.zeros(N)
    for k in range(N):
        tmid = (k + 0.5) * TF / N
        us[k] = USAT * (1.0 if math.sin(2 * math.pi * tmid / 0.8) > 0 else -1.0)
    x = X0.copy()
    xs = np.zeros((N + 1, 4))
    h = TF / N / nper
    for k in range(N):
        xs[k] = x
        for _ in range(nper):
            x = rk4(x, us[k], h)
    xs[N] = x
    return xs, us


# ---------------- transcriptions (fixed tf) -------------------------------------------
def build_trapezoid(N):
    """z = [x_0..x_N, u_0..u_{N-1}]; min dt*sum u^2; defects + 8 boundary rows."""
    nx1 = N + 1
    n = 4 * nx1 + N
    mE = 4 * N + 8
    mI = 2 * N
    dt = TF / N

    def split(z):
        return z[:4 * nx1].reshape(nx1, 4), z[4 * nx1:4 * nx1 + N]

    def f_val(z):
        _, us = split(z)
        return dt * float(us @ us)

    def f_grad(z):
        _, us = split(z)
        g = np.zeros(n)
        g[4 * nx1:] = 2.0 * dt * us
        return g

    def gE(z):
        xs, us = split(z)
        out = np.zeros(mE)
        for k in range(N):
            fk = rhs(xs[k], us[k])
            fk1 = rhs(xs[k + 1], us[k])
            out[4 * k:4 * k + 4] = xs[k + 1] - xs[k] - 0.5 * dt * (fk + fk1)
        out[4 * N:4 * N + 4] = xs[0] - X0
        out[4 * N + 4:] = xs[N] - XF
        return out

    def gE_jac(z):
        xs, us = split(z)
        J = np.zeros((mE, n))
        for k in range(N):
            Jxk, Juk = rhs_jac(xs[k], us[k])
            Jxk1, Juk1 = rhs_jac(xs[k + 1], us[k])
            r = 4 * k
            J[r:r + 4, 4 * k:4 * k + 4] = -np.eye(4) - 0.5 * dt * Jxk
            J[r:r + 4, 4 * (k + 1):4 * (k + 1) + 4] = np.eye(4) - 0.5 * dt * Jxk1
            J[r:r + 4, 4 * nx1 + k] = -0.5 * dt * (Juk + Juk1)
        J[4 * N:4 * N + 4, 0:4] = np.eye(4)
        J[4 * N + 4:, 4 * nx1 - 4:4 * nx1] = np.eye(4)
        return J

    def gI(z):
        _, us = split(z)
        return np.concatenate([USAT - us, us + USAT])

    def gI_jac(z):
        J = np.zeros((mI, n))
        off = 4 * nx1
        for k in range(N):
            J[k, off + k] = -1.0
            J[N + k, off + k] = 1.0
        return J

    def z0():
        xs, us = pumping_guess_states(N)
        z = np.zeros(n)
        z[:4 * nx1] = xs.ravel()
        z[4 * nx1:] = us
        return z

    return dict(n=n, mE=mE, mI=mI, f_val=f_val, f_grad=f_grad, gE=gE, gE_jac=gE_jac,
                gI=gI, gI_jac=gI_jac, z0=z0, N=N, kind="trapezoid")


def build_hs(N):
    """Separated Hermite-Simpson: z = [x_0..x_N, xm_0..xm_{N-1}, u_0..u_{2N}]."""
    nx1 = N + 1
    n = 4 * (2 * N + 1) + (2 * N + 1)
    mE = 8 * N + 8
    mI = 2 * (2 * N + 1)
    dt = TF / N

    def split(z):
        return (z[:4 * nx1].reshape(nx1, 4), z[4 * nx1:8 * N + 4].reshape(N, 4),
                z[8 * N + 4:8 * N + 4 + (2 * N + 1)])

    def f_val(z):
        _, _, us = split(z)
        q = 0.0
        for k in range(N):
            q += us[2 * k] ** 2 + 4.0 * us[2 * k + 1] ** 2 + us[2 * k + 2] ** 2
        return dt / 6.0 * q

    def f_grad(z):
        _, _, us = split(z)
        g = np.zeros(n)
        off = 8 * N + 4
        for k in range(N):
            g[off + 2 * k] += dt / 6.0 * 2.0 * us[2 * k]
            g[off + 2 * k + 1] += dt / 6.0 * 8.0 * us[2 * k + 1]
            g[off + 2 * k + 2] += dt / 6.0 * 2.0 * us[2 * k + 2]
        return g

    def gE(z):
        xs, xm, us = split(z)
        out = np.zeros(mE)
        for k in range(N):
            fk = rhs(xs[k], us[2 * k])
            fm = rhs(xm[k], us[2 * k + 1])
            fk1 = rhs(xs[k + 1], us[2 * k + 2])
            out[4 * k:4 * k + 4] = xm[k] - 0.5 * (xs[k] + xs[k + 1]) - dt / 8.0 * (fk - fk1)
            out[4 * N + 4 * k:4 * N + 4 * k + 4] = xs[k + 1] - xs[k] \
                - dt / 6.0 * (fk + 4.0 * fm + fk1)
        out[8 * N:8 * N + 4] = xs[0] - X0
        out[8 * N + 4:] = xs[N] - XF
        return out

    def gE_jac(z):
        xs, xm, us = split(z)
        J = np.zeros((mE, n))
        im, iu = 4 * nx1, 8 * N + 4
        for k in range(N):
            fk = rhs(xs[k], us[2 * k])
            fk1 = rhs(xs[k + 1], us[2 * k + 2])
            fm = rhs(xm[k], us[2 * k + 1])
            Jxk, Juk = rhs_jac(xs[k], us[2 * k])
            Jxk1, Juk1 = rhs_jac(xs[k + 1], us[2 * k + 2])
            Jxm, Jum = rhs_jac(xm[k], us[2 * k + 1])
            r = 4 * k
            J[r:r + 4, im + 4 * k:im + 4 * k + 4] = np.eye(4)
            J[r:r + 4, 4 * k:4 * k + 4] = -0.5 * np.eye(4) - dt / 8.0 * Jxk
            J[r:r + 4, 4 * (k + 1):4 * (k + 1) + 4] = -0.5 * np.eye(4) + dt / 8.0 * Jxk1
            J[r:r + 4, iu + 2 * k] = -dt / 8.0 * Juk
            J[r:r + 4, iu + 2 * k + 2] = dt / 8.0 * Juk1
            r2 = 4 * N + 4 * k
            J[r2:r2 + 4, 4 * k:4 * k + 4] = -np.eye(4) - dt / 6.0 * Jxk
            J[r2:r2 + 4, 4 * (k + 1):4 * (k + 1) + 4] = np.eye(4) - dt / 6.0 * Jxk1
            J[r2:r2 + 4, im + 4 * k:im + 4 * k + 4] = -dt * 4.0 / 6.0 * Jxm
            J[r2:r2 + 4, iu + 2 * k] = -dt / 6.0 * Juk
            J[r2:r2 + 4, iu + 2 * k + 1] = -dt * 4.0 / 6.0 * Jum
            J[r2:r2 + 4, iu + 2 * k + 2] = -dt / 6.0 * Juk1
        J[8 * N:8 * N + 4, 0:4] = np.eye(4)
        J[8 * N + 4:, 4 * nx1 - 4:4 * nx1] = np.eye(4)
        return J

    def gI(z):
        _, _, us = split(z)
        return np.concatenate([USAT - us, us + USAT])

    def gI_jac(z):
        J = np.zeros((mI, n))
        off = 8 * N + 4
        for k in range(2 * N + 1):
            J[k, off + k] = -1.0
            J[(2 * N + 1) + k, off + k] = 1.0
        return J

    def z0():
        xs, us_k = pumping_guess_states(N)
        z = np.zeros(n)
        z[:4 * nx1] = xs.ravel()
        for k in range(N):
            z[4 * nx1 + 4 * k:4 * nx1 + 4 * k + 4] = 0.5 * (xs[k] + xs[k + 1])
        ufull = np.zeros(2 * N + 1)
        for k in range(N):
            ufull[2 * k] = us_k[k]
            ufull[2 * k + 1] = us_k[k]
        ufull[2 * N] = us_k[N - 1]
        z[8 * N + 4:8 * N + 4 + (2 * N + 1)] = ufull
        return z

    return dict(n=n, mE=mE, mI=mI, f_val=f_val, f_grad=f_grad, gE=gE, gE_jac=gE_jac,
                gI=gI, gI_jac=gI_jac, z0=z0, N=N, kind="hs")


def build_shooting(nu_nodes=24, nsub=240):
    """z = [u_0..u_{nu-1} (piecewise-linear nodes)]; RK4 rollout; min trapz(u^2)dt;
    jacobians by central finite differences (h=1e-6), fixed order."""
    n = nu_nodes
    mE = 4
    mI = 2 * nu_nodes

    def ctrl(us):
        t = (np.arange(nsub) + 0.5) * TF / nsub
        kn = t / TF * (nu_nodes - 1)
        k0 = np.clip(np.floor(kn).astype(int), 0, nu_nodes - 2)
        w = kn - k0
        return us[k0] * (1 - w) + us[k0 + 1] * w

    def rollout(us):
        x = X0.copy()
        uc = ctrl(us)
        h = TF / nsub
        for k in range(nsub):
            x = rk4(x, uc[k], h)
        return x

    def f_val(z):
        uc = ctrl(z)
        return TF / nsub * float(uc @ uc)

    def f_grad(z):
        g = np.zeros(n)
        h = 1e-6
        for j in range(n):
            e = np.zeros(n)
            e[j] = h
            g[j] = (f_val(z + e) - f_val(z - e)) / (2 * h)
        return g

    def gE(z):
        return rollout(z) - XF

    def gE_jac(z):
        J = np.zeros((mE, n))
        h = 1e-6
        for j in range(n):
            e = np.zeros(n)
            e[j] = h
            J[:, j] = (rollout(z + e) - rollout(z - e)) / (2 * h)
        return J

    def gI(z):
        return np.concatenate([USAT - z, z + USAT])

    def gI_jac(z):
        J = np.zeros((mI, n))
        for k in range(nu_nodes):
            J[k, k] = -1.0
            J[nu_nodes + k, k] = 1.0
        return J

    def z0():
        _, us = pumping_guess_states(24)
        return us.copy()

    return dict(n=n, mE=mE, mI=mI, f_val=f_val, f_grad=f_grad, gE=gE, gE_jac=gE_jac,
                gI=gI, gI_jac=gI_jac, z0=z0, N=nu_nodes, kind="shooting")


# ---------------- driver ---------------------------------------------------------------
def solve_problem(P, verbose=False, max_iter=800):
    t0 = time.perf_counter()
    z, lam, nu, info = ipm_solve(P["n"], P["mE"], P["mI"], P["f_val"], P["f_grad"],
                                 P["gE"], P["gE_jac"], P["gI"], P["gI_jac"], P["z0"](),
                                 verbose=verbose, max_iter=max_iter)
    dt = time.perf_counter() - t0
    viol = float(np.abs(P["gE"](z)).max()) if P["mE"] else 0.0
    iviol = max(0.0, float((-P["gI"](z)).max())) if P["mI"] else 0.0
    J = P["f_val"](z)
    print(f"{P['kind']}: J={J:.12f} iters={info['iters']} ok={info['ok']} "
          f"viol={viol:.2e} iviol={iviol:.2e} z_sum={info['z_sum']:.12f} seconds={dt:.3f}")
    return dict(z=z, lam=lam, nu=nu, info=info, J=J, viol=viol, iviol=iviol,
                seconds=dt, P=P)


def save_traj(res, path):
    P, z = res["P"], res["z"]
    dt = TF / P["N"]
    if P["kind"] == "trapezoid":
        N = P["N"]
        xs = z[:4 * (N + 1)].reshape(N + 1, 4)
        us = z[4 * (N + 1):]
        rows = [(k * dt, *xs[k], us[k]) for k in range(N)]
        rows.append((TF, *xs[N], us[N - 1]))
    elif P["kind"] == "hs":
        N = P["N"]
        nx1 = N + 1
        xs = z[:4 * nx1].reshape(nx1, 4)
        us = z[8 * N + 4:]
        rows = [(k * dt, *xs[k], us[2 * k]) for k in range(N)]
        rows.append((TF, *xs[N], us[2 * N]))
    else:
        nsub = 240
        us = z
        t = (np.arange(nsub) + 0.5) * TF / nsub
        kn = t / TF * (len(us) - 1)
        k0 = np.clip(np.floor(kn).astype(int), 0, len(us) - 2)
        w = kn - k0
        uc = us[k0] * (1 - w) + us[k0 + 1] * w
        x = X0.copy()
        rows = [(0.0, *X0, 0.0)]
        h = TF / nsub
        for k in range(nsub):
            x = rk4(x, uc[k], h)
            rows.append(((k + 1) * h, *x, uc[k]))
    arr = np.array(rows)
    np.savetxt(path, arr, delimiter=",", header="time,x,dotx,phi,dotphi,u",
               comments="", fmt="%.12e")
    return arr


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    xv = np.array([0.3, -0.2, 0.9, 1.1])
    Jx_a, Ju_a = rhs_jac(xv, 2.0)
    h = 1e-6
    Jx_n = np.zeros((4, 4))
    for j in range(4):
        e = np.zeros(4)
        e[j] = h
        Jx_n[:, j] = (rhs(xv + e, 2.0) - rhs(xv - e, 2.0)) / (2 * h)
    Ju_n = (rhs(xv, 2.0 + h) - rhs(xv, 2.0 - h)) / (2 * h)
    v1 = float(max(np.abs(Jx_a - Jx_n).max(), np.abs(Ju_a - Ju_n).max()))
    print(f"V1_jacobian_max={v1:.3e}")
    out["V1"] = v1

    # own-engine instances (reduced sizes, hybrid protocol SPEC 0): production
    # instances are solved by scipy (solve_scipy.py) / Ipopt (julia/solve_ipopt.jl)
    # own-engine instance: trapezoid N=20 (the shooting variant diverges with
    # finite-difference jacobians and the HS variant is unstable -- both are
    # documented in the section README; production solves use Ipopt/SciPy)
    for name, builder in [("trapezoid", lambda: build_trapezoid(20))]:
        res = solve_problem(builder(), verbose=args.verbose)
        arr = save_traj(res, os.path.join(args.output, f"traj_{name}_python.csv"))
        out[name] = {"J": res["J"], "iters": res["info"]["iters"], "ok": res["info"]["ok"],
                     "viol": res["viol"], "iviol": res["iviol"], "z_sum": res["info"]["z_sum"],
                     "phi_max_deg": float(np.degrees(np.abs(arr[:, 3]).max())),
                     "u_min": float(arr[:, 5].min()), "u_max": float(arr[:, 5].max()),
                     "seconds": res["seconds"]}

    with open(os.path.join(args.output, "summary_python.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)


if __name__ == "__main__":
    main()
