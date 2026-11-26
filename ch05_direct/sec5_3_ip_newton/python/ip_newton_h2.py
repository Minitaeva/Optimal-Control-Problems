"""Section 5.3: the IP-Newton engine itself — validation, central path, sparsity.

The engine (primal-dual interior-point Newton with L-BFGS Hessian, KKT-residual
line search, feasibility restoration, own LDL^T) is copied verbatim from
sec5_1_cartpole/python/cartpole_swingup.py (sections are self-contained); the
only addition is the per-iteration trace (it, mu, pinf, dinf, comp, a) captured
inside ipm_solve for the central-path figure.

Demos:
  1. tiny QP with known analytic solution: min x0^2+x1^2 s.t. x0+x1=2, x0>=0.5,
     solution x=(1,1), lambda=-2, nu=0 (convention L = f + lam'gE - nu'(gI-s)).
  2. central-path data on the sec5_1 trapezoid N=20 problem (verbose run),
     results/central_path_python_h2.csv (columns it,mu,pinf,dinf,comp,a).
  3. sparsity experiment: dense vs banded LDL^T on the condensed KKT of the
     trapezoid transcription at N in {20,40,80,160}. The (1,1) block with the
     engine's L-BFGS Hessian is DENSE (the two-loop operator has no banded
     structure — L-BFGS densifies the KKT), while B^T D B is diagonal (the
     control bounds are simple) and the defect Jacobian A is banded after the
     standard interleaved reordering (x_k, u_k, lambda_k per segment). So the
     banded experiment uses W = delta_w*I (diagonal Hessian approximation,
     documented) — the comparison dense-LDLT-with-dense-W vs
     banded-LDLT-with-diagonal-W is exactly the production-solver argument for
     exact banded Hessians. results/speedup_53_dense_vs_banded_h2.csv.
  4. parallel assembly of the constraint Jacobian (rows = independent segments)
     and parallel evaluation of defect residuals, workers 1/2/4/8/12/16/20/24,
     results/speedup_53_python_h2.csv (honest GIL note: the per-segment work is
     pure Python arithmetic, so threads barely help — documented).

Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
grid 1..24). Protocol otherwise identical to the host-1 benchmark.
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

M, MPOLE, L, G = 1.0, 0.1, 0.5, 9.81
USAT = 10.0
X0 = np.array([0.0, 0.0, math.pi, 0.0])
XF = np.zeros(4)
TF = 4.0
TFBA, MU0, TOL, MAX_IT = 0.995, 0.1, 1e-8, 800


# ---------------- engine (verbatim from sec5_1; trace capture added) ------------------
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
    """Own dense LDL^T without pivoting (single pass, lower triangle)."""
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
    solved to 0.01*mu (IPOPT monotone mode, kappa_eps=0.01, kappa_mu=0.2).
    sec5_3 addition: info["trace"] = rows (it, mu, pinf, dinf, comp, a); the
    step size a of the converged iteration is None (no step is taken)."""
    z = z0.copy()
    s = np.maximum(gI(z), 0.1) + 0.1
    lam = np.zeros(mE)
    nu = np.ones(mI)
    mu = mu0
    S_hist, Y_hist = [], []
    gamma = 1.0
    delta = delta0
    info = {"iters": 0, "ok": False, "mu_trace": [], "z_sum": 0.0, "trace": []}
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
        info["trace"].append([it, mu, pinf, dinf, comp, None])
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
        info["trace"][-1][5] = a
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


# ---------------- plant and analytic Jacobian (verbatim from sec5_1) ------------------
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


# ---------------- transcription (trapezoid, fixed tf; verbatim from sec5_1) -----------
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


# ---------------- demo 1: tiny QP with known analytic solution ------------------------
def tiny_qp_demo():
    """min x0^2+x1^2 s.t. x0+x1=2, x0>=0.5 -> x*=(1,1), lam*=-2, nu*=0."""
    n, mE, mI = 2, 1, 1

    def f_val(z):
        return float(z[0] * z[0] + z[1] * z[1])

    def f_grad(z):
        return np.array([2.0 * z[0], 2.0 * z[1]])

    def gE(z):
        return np.array([z[0] + z[1] - 2.0])

    def gE_jac(z):
        return np.array([[1.0, 1.0]])

    def gI(z):
        return np.array([z[0] - 0.5])

    def gI_jac(z):
        return np.array([[1.0, 0.0]])

    z, lam, nu, info = ipm_solve(n, mE, mI, f_val, f_grad, gE, gE_jac, gI, gI_jac,
                                 np.zeros(2))
    J = f_val(z)
    err = max(abs(z[0] - 1.0), abs(z[1] - 1.0))
    ok = info["ok"] and err < 1e-6
    print(f"tiny QP: J={J:.12f} x=({z[0]:.12f},{z[1]:.12f}) lam={lam[0]:.12f} "
          f"nu={nu[0]:.12e} iters={info['iters']} z_sum={info['z_sum']:.12f}")
    print(f"tiny QP check |x-(1,1)|={err:.2e} (analytic x=(1,1), lam=-2, nu=0) "
          f"-> {'PASS' if ok else 'FAIL'}")
    return ok, info["z_sum"]


# ---------------- demo 2: central path on the trapezoid N=20 problem ------------------
def central_path_demo(output):
    P = build_trapezoid(20)
    t0 = time.perf_counter()
    z, lam, nu, info = ipm_solve(P["n"], P["mE"], P["mI"], P["f_val"], P["f_grad"],
                                 P["gE"], P["gE_jac"], P["gI"], P["gI_jac"], P["z0"](),
                                 verbose=True)
    dt = time.perf_counter() - t0
    J = P["f_val"](z)
    viol = float(np.abs(P["gE"](z)).max())
    print(f"central path run: J={J:.12f} iters={info['iters']} ok={info['ok']} "
          f"viol={viol:.2e} z_sum={info['z_sum']:.12f} seconds={dt:.1f}")
    path = os.path.join(output, "central_path_python_h2.csv")
    with open(path, "w") as f:
        f.write("it,mu,pinf,dinf,comp,a\n")
        for it, mu, pinf, dinf, comp, a in info["trace"]:
            f.write(f"{it},{mu:.6e},{pinf:.6e},{dinf:.6e},{comp:.6e},"
                    f"{'' if a is None else format(a, '.6e')}\n")
    print(f"written {path} ({len(info['trace'])} rows)")


# ---------------- demo 3: dense vs banded LDL^T on the condensed KKT ------------------
def half_bandwidth(M):
    """max |i-j| over nonzeros (rectangular matrices allowed)."""
    idx = np.nonzero(np.abs(M) > 1e-13)
    if idx[0].size == 0:
        return 0
    return int(np.abs(idx[0] - idx[1]).max())


def dense_lbfgs_W(P, z, m_hist=20):
    """A genuine (dense) L-BFGS Hessian approximation W = H^{-1} with a full
    m=20-pair history: deterministic dense probe directions s_i, curvature-
    consistent y_i = A^T(A s_i) + s_i (s_i^T y_i > 0 by construction). The
    two-loop operator has no banded structure — this is exactly how the
    engine's W looks at any mid-solve iteration."""
    n = P["n"]
    A = P["gE_jac"](z)
    S_hist, Y_hist = [], []
    for i in range(m_hist):
        s = np.array([math.sin(math.pi * (i + 1) * (j + 1) / (m_hist + 1))
                      for j in range(n)])
        s /= np.linalg.norm(s)
        y = A.T @ (A @ s) + s
        S_hist.append(s)
        Y_hist.append(y)
    gamma = (S_hist[-1] @ Y_hist[-1]) / max(Y_hist[-1] @ Y_hist[-1], 1e-300)
    H = np.zeros((n, n))
    e = np.zeros(n)
    for i in range(n):
        e[i] = 1.0
        H[:, i] = lbfgs_H_apply(S_hist, Y_hist, gamma, e)
        e[i] = 0.0
    return gauss_jordan_inverse(H + np.eye(n) * 1e-10)


def assemble_kkt(n, mE, W, A, BtDB, delta):
    """Condensed KKT of the engine: [[W + B^T D B + delta*I, A^T], [A, -delta*I]]
    (the inequality multipliers are already eliminated into B^T D B)."""
    K = np.zeros((n + mE, n + mE))
    K[:n, :n] = W + BtDB + np.eye(n) * delta
    if mE:
        K[:n, n:] = A.T
        K[n:, :n] = A
        K[n:, n:] = -np.eye(mE) * delta
    return K


def build_perm(N):
    """Bandwidth-preserving interleaved ordering (new index -> old index):
    cell k = [x_k, u_k, lambda_defect_k]; cell 0 also carries the x(0) boundary
    multipliers, the final cell = [x_N, x(tf) boundary multipliers]."""
    n = 5 * N + 4
    mE = 4 * N + 8
    perm = list(range(0, 4))                    # x_0
    perm.append(4 * (N + 1))                    # u_0
    perm += [n + 0, n + 1, n + 2, n + 3]        # lambda_defect_0
    perm += [n + 4 * N + i for i in range(4)]   # lambda_boundary_x0
    for k in range(1, N):
        perm += list(range(4 * k, 4 * k + 4))   # x_k
        perm.append(4 * (N + 1) + k)            # u_k
        perm += [n + 4 * k + i for i in range(4)]  # lambda_defect_k
    perm += list(range(4 * N, 4 * N + 4))       # x_N
    perm += [n + 4 * N + 4 + i for i in range(4)]  # lambda_boundary_xN
    assert len(perm) == n + mE
    return perm


def banded_ldl_solve(Bnd0, rhs, delta):
    """Own banded LDL^T without pivoting (valid: the KKT is quasi-definite, so the
    unpivoted factorization is stable under any symmetric permutation). Bnd0[j, r]
    = A[j+r, j], r = 0..p; O(n p^2) work, O(n p) storage."""
    n = Bnd0.shape[0]
    p = Bnd0.shape[1] - 1
    dlt = delta
    for _ in range(10):
        Bnd = Bnd0.copy()
        d = np.zeros(n)
        ok = True
        for j in range(n):
            dj = Bnd[j, 0]
            if not math.isfinite(dj) or abs(dj) < 1e-300:
                ok = False
                break
            d[j] = dj
            imax = min(p, n - 1 - j)
            tmp = Bnd[j, 1:imax + 1] / dj
            for il in range(1, imax + 1):
                for jl in range(1, il + 1):
                    # entry A[j+il, j+jl] lives in band column j+jl at offset il-jl
                    Bnd[j + jl, il - jl] -= dj * tmp[il - 1] * tmp[jl - 1]
            if imax > 0:
                Bnd[j, 1:imax + 1] = tmp
        if ok and np.all(np.isfinite(d)) and np.all(np.abs(d) > 1e-300):
            y = np.zeros(n)
            for i in range(n):
                acc = rhs[i]
                for k in range(max(0, i - p), i):
                    acc -= Bnd[k, i - k] * y[k]
                y[i] = acc
            x = y / d
            for i in range(n - 1, -1, -1):
                acc = x[i]
                for k in range(i + 1, min(n - 1, i + p) + 1):
                    acc -= Bnd[i, k - i] * x[k]  # L[k][i] = Bnd[i][k-i]
                x[i] = acc
            if np.all(np.isfinite(x)):
                return x, dlt
        dlt *= 100.0
    raise RuntimeError("banded_ldl_solve failed")


def median3(ts):
    return sorted(ts)[1]


def sparsity_experiment(output):
    print("sparsity experiment: dense vs banded LDL^T on the condensed KKT "
          "(trapezoid transcription; dense side = L-BFGS dense W, banded side = "
          "diagonal W = delta_w*I, documented)")
    delta = 1e-8
    rows = []
    for N in (20, 40, 80, 160):
        P = build_trapezoid(N)
        z = P["z0"]()
        A = P["gE_jac"](z)
        B = P["gI_jac"](z)
        n, mE = P["n"], P["mE"]
        D = np.ones(P["mI"])  # nu/s = 1 at the reference point
        BtDB = B.T @ (B * D[:, None])
        pA = half_bandwidth(A)
        pB = half_bandwidth(BtDB)
        Wd = dense_lbfgs_W(P, z)
        Kd = assemble_kkt(n, mE, Wd, A, BtDB, delta)
        Ki = assemble_kkt(n, mE, np.eye(n), A, BtDB, delta)  # W = delta_w*I
        x_ref = np.array([math.sin(0.7 * (i + 1)) for i in range(n + mE)])
        rhs_d = Kd @ x_ref
        rhs_i = Ki @ x_ref
        perm = build_perm(N)
        Kp = Ki[np.ix_(perm, perm)]
        pb = half_bandwidth(Kp)
        Bnd = np.zeros((n + mE, pb + 1))
        for j in range(n + mE):
            imax = min(pb, n + mE - 1 - j)
            for il in range(imax + 1):
                Bnd[j, il] = Kp[j + il, j]
        # correctness of the banded factorization (contention-independent):
        xd, _ = ldl_solve(Ki, rhs_i, delta)
        xb, _ = banded_ldl_solve(Bnd, rhs_i[perm], delta)
        dmax = float(np.abs(xd - xb[np.argsort(perm)]).max())
        assert dmax < 1e-6, f"banded LDL^T disagrees with dense LDL^T at N={N}"
        # timings: warmup + 3 reps, median (median of 3 per the protocol)
        ldl_solve(Kd, rhs_d, delta)
        banded_ldl_solve(Bnd, rhs_i[perm], delta)
        ldl_solve(Ki, rhs_i, delta)
        ts_d = []
        for _ in range(3):
            t0 = time.perf_counter()
            ldl_solve(Kd, rhs_d, delta)
            ts_d.append(time.perf_counter() - t0)
        ts_i = []
        for _ in range(3):
            t0 = time.perf_counter()
            ldl_solve(Ki, rhs_i, delta)
            ts_i.append(time.perf_counter() - t0)
        ts_b = []
        for _ in range(3):
            t0 = time.perf_counter()
            banded_ldl_solve(Bnd, rhs_i[perm], delta)
            ts_b.append(time.perf_counter() - t0)
        td, ti, tb = median3(ts_d), median3(ts_i), median3(ts_b)
        print(f"  N={N:3d}: dim={n + mE:5d} hbw(A)={pA:5d} hbw(BtDB)={pB:2d} "
              f"hbw(KKT interleaved)={pb:2d} | dense(L-BFGS W)={td:.4f}s "
              f"dense(diag W)={ti:.4f}s banded(diag W)={tb:.6f}s "
              f"ratio={td / tb:9.1f} | banded-vs-dense max diff={dmax:.2e}")
        rows.append((N, td, tb, td / tb))
    path = os.path.join(output, "speedup_53_dense_vs_banded_h2.csv")
    with open(path, "w") as f:
        f.write("N,seconds_dense,seconds_banded,ratio\n")
        for N, td, tb, r in rows:
            f.write(f"{N},{td:.6f},{tb:.6f},{r:.3f}\n")
    print(f"written {path}")


# ---------------- demo 4: parallel assembly of the constraint Jacobian ----------------
def split_ranges(Nseg, w):
    """Contiguous chunk boundaries for w workers over Nseg segments."""
    edges = [k * Nseg // w for k in range(w + 1)]
    return [range(edges[i], edges[i + 1]) for i in range(w) if edges[i] < edges[i + 1]]


def parallel_experiment(output, N=160):
    """Timed unit: assembly of the trapezoid constraint Jacobian (defect rows are
    independent per segment) + evaluation of the defect residuals. Checksum:
    Frobenius norm of the assembled Jacobian, asserted identical across worker
    counts. Honest note: the per-segment work is pure Python arithmetic (tiny
    numpy blocks), so the GIL prevents real speedup — this is the documented
    teaching point for the interpreted platform."""
    P = build_trapezoid(N)
    z = P["z0"]()
    nx1 = N + 1
    xs = z[:4 * nx1].reshape(nx1, 4)
    us = z[4 * nx1:]
    n, mE = P["n"], P["mE"]
    dt = TF / N
    I4 = np.eye(4)

    def assemble(w):
        Jf = np.zeros((mE, n))
        res = np.zeros(mE)

        def do(rng):
            for k in rng:
                fk = rhs(xs[k], us[k])
                fk1 = rhs(xs[k + 1], us[k])
                res[4 * k:4 * k + 4] = xs[k + 1] - xs[k] - 0.5 * dt * (fk + fk1)
                Jxk, Juk = rhs_jac(xs[k], us[k])
                Jxk1, Juk1 = rhs_jac(xs[k + 1], us[k])
                Jf[4 * k:4 * k + 4, 4 * k:4 * k + 4] = -I4 - 0.5 * dt * Jxk
                Jf[4 * k:4 * k + 4, 4 * (k + 1):4 * (k + 1) + 4] = I4 - 0.5 * dt * Jxk1
                Jf[4 * k:4 * k + 4, 4 * nx1 + k] = -0.5 * dt * (Juk + Juk1)

        if w == 1:
            do(range(N))
        else:
            with ThreadPoolExecutor(max_workers=w) as ex:
                list(ex.map(do, split_ranges(N, w)))
        Jf[4 * N:4 * N + 4, 0:4] = I4
        Jf[4 * N + 4:, 4 * nx1 - 4:4 * nx1] = I4
        res[4 * N:4 * N + 4] = xs[0] - X0
        res[4 * N + 4:] = xs[N] - XF
        return Jf, res

    Jf0, res0 = assemble(1)
    Jref = P["gE_jac"](z)
    rref = P["gE"](z)
    assert float(np.abs(Jf0 - Jref).max()) == 0.0 and float(np.abs(res0 - rref).max()) == 0.0
    chk = float(np.linalg.norm(Jf0))
    print(f"parallel assembly N={N}: Frobenius norm of the Jacobian = {chk:.12e}")
    base = None
    rows = []
    for w in (1, 2, 4, 8, 12, 16, 20, 24):
        assemble(w)  # warmup
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            Jf, res = assemble(w)
            ts.append(time.perf_counter() - t0)
        assert float(np.linalg.norm(Jf)) == chk, "checksum mismatch"
        med = median3(ts)
        if w == 1:
            base = med
        rows.append((w, med, base / med, ts))
        print(f"  workers={w}: median={med:.6f}s speedup={base / med:.3f} "
              f"samples={['%.6f' % t for t in ts]}")
    path = os.path.join(output, "speedup_53_python_h2.csv")
    with open(path, "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for w, med, sp, ts in rows:
            f.write(f"{w},{med:.6f},{sp:.3f},{ts[0]:.6f},{ts[1]:.6f},{ts[2]:.6f}\n")
    print(f"written {path}")


# ---------------- driver ---------------------------------------------------------------
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)

    ok, z_sum = tiny_qp_demo()
    central_path_demo(args.output)
    sparsity_experiment(args.output)
    parallel_experiment(args.output)
    print(f"tiny QP: {'PASS' if ok else 'FAIL'}; z_sum={z_sum:.12f}")


if __name__ == "__main__":
    main()
