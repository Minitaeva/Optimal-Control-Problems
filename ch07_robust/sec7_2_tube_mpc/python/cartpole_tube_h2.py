# Tube MPC of the cart-pendulum (ch7 sec7.2, Layer A).
#
# Structure of Langson et al. (2004): a NOMINAL loop solves the ch6 condensed box-QP
# (terminal weight P_DARE, own Goldfarb-Idnani dual active-set QP, the exact ch6 code)
# for the nominal design dynamics; the PLANT runs the same first control plus the
# ancillary LQR feedback on the measured error e = x - x_nom; the error dynamics
# e+ = (Ad - Bd K_anc) e + Bd w under a bounded force disturbance |w| <= w_max stay in
# an ellipsoidal Robustly Positively Invariant (RPI) set computed from the ancillary
# closed loop (K_anc = the ch4 LQR gain). The control bounds are TIGHTENED by the tube:
# |u_nom| <= USAT - kappa with kappa = w_max * sqrt(K_anc Sigma K_anc') over the RPI
# set. A BOX tube (Schur |Acl|) does not exist for this plant (the slow position pole
# keeps rho(|Acl|) > 1 for every LQR tested) - documented; the ellipsoidal construction
# is the standard fallback and is conservative, which the Monte Carlo makes visible.
#
# Disturbances: scalar cart-force channel, study grid w_max in {0.01, 0.02, 0.05} N;
# (i) worst-case constant push, (ii) Monte Carlo of 32 seeded sequences with common
# random numbers (an own Halton base-13 sequence, identical on all platforms).
#
# Outputs (results/): tube_radii.csv, traj_tube_<tag>.csv, summary_tube.json,
# speedup_72_python.csv (--bench: the 32 MC closed loops as the parallel ensemble).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

TS = 0.01
N = 20
NSTEPS = 500
M, MPOLE, L, G, USAT = 1.0, 0.1, 0.5, 9.81, 10.0
QMAT = np.diag([1.0, 0.1, 10.0, 0.1])
RVAL = 1.0
X0 = (0.0, 0.0, 0.2, 0.0)
BETAS = [0.002 * i for i in range(1, 7)]   # admissible band: 1-beta > rho^2 ~ 0.9867

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


# ---------------- plant and design model (exact ch4/ch6 conventions) ----------------
def rhs(x, u):
    s, c = np.sin(x[2]), np.cos(x[2])
    den = M + MPOLE * s * s
    ddx = (u + MPOLE * L * x[3] ** 2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[3] ** 2 * s) + (M + MPOLE) * G * s) / (L * den)
    return np.array([x[1], ddx, x[3], ddphi])


def rk4(x, u, dt):
    k1 = rhs(x, u)
    k2 = rhs(x + 0.5 * dt * k1, u)
    k3 = rhs(x + 0.5 * dt * k2, u)
    k4 = rhs(x + dt * k3, u)
    return x + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0


def linear_ab():
    A = np.array([[0.0, 1.0, 0.0, 0.0],
                  [0.0, 0.0, -MPOLE * G / M, 0.0],
                  [0.0, 0.0, 0.0, 1.0],
                  [0.0, 0.0, (M + MPOLE) * G / (L * M), 0.0]])
    B = np.array([0.0, 1.0 / M, 0.0, -1.0 / (L * M)])
    return A, B


def discretize(A, B, ts):
    Ad = np.eye(4) + ts * A + 0.5 * ts * ts * (A @ A)
    Bd = ts * B + 0.5 * ts * ts * (A @ B)
    Qd = ts * QMAT + 0.5 * ts * ts * (A.T @ QMAT + QMAT @ A)
    Rd = ts * RVAL
    return Ad, Bd, Qd, Rd


def dare(Ad, Bd, Qd, Rd):
    P = np.zeros((4, 4))
    for _ in range(20000):
        v = Bd.T @ P
        S = Rd + v @ Bd
        K = (v @ Ad) / S
        Pn = Qd + Ad.T @ P @ (Ad - np.outer(Bd, K))
        Pn = 0.5 * (Pn + Pn.T)
        if np.abs(Pn - P).max() < 1e-12 * max(1.0, np.abs(P).max()):
            P = Pn
            break
        P = Pn
    v = Bd.T @ P
    K = (v @ Ad) / (Rd + v @ Bd)
    return P, K


# ---------------- own Goldfarb-Idnani dual active-set QP (exact ch6 code) ----------------
def gauss_jordan_inv(A):
    n = A.shape[0]
    W = np.array(A, dtype=float)
    iv = np.eye(n)
    for k in range(n):
        p = k + int(np.argmax(np.abs(W[k:, k])))
        if abs(W[p, k]) < 1e-300:
            raise ValueError("singular")
        if p != k:
            W[[k, p]] = W[[p, k]]
            iv[[k, p]] = iv[[p, k]]
        piv = W[k, k]
        W[k] /= piv
        iv[k] /= piv
        for i in range(n):
            if i == k:
                continue
            c = W[i, k]
            if c != 0.0:
                W[i] -= c * W[k]
                iv[i] -= c * iv[k]
    return iv


def gi_qp(H, g, C, d, tol=1e-10, max_iter=1000):
    """min 1/2 x'Hx + g'x s.t. C x <= d; returns (x, n_active, ok)."""
    n = len(g)
    m = C.shape[0]
    Hinv = gauss_jordan_inv(H)
    x = -Hinv @ g
    act = []
    mult = []
    for _ in range(max_iter):
        viol = C @ x - d
        p, vp = -1, tol
        for i in range(m):
            if i in act:
                continue
            if viol[i] > vp:
                vp = viol[i]
                p = i
        if p < 0:
            return x, len(act), True
        npr = C[p].copy()
        u_p = 0.0
        while True:
            z = Hinv @ npr
            r = np.zeros(0)
            if act:
                Aact = C[act, :]
                r = np.linalg.solve(Aact @ Hinv @ Aact.T, Aact @ (Hinv @ npr))
                z = z - Hinv @ (Aact.T @ r)
            if np.max(np.abs(z)) < 1e-13:
                if not act or np.min(mult) >= -1e-12:
                    return x, len(act), False
                j = int(np.argmin(mult))
                t = mult[j] / r[j] if r[j] > 1e-16 else 0.0
                for jj in range(len(act)):
                    mult[jj] -= t * r[jj]
                u_p += t
                act.pop(j)
                mult.pop(j)
                continue
            nz = npr @ z
            if nz <= 1e-14:
                return x, len(act), False
            t2 = vp / nz
            t1 = float("inf")
            jdrop = -1
            for j in range(len(act)):
                if r[j] > 1e-16:
                    tt = mult[j] / r[j]
                    if tt < t1:
                        t1 = tt
                        jdrop = j
            t = min(t1, t2)
            x = x - t * z
            for jj in range(len(act)):
                mult[jj] -= t * r[jj]
            u_p += t
            vp = vp - t * nz
            if t2 <= t1:
                act.append(p)
                mult.append(u_p)
                break
            act.pop(jdrop)
            mult.pop(jdrop)
    return x, len(act), False


def build_condensed(Ad, Bd, Qd, Rd, P, N):
    nx = 4
    T = np.zeros(((N + 1) * nx, N))
    Sfree = np.zeros(((N + 1) * nx, nx))
    Sfree[0:nx] = np.eye(nx)
    Ak = np.eye(nx)
    for k in range(1, N + 1):
        Ak = Ak @ Ad
        Sfree[k * nx:(k + 1) * nx] = Ak
        for j in range(k - 1):
            T[k * nx:(k + 1) * nx, j] = Ad @ T[(k - 1) * nx:k * nx, j]
        T[k * nx:(k + 1) * nx, k - 1] = Bd
    Qbar = np.zeros(((N + 1) * nx, (N + 1) * nx))
    for k in range(N):
        Qbar[k * nx:(k + 1) * nx, k * nx:(k + 1) * nx] = Qd
    Qbar[N * nx:, N * nx:] = P
    Rbar = Rd * np.eye(N)
    H = T.T @ Qbar @ T + Rbar
    return H, T, Sfree, Qbar, Rbar


# ---------------- ellipsoidal RPI tube (fixed beta grid, minimum kappa) ----------------
def build_tube(Ad, Bd, K_anc, w_max):
    Acl = Ad - np.outer(Bd, K_anc)
    rho = max(abs(np.linalg.eigvals(Acl)))
    best = None
    for beta in BETAS:
        lim = 1.0 - beta
        if lim <= rho * rho:
            continue
        P0 = np.eye(4)
        for _ in range(50000):
            Pn = Acl.T @ P0 @ Acl / lim + np.eye(4)
            if np.abs(Pn - P0).max() < 1e-12 * max(1.0, np.abs(P0).max()):
                P0 = Pn
                break
            P0 = Pn
        lam = float(Bd @ P0 @ Bd)
        # scalar disturbance channel; S-procedure bound (verified: contains the
        # worst-case steady offset and the 20000-step worst-case trajectory)
        gamma = lam * w_max ** 2 * (1.0 + np.sqrt(1.0 - beta)) ** 2 / beta ** 2
        Sig = gamma * np.linalg.inv(P0)
        kap = w_max * float(np.sqrt(K_anc @ Sig @ K_anc))
        if best is None or kap < best["kappa"]:
            best = dict(beta=float(beta), kappa=float(kap), Sig=Sig,
                        radii=np.sqrt(np.diag(Sig)), rho=float(rho))
    return best


def halton1(n, base):
    out = np.zeros(n)
    for i in range(n):
        f, r, k = 1.0, 0.0, i + 1
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        out[i] = r
    return out


def run_loop(Ad, Bd, Qd, Rd, P, K_anc, H, T, Sfree, Qbar, tube, w_max, tighten,
             mode, seed_offset=0, x_start=None):
    kap = tube["kappa"]
    ub_val = max(USAT - kap, 0.0) if tighten else USAT
    C = np.vstack([np.eye(N), -np.eye(N)])
    d = np.full(2 * N, ub_val)
    hu = halton1(NSTEPS + seed_offset, 13)[seed_offset:]
    if mode == "worst":
        wseq = np.full(NSTEPS, w_max)
    else:
        wseq = w_max * (2.0 * hu - 1.0)
    x0v = x_start if x_start is not None else X0
    xn = np.array(x0v, float)
    x = np.array(x0v, float)
    maxu = 0.0
    viol_u = 0
    emax = np.zeros(4)
    viol_tube = 0
    us = np.empty(NSTEPS)
    xs = np.empty((NSTEPS + 1, 4))
    xs[0] = x
    Sig = tube["Sig"]
    for k in range(NSTEPS):
        g = T.T @ Qbar @ (Sfree @ xn)
        useq, _, ok = gi_qp(H, g, C, d)
        if not ok:
            raise RuntimeError("QP failed")
        u_nom = useq[0]
        e = x - xn
        u = u_nom - K_anc @ e   # ancillary correction: u_err = -K e (ch4 convention)
        maxu = max(maxu, abs(u))
        if abs(u) > USAT + 1e-9:
            viol_u += 1
        x = rk4(x, u, TS)
        x[1] += wseq[k] / M * TS          # disturbance applied to the cart velocity
        xn = rk4(xn, u_nom, TS)   # nominal = the same nonlinear model, undisturbed
        emax = np.maximum(emax, np.abs(x - xn))
        if float((x - xn) @ np.linalg.inv(Sig) @ (x - xn)) > 1.0 + 1e-9:
            viol_tube += 1
        us[k] = u
        xs[k + 1] = x
    J = float(sum(TS * (QMAT[0, 0] * xs[k, 0] ** 2 + QMAT[1, 1] * xs[k, 1] ** 2
                        + QMAT[2, 2] * xs[k, 2] ** 2 + QMAT[3, 3] * xs[k, 3] ** 2
                        + RVAL * us[k] ** 2) for k in range(NSTEPS)))
    return dict(J=J, maxu=float(maxu), viol_u=int(viol_u), viol_tube=int(viol_tube),
                emax=emax.tolist(), us=us, xs=xs)


def one_mc(args):
    w_max, tighten, off = args[:3]
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, TS)
    P, K_lqr = dare(Ad, Bd, Qd, Rd)
    tube = build_tube(Ad, Bd, K_lqr, w_max)
    H, T, Sfree, Qbar, Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    x_start = args[3] if len(args) > 3 else None
    r = run_loop(Ad, Bd, Qd, Rd, P, K_lqr, H, T, Sfree, Qbar, tube,
                 w_max, tighten, "mc", off, x_start)
    return (r["J"], r["viol_u"], r["viol_tube"], float(np.sum(r["xs"][:, 2])))


def bench(w_max):
    rows = ["workers,median_s,checksum"]
    tasks = [(w_max, True, 100 * i) for i in range(32)]
    ref = None
    for workers in (1, 2, 4, 8, 12, 16, 20, 24):
        times = []
        chk = None
        for _ in range(3):
            t0 = time.perf_counter()
            if workers == 1:
                res = [one_mc(t) for t in tasks]
            else:
                with Pool(workers) as p:
                    res = p.map(one_mc, tasks)
            times.append(time.perf_counter() - t0)
            chk = "%.10f" % sum(r[3] for r in res)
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
        rows = bench(0.02)
        with open(os.path.join(RES, "speedup_72_python_h2.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        return
    t0 = time.perf_counter()
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, TS)
    P, K_lqr = dare(Ad, Bd, Qd, Rd)
    tube_ref = build_tube(Ad, Bd, K_lqr, 1.0)     # per-unit tube (w_max factor pulled out)
    np.savetxt(os.path.join(RES, "tube_radii_h2.csv"),
               np.column_stack([np.arange(4), tube_ref["radii"]]),
               delimiter=",", header="state,radius_per_unit_w", comments="", fmt="%.12e")
    H, T, Sfree, Qbar, Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    summary = {"section": "sec7_2_tube_mpc layer A (cart-pole)",
               "platform": "python", "N": N, "Ts": TS,
               "ancillary": "ch4 LQR gain (K_lqr)",
               "beta": tube_ref["beta"], "rho_Acl": tube_ref["rho"],
               "kappa_at_wmax": {}, "studies": {}}
    z_sum = 0.0
    for w_max in (0.01, 0.02, 0.05):
        tube = build_tube(Ad, Bd, K_lqr, w_max)
        summary["kappa_at_wmax"][str(w_max)] = tube["kappa"]
        for tighten in (False, True):
            tag = ("w%g_%s" % (w_max, "tight" if tighten else "raw")).replace(".", "p")
            r = run_loop(Ad, Bd, Qd, Rd, P, K_lqr, H, T, Sfree, Qbar, tube,
                         w_max, tighten, "worst")
            summary["studies"][tag + "_worst"] = dict(
                J=r["J"], maxu=r["maxu"], viol_u=r["viol_u"], viol_tube=r["viol_tube"],
                emax=[float(v) for v in r["emax"]])
            with open(os.path.join(RES, f"traj_tube_{tag}_worst_h2.csv"), "w") as f:
                f.write("time,x,dx,phi,dphi,u\n")
                for k in range(NSTEPS):
                    f.write("%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n"
                            % (k * TS, r["xs"][k, 0], r["xs"][k, 1], r["xs"][k, 2],
                               r["xs"][k, 3], r["us"][k]))
            z_sum += r["xs"][-1, 2]
            mc = [one_mc((w_max, tighten, 100 * i)) for i in range(32)]
            summary["studies"][tag + "_mc"] = dict(
                J_mean=float(np.mean([m[0] for m in mc])),
                viol_u_total=int(sum(m[1] for m in mc)),
                viol_tube_total=int(sum(m[2] for m in mc)))
            print(f"w={w_max} tighten={tighten}: worst J={r['J']:.4f} maxu={r['maxu']:.4f} "
                  f"viol_u={r['viol_u']} viol_tube={r['viol_tube']} | "
                  f"mc32: viol_u={summary['studies'][tag + '_mc']['viol_u_total']} "
                  f"viol_tube={summary['studies'][tag + '_mc']['viol_tube_total']}")
    # bound-active study: phi0 = 0.5 (the ch6 riding scenario), w_max = 0.02:
    # the control rides +-10 N, and the tube tightening is exactly what keeps the
    # PLANT control inside the limit while the nominal QP sits on the tightened bound
    tube = build_tube(Ad, Bd, K_lqr, 0.02)
    x5 = (0.0, 0.0, 0.5, 0.0)
    for tighten in (False, True):
        tag = ("phi5_" + ("tight" if tighten else "raw"))
        r = run_loop(Ad, Bd, Qd, Rd, P, K_lqr, H, T, Sfree, Qbar, tube,
                     0.02, tighten, "worst", 0, x5)
        summary["studies"][tag + "_worst"] = dict(
            J=r["J"], maxu=r["maxu"], viol_u=r["viol_u"], viol_tube=r["viol_tube"],
            emax=[float(v) for v in r["emax"]])
        with open(os.path.join(RES, f"traj_tube_{tag}_worst_h2.csv"), "w") as f:
            f.write("time,x,dx,phi,dphi,u\n")
            for k in range(NSTEPS):
                f.write("%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n"
                        % (k * TS, r["xs"][k, 0], r["xs"][k, 1], r["xs"][k, 2],
                           r["xs"][k, 3], r["us"][k]))
        z_sum += r["xs"][-1, 2]
        mc = [one_mc((0.02, tighten, 100 * i, x5)) for i in range(32)]
        summary["studies"][tag + "_mc"] = dict(
            J_mean=float(np.mean([m[0] for m in mc])),
            viol_u_total=int(sum(m[1] for m in mc)),
            viol_tube_total=int(sum(m[2] for m in mc)))
        print(f"phi0=0.5 tighten={tighten}: worst J={r['J']:.4f} maxu={r['maxu']:.4f} "
              f"viol_u={r['viol_u']} viol_tube={r['viol_tube']} | "
              f"mc32: viol_u={summary['studies'][tag + '_mc']['viol_u_total']} "
              f"viol_tube={summary['studies'][tag + '_mc']['viol_tube_total']}")
    summary["z_sum"] = "%.12f" % z_sum
    summary["wall_s"] = time.perf_counter() - t0
    with open(os.path.join(RES, "summary_tube_h2.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("z_sum=%.12f" % z_sum)
    print("done in %.1f s" % summary["wall_s"])


if __name__ == "__main__":
    main()
