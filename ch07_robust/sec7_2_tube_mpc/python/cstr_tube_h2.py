# Tube layer for the CSTR (ch7 sec7.2, Layer B).
#
# The nominal control program is the ch6 sec6.1 baseline NMPC trajectory (replayed, not
# re-solved: the tube layer studies the feedback around a recorded nominal, which is the
# standard offline/online split of tube MPC). The plant runs in closed loop with
#     u = u_nom(t_k) + K_k (x - x_nom(t_k)),
# where K_k is a time-varying ancillary gain: the plant linearized along the nominal
# trajectory at each period start (frozen gain schedule, computed once), Taylor-2 ZOH
# discretized, LQR per segment. NO RPI CLAIM is made: the tube here is EMPIRICAL - the
# Monte Carlo envelopes are compared with the linearized error prediction.
#
# Uncertainty: (i) additive bounded T-disturbance |w_T| <= w_max, grid {0.005, 0.01, 0.02};
# (ii) parameter error (k0, dH) drawn from the sec7.1 box (32 CRN Halton scenarios).
# Outputs: traj_ctube_<tag>.csv, summary_ctube.json, speedup_72b_python.csv (--bench).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

TS = 0.1
NSUB = 4
NSTEPS = 100
X0 = (0.9, 1.0)
XB = (0.7, 1.15)
QLQR = (10.0, 1.0)
RLQR = 1.0

HERE = os.path.dirname(os.path.abspath(__file__))
CH6 = os.path.join(HERE, "..", "..", "..", "ch06_mpc", "sec6_1_cstr", "results")
RES = os.path.join(HERE, "..", "results")


def rhs(x, u, k0, dH):
    c, T = x
    r = k0 * c * np.exp(dH * (1.0 / 1.15 - 1.0 / T))
    return np.array([1.0 - c - r, 1.0 - T + 0.5 * r + u])


def jacobian(x, u, k0, dH):
    c, T = x
    e = np.exp(dH * (1.0 / 1.15 - 1.0 / T))
    r = k0 * c * e
    dr_dc = k0 * e
    dr_dT = k0 * c * e * dH / (T * T)
    return np.array([[dr_dc * -1.0 + -1.0, 0.0],
                     [0.5 * dr_dc, -0.5 * dr_dT - 1.0]])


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


def dare_small(Ad, Bd, Qd, Rd):
    P = np.zeros((2, 2))
    for _ in range(30000):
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
    return K


def gain_schedule(u_nom, plant):
    """Time-varying ancillary gains along the recorded nominal program."""
    x = np.array(X0, float)
    Ks = np.empty((NSTEPS, 2))
    xs = np.empty((NSTEPS + 1, 2))
    xs[0] = x
    h = TS / NSUB
    for k in range(NSTEPS):
        A = jacobian(x, u_nom[k], *plant)
        # control enters only the T equation: B = (0, 1)
        B = np.array([0.0, 1.0])
        Ad = np.eye(2) + TS * A + 0.5 * TS * TS * (A @ A)
        Bd = TS * B + 0.5 * TS * TS * (A @ B)
        Qd = TS * np.diag(QLQR) + 0.5 * TS * TS * (A.T @ np.diag(QLQR)
                                                   + np.diag(QLQR) @ A)
        Rd = TS * RLQR
        Ks[k] = dare_small(Ad, Bd, Qd, Rd)
        for _ in range(NSUB):
            k1 = rhs(x, u_nom[k], *plant)
            k2 = rhs(x + 0.5 * h * k1, u_nom[k], *plant)
            k3 = rhs(x + 0.5 * h * k2, u_nom[k], *plant)
            k4 = rhs(x + h * k3, u_nom[k], *plant)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        xs[k + 1] = x
    return Ks, xs


def run_loop(Ks, x_nom, u_nom, plant, w_max, wseq, k0, dH, feedforward=True):
    x = np.array(X0, float)
    us = np.empty(NSTEPS)
    xs = np.empty((NSTEPS + 1, 2))
    xs[0] = x
    viol = 0
    Tpk = 0.0
    h = TS / NSUB
    for k in range(NSTEPS):
        u = u_nom[k] + (Ks[k] @ (x - x_nom[k]) if feedforward else 0.0)
        u = min(max(u, -0.4), 0.4)
        for i in range(NSUB):
            k1 = rhs(x, u, k0, dH)
            k2 = rhs(x + 0.5 * h * k1, u, k0, dH)
            k3 = rhs(x + 0.5 * h * k2, u, k0, dH)
            k4 = rhs(x + h * k3, u, k0, dH)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if i == NSUB - 1:
                pass
            x[1] += wseq[k] / NSUB     # distributed T-disturbance over the period
        us[k] = u
        xs[k + 1] = x
        Tpk = max(Tpk, x[1])
        if x[1] > 1.35 + 1e-9:
            viol += 1
    return dict(xs=xs, us=us, T_peak=float(Tpk), violations=int(viol),
                final=float(x[1]))


def one_mc(args):
    w_max, feedforward, off = args
    u_nom = np.loadtxt(os.path.join(CH6, "traj_mpc_python.csv"), delimiter=",",
                       skiprows=1)[:NSTEPS, 3]
    h2 = halton1(NSTEPS, 2)
    wseq = w_max * (2.0 * np.roll(h2, -off) - 1.0)
    S = np.loadtxt(os.path.join(RES, "..", "..", "sec7_1_scenarios", "results",
                                "scenarios_32.csv"), delimiter=",", skiprows=1)
    idx = (off * 7 + 3) % 32
    k0, dH = S[idx]
    Ks, x_nom = gain_schedule(u_nom, (3.0 / 7.0, 3.0))
    r = run_loop(Ks, x_nom, u_nom, (k0, dH), w_max, wseq, k0, dH, feedforward)
    return (r["T_peak"], r["violations"], r["final"])


def bench(w_max):
    rows = ["workers,median_s,checksum"]
    tasks = [(w_max, True, i) for i in range(32)]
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
            chk = "%.10f" % sum(r[2] for r in res)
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
        rows = bench(0.01)
        with open(os.path.join(RES, "speedup_72b_python_h2.csv"), "w") as f:
            f.write("\n".join(rows) + "\n")
        return
    t0 = time.perf_counter()
    u_nom = np.loadtxt(os.path.join(CH6, "traj_mpc_python.csv"), delimiter=",",
                       skiprows=1)[:NSTEPS, 3]
    Ks, x_nom = gain_schedule(u_nom, (3.0 / 7.0, 3.0))
    summary = {"section": "sec7_2_tube_mpc layer B (CSTR)",
               "platform": "python", "ancillary": "per-step linearization LQR",
               "studies": {}}
    for w_max in (0.005, 0.01, 0.02):
        for ff in (True, False):
            tag = ("w%g_%s" % (w_max, "fb" if ff else "open")).replace(".", "p")
            h2 = halton1(NSTEPS, 2)
            wseq = w_max * (2.0 * h2 - 1.0)
            r = run_loop(Ks, x_nom, u_nom, (3.0 / 7.0, 3.0), w_max, wseq,
                         3.0 / 7.0, 3.0, ff)
            summary["studies"][tag] = dict(T_peak=r["T_peak"], violations=r["violations"],
                                           T_final=r["final"])
            with open(os.path.join(RES, f"traj_ctube_{tag}_h2.csv"), "w") as f:
                f.write("time,c,T,u\n")
                for k in range(NSTEPS):
                    f.write("%.12e,%.12e,%.12e,%.12e\n"
                            % (k * TS, r["xs"][k, 0], r["xs"][k, 1], r["us"][k]))
            # parameter-error MC (32 CRN scenarios)
            mc = [one_mc((w_max, ff, i)) for i in range(32)]
            summary["studies"][tag + "_mc"] = dict(
                T_peak_max=float(max(m[0] for m in mc)),
                violations_total=int(sum(m[1] for m in mc)),
                T_final_mean=float(np.mean([m[2] for m in mc])))
            print(f"w={w_max} fb={ff}: Tpk={r['T_peak']:.4f} viol={r['violations']} | "
                  f"mc32: Tpk_max={summary['studies'][tag + '_mc']['T_peak_max']:.4f} "
                  f"viol={summary['studies'][tag + '_mc']['violations_total']}")
    z_sum = sum(summary["studies"][t]["T_final"] for t in summary["studies"]
                if not t.endswith("_mc"))
    summary["z_sum"] = "%.12f" % z_sum
    summary["wall_s"] = time.perf_counter() - t0
    with open(os.path.join(RES, "summary_ctube_h2.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("z_sum=%.12f done in %.1f s" % (z_sum, summary["wall_s"]))


if __name__ == "__main__":
    main()
