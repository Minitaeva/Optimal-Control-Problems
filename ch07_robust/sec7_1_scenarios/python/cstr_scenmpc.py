# Scenario MPC of the CSTR (ch7 sec7.1, Layer B).
#
# The ch6 NMPC loop (N = 10, Ts = 0.1 s, single-shooting horizon rollouts, warm start,
# deterministic two-start protocol) is made ROBUST: every step solves the epigraph of the
# worst case over a REDUCED scenario set K_s = 8 (the first 8 Halton points, nominal
# included), with the same ceiling constraints enforced for every scenario of the set.
# The closed loop runs 100 steps from (0.9, 1.0) on three evaluation plants (nominal,
# hot corner, cold corner) for both controllers (nominal K=1 and scenario K_s=8); each
# controller is scored on the plant it does not know.
#
# Outputs (results/): traj_smpc_<tag>.csv, summary_scenmpc.json.
import json
import os
import time

import numpy as np
from scipy.optimize import minimize

TS = 0.1
NSUB = 4
N = 10
USAT = 0.4
TMAX = 1.35
XB = (0.7, 1.15)
QW = (1.0, 1.0)
RW = 0.05
K_S = 8
X0 = (0.9, 1.0)
STEPS = 100

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")


def rhs(x, u, k0, dH):
    c, T = x
    r = k0 * c * np.exp(dH * (1.0 / 1.15 - 1.0 / T))
    return np.array([1.0 - c - r, 1.0 - T + 0.5 * r + u])


def rollout(u, x0, k0, dH):
    x = np.array(x0, float)
    h = TS / NSUB
    st = np.empty((N + 1, 2))
    st[0] = x
    for j in range(N):
        for _ in range(NSUB):
            k1 = rhs(x, u[j], k0, dH)
            k2 = rhs(x + 0.5 * h * k1, u[j], k0, dH)
            k3 = rhs(x + 0.5 * h * k2, u[j], k0, dH)
            k4 = rhs(x + h * k3, u[j], k0, dH)
            x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        st[j + 1] = x
    return st


def step_cost(st, u):
    return TS * sum(QW[0] * (st[j, 0] - XB[0]) ** 2 + QW[1] * (st[j, 1] - XB[1]) ** 2
                    + RW * u[j] ** 2 for j in range(N))


def solve_step(x0, scen, u_warm):
    """Epigraph over scen (rows (k0, dH)); two-start protocol; returns (u, t, iters, ok)."""
    def obj(z):
        return z[-1]

    def con(z):
        u, t = z[:-1], z[-1]
        out = np.empty(len(scen) + len(scen) * N)
        for k, (k0, dH) in enumerate(scen):
            st = rollout(u, x0, k0, dH)
            out[k] = t - step_cost(st, u)
            out[len(scen) + k * N:len(scen) + (k + 1) * N] = TMAX - st[1:N + 1, 1]
        return out

    bounds = [(-USAT, USAT)] * N + [(0.0, 2.0)]
    best = None
    it_sum = 0
    for guess in (np.r_[u_warm, 0.05], np.r_[np.full(N, USAT), 0.05]):
        r = minimize(obj, guess, method="SLSQP", bounds=bounds,
                     constraints=[{"type": "ineq", "fun": con}],
                     options={"maxiter": 100, "ftol": 1e-9})
        it_sum += r.nit
        if r.success and (best is None or r.x[-1] < best.x[-1]):
            best = r
    return best.x[:-1].copy(), best.x[-1], it_sum, best.success


def run_loop(scen_ctrl, plant, u_warm0):
    x = np.array(X0, float)
    traj = np.empty((STEPS + 1, 2))
    us = np.empty(STEPS)
    u_warm = u_warm0.copy()
    J = 0.0
    viol = 0
    Tpk = 0.0
    iters = []
    t_solve = 0.0
    traj[0] = x
    for k in range(STEPS):
        t0 = time.perf_counter()
        u, t, it, ok = solve_step(x, scen_ctrl, u_warm)
        t_solve += time.perf_counter() - t0
        iters.append(it)
        st = rollout(np.array([u[0]]), x, *plant, 1) if False else None
        # plant step under the applied first control
        stn = np.empty((2, 2))
        stn[0] = x
        xx = x.copy()
        h = TS / NSUB
        for _ in range(NSUB):
            k1 = rhs(xx, u[0], *plant)
            k2 = rhs(xx + 0.5 * h * k1, u[0], *plant)
            k3 = rhs(xx + 0.5 * h * k2, u[0], *plant)
            k4 = rhs(xx + h * k3, u[0], *plant)
            xx = xx + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        stn[1] = xx
        # stage cost of the APPLIED step on the true plant (ch6 convention)
        J += TS * (QW[0] * (x[0] - XB[0]) ** 2 + QW[1] * (x[1] - XB[1]) ** 2 + RW * u[0] ** 2)
        Tpk = max(Tpk, xx[1])
        if xx[1] > TMAX + 1e-9:
            viol += 1
        u_warm = np.r_[u[1:], u[-1]]
        x = xx
        traj[k + 1] = x
        us[k] = u[0]
    return dict(traj=traj, us=us, J=float(J), T_peak=float(Tpk), violations=int(viol),
                iters_mean=float(np.mean(iters)), solve_total_s=t_solve)


def main():
    S = np.loadtxt(os.path.join(RES, "scenarios_32.csv"), delimiter=",", skiprows=1)
    S8 = S[:K_S].copy()
    nominal = np.array([3.0 / 7.0, 3.0])
    plants = {"nominal": nominal, "hot": (0.50, 3.20), "cold": (0.35, 2.80)}
    summary = {"section": "sec7_1_scenarios layer B (scenario MPC)",
               "platform": "python", "N": N, "Ts": TS, "K_s": K_S,
               "solver": "scipy SLSQP ftol 1e-9 maxiter 100, two-start",
               "loops": {}}
    t0 = time.perf_counter()
    for tag, plant in plants.items():
        r_nom = run_loop(np.array([nominal]), np.array(plant), np.zeros(N))
        r_smpc = run_loop(S8, np.array(plant), np.zeros(N))
        summary["loops"][tag] = {
            "nominal": {kk: vv for kk, vv in r_nom.items() if kk not in ("traj", "us")},
            "scenario": {kk: vv for kk, vv in r_smpc.items() if kk not in ("traj", "us")},
        }
        for name, r in (("nmpc", r_nom), ("smpc", r_smpc)):
            with open(os.path.join(RES, f"traj_smpc_{tag}_{name}.csv"), "w") as f:
                f.write("time,c,T,u\n")
                for k in range(STEPS):
                    f.write("%.12e,%.12e,%.12e,%.12e\n"
                            % (k * TS, r["traj"][k, 0], r["traj"][k, 1], r["us"][k]))
        print(f"{tag}: nominal J={r_nom['J']:.5f} Tmax={r_nom['T_peak']:.4f} | "
              f"scenario J={r_smpc['J']:.5f} Tmax={r_smpc['T_peak']:.4f}")
    summary["wall_s"] = time.perf_counter() - t0
    z_sum = 0.0
    for tag in plants:
        d = np.loadtxt(os.path.join(RES, f"traj_smpc_{tag}_smpc.csv"), delimiter=",",
                       skiprows=1)
        z_sum += d[-1, 1]
    summary["z_sum"] = "%.12f" % z_sum
    with open(os.path.join(RES, "summary_scenmpc.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("z_sum=%.12f wall %.0f s" % (z_sum, summary["wall_s"]))


if __name__ == "__main__":
    main()
