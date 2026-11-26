"""Production-size swing-up solves with scipy (hybrid protocol, SPEC 0).

Solves the SAME transcriptions as cartpole_swingup.py at production sizes
(trapezoid N=120, Hermite-Simpson N=60) with scipy.optimize.minimize
(SLSQP, analytic jacobians reused from the builders) and writes
results/scipy_<name>.csv + results/summary_scipy.json.
Cross-checked against Ipopt (julia/solve_ipopt.jl) and the own engine (reduced N).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cartpole_swingup as C


def solve_scipy(P, name, maxiter=500):
    x0 = P["z0"]()
    cons = []
    if P["mE"]:
        cons.append({"type": "eq", "fun": P["gE"], "jac": P["gE_jac"]})
    if P["mI"]:
        cons.append({"type": "ineq", "fun": P["gI"], "jac": P["gI_jac"]})
    t0 = time.perf_counter()
    r = minimize(P["f_val"], x0, jac=P["f_grad"], constraints=cons,
                 method="SLSQP", options={"maxiter": maxiter, "ftol": 1e-9})
    dt = time.perf_counter() - t0
    z = r.x
    viol = float(np.abs(P["gE"](z)).max()) if P["mE"] else 0.0
    iviol = 0.0
    if P["mI"]:
        iviol = max(0.0, float((-P["gI"](z)).max()))
    J = P["f_val"](z)
    print(f"{name}: J={J:.12f} nit={r.nit} ok={bool(r.success)} viol={viol:.2e} "
          f"iviol={iviol:.2e} seconds={dt:.3f} ({r.message.decode() if isinstance(r.message, bytes) else r.message})")
    return z, J, r.nit, bool(r.success), viol, iviol, dt


def save_traj(P, z, path):
    dt = C.TF / P["N"]
    if P["kind"] == "trapezoid":
        N = P["N"]
        xs = z[:4 * (N + 1)].reshape(N + 1, 4)
        us = z[4 * (N + 1):]
        rows = [(k * dt, *xs[k], us[k]) for k in range(N)]
        rows.append((C.TF, *xs[N], us[N - 1]))
    elif P["kind"] == "hs":
        N = P["N"]
        nx1 = N + 1
        xs = z[:4 * nx1].reshape(nx1, 4)
        us = z[8 * N + 4:]
        rows = [(k * dt, *xs[k], us[2 * k]) for k in range(N)]
        rows.append((C.TF, *xs[N], us[2 * N]))
    else:
        nsub = 240
        nu = P["N"]
        t = (np.arange(nsub) + 0.5) * C.TF / nsub
        kn = t / C.TF * (nu - 1)
        k0 = np.clip(np.floor(kn).astype(int), 0, nu - 2)
        w = kn - k0
        uc = z[k0] * (1 - w) + z[k0 + 1] * w
        x = C.X0.copy()
        rows = [(0.0, *C.X0, 0.0)]
        h = C.TF / nsub
        for k in range(nsub):
            x = C.rk4(x, uc[k], h)
            rows.append(((k + 1) * h, *x, uc[k]))
    arr = np.array(rows)
    np.savetxt(path, arr, delimiter=",", header="time,x,dotx,phi,dotphi,u",
               comments="", fmt="%.12e")
    return arr


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}
    for name, P in [("trapezoid", C.build_trapezoid(120)),
                    ("hermite_simpson", C.build_hs(60)),
                    ("shooting", C.build_shooting(24, 240))]:
        z, J, nit, ok, viol, iviol, dt = solve_scipy(P, name)
        arr = save_traj(P, z, os.path.join(args.output, f"scipy_{name}.csv"))
        out[name] = {"J": J, "nit": int(nit), "ok": ok, "viol": viol, "iviol": iviol,
                     "z_sum": float(np.sum(z)),
                     "phi_max_deg": float(np.degrees(np.abs(arr[:, 3]).max())),
                     "seconds": dt}
    with open(os.path.join(args.output, "summary_scipy.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
