"""Production-size solves with scipy (hybrid protocol, _work/ch05/SPEC.md 0).

Solves the trapezoidal NLPs with scipy.optimize.minimize (SLSQP, analytic
jacobians from goddard_cstr.py): the CSTR with T <= 1.35 at the PRODUCTION
size N=120, and the Goddard q <= q_max problem (free tf) plus its
unconstrained cross-check at the REDUCED size N=80.

Documented limitation: SLSQP's dense O(n^3) subproblem makes the Goddard
NLP impractical at production N=400 (a free-tf N=400 run was killed after
>45 min without converging; even N=80 needs ~140 iterations / ~46 s), so the
scipy Goddard cross-check is run at N=80 and compared against Ipopt AT THE
SAME N (julia/solve_ipopt.jl 80). The production N=400 solves are Ipopt's
(julia/solve_ipopt.jl). Writes results/scipy_*.csv + summary_scipy.json.

Honest note: SLSQP does not expose Lagrange multipliers, so the multiplier
CSVs (q <= q_max, T <= 1.35) are produced by the Ipopt path only.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import goddard_cstr as G

H_SHOOT = 1.0128369183192143  # ch2 shooting reference h(tf*)
N_GODDARD_SCIPY = 80          # reduced size (see module docstring)


def solve_slsqp(P, name, maxiter=500):
    z0 = P["z0"]()
    cons = [{"type": "eq", "fun": P["gE"], "jac": P["gE_jac"]}]
    if P["mI"]:
        cons.append({"type": "ineq", "fun": P["gI"], "jac": P["gI_jac"]})
    t0 = time.perf_counter()
    r = minimize(P["f_val"], z0, jac=P["f_grad"], constraints=cons,
                 bounds=P.get("bounds"), method="SLSQP",
                 options={"maxiter": maxiter, "ftol": 1e-9})
    dt = time.perf_counter() - t0
    z = r.x
    viol = float(np.abs(P["gE"](z)).max()) if P["mE"] else 0.0
    iviol = max(0.0, float((-P["gI"](z)).max())) if P["mI"] else 0.0
    J = P["f_val"](z)
    msg = r.message.decode() if isinstance(r.message, bytes) else r.message
    print(f"{name}: J={J:.12f} nit={r.nit} ok={bool(r.success)} viol={viol:.2e} "
          f"iviol={iviol:.2e} seconds={dt:.3f} ({msg})")
    return z, J, r.nit, bool(r.success), viol, iviol, dt


def save_goddard(P, z, path):
    N = P["N"]
    nx1 = N + 1
    xs = z[:3 * nx1].reshape(nx1, 3)
    Ts = z[3 * nx1:3 * nx1 + N]
    tf = z[-1]
    tk = np.linspace(0.0, tf, nx1)
    q = 0.155 * xs[:, 1] ** 2 * np.exp(-500.0 * (xs[:, 0] - 1.0))
    rows = [(tk[k], xs[k, 0], xs[k, 1], xs[k, 2], Ts[k] if k < N else Ts[-1], q[k])
            for k in range(nx1)]
    arr = np.array(rows)
    np.savetxt(path, arr, delimiter=",", header="time,h,v,m,T,q",
               comments="", fmt="%.12e")
    return arr


def save_cstr(z, path):
    N = (len(z) - 2) // 3
    dt = G.TF_CSTR / N
    xs = z[:2 * (N + 1)].reshape(N + 1, 2)
    us = z[2 * (N + 1):]
    rows = [(k * dt, xs[k, 0], xs[k, 1], us[k]) for k in range(N)]
    rows.append((G.TF_CSTR, xs[N, 0], xs[N, 1], us[N - 1]))
    arr = np.array(rows)
    np.savetxt(path, arr, delimiter=",", header="time,c,T,u", comments="", fmt="%.12e")
    return arr


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=os.path.join(here, "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.output, exist_ok=True)
    out = {}

    # production size: CSTR N=120 (tf = 4 fixed), T <= 1.35
    Pc = G.build_cstr(120)
    zc, Jc, nitc, okc, violc, iviolc, dtc = solve_slsqp(Pc, "scipy cstr N=120")
    arrc = save_cstr(zc, os.path.join(args.output, "scipy_cstr.csv"))
    out["cstr"] = {
        "N": 120, "J": Jc, "nit": int(nitc), "ok": okc, "viol": violc,
        "iviol": iviolc, "z_sum": float(np.sum(zc)),
        "T_max": float(arrc[:, 2].max()), "seconds": dtc}

    # reduced size (documented): Goddard N=80 with q <= q_max, free tf
    Pg = G.build_goddard(N_GODDARD_SCIPY)
    zg, Jg, nitg, okg, violg, iviog, dtg = solve_slsqp(
        Pg, f"scipy goddard constrained N={N_GODDARD_SCIPY}")
    arrg = save_goddard(Pg, zg, os.path.join(args.output, "scipy_goddard.csv"))
    h_constr = -Jg
    out["goddard_constrained"] = {
        "N": N_GODDARD_SCIPY, "h_tf": h_constr, "tf": zg[-1], "nit": int(nitg),
        "ok": okg, "viol": violg, "iviol": iviog,
        "T_max": float(arrg[:, 4].max()), "q_max": float(arrg[:, 5].max()),
        "z_sum": float(np.sum(zg)), "seconds": dtg}

    # unconstrained Goddard cross-check, same reduced size
    Pu = G.build_goddard(N_GODDARD_SCIPY, qmax=None)
    zu, Ju, nitu, oku, violu, iviolu, dtu = solve_slsqp(
        Pu, f"scipy goddard unconstrained N={N_GODDARD_SCIPY}")
    save_goddard(Pu, zu, os.path.join(args.output, "scipy_goddard_unconstrained.csv"))
    h_unconstr = -Ju
    out["goddard_unconstrained"] = {
        "N": N_GODDARD_SCIPY, "h_tf": h_unconstr, "tf": zu[-1], "nit": int(nitu),
        "ok": oku, "viol": violu, "iviol": iviolu, "z_sum": float(np.sum(zu)),
        "seconds": dtu, "vs_shooting_diff": abs(h_unconstr - H_SHOOT)}
    print(f"vs ch2 shooting h*={H_SHOOT:.16f}: unconstrained N={N_GODDARD_SCIPY} "
          f"diff={abs(h_unconstr - H_SHOOT):.3e} (discretization, O(dt^2)); "
          f"constrained below unconstrained: {h_constr < h_unconstr}")

    with open(os.path.join(args.output, "summary_scipy.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
