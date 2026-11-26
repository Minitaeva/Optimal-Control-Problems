# sec6_4 (SPEC ch6 4): the real-time BUDGET experiment without the threading
# demo -- the cart-pole MPC baseline loop (sec6_2) run cycle-by-cycle with the
# measured per-cycle wall time (solve + plant step) compared against the
# control period Ts. The threading architecture itself is the C# demo; this
# counterpart records what a desktop interpreter does to the same budget.
import os
import sys
import time
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "sec6_2_cartpole", "python"))
import cartpole_mpc as m           # noqa: E402  (module main is guarded)
import numpy as np                 # noqa: E402

def main():
    outdir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(outdir, exist_ok=True)
    N, ts = 20, 0.01
    T_END = 5.0
    nstep = int(round(T_END / ts))
    A, B = m.linear_ab()
    Ad, Bd, Qd, Rd = m.discretize(A, B, ts)
    P, Klqr = m.dare(Ad, Bd, Qd, Rd)
    H, T, Sfree, Qbar, Rbar = m.build_condensed(Ad, Bd, Qd, Rd, P, N)
    C = np.vstack([np.eye(N), -np.eye(N)])
    d = np.full(2 * N, m.USAT)
    x = np.array([0.0, 0.0, 0.2, 0.0])
    cyc = np.empty(nstep)
    overruns = 0
    for k in range(nstep):
        t0 = time.perf_counter()
        g = T.T @ Qbar @ (Sfree @ x)
        u, nact, ok = m.gi_qp(H, g, C, d)
        u1 = min(max(u[0], -m.USAT), m.USAT)
        x = m.rk4(x, u1, ts)
        cyc[k] = time.perf_counter() - t0
        overruns += 1 if cyc[k] > ts else 0
    tail = sorted(cyc[1:])
    n = len(tail)
    med = tail[n // 2] if n % 2 else 0.5 * (tail[n // 2 - 1] + tail[n // 2])
    with open(os.path.join(outdir, "budget_overrun_python.csv"), "w") as f:
        f.write("step,cycle_time_s,overrun\n")
        for k in range(nstep):
            f.write("%d,%.9e,%s\n" % (k + 1, cyc[k], "yes" if cyc[k] > ts else "no"))
    with open(os.path.join(outdir, "rt_budget_python.json"), "w") as f:
        f.write("{\n")
        f.write('  "cycles": %d, "Ts": %g,\n' % (nstep, ts))
        f.write('  "median_cycle_s": %.6e, "p95_cycle_s": %.6e, "max_cycle_s": %.6e,\n'
                % (med, tail[int(0.95 * n)], tail[-1]))
        f.write('  "overruns": %d, "overrun_rate": %.4f\n' % (overruns, overruns / nstep))
        f.write("}\n")
    print("rt budget: median %.3e p95 %.3e max %.3e overruns %d/%d"
          % (med, tail[int(0.95 * n)], tail[-1], overruns, nstep))

if __name__ == "__main__":
    main()
