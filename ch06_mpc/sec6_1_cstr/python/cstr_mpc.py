# Nonlinear MPC of the two-state CSTR (SPEC ch6 1): receding-horizon single
# shooting, Ts = 0.1 s, N = 10, quadratic tracking cost, box control
# u in [-0.4, 0.4], temperature ceiling T <= 1.35 enforced at the horizon knots.
# Each step solves ONE NLP by scipy SLSQP with a shifted (warm-started) guess;
# the first control is applied for one period, then the state is re-measured.
# Baseline scenario: x0 = (0.9, 1.0) -> equilibrium (0.7, 1.15), 100 steps.
# Second scenario (SPEC 1 amendment): N = 3, Q = diag(500, 1) -- a myopic
# aggressive start-up whose optimal path RIDES the ceiling T = 1.35.
# Plant and prediction share the same nominal model (RK4, 4 substeps/period):
# the closed loop is nominal; the Engee block model replay (chapter 6) provides
# the independent-integration check of the applied control sequence.
import os
import time
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import solve_ivp

# ---------------- model (ch3 sec3_3 / ch5 sec5_2, dimensionless) ----------------
def rhs(x, u):
    c, T = x
    r = 3.0 / 7.0 * c * np.exp(3.0 * (1.0 / 1.15 - 1.0 / T))
    return np.array([1.0 - c - r, 1.0 - T + 0.5 * r + u])

def rk4(x, u, dt, nsub=4):
    h = dt / nsub
    for _ in range(nsub):
        k1 = rhs(x, u)
        k2 = rhs(x + 0.5 * h * k1, u)
        k3 = rhs(x + 0.5 * h * k2, u)
        k4 = rhs(x + h * k3, u)
        x = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return x

# ---------------- constants (SPEC ch6 1, single source of truth) ----------------
TS = 0.1            # control period, s
NSUB = 4            # RK4 substeps per control period
USAT = 0.4          # |u| <= USAT
TMAX = 1.35         # temperature ceiling
XB = np.array([0.7, 1.15])   # target (uncontrolled equilibrium)
T_END = 10.0        # closed-loop length, s
SOLVER_FTOL = 1e-9  # SLSQP optimality tolerance
SOLVER_MAXIT = 100  # per-step iteration budget

def rollout(x0, us, N):
    xs = np.empty((N + 1, 2))
    xs[0] = x0
    for k in range(N):
        xs[k + 1] = rk4(xs[k], us[k], TS, NSUB)
    return xs

def mpc_step(x0, us_guess, N, qw):
    """One receding-horizon NLP: decision variables = N future controls.
    Deterministic multi-start (SPEC ch6 0): the shifted previous solution AND
    the full-heat guess; the lower objective is taken. The myopic problems are
    multi-modal (the ignition ridge separates a docile and an aggressive
    optimum), so a single start is platform-dependent -- multi-start makes the
    closed loop reproducible across solvers."""
    def cost(us):
        xs = rollout(x0, us, N)
        return TS * sum(qw @ (xs[k] - XB) ** 2 + 0.05 * us[k] ** 2 for k in range(N))
    def cons_T(us):
        return TMAX - rollout(x0, us, N)[1:, 1]   # >= 0 at the N knots
    best = None
    for us0 in (np.asarray(us_guess, float), np.full(N, USAT)):
        res = minimize(cost, us0, method="SLSQP",
                       bounds=[(-USAT, USAT)] * N,
                       constraints=[{"type": "ineq", "fun": cons_T}],
                       options={"ftol": SOLVER_FTOL, "maxiter": SOLVER_MAXIT})
        if best is None or res.fun < best.fun:
            best = res
    return best

def run_scenario(tag, N, qw, x0, outdir):
    """tag selects the handoff file names: 'python' -> traj_mpc_python.csv +
    summary_mpc.json; '2_python' -> traj_mpc2_python.csv + summary_mpc2.json."""
    nstep = int(round(T_END / TS))
    xs = np.empty((nstep + 1, 2))
    us_hist = np.empty(nstep)
    iters = np.empty(nstep, dtype=int)
    solve_t = np.empty(nstep)
    status = []
    us = np.zeros(N)
    x = np.array(x0, float)
    xs[0] = x
    for k in range(nstep):
        t0 = time.perf_counter()
        res = mpc_step(x, us, N, qw)
        solve_t[k] = time.perf_counter() - t0
        status.append(str(res.message))
        iters[k] = res.nit
        us = np.r_[res.x[1:], res.x[-1]]          # warm start: shift by one
        us_hist[k] = res.x[0]
        x = rk4(x, us_hist[k], TS, NSUB)          # plant = prediction (nominal)
        xs[k + 1] = x
    j_cl = TS * sum(qw @ (xs[k] - XB) ** 2 + 0.05 * us_hist[k] ** 2
                    for k in range(nstep))
    act_t = int(np.sum(np.abs(xs[:, 1] - TMAX) < 1e-6))
    act_u = int(np.sum(np.abs(np.abs(us_hist) - USAT) < 1e-7))
    stab = float(np.max(np.abs(xs[nstep - 9:] - XB)))
    checksum = float(np.sum(xs) + np.sum(us_hist))
    # independent high-accuracy replay of the applied control (SPEC 6 ethalon)
    def f(t, y):
        u = us_hist[min(int(t / TS), nstep - 1)]
        return rhs(y, u)
    sol = solve_ivp(f, (0.0, T_END), np.array(x0, float), method="DOP853",
                    rtol=1e-10, atol=1e-12, dense_output=True,
                    t_eval=np.arange(0.0, T_END + 1e-9, 0.01))
    s2 = "" if tag == "python" else "2"
    # per-step solve times + solver status (merged by sec6_3_timing)
    with open(os.path.join(outdir, f"step_times_cstr_{tag}.csv"), "w") as f:
        f.write("step,solve_time_s,status\n")
        for k in range(nstep):
            f.write("%d,%.9e,%s\n" % (k + 1, solve_t[k], status[k]))
    with open(os.path.join(outdir, f"replay_continuous{s2}_python.csv"), "w") as f:
        f.write("time,c,T\n")
        for i in range(len(sol.t)):
            f.write("%.12e,%.12e,%.12e\n" % (sol.t[i], sol.y[0, i], sol.y[1, i]))
    # ethalon trajectory on the control grid (state at step START, applied u)
    with open(os.path.join(outdir, f"traj_mpc{s2}_python.csv"), "w") as f:
        f.write("time,c,T,u\n")
        for k in range(nstep):
            f.write("%.12e,%.12e,%.12e,%.12e\n" % (k * TS, xs[k, 0], xs[k, 1], us_hist[k]))
        f.write("%.12e,%.12e,%.12e,%.12e\n" % (T_END, xs[nstep, 0], xs[nstep, 1], us_hist[-1]))
    # summary JSON (written by hand, no external writer dependency)
    with open(os.path.join(outdir, f"summary_mpc{s2}.json"), "w") as f:
        f.write("{\n")
        f.write('  "scenario": "%s", "N": %d, "Ts": %g, "Q": [%g, %g], "R": 0.05,\n'
                % (tag, N, TS, qw[0], qw[1]))
        f.write('  "solver": "scipy SLSQP ftol %g maxiter %d",\n' % (SOLVER_FTOL, SOLVER_MAXIT))
        f.write('  "iters_mean": %.2f, "iters_max": %d,\n' % (iters.mean(), iters.max()))
        f.write('  "iters_warm_first10": [%s],\n' % ", ".join(str(i) for i in iters[:10]))
        f.write('  "J_closed_loop": %.12f,\n' % j_cl)
        f.write('  "T_peak": %.12f,\n' % float(np.max(xs[:, 1])))
        f.write('  "active_T_steps": %d,\n' % act_t)
        f.write('  "active_u_steps": %d,\n' % act_u)
        f.write('  "stability_margin": %.3e, "stable": %s,\n' % (stab, "true" if stab < 1e-3 else "false"))
        f.write('  "solve_median_s": %.6e, "solve_max_s": %.6e,\n'
                % (float(np.median(solve_t[1:])), float(np.max(solve_t[1:]))))
        f.write('  "z_sum": %.12f\n' % checksum)
        f.write("}\n")
    print("%s: N=%d Q=(%g,%g) J=%.12f Tpeak=%.6f activeT=%d activeU=%d iters(m)=%.1f stable=%s"
          % (tag, N, qw[0], qw[1], j_cl, float(np.max(xs[:, 1])), act_t, act_u,
             iters.mean(), stab < 1e-3))
    return xs, us_hist

if __name__ == "__main__":
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(outdir, exist_ok=True)
    run_scenario("python", 10, np.array([1.0, 1.0]), (0.9, 1.0), outdir)      # baseline
    run_scenario("2_python", 3, np.array([500.0, 1.0]), (0.9, 1.0), outdir)   # ceiling-riding
