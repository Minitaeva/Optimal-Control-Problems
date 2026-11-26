# Constrained linear MPC of the cart-pendulum with the ModelPredictiveControl.jl
# package (v0.6.6, arXiv:2411.09764) -- a PACKAGE-BASED ADDITION to the own
# condensed QP + Goldfarb-Idnani implementation of cartpole_mpc.jl, run on the
# same baseline scenario: x0 = (0, 0, 0.2, 0), N = 20, Ts = 0.01, 500 steps.
# Design model: the SAME upright linearization (M = 1, m = 0.1, l = 0.5) and
# the SAME Taylor-2 ZOH discretization as the own code, wrapped in a LinModel;
# the plant is the nonlinear RK4 of cartpole_mpc.jl (one step per period).
# The model functions/matrices are in ABSOLUTE coordinates with zero operating
# points, so the measured state and the zero setpoint are fed to the package
# directly. Design mapping (own criterion -> package cost):
#   Q = diag(1, 0.1, 10, 0.1) on the states -> Mwt = [1, 0.1, 10, 0.1];
#   R = 1 on the ABSOLUTE u -> Lwt = [1.0] with ru = 0
#       (the package weights input INCREMENTS by Nwt -- set Nwt = 0, the own
#       criterion has no move suppression; the uniform 1/Ts scaling of the
#       own stage weights Qd ~ Ts*Q, Rd = Ts*R does not change the optimum);
#   |u| <= 10 -> hard input bounds through setconstraint!.
# HONEST DIFFERENCE: the package scheme has NO terminal weight. In v0.6.6 the
# Nwt argument weights the input INCREMENTS over the control horizon, not the
# terminal state, and no terminal cost can be attached through the public API;
# the own implementation closes the loop with the DARE solution P as the
# terminal weight (J = 3.850146278, stable). Without it the receding-horizon
# problem is a plain N-stage LQ problem, and on this UNSTABLE plant the
# noterm design diverges -- the own implementation does the same (the ch6
# horizon study: with no terminal weight ANY horizon diverges here). The
# package run below therefore DIVERGES as well (bound |u| = 10 eventually
# active); its J is reported as measured and is NOT comparable to the
# terminal-P ethalon -- the divergence itself demonstrates how much the
# terminal weight matters on this plant.
# The estimator is the package default for a LinModel, a SteadyKalmanFilter
# with the integral action disabled (offset-free action is unnecessary here).
using ModelPredictiveControl, JuMP, Printf
# OSQP is a (non-direct) dependency of ModelPredictiveControl; reach it through
# the package namespace -- ModelPredictiveControl.OSQP.Optimizer
const MPC = ModelPredictiveControl
include(joinpath(@__DIR__, "cartpole_mpc.jl"))   # rhs, rk4, linear_ab, discretize, USAT, QMAT, RVAL (main guarded)

TS_PKG = 0.01                                     # control period, s (baseline setting)
N_PKG = 20                                        # horizon (both prediction and control)
A, B = linear_ab()
Ad, Bd, _Qd, _Rd = discretize(A, B, TS_PKG)      # Taylor-2 ZOH, as in the own code
Bu = reshape(Bd, 4, 1)                           # LinModel wants a matrix of inputs

# LinModel from the discrete matrices: C = I (full state measured), no disturbances
model = LinModel(Ad, Bu, Matrix{Float64}(I, 4, 4), zeros(4, 0), zeros(4, 0), TS_PKG, 1, 4, 4, 0)

estim = SteadyKalmanFilter(model, nint_ym = 0)   # no integral augmentation
mpc = LinMPC(estim;
    Hp = N_PKG, Hc = N_PKG,                      # all N future controls free, as the own code
    Mwt = [1.0, 0.1, 10.0, 0.1],                 # Q = diag(1, 0.1, 10, 0.1)
    Nwt = [0.0],                                 # no move suppression (own criterion)
    Lwt = [1.0],                                 # R = 1 on the absolute u (ru = 0)
    Cwt = Inf,                                   # hard constraints only, as the own code
    ru  = [0.0],
    optim = JuMP.Model(optimizer_with_attributes(
        MPC.OSQP.Optimizer, "verbose" => false, "eps_abs" => 1e-9,
        "eps_rel" => 1e-9, "max_iter" => 200000, "polish" => true)))
setconstraint!(mpc; umin = [-USAT], umax = [USAT])

function run_pkg(phi0, nstep, outdir)
    x = [0.0, 0.0, phi0, 0.0]
    xs = zeros(nstep + 1, 4)
    us_hist = zeros(nstep)
    xs[1, :] .= x
    setstate!(mpc, copy(x))                      # estimator starts at the measured state
    initstate!(mpc, [0.0], copy(x))              # lastu0 = 0, covariance = P0
    for k in 1:nstep
        y = copy(x)                              # full state measurement
        u = moveinput!(mpc, zeros(4))            # ry = upright at the origin
        us_hist[k] = u[1]
        xs[k + 1, :] .= rk4(x, u[1], TS_PKG)     # plant = nonlinear RK4, one step per period
        x = xs[k + 1, :]
        updatestate!(mpc, u, y)                  # estimator update (after the solve)
    end
    j_cl = sum(TS_PKG * (QMAT[1, 1] * xs[k, 1]^2 + QMAT[2, 2] * xs[k, 2]^2
                         + QMAT[3, 3] * xs[k, 3]^2 + QMAT[4, 4] * xs[k, 4]^2
                         + RVAL * us_hist[k]^2) for k in 1:nstep)
    max_u = maximum(abs.(us_hist))
    final = xs[nstep + 1, :]
    open(joinpath(outdir, "traj_mpc_pkg_julia.csv"), "w") do f
        println(f, "time,x,dotx,phi,dotphi,u")
        for k in 1:nstep
            @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                    (k - 1) * TS_PKG, xs[k, 1], xs[k, 2], xs[k, 3], xs[k, 4], us_hist[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                nstep * TS_PKG, final[1], final[2], final[3], final[4], us_hist[nstep])
    end
    open(joinpath(outdir, "summary_mpc_pkg_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"design\": \"ModelPredictiveControl.jl LinMPC, Taylor-2 ZOH Ts = 0.01, Hp = Hc = 20, Mwt = [1, 0.1, 10, 0.1], Lwt = 1, hard |u| <= 10, NO terminal weight\",")
        println(f, "  \"solver\": \"package LinMPC (OSQP eps 1e-9) + SteadyKalmanFilter\",")
        @printf(f, "  \"J_closed_loop\": %.12f,\n", j_cl)
        @printf(f, "  \"max_abs_u\": %.12f,\n", max_u)
        @printf(f, "  \"final_state\": [%.6e, %.6e, %.6e, %.6e],\n", final[1], final[2], final[3], final[4])
        println(f, "  \"note\": \"no terminal weight in the package scheme; the closed loop diverges as in the own noterm horizon study; the own terminal-P design gives J = 3.850146278\"")
        println(f, "}")
    end
    @printf("pkg cartpole: J=%.9f max|u|=%.6f final phi=%.3e | vs own terminal-P impl J=3.850146278\n",
            j_cl, max_u, final[3])
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    run_pkg(0.2, Int(round(5.0 / TS_PKG)), outdir)
end
