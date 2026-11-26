# Nonlinear MPC of the two-state CSTR with the ModelPredictiveControl.jl package
# (v0.6.6, arXiv:2411.09764) -- a PACKAGE-BASED ADDITION to the own JuMP+Ipopt
# implementation of cstr_mpc.jl, run on the same baseline scenario
# x0 = (0.9, 1.0) -> (0.7, 1.15), N = 10, Ts = 0.1, 100 steps.
# The prediction model is a NonLinModel whose state update is the SAME RK4
# discretization with 4 substeps per control period as the own implementation,
# so plant and prediction share one nominal model and the closed loop is
# nominal. The model functions are written in ABSOLUTE coordinates with zero
# operating points (uop = yop = 0): the package predicts in deviation
# variables around uop/yop, so with zero ops the absolute state, measurement
# and setpoints can be fed to the estimator and to moveinput! directly.
# Design mapping (own criterion -> package cost):
#   Q = I on (c - 0.7, T - 1.15)  ->  Mwt = [1, 1]  (stage weights, ry = target);
#   R = 0.05 on the ABSOLUTE u    ->  Lwt = [0.05] with ru = 0
#       (the package weights input INCREMENTS by Nwt -- set Nwt = 0, the own
#       criterion has no move suppression);
#   no terminal weight            ->  the package default has none either.
# Two honest differences of the package scheme are kept and reported:
#   (i) the stage weights land on the predictions y(k+1)..y(k+Hp), while the
#   own horizon penalizes the states at the period STARTS x(k)..x(k+N-1);
#   (ii) the temperature ceiling T <= 1.35 is a predicted-OUTPUT constraint
#   yhat_max applied at ALL Hp prediction knots through setconstraint! (with
#   Cwt = Inf the constraints are hard, as in the own implementation). The
#   package evaluates the nonlinear output constraints through ForwardDiff,
#   where an infinite bound produces NaN partials (Y - Inf), so the
#   non-binding components carry generous FINITE stand-ins for +/-Inf
#   (c in [0, 1.5], T >= 0.5) instead of literal infinities.
# The estimator is the package default for a NonLinModel, an
# UnscentedKalmanFilter with the integral action disabled (plant = model
# nominally, so offset-free action is unnecessary); the default alpha = 1e-3
# makes the covariance update lose positive definiteness on this noise-free
# loop, so the conventional alpha = 1 is used.
# The package solves ONE NLP per step (no two-start protocol of SPEC ch6 0);
# with the Ipopt budget shared with the own code (tol 1e-8, max_iter 100) the
# 100 steps end 75x LOCALLY_SOLVED, 21x ALMOST_LOCALLY_SOLVED, 4x
# ITERATION_LIMIT -- yet the tracking remains within 7e-3 of the ethalon.
using ModelPredictiveControl, JuMP, Ipopt, Printf
include(joinpath(@__DIR__, "cstr_mpc.jl"))   # rhs, rk4, TS, NSUB, USAT, TMAX, XB, T_END (main guarded)

# prediction model: discrete f = RK4 with NSUB substeps (as in cstr_mpc.jl),
# full state measured -> h = identity; absolute coordinates, zero ops
f_cstr(x, u, _) = rk4(x, u[1], TS, NSUB)     # package passes u as a 1-vector; rhs wants a scalar
h_cstr(x, _)   = [x[1], x[2]]
model = NonLinModel(f_cstr, h_cstr, TS, 1, 2, 2)

estim = UnscentedKalmanFilter(model, nint_ym = 0, α = 1.0)   # no integral augmentation
mpc = NonLinMPC(estim;
    Hp = 10, Hc = 10,                        # N = 10 free controls, as the own code
    Mwt = [1.0, 1.0],                        # Q = I on (c - 0.7, T - 1.15)
    Nwt = [0.0],                             # no move suppression (own criterion)
    Lwt = [0.05],                            # R = 0.05 on the absolute u (ru = 0)
    Cwt = Inf,                               # hard constraints only, as the own code
    ru  = [0.0],
    optim = JuMP.Model(optimizer_with_attributes(
        Ipopt.Optimizer, "sb" => "yes", "print_level" => 0,
        "tol" => 1e-8, "max_iter" => 100)))
# generous finite stand-ins for +/-Inf on the non-binding c-component (see above)
setconstraint!(mpc; umin = [-USAT], umax = [USAT], ŷmin = [0.0, 0.5], ŷmax = [1.5, TMAX])

function run_pkg(x0, nstep, outdir)
    x = Float64.(collect(x0))
    xs = zeros(nstep + 1, 2)
    us_hist = zeros(nstep)
    xs[1, :] .= x
    setstate!(mpc, copy(x))                  # estimator starts at the measured state
    initstate!(mpc, [0.0], copy(x))          # lastu0 = 0, covariance = P0
    for k in 1:nstep
        y = copy(x)                          # full state measurement
        u = moveinput!(mpc, XB)              # ry = (0.7, 1.15), the target
        us_hist[k] = u[1]
        xs[k + 1, :] .= rk4(x, u[1], TS, NSUB)  # plant = prediction (nominal)
        x = xs[k + 1, :]
        updatestate!(mpc, u, y)              # estimator update (after the solve)
    end
    j_cl = TS * sum((xs[k, 1] - XB[1])^2 + (xs[k, 2] - XB[2])^2
                    + 0.05 * us_hist[k]^2 for k in 1:nstep)
    t_peak = maximum(xs[:, 2])
    max_u = maximum(abs.(us_hist))
    # comparison with the own Python ethalon at the control-period nodes
    ref = joinpath(outdir, "traj_mpc_python.csv")
    dc = dtmax = 0.0
    if isfile(ref)
        lines = collect(eachline(ref))[2:end]           # skip the header
        rows = [parse.(Float64, split(strip(l), ',')) for l in lines]
        dc   = maximum(abs(rows[k][2] - xs[k, 1]) for k in 1:min(length(rows), size(xs, 1)))
        dtmax = maximum(abs(rows[k][3] - xs[k, 2]) for k in 1:min(length(rows), size(xs, 1)))
    end
    open(joinpath(outdir, "traj_mpc_pkg_julia.csv"), "w") do f
        println(f, "time,c,T,u")
        for k in 1:nstep
            @printf(f, "%.12e,%.12e,%.12e,%.12e\n", (k - 1) * TS, xs[k, 1], xs[k, 2], us_hist[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e\n", T_END, xs[nstep + 1, 1], xs[nstep + 1, 2], us_hist[nstep])
    end
    open(joinpath(outdir, "summary_mpc_pkg_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"design\": \"ModelPredictiveControl.jl NonLinMPC, RK4 4 substeps, Hp = Hc = 10, Mwt = [1, 1], Lwt = 0.05, hard umin/umax and yhat_max = 1.35\",")
        println(f, "  \"solver\": \"package NonLinMPC (Ipopt tol 1e-8) + UnscentedKalmanFilter\",")
        @printf(f, "  \"J_closed_loop\": %.12f,\n", j_cl)
        @printf(f, "  \"T_peak\": %.12f,\n", t_peak)
        @printf(f, "  \"max_abs_u\": %.12f,\n", max_u)
        @printf(f, "  \"max_dc_vs_python\": %.3e,\n", dc)
        @printf(f, "  \"max_dT_vs_python\": %.3e\n", dtmax)
        println(f, "}")
    end
    @printf("pkg CSTR: J=%.12f Tpeak=%.6f max|u|=%.6f | vs own impl J=0.023952686255 Tpeak=1.162380 | max|dc|=%.3e max|dT|=%.3e\n",
            j_cl, t_peak, max_u, dc, dtmax)
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    run_pkg((0.9, 1.0), Int(round(T_END / TS)), outdir)
end
