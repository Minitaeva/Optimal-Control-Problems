# Production-size solves with JuMP + Ipopt (hybrid protocol, _work/ch05/SPEC.md 0).
# Goddard ascent WITH the dynamic-pressure state constraint (trapezoid N=400,
# free tf) and the CSTR maneuver (0.9,1.0) -> (0.63,1.20) with T <= 1.35 ACTIVE
# (trapezoid N=120, tf = 4 s; reformulation history in python/goddard_cstr.py -
# the interim targets were drift-trivial or LOCALLY_INFEASIBLE, and from the
# equilibrium start (0.7,1.15) the T <= 1.35 ceiling can never bind),
# both models EXACTLY as ch2 sec2_3 / ch3 sec3_3. An unconstrained Goddard run
# is included as the cross-check against the ch2 shooting reference.
# Reduced mode: julia solve_ipopt.jl 30 solves both NLPs at N = 30 for the
# own-engine comparison (sec5_2 protocol, same reduced size as the own IPM).
using JuMP, Ipopt, Printf, DelimitedFiles
const MOI = JuMP.MOI

# q_max = 0.95 * max_t q along the ch2 shooting trajectory, computed ONCE from
# Repository/ch02_indirect/sec2_3_goddard/python/trajectory.csv (columns h, v):
# max_t q = 3.73461370691811e-4 -> q_max = 3.5478830215722045e-4 (ACTIVE by design).
const QMAX = 3.5478830215722045e-4
const C0 = 0.9; const T0S = 1.0; const CF = 0.63; const TFS = 1.20
const TF_CSTR = 4.0; const TMAX = 1.35; const USAT = 0.4
const H_SHOOT = 1.0128369183192143   # ch2 shooting reference h(tf*)

function goddard_rhs(x, T)
    h, v, m = x
    D = 310.0*v^2*exp(-500.0*(h-1.0))
    [v, (T-D)/m - 1.0/h^2, -T/0.5]
end
function cstr_rhs(x, u)
    c, T = x
    r = (3.0/7.0)*c*exp(3.0*(1.0/1.15 - 1.0/T))
    [1.0-c-r, 1.0-T+0.5*r+u]
end

function lininterp(t, y, tq)
    out = zeros(length(tq))
    for (j, tv) in enumerate(tq)
        if tv <= t[1]; out[j] = y[1]; continue; end
        if tv >= t[end]; out[j] = y[end]; continue; end
        k = 1
        while t[k+1] < tv; k += 1; end
        w = (tv - t[k])/(t[k+1]-t[k])
        out[j] = y[k] + w*(y[k+1]-y[k])
    end
    out
end

# initial guess for Goddard from the ch2 shooting trajectory (interp onto knots)
function goddard_guess(N)
    here = dirname(@__DIR__)
    csv = joinpath(here, "..", "..", "ch02_indirect", "sec2_3_goddard",
                   "python", "trajectory.csv")
    d = readdlm(csv, ',', Float64; header=true)[1]
    tf0 = d[end, 1]
    tk = collect(range(0.0, tf0, length=N+1))
    gxs = hcat(lininterp(d[:, 1], d[:, 2], tk), lininterp(d[:, 1], d[:, 3], tk),
               lininterp(d[:, 1], d[:, 4], tk), lininterp(d[:, 1], d[:, 5], tk))
    gxs, tf0
end

function base_model()
    m = Model(Ipopt.Optimizer)
    set_optimizer_attribute(m, "print_level", 0)
    set_optimizer_attribute(m, "tol", 1e-8)
    set_optimizer_attribute(m, "constr_viol_tol", 1e-8)
    set_optimizer_attribute(m, "max_iter", 3000)
    m
end

# ---- Goddard, trapezoid N, free tf, q <= qmax (qmax = nothing -> unconstrained)
function solve_goddard(N; qmax=QMAX)
    gxs, tf0 = goddard_guess(N)
    m = base_model()
    # explicit tf bounds: free tf in a max-radius ascent is bounded in fact, but the
    # time-reversed-trajectory pathology (sec5_1 lesson) needs the box to keep the
    # NLP provably bounded: 0.01 <= tf <= 5.
    @variable(m, 0.01 <= tf <= 5.0, start = tf0)
    @variable(m, x[1:N+1, 1:3])
    @variable(m, 0 <= T[1:N] <= 3.5)
    for k in 1:N+1, i in 1:3; set_start_value(x[k, i], gxs[k, i]); end
    for k in 1:N; set_start_value(T[k], gxs[k, 4]); end
    dt = tf / N
    @objective(m, Max, x[N+1, 1])
    for k in 1:N   # trapezoid defects, scaled by 1/dt (dt = tf/N is a variable)
        @NLconstraint(m, [i=1:3], (x[k+1, i]-x[k, i])/dt ==
            0.5*(goddard_rhs(x[k, :], T[k])[i] + goddard_rhs(x[k+1, :], T[k])[i]))
    end
    @constraint(m, x[1, 1] == 1.0)
    @constraint(m, x[1, 2] == 0.0)
    @constraint(m, x[1, 3] == 1.0)
    @constraint(m, x[N+1, 3] == 0.6)
    qc = nothing
    if qmax !== nothing   # dynamic-pressure path constraint q(h, v) <= q_max
        qc = @NLconstraint(m, [k=1:N+1],
            0.155*x[k, 2]^2*exp(-500.0*(x[k, 1]-1.0)) <= qmax)
    end
    t0 = time(); optimize!(m); secs = time() - t0
    ok = termination_status(m) == MOI.LOCALLY_SOLVED
    xs = [value(x[k, i]) for k in 1:N+1, i in 1:3]
    Ts = [value(T[k]) for k in 1:N]
    tfv = value(tf)
    qd = qc === nothing ? Float64[] : [dual(qc[k]) for k in 1:N+1]
    (h=xs[N+1, 1], tf=tfv, ok=ok, iters=MOI.get(m, MOI.BarrierIterations()),
     seconds=secs, xs=xs, Ts=Ts, qduals=qd, term=termination_status(m))
end

# ---- CSTR, trapezoid N, tf = 4 fixed, T <= 1.35 -------------------------------
function solve_cstr(N)
    dt = TF_CSTR / N
    m = base_model()
    @variable(m, x[1:N+1, 1:2])
    @variable(m, -USAT <= u[1:N] <= USAT)
    for k in 1:N+1   # linear-interpolation start guess, u = 0
        set_start_value(x[k, 1], C0 + (CF - C0)*(k-1)/N)
        set_start_value(x[k, 2], T0S + (TFS - T0S)*(k-1)/N)
    end
    @objective(m, Min, 0.05*dt*sum(u[k]^2 for k in 1:N))
    for k in 1:N
        @NLconstraint(m, [i=1:2], x[k+1, i]-x[k, i] ==
            dt/2*(cstr_rhs(x[k, :], u[k])[i] + cstr_rhs(x[k+1, :], u[k])[i]))
    end
    @constraint(m, x[1, 1] == C0); @constraint(m, x[1, 2] == T0S)
    @constraint(m, x[N+1, 1] == CF); @constraint(m, x[N+1, 2] == TFS)
    tc = @constraint(m, [k=1:N+1], x[k, 2] <= TMAX)   # state constraint T <= 1.35
    t0 = time(); optimize!(m); secs = time() - t0
    ok = termination_status(m) == MOI.LOCALLY_SOLVED
    xs = [value(x[k, i]) for k in 1:N+1, i in 1:2]
    us = [value(u[k]) for k in 1:N]
    J = objective_value(m)
    # same sign convention as the Goddard multipliers: nu = -dual >= 0 when active
    td = [-dual(tc[k]) for k in 1:N+1]
    (J=J, ok=ok, iters=MOI.get(m, MOI.BarrierIterations()), seconds=secs,
     xs=xs, us=us, Tduals=td, term=termination_status(m))
end

function results_dir()
    out = joinpath(dirname(@__DIR__), "results"); mkpath(out); out
end

function save_goddard(res, N, path, multpath)
    out = results_dir()
    dt = res.tf / N
    open(path, "w") do f
        println(f, "time,h,v,m,T,q")
        for k in 1:N
            q = 0.155*res.xs[k, 2]^2*exp(-500.0*(res.xs[k, 1]-1.0))
            @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                (k-1)*dt, res.xs[k, 1], res.xs[k, 2], res.xs[k, 3], res.Ts[k], q)
        end
        q = 0.155*res.xs[N+1, 2]^2*exp(-500.0*(res.xs[N+1, 1]-1.0))
        @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
            res.tf, res.xs[N+1, 1], res.xs[N+1, 2], res.xs[N+1, 3], res.Ts[N], q)
    end
    if multpath !== nothing
        # Sign convention (book): L = f + lam'gE - nu'(gI - s), nu >= 0, with
        # gI = q_max - q >= 0. JuMP reports the dual of (q - q_max <= 0), which for
        # the MAX objective is NEGATIVE on the active arc, so nu = -dual >= 0.
        open(multpath, "w") do f
            println(f, "time,nu_q")
            for k in 1:N+1
                @printf(f, "%.12e,%.12e\n", (k-1)*dt, -res.qduals[k])
            end
        end
    end
end

function save_cstr(res, N, path, multpath)
    out = results_dir()
    dt = TF_CSTR / N
    open(path, "w") do f
        println(f, "time,c,T,u")
        for k in 1:N
            @printf(f, "%.12e,%.12e,%.12e,%.12e\n",
                (k-1)*dt, res.xs[k, 1], res.xs[k, 2], res.us[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e\n",
            TF_CSTR, res.xs[N+1, 1], res.xs[N+1, 2], res.us[N])
    end
    if multpath !== nothing
        open(multpath, "w") do f
            println(f, "time,nu_T")
            for k in 1:N+1
                @printf(f, "%.12e,%.12e\n", (k-1)*dt, res.Tduals[k])
            end
        end
    end
end

function run()
    out = results_dir()
    # optional reduced-size mode: julia solve_ipopt.jl 30 -> both NLPs at N = 30
    red = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 0
    if red > 0
        rg = solve_goddard(red)
        @printf("ipopt reduced goddard N=%d: h(tf)=%.12f tf=%.12f iters=%d ok=%s\n",
            red, rg.h, rg.tf, rg.iters, rg.ok)
        save_goddard(rg, red, joinpath(out, "ipopt_goddard_reduced.csv"),
                     joinpath(out, "ipopt_goddard_reduced_qmult.csv"))
        ru = solve_goddard(red; qmax=nothing)
        @printf("ipopt reduced goddard unconstrained N=%d: h(tf)=%.12f tf=%.12f iters=%d ok=%s\n",
            red, ru.h, ru.tf, ru.iters, ru.ok)
        save_goddard(ru, red, joinpath(out, "ipopt_goddard_unconstrained_reduced.csv"),
                     nothing)
        rc = solve_cstr(red)
        @printf("ipopt reduced cstr N=%d: J=%.12f iters=%d ok=%s\n",
            red, rc.J, rc.iters, rc.ok)
        save_cstr(rc, red, joinpath(out, "ipopt_cstr_reduced.csv"),
                  joinpath(out, "ipopt_cstr_reduced_Tmult.csv"))
        open(joinpath(out, "summary_ipopt_reduced.json"), "w") do f
            println(f, "{")
            @printf(f, "  \"goddard\": {\"N\": %d, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s},\n",
                red, rg.h, rg.tf, rg.iters, rg.ok ? "true" : "false")
            @printf(f, "  \"goddard_unconstrained\": {\"N\": %d, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s},\n",
                red, ru.h, ru.tf, ru.iters, ru.ok ? "true" : "false")
            @printf(f, "  \"cstr\": {\"N\": %d, \"J\": %.12f, \"iters\": %d, \"ok\": %s}\n",
                red, rc.J, rc.iters, rc.ok ? "true" : "false")
            println(f, "}")
        end
        return
    end
    # ---- production: Goddard N=400 with the state constraint -------------------
    rg = solve_goddard(400)
    nu = -rg.qduals   # positive multiplier convention (see save_goddard)
    dt400 = rg.tf / 400
    numax = maximum(nu)
    act = [k for k in 1:401 if nu[k] > 0.01*numax]   # active arc: nu > 1% of peak
    @printf("ipopt goddard constrained N=400: h(tf)=%.12f tf=%.12f iters=%d ok=%s seconds=%.2f\n",
        rg.h, rg.tf, rg.iters, rg.ok, rg.seconds)
    @printf("  q active nodes (nu>0.01*nu_max): %d, nu_max=%.3e, arc t=[%.6f, %.6f]\n",
        length(act), numax, length(act) > 0 ? (act[1]-1)*dt400 : 0.0,
        length(act) > 0 ? (act[end]-1)*dt400 : 0.0)
    save_goddard(rg, 400, joinpath(out, "ipopt_goddard.csv"),
                 joinpath(out, "ipopt_goddard_qmult.csv"))
    # ---- cross-check: unconstrained Goddard N=400 ------------------------------
    ru = solve_goddard(400; qmax=nothing)
    @printf("ipopt goddard unconstrained N=400: h(tf)=%.12f tf=%.12f iters=%d ok=%s seconds=%.2f\n",
        ru.h, ru.tf, ru.iters, ru.ok, ru.seconds)
    @printf("vs ch2 shooting h*=%.16f: unconstrained diff=%.3e; constrained below unconstrained: %s\n",
        H_SHOOT, abs(ru.h - H_SHOOT), rg.h < ru.h)
    # ---- production: CSTR N=120 ------------------------------------------------
    rc = solve_cstr(120)
    @printf("ipopt cstr N=120: J=%.12f iters=%d ok=%s seconds=%.2f Tmax=%.12f nu_T_max=%.3e\n",
        rc.J, rc.iters, rc.ok, rc.seconds, maximum(rc.xs[:, 2]), maximum(rc.Tduals))
    save_cstr(rc, 120, joinpath(out, "ipopt_cstr.csv"),
              joinpath(out, "ipopt_cstr_Tmult.csv"))
    open(joinpath(out, "summary_ipopt.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"goddard_constrained\": {\"N\": 400, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s, \"seconds\": %.2f, \"q_active_nodes\": %d, \"nu_q_max\": %.3e},\n",
            rg.h, rg.tf, rg.iters, rg.ok ? "true" : "false", rg.seconds,
            length(act), maximum(nu))
        @printf(f, "  \"goddard_unconstrained\": {\"N\": 400, \"h_tf\": %.12f, \"tf\": %.12f, \"iters\": %d, \"ok\": %s, \"seconds\": %.2f, \"vs_shooting_diff\": %.3e},\n",
            ru.h, ru.tf, ru.iters, ru.ok ? "true" : "false", ru.seconds, abs(ru.h - H_SHOOT))
        @printf(f, "  \"cstr\": {\"N\": 120, \"J\": %.12f, \"iters\": %d, \"ok\": %s, \"seconds\": %.2f, \"T_max\": %.12f}\n",
            rc.J, rc.iters, rc.ok ? "true" : "false", rc.seconds, maximum(rc.xs[:, 2]))
        println(f, "}")
    end
end
run()
