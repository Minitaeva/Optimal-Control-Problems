# Nonlinear MPC of the two-state CSTR (SPEC ch6 1): receding-horizon single
# shooting solved by JuMP + Ipopt (the same solver the Engee notebooks use).
# The horizon trajectory is an explicit RK4 expression chain (4 substeps per
# period) built ONCE; the measured state enters through NLparameters updated
# at every step, so the SAME model is reused with a shifted (warm-started)
# control guess -- the warm start is part of the subject matter.
# Baseline scenario: x0 = (0.9, 1.0) -> (0.7, 1.15), N = 10, Ts = 0.1, 100 steps.
# Second scenario: N = 3, Q = diag(500, 1) -- rides/grazes the ceiling T = 1.35.
# Plant and prediction share the same nominal model: the closed loop is
# nominal; the Engee block-model replay provides the independent check.
using JuMP, Ipopt, Printf

const MOI = JuMP.MOI

# model (ch3 sec3_3 / ch5 sec5_2, dimensionless)
function rhs(x, u)
    c, T = x
    r = 3.0 / 7.0 * c * exp(3.0 * (1.0 / 1.15 - 1.0 / T))
    [1.0 - c - r, 1.0 - T + 0.5 * r + u]
end
function rk4(x, u, dt, nsub=4)
    h = dt / nsub
    for _ in 1:nsub
        k1 = rhs(x, u); k2 = rhs(x .+ 0.5h .* k1, u)
        k3 = rhs(x .+ 0.5h .* k2, u); k4 = rhs(x .+ h .* k3, u)
        x = x .+ h .* (k1 .+ 2k2 .+ 2k3 .+ k4) ./ 6.0
    end
    x
end

const TS = 0.1        # control period, s
const NSUB = 4        # RK4 substeps per control period
const USAT = 0.4      # |u| <= USAT
const TMAX = 1.35     # temperature ceiling
const XB = [0.7, 1.15]# target (uncontrolled equilibrium)
const T_END = 10.0    # closed-loop length, s
const TOL = 1e-8      # Ipopt tolerance (SLSQP cross-check: ftol 1e-9)

function build_model(N, qw)
    m = Model(Ipopt.Optimizer)
    set_optimizer_attribute(m, "print_level", 0)
    set_optimizer_attribute(m, "tol", TOL)
    set_optimizer_attribute(m, "max_iter", 100)
    @NLparameter(m, x0c == 0.9)
    @NLparameter(m, x0T == 1.0)
    @variable(m, -USAT <= u[1:N] <= USAT)
    # horizon trajectory: explicit RK4 expression chain over N*NSUB substeps
    cexp = @NLexpression(m, x0c)
    Texp = @NLexpression(m, x0T)
    cvec = Any[cexp]; Tvec = Any[Texp]
    cstart = Any[]; Tstart = Any[]           # states at the period starts
    h = TS / NSUB
    for k in 1:N
        cstart = vcat(cstart, cexp); Tstart = vcat(Tstart, Texp)
        for s in 1:NSUB
            rex = @NLexpression(m, 3 / 7 * cexp * exp(3 * (1 / 1.15 - 1 / Texp)))
            k1c = @NLexpression(m, 1 - cexp - rex)
            k1T = @NLexpression(m, 1 - Texp + 0.5 * rex + u[k])
            k2c = @NLexpression(m, 1 - (cexp + 0.5h * k1c) - (3 / 7 * (cexp + 0.5h * k1c) * exp(3 * (1 / 1.15 - 1 / (Texp + 0.5h * k1T)))))
            k2T = @NLexpression(m, 1 - (Texp + 0.5h * k1T) + 0.5 * (3 / 7 * (cexp + 0.5h * k1c) * exp(3 * (1 / 1.15 - 1 / (Texp + 0.5h * k1T)))) + u[k])
            k3c = @NLexpression(m, 1 - (cexp + 0.5h * k2c) - (3 / 7 * (cexp + 0.5h * k2c) * exp(3 * (1 / 1.15 - 1 / (Texp + 0.5h * k2T)))))
            k3T = @NLexpression(m, 1 - (Texp + 0.5h * k2T) + 0.5 * (3 / 7 * (cexp + 0.5h * k2c) * exp(3 * (1 / 1.15 - 1 / (Texp + 0.5h * k2T)))) + u[k])
            k4c = @NLexpression(m, 1 - (cexp + h * k3c) - (3 / 7 * (cexp + h * k3c) * exp(3 * (1 / 1.15 - 1 / (Texp + h * k3T)))))
            k4T = @NLexpression(m, 1 - (Texp + h * k3T) + 0.5 * (3 / 7 * (cexp + h * k3c) * exp(3 * (1 / 1.15 - 1 / (Texp + h * k3T)))) + u[k])
            cexp = @NLexpression(m, cexp + h / 6 * (k1c + 2k2c + 2k3c + k4c))
            Texp = @NLexpression(m, Texp + h / 6 * (k1T + 2k2T + 2k3T + k4T))
            push!(cvec, cexp); push!(Tvec, Texp)
        end
    end
    @NLobjective(m, Min, TS * sum(qw[1] * (cstart[k] - XB[1])^2
                                  + qw[2] * (Tstart[k] - XB[2])^2
                                  + 0.05 * u[k]^2 for k in 1:N))
    # temperature ceiling at the N horizon knots (substeps NSUB, 2*NSUB, ...)
    for k in 1:N
        @NLconstraint(m, Tvec[k * NSUB + 1] <= TMAX)
    end
    m, u, x0c, x0T
end

function run_scenario(tag, N, qw, x0, outdir)
    nstep = Int(round(T_END / TS))
    m, u, x0c, x0T = build_model(N, qw)
    xs = zeros(nstep + 1, 2)
    us_hist = zeros(nstep)
    iters = zeros(Int, nstep)
    solve_t = zeros(nstep)
    status = Vector{String}(undef, nstep)
    ok = trues(nstep)
    us = zeros(N)
    x = Float64.(collect(x0))
    xs[1, :] .= x
    for k in 1:nstep
        set_value(x0c, x[1]); set_value(x0T, x[2])
        # deterministic two-start protocol (SPEC ch6 0): warm/shifted guess and
        # the full-heat guess; the lower objective wins (multi-modality).
        t0 = time_ns()
        for j in 1:N; set_start_value(u[j], us[j]); end
        optimize!(m)
        ok[k] = termination_status(m) == MOI.LOCALLY_SOLVED
        iters[k] = MOI.get(m, MOI.BarrierIterations())
        status[k] = string(termination_status(m))
        uv = [value(u[j]) for j in 1:N]
        jbest = objective_value(m)
        for j in 1:N; set_start_value(u[j], USAT); end
        optimize!(m)
        solve_t[k] = (time_ns() - t0) / 1e9
        ok[k] &= termination_status(m) == MOI.LOCALLY_SOLVED
        iters[k] += MOI.get(m, MOI.BarrierIterations())
        if objective_value(m) < jbest
            uv = [value(u[j]) for j in 1:N]
            status[k] = string(termination_status(m)) * "+aggr"
        end
        us = vcat(uv[2:end], uv[end])          # warm start: shift by one
        us_hist[k] = uv[1]
        x = rk4(x, us_hist[k], TS, NSUB)       # plant = prediction (nominal)
        xs[k + 1, :] .= x
    end
    qwv = collect(qw)
    j_cl = TS * sum(qwv[1] * (xs[k, 1] - XB[1])^2 + qwv[2] * (xs[k, 2] - XB[2])^2
                    + 0.05 * us_hist[k]^2 for k in 1:nstep)
    act_t = count(abs.(xs[:, 2] .- TMAX) .< 1e-6)
    act_u = count(abs.(abs.(us_hist) .- USAT) .< 1e-7)
    stab = maximum(maximum(abs.(xs[nstep-8:end, :] .- XB')))
    checksum = sum(xs) + sum(us_hist)
    s2 = tag == "julia" ? "" : "2"
    # per-step solve times + solver status (merged by sec6_3_timing)
    open(joinpath(outdir, "step_times_cstr_$(s2 == "" ? "julia" : "2_julia").csv"), "w") do f
        println(f, "step,solve_time_s,status")
        for k in 1:nstep
            @printf(f, "%d,%.9e,%s\n", k, solve_t[k], status[k])
        end
    end
    open(joinpath(outdir, "traj_mpc$(s2)_julia.csv"), "w") do f
        println(f, "time,c,T,u")
        for k in 1:nstep
            @printf(f, "%.12e,%.12e,%.12e,%.12e\n", (k - 1) * TS, xs[k, 1], xs[k, 2], us_hist[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e\n", T_END, xs[nstep + 1, 1], xs[nstep + 1, 2], us_hist[nstep])
    end
    open(joinpath(outdir, "summary_mpc$(s2)_julia.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"scenario\": \"%s\", \"N\": %d, \"Ts\": %g, \"Q\": [%g, %g], \"R\": 0.05,\n", tag, N, TS, qwv[1], qwv[2])
        @printf(f, "  \"solver\": \"JuMP Ipopt tol %g\",\n", TOL)
        @printf(f, "  \"iters_mean\": %.2f, \"iters_max\": %d,\n", sum(iters) / nstep, maximum(iters))
        @printf(f, "  \"iters_warm_first10\": [%s],\n", join(iters[1:10], ", "))
        @printf(f, "  \"J_closed_loop\": %.12f,\n", j_cl)
        @printf(f, "  \"T_peak\": %.12f,\n", maximum(xs[:, 2]))
        @printf(f, "  \"active_T_steps\": %d,\n", act_t)
        @printf(f, "  \"active_u_steps\": %d,\n", act_u)
        @printf(f, "  \"all_solved\": %s,\n", all(ok) ? "true" : "false")
        @printf(f, "  \"z_sum\": %.12f\n", checksum)
        println(f, "}")
    end
    @printf("%s: N=%d Q=(%g,%g) J=%.12f Tpeak=%.6f activeT=%d activeU=%d iters(m)=%.1f allsolved=%s\n",
            tag, N, qwv[1], qwv[2], j_cl, maximum(xs[:, 2]), act_t, act_u,
            sum(iters) / nstep, all(ok))
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    run_scenario("julia", 10, (1.0, 1.0), (0.9, 1.0), outdir)     # baseline
    run_scenario("2_julia", 3, (500.0, 1.0), (0.9, 1.0), outdir)  # ceiling grazing
end
