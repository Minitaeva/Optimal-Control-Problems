# Scenario optimization of the CSTR with uncertain kinetics (ch7 sec7.1, Layer A).
# Julia production path: the same epigraph robust program as the Python section,
# formulated in JuMP and solved by Ipopt (the same solver stack as the Engee notebooks).
# Decision variables z = [u_0..u_19, t]; the horizon trajectory of every scenario is an
# explicit RK4 expression chain (NSUB substeps per period). Constraints: the worst-case
# cost rows J_k(u) - t <= 0 and the ceiling rows T_k(t_j) <= 1.35 at the period ends.
# After the solve, plain-RK4 rollouts score the robust program over the 32-scenario
# ensemble and over a fresh 512-point Halton sample (the validation protocol of §7.1).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using JuMP, Ipopt, Printf

const TS = 0.1
const NSUB = 4
const M = 20
const USAT = 0.4
const TMAX = 1.35
const XB = (0.7, 1.15)
const QW = (1.0, 1.0)
const RW = 0.05
const K = 32
const MC = 512
const X0 = (0.9, 1.0)

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

function rhs(c, T, u, k0, dH)
    r = k0 * c * exp(dH * (1.0 / 1.15 - 1.0 / T))
    return (1.0 - c - r, 1.0 - T + 0.5 * r + u)
end

function halton(n::Int, base::Int)
    out = zeros(n)
    for i in 1:n
        f, r, k = 1.0, 0.0, i
        while k > 0
            f /= base
            r += f * (k % base)
            k = div(k, base)
        end
        out[i] = r
    end
    return out
end

function make_scenarios()
    h2 = halton(K, 2)
    h3 = halton(K, 3)
    k0 = 0.35 .+ 0.15 .* h2
    dH = 2.8 .+ 0.4 .* h3
    k0[1] = 3.0 / 7.0
    dH[1] = 3.0
    return [(Float64(k0[k]), Float64(dH[k])) for k in 1:K]
end

"""Plain-RK4 rollout of one scenario under u; returns (J, peak T, final state)."""
function rollout_stats(u, k0, dH)
    c, T = X0
    h = TS / NSUB
    J = 0.0
    Tmax = T
    for j in 1:M
        for _ in 1:NSUB
            k1 = rhs(c, T, u[j], k0, dH)
            k2 = rhs(c + 0.5h * k1[1], T + 0.5h * k1[2], u[j], k0, dH)
            k3 = rhs(c + 0.5h * k2[1], T + 0.5h * k2[2], u[j], k0, dH)
            k4 = rhs(c + h * k3[1], T + h * k3[2], u[j], k0, dH)
            c += h / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
            T += h / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
        end
        J += TS * (QW[1] * (c - XB[1])^2 + QW[2] * (T - XB[2])^2 + RW * u[j]^2)
        Tmax = max(Tmax, T)
    end
    return J, Tmax, c
end

function ensemble_score(u, S)
    Js = [rollout_stats(u, s[1], s[2])[1] for s in S]
    Tp = maximum(rollout_stats(u, s[1], s[2])[2] for s in S)
    viol = count(rollout_stats(u, s[1], s[2])[2] > TMAX + 1e-9 for s in S)
    return (J_worst = maximum(Js), J_mean = sum(Js) / length(S), T_peak = Tp,
            violations = viol)
end

"""Robust epigraph program in JuMP: min t s.t. J_k(u) <= t, ceiling rows, all K."""
function solve_robust(S, u_start)
    m = Model(Ipopt.Optimizer)
    set_optimizer_attribute(m, "print_level", 0)
    set_optimizer_attribute(m, "tol", 1e-9)
    set_optimizer_attribute(m, "max_iter", 300)
    @variable(m, -USAT <= u[1:M] <= USAT)
    @variable(m, 0.0 <= t <= 2.0)
    for (k, (k0, dH)) in enumerate(S)
        cexp = @NLexpression(m, X0[1])
        Texp = @NLexpression(m, X0[2])
        cstart = Any[]; Tstart = Any[]; Tend = Any[]
        h = TS / NSUB
        for j in 1:M
            push!(cstart, cexp); push!(Tstart, Texp)
            for _ in 1:NSUB
                k1c = @NLexpression(m, 1 - cexp - k0 * cexp * exp(dH * (1 / 1.15 - 1 / Texp)))
                k1T = @NLexpression(m, 1 - Texp + 0.5 * k0 * cexp * exp(dH * (1 / 1.15 - 1 / Texp)) + u[j])
                c2 = @NLexpression(m, cexp + 0.5 * h * k1c)
                T2 = @NLexpression(m, Texp + 0.5 * h * k1T)
                k2c = @NLexpression(m, 1 - c2 - k0 * c2 * exp(dH * (1 / 1.15 - 1 / T2)))
                k2T = @NLexpression(m, 1 - T2 + 0.5 * k0 * c2 * exp(dH * (1 / 1.15 - 1 / T2)) + u[j])
                c3 = @NLexpression(m, cexp + 0.5 * h * k2c)
                T3 = @NLexpression(m, Texp + 0.5 * h * k2T)
                k3c = @NLexpression(m, 1 - c3 - k0 * c3 * exp(dH * (1 / 1.15 - 1 / T3)))
                k3T = @NLexpression(m, 1 - T3 + 0.5 * k0 * c3 * exp(dH * (1 / 1.15 - 1 / T3)) + u[j])
                c4 = @NLexpression(m, cexp + h * k3c)
                T4 = @NLexpression(m, Texp + h * k3T)
                k4c = @NLexpression(m, 1 - c4 - k0 * c4 * exp(dH * (1 / 1.15 - 1 / T4)))
                k4T = @NLexpression(m, 1 - T4 + 0.5 * k0 * c4 * exp(dH * (1 / 1.15 - 1 / T4)) + u[j])
                cexp = @NLexpression(m, cexp + h / 6 * (k1c + 2 * k2c + 2 * k3c + k4c))
                Texp = @NLexpression(m, Texp + h / 6 * (k1T + 2 * k2T + 2 * k3T + k4T))
            end
            push!(Tend, Texp)
        end
        Jk = @NLexpression(m, TS * sum(QW[1] * (cstart[j] - XB[1])^2 +
                                       QW[2] * (Tstart[j] - XB[2])^2 +
                                       RW * u[j]^2 for j in 1:M))
        @NLconstraint(m, Jk - t <= 0)
        for j in 1:M
            @NLconstraint(m, Tend[j] - TMAX <= 0)
        end
    end
    @objective(m, Min, t)
    set_start_value.(u, u_start)
    set_start_value(t, 0.05)
    optimize!(m)
    return u, t, termination_status(m)
end


"""Parallel bench: the 32 individual scenario NLPs (Threads), speedup convention."""
function bench()
    S = make_scenarios()
    ref = nothing
    workers = Threads.nthreads()
    times = Float64[]
    chk = ""
    for _ in 1:3
        t0 = time_ns()
        results = Vector{Float64}(undef, K)
        Threads.@threads for k in 1:K
            # individual scenario problem: min J_k over u (plain NLP, Ipopt)
            m = Model(Ipopt.Optimizer)
            set_optimizer_attribute(m, "print_level", 0)
            set_optimizer_attribute(m, "tol", 1e-9)
            set_optimizer_attribute(m, "max_iter", 200)
            (k0v, dHv) = S[k]
            @variable(m, -USAT <= u[1:M] <= USAT)
            cexp = @NLexpression(m, X0[1]); Texp = @NLexpression(m, X0[2])
            cstart = Any[]; Tstart = Any[]
            h = TS / NSUB
            for j in 1:M
                push!(cstart, cexp); push!(Tstart, Texp)
                for _ in 1:NSUB
                    k1c = @NLexpression(m, 1 - cexp - k0v * cexp * exp(dHv * (1 / 1.15 - 1 / Texp)))
                    k1T = @NLexpression(m, 1 - Texp + 0.5 * k0v * cexp * exp(dHv * (1 / 1.15 - 1 / Texp)) + u[j])
                    c2 = @NLexpression(m, cexp + 0.5 * h * k1c); T2 = @NLexpression(m, Texp + 0.5 * h * k1T)
                    k2c = @NLexpression(m, 1 - c2 - k0v * c2 * exp(dHv * (1 / 1.15 - 1 / T2)))
                    k2T = @NLexpression(m, 1 - T2 + 0.5 * k0v * c2 * exp(dHv * (1 / 1.15 - 1 / T2)) + u[j])
                    c3 = @NLexpression(m, cexp + 0.5 * h * k2c); T3 = @NLexpression(m, Texp + 0.5 * h * k2T)
                    k3c = @NLexpression(m, 1 - c3 - k0v * c3 * exp(dHv * (1 / 1.15 - 1 / T3)))
                    k3T = @NLexpression(m, 1 - T3 + 0.5 * k0v * c3 * exp(dHv * (1 / 1.15 - 1 / T3)) + u[j])
                    c4 = @NLexpression(m, cexp + h * k3c); T4 = @NLexpression(m, Texp + h * k3T)
                    k4c = @NLexpression(m, 1 - c4 - k0v * c4 * exp(dHv * (1 / 1.15 - 1 / T4)))
                    k4T = @NLexpression(m, 1 - T4 + 0.5 * k0v * c4 * exp(dHv * (1 / 1.15 - 1 / T4)) + u[j])
                    cexp = @NLexpression(m, cexp + h / 6 * (k1c + 2 * k2c + 2 * k3c + k4c))
                    Texp = @NLexpression(m, Texp + h / 6 * (k1T + 2 * k2T + 2 * k3T + k4T))
                end
            end
            @NLobjective(m, Min, TS * sum(QW[1] * (cstart[j] - XB[1])^2 +
                                          QW[2] * (Tstart[j] - XB[2])^2 +
                                          RW * u[j]^2 for j in 1:M))
            set_start_value.(u, zeros(M))
            optimize!(m)
            results[k] = objective_value(m)
        end
        push!(times, (time_ns() - t0) / 1e9)
        chk = @sprintf("%.10f", sum(results))
        if ref === nothing
            ref = chk
        end
        chk == ref || error("checksum changed with worker count")
    end
    sort!(times)
    med = @sprintf("%.3f", times[2])
    println("  workers=$workers: median ", med, " s checksum ", chk)
    # Host-2: one row per invocation at the real thread count; replaced on re-runs, appended when missing
    path = joinpath(RES, "speedup_71_julia_h2.csv")
    prev = isfile(path) ? readlines(path) : String[]
    out = String[]
    replaced = false
    for ln in prev
        if !replaced && startswith(ln, "$workers,")
            push!(out, "$workers,$med,$chk")
            replaced = true
        else
            push!(out, ln)
        end
    end
    replaced || (isempty(prev) && push!(out, "workers,median_s,checksum"))
    replaced || push!(out, "$workers,$med,$chk")
    open(path, "w") do f
        for r in out
            println(f, r)
        end
    end
end

function main()
    mkpath(RES)
    if "--bench" in ARGS
        bench()
        return
    end
    S = make_scenarios()
    open(joinpath(RES, "scenarios_32_julia_h2.csv"), "w") do f
        println(f, "k0,dH")
        for (k0, dH) in S
            println(f, @sprintf("%.12e,%.12e", k0, dH))
        end
    end

    t0 = time_ns()
    # deterministic two-start protocol (ch6): the program is nonconvex
    best = nothing
    for start_name in ("zeros", "hot")
        u0 = start_name == "zeros" ? zeros(M) : fill(USAT, M)
        u_sol, t_sol, status = solve_robust(S, u0)
        ur_try = collect(value.(u_sol))
        sc_try = ensemble_score(ur_try, S)
        println("robust start ", start_name, " -> J_worst ", sc_try.J_worst, " status ", status)
        if best === nothing || sc_try.J_worst < best[2].J_worst
            best = (ur_try, sc_try)
        end
    end
    ur, sc = best
    println("robust: J_worst ", sc.J_worst, " J_mean ", sc.J_mean,
            " T_peak ", sc.T_peak, " viol ", sc.violations)

    open(joinpath(RES, "u_robust_julia_h2.csv"), "w") do f
        for v in ur
            println(f, @sprintf("%.12e", v))
        end
    end
    for (k, (k0, dH)) in enumerate(S)
        c, T = X0
        h = TS / NSUB
        open(joinpath(RES, "traj_robust_$(k-1)_julia.csv"), "w") do f
            println(f, "time,c,T")
            println(f, @sprintf("%.12e,%.12e,%.12e", 0.0, c, T))
            for j in 1:M
                for _ in 1:NSUB
                    k1 = rhs(c, T, ur[j], k0, dH)
                    k2 = rhs(c + 0.5h * k1[1], T + 0.5h * k1[2], ur[j], k0, dH)
                    k3 = rhs(c + 0.5h * k2[1], T + 0.5h * k2[2], ur[j], k0, dH)
                    k4 = rhs(c + h * k3[1], T + h * k3[2], ur[j], k0, dH)
                    c += h / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
                    T += h / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
                end
                println(f, @sprintf("%.12e,%.12e,%.12e", j * TS, c, T))
            end
        end
    end

    # MC-512 validation on a fresh Halton sample (indices shifted vs the scenario set)
    h2 = halton(MC + K, 2)[K+1:end]
    h3 = halton(MC + K, 3)[K+1:end]
    Smc = [(0.35 + 0.15 * h2[i], 2.8 + 0.4 * h3[i]) for i in 1:MC]
    mc = ensemble_score(ur, Smc)
    println("MC-512: J_worst ", mc.J_worst, " T_peak ", mc.T_peak, " viol ", mc.violations)

    summary = Dict(
        "section" => "sec7_1_scenarios layer A (robust open-loop design)",
        "platform" => "julia",
        "solver" => "JuMP + Ipopt tol 1e-9 maxiter 300",
        "M" => M, "Ts" => TS, "K" => K,
        "robust_ensemble" => Dict(k => getfield(sc, k) for k in (:J_worst, :J_mean, :T_peak, :violations)),
        "mc512" => Dict(k => getfield(mc, k) for k in (:J_worst, :T_peak, :violations)),
        "J_robust" => rollout_stats(ur, S[1]...)[1],
        "checksum_robust" => @sprintf("%.12f", sum(ur)),
        "wall_s" => (time_ns() - t0) / 1e9)
    open(joinpath(RES, "summary_scenarios_julia_h2.json"), "w") do f
        println(f, "{")
        println(f, "  \"section\": \"sec7_1_scenarios layer A (robust open-loop design)\",")
        println(f, "  \"platform\": \"julia\",")
        println(f, "  \"solver\": \"JuMP + Ipopt tol 1e-9 maxiter 300\",")
        @printf(f, "  \"M\": %d, \"Ts\": %g, \"K\": %d,\n", M, TS, K)
        @printf(f, "  \"J_worst\": %.12f, \"J_mean\": %.12f, \"T_peak\": %.12f, \"violations\": %d,\n",
                sc.J_worst, sc.J_mean, sc.T_peak, sc.violations)
        @printf(f, "  \"mc512\": {\"J_worst\": %.12f, \"T_peak\": %.12f, \"violations\": %d},\n",
                mc.J_worst, mc.T_peak, mc.violations)
        @printf(f, "  \"J_robust\": %.12f,\n", rollout_stats(ur, S[1]...)[1])
        @printf(f, "  \"checksum_robust\": \"%.12f\",\n", sum(ur))
        @printf(f, "  \"z_sum\": \"%.12f\",\n", sum(ur))
        @printf(f, "  \"wall_s\": %.1f\n", (time_ns() - t0) / 1e9)
        println(f, "}")
    end
    println("J=", rollout_stats(ur, S[1]...)[1], " z_sum=", @sprintf("%.12f", sum(ur)))
    println("done in ", round(summary["wall_s"]; digits = 1), " s")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
