# Scenario MPC of the CSTR (ch7 sec7.1, Layer B) - Julia production path.
#
# The ch6 NMPC loop (N = 10, Ts = 0.1 s, single-shooting rollouts, warm start,
# deterministic two-start protocol) is made robust: every step solves the epigraph of
# the worst case over the REDUCED scenario set K_s = 8 (the first 8 Halton points,
# nominal included). The JuMP model is built ONCE (the measured state enters through
# NLparameters, ch6 pattern) and reused for all 100 steps of every closed loop.
# Three evaluation plants (nominal, hot corner, cold corner) for both controllers
# (nominal K=1 and scenario K_s=8): each controller is scored on a plant it ignores.
using JuMP, Ipopt, Printf

const TS = 0.1
const NSUB = 4
const N = 10
const USAT = 0.4
const TMAX = 1.35
const XB = (0.7, 1.15)
const QW = (1.0, 1.0)
const RW = 0.05
const K_S = 8
const X0 = (0.9, 1.0)
const STEPS = 100

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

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

"""Build the epigraph MPC model ONCE for a fixed scenario list; the measured state
enters through NLparameters (the ch6 reuse pattern)."""
function build_model(scen)
    m = Model(Ipopt.Optimizer)
    set_optimizer_attribute(m, "print_level", 0)
    set_optimizer_attribute(m, "tol", 1e-9)
    set_optimizer_attribute(m, "max_iter", 100)
    @NLparameter(m, x0c == X0[1])
    @NLparameter(m, x0T == X0[2])
    @variable(m, -USAT <= u[1:N] <= USAT)
    @variable(m, 0.0 <= t <= 2.0)
    for (k0, dH) in scen
        cexp = @NLexpression(m, x0c)
        Texp = @NLexpression(m, x0T)
        cstart = Any[]; Tstart = Any[]; Tend = Any[]
        h = TS / NSUB
        for j in 1:N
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
                                       RW * u[j]^2 for j in 1:N))
        @NLconstraint(m, Jk - t <= 0)
        for j in 1:N
            @NLconstraint(m, Tend[j] - TMAX <= 0)
        end
    end
    @objective(m, Min, t)
    return m, u, t, x0c, x0T
end

"""One receding-horizon step: warm start + full-heat guess, lower epigraph kept."""
function solve_step!(m, u, t, x0c, x0T, x0, u_warm)
    set_value(x0c, x0[1])
    set_value(x0T, x0[2])
    best = nothing
    for guess in (u_warm, fill(USAT, N))
        set_start_value.(u, guess)
        set_start_value(t, 0.05)
        optimize!(m)
        if termination_status(m) in (MOI.LOCALLY_SOLVED, MOI.OPTIMAL)
            tt = value(t)
            if best === nothing || tt < best[2]
                best = (collect(value.(u)), tt)
            end
        end
    end
    return best
end

"""Plain-RK4 plant step under the applied control."""
function plant_step(x, u1, k0, dH)
    c, T = x
    h = TS / NSUB
    for _ in 1:NSUB
        k1 = rhs_t(c, T, u1, k0, dH)
        k2 = rhs_t(c + 0.5h * k1[1], T + 0.5h * k1[2], u1, k0, dH)
        k3 = rhs_t(c + 0.5h * k2[1], T + 0.5h * k2[2], u1, k0, dH)
        k4 = rhs_t(c + h * k3[1], T + h * k3[2], u1, k0, dH)
        c += h / 6 * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
        T += h / 6 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
    end
    return (c, T)
end

function rhs_t(c, T, u, k0, dH)
    r = k0 * c * exp(dH * (1.0 / 1.15 - 1.0 / T))
    return (1.0 - c - r, 1.0 - T + 0.5 * r + u)
end

function run_loop(m, u, t, x0c, x0T, scen_ctrl, plant)
    x = X0
    u_warm = zeros(N)
    J = 0.0
    Tpk = 0.0
    viol = 0
    traj = zeros(STEPS + 1, 2)
    us = zeros(STEPS)
    traj[1, :] .= x
    solve_t = 0.0
    for k in 1:STEPS
        t0 = time_ns()
        best = solve_step!(m, u, t, x0c, x0T, x, u_warm)
        solve_t += (time_ns() - t0) / 1e9
        uapp = best === nothing ? u_warm : best[1]
        u1 = uapp[1]
        # applied-step cost on the TRUE plant (ch6 convention)
        J += TS * (QW[1] * (x[1] - XB[1])^2 + QW[2] * (x[2] - XB[2])^2 + RW * u1^2)
        u_warm = vcat(uapp[2:end], uapp[end])
        x = plant_step(x, u1, plant[1], plant[2])
        Tpk = max(Tpk, x[2])
        (x[2] > TMAX + 1e-9) && (viol += 1)
        traj[k + 1, :] .= x
        us[k] = u1
    end
    return (traj = traj, us = us, J = J, T_peak = Tpk, violations = viol,
            solve_total_s = solve_t)
end

function main()
    mkpath(RES)
    S = Tuple{Float64,Float64}[]
    for (i, line) in enumerate(eachline(joinpath(RES, "scenarios_32.csv")))
        i == 1 && continue
        vals = split(strip(line), ',')
        push!(S, (parse(Float64, vals[1]), parse(Float64, vals[2])))
    end
    S8 = S[1:K_S]
    nominal = (3.0 / 7.0, 3.0)
    plants = Dict("nominal" => nominal, "hot" => (0.50, 3.20), "cold" => (0.35, 2.80))

    m_nom = build_model([nominal])
    m_smpc = build_model(S8)
    results = Dict{String,Any}()
    for (tag, plant) in plants
        r_nom = run_loop(m_nom..., [nominal], plant)
        r_smpc = run_loop(m_smpc..., S8, plant)
        results[tag] = Dict(
            "nominal" => Dict("J" => r_nom.J, "T_peak" => r_nom.T_peak,
                              "violations" => r_nom.violations),
            "scenario" => Dict("J" => r_smpc.J, "T_peak" => r_smpc.T_peak,
                               "violations" => r_smpc.violations))
        for (nm, r) in (("nmpc", r_nom), ("smpc", r_smpc))
            open(joinpath(RES, "traj_smpc_$(tag)_$(nm)_julia.csv"), "w") do f
                println(f, "time,c,T,u")
                for k in 1:STEPS
                    println(f, @sprintf("%.12e,%.12e,%.12e,%.12e",
                                        (k - 1) * TS, r.traj[k, 1], r.traj[k, 2], r.us[k]))
                end
            end
        end
        println("$tag: nominal J=", round(r_nom.J, digits = 5), " Tmax=",
                round(r_nom.T_peak, digits = 4), " | scenario J=", round(r_smpc.J, digits = 5),
                " Tmax=", round(r_smpc.T_peak, digits = 4))
    end
    z_sum = 0.0
    for tag in keys(plants)
        rows = Vector{Vector{Float64}}()
        for (i, line) in enumerate(eachline(joinpath(RES, "traj_smpc_$(tag)_smpc_julia.csv")))
            i == 1 && continue
            vals = split(strip(line), ',')
            push!(rows, [parse(Float64, v) for v in vals])
        end
        z_sum += rows[end][3]
    end
    open(joinpath(RES, "summary_scenmpc_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"section\": \"sec7_1_scenarios layer B (scenario MPC)\",")
        println(f, "  \"platform\": \"julia\", \"N\": $N, \"Ts\": $TS, \"K_s\": $K_S,")
        for (tag, res) in sort(collect(results))
            for ctrl in ("nominal", "scenario")
                d = res[ctrl]
                @printf(f, "  \"%s_%s\": {\"J\": %.12f, \"T_peak\": %.12f, \"violations\": %d},\n",
                        tag, ctrl, d["J"], d["T_peak"], d["violations"])
            end
        end
        @printf(f, "  \"z_sum\": \"%.12f\"\n", z_sum)
        println(f, "}")
    end
    println("z_sum=", @sprintf("%.12f", z_sum))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
