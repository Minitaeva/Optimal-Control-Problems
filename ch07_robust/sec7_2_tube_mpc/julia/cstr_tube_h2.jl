# Tube layer for the CSTR (ch7 sec7.2, Layer B) - Julia production path.
# The nominal control program is the ch6 sec6.1 baseline NMPC trajectory (replayed,
# not re-solved: the tube layer studies the feedback around a recorded nominal).
# Ancillary: u = u_nom(t_k) + K_k (x - x_nom(t_k)), K_k from the plant linearized
# along the nominal trajectory (frozen gain schedule, 2x2 LQR per segment).
# NO RPI CLAIM: the tube here is empirical - MC envelopes vs linearized prediction.
# Modes: default (the 6 study configs), "--bench" (32 MC loops, Threads).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using Printf, LinearAlgebra

const TS = 0.1
const NSUB = 4
const NSTEPS = 100
const X0 = (0.9, 1.0)
const QLQR = (10.0, 1.0)
const RLQR = 1.0

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")
const CH6 = normpath(joinpath(HERE, "..", "..", "..", "ch06_mpc", "sec6_1_cstr", "results"))

function rhs(x, u, k0, dH)
    c, T = x
    r = k0 * c * exp(dH * (1.0 / 1.15 - 1.0 / T))
    return (1.0 - c - r, 1.0 - T + 0.5 * r + u)
end

function jacobian(x, u, k0, dH)
    c, T = x
    e = exp(dH * (1.0 / 1.15 - 1.0 / T))
    dr_dc = k0 * e
    dr_dT = k0 * c * e * dH / (T * T)
    return [-dr_dc - 1.0            0.0;
            0.5 * dr_dc             -0.5 * dr_dT - 1.0]
end

function halton(n, base)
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

function dare_small(Ad, Bd, Qd, Rd)
    P = zeros(2, 2)
    K = zeros(2)
    for _ in 1:30000
        vn = P * Bd
        S = Rd + dot(Bd, vn)
        K = (Ad' * vn) / S
        Pn = Qd .+ Ad' * P * (Ad .- Bd * K')
        Pn = 0.5 * (Pn .+ Pn')
        if maximum(abs.(Pn .- P)) < 1e-12 * max(1.0, maximum(abs.(P)))
            P = Pn
            break
        end
        P = Pn
    end
    vn = P * Bd
    K = (Ad' * vn) / (Rd + dot(Bd, vn))
    return K
end

function gain_schedule(u_nom, plant)
    x = collect(X0)
    Ks = zeros(NSTEPS, 2)
    xs = zeros(NSTEPS + 1, 2)
    xs[1, :] .= x
    h = TS / NSUB
    for k in 1:NSTEPS
        A = jacobian(x, u_nom[k], plant[1], plant[2])
        B = [0.0, 1.0]
        Ad = Matrix(1.0I, 2, 2) .+ TS .* A .+ 0.5 * TS^2 .* (A * A)
        Bd = TS .* B .+ 0.5 * TS^2 .* (A * B)
        Qm = diagm(0 => collect(QLQR))
        Qd = TS .* Qm .+ 0.5 * TS^2 .* (A' * Qm .+ Qm * A)
        Rd = TS * RLQR
        Ks[k, :] .= dare_small(Ad, Bd, Qd, Rd)
        for _ in 1:NSUB
            k1 = rhs(x, u_nom[k], plant[1], plant[2])
            k2 = rhs(x .+ 0.5h .* collect(k1), u_nom[k], plant[1], plant[2])
            k3 = rhs(x .+ 0.5h .* collect(k2), u_nom[k], plant[1], plant[2])
            k4 = rhs(x .+ h .* collect(k3), u_nom[k], plant[1], plant[2])
            x = x .+ h / 6.0 .* (collect(k1) .+ 2 .* collect(k2) .+ 2 .* collect(k3) .+ collect(k4))
        end
        xs[k+1, :] .= x
    end
    return Ks, xs
end

function run_loop(Ks, x_nom, u_nom, plant, wseq, k0, dH, feedforward)
    x = collect(X0)
    us = zeros(NSTEPS)
    xs = zeros(NSTEPS + 1, 2)
    xs[1, :] .= x
    viol = 0
    Tpk = 0.0
    h = TS / NSUB
    for k in 1:NSTEPS
        u = feedforward ? u_nom[k] + dot(Ks[k, :], x .- x_nom[k, :]) : u_nom[k]
        u = clamp(u, -0.4, 0.4)
        for i in 1:NSUB
            k1 = rhs(x, u, k0, dH)
            k2 = rhs(x .+ 0.5h .* collect(k1), u, k0, dH)
            k3 = rhs(x .+ 0.5h .* collect(k2), u, k0, dH)
            k4 = rhs(x .+ h .* collect(k3), u, k0, dH)
            x = x .+ h / 6.0 .* (collect(k1) .+ 2 .* collect(k2) .+ 2 .* collect(k3) .+ collect(k4))
            x[2] += wseq[k] / NSUB
        end
        us[k] = u
        xs[k+1, :] .= x
        Tpk = max(Tpk, x[2])
        x[2] > 1.35 + 1e-9 && (viol += 1)
    end
    return (xs = xs, us = us, T_peak = Tpk, violations = viol, final = x[2])
end

function load_nominal()
    rows = Vector{Vector{Float64}}()
    for (i, line) in enumerate(eachline(joinpath(CH6, "traj_mpc_python.csv")))
        i == 1 && continue
        vals = split(strip(line), ',')
        push!(rows, [parse(Float64, v) for v in vals])
    end
    return [rows[k][4] for k in 1:NSTEPS]
end

function load_scenarios()
    Spath = normpath(joinpath(HERE, "..", "..", "sec7_1_scenarios", "results",
                              "scenarios_32.csv"))
    S = Vector{Tuple{Float64,Float64}}()
    for (i, line) in enumerate(eachline(Spath))
        i == 1 && continue
        vals = split(strip(line), ',')
        push!(S, (parse(Float64, vals[1]), parse(Float64, vals[2])))
    end
    return S
end

function one_mc(args)
    w_max, feedforward, off = args
    u_nom = load_nominal()
    h2 = halton(NSTEPS, 2)
    wseq = w_max .* (2.0 .* circshift(h2, -off) .- 1.0)
    S = load_scenarios()
    idx = (off * 7 + 3) % 32
    k0, dH = S[idx + 1]
    Ks, x_nom = gain_schedule(u_nom, (3.0 / 7.0, 3.0))
    r = run_loop(Ks, x_nom, u_nom, (k0, dH), wseq, k0, dH, feedforward)
    return (r.T_peak, r.violations, r.final)
end

function bench(w_max)
    tasks = [(w_max, true, i) for i in 0:31]
    ref = nothing
    workers = Threads.nthreads()
    times = Float64[]
    chk = ""
    for _ in 1:3
        t0 = time_ns()
        results = Vector{Any}(undef, 32)
        Threads.@threads for i in 1:32
            results[i] = one_mc(tasks[i])
        end
        push!(times, (time_ns() - t0) / 1e9)
        s = 0.0
        for r in results
            s += r[3]
        end
        chk = @sprintf("%.10f", s)
        if ref === nothing
            ref = chk
        end
        chk == ref || error("checksum changed with worker count")
    end
    sort!(times)
    med = @sprintf("%.3f", times[2])
    println("  workers=$workers: median ", med, " s checksum ", chk)
    # Host-2: one row per invocation at the real thread count; replaced on re-runs, appended when missing
    path = joinpath(RES, "speedup_72b_julia_h2.csv")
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
        bench(0.01)
        return
    end
    t0 = time_ns()
    u_nom = load_nominal()
    Ks, x_nom = gain_schedule(u_nom, (3.0 / 7.0, 3.0))
    z_sum = 0.0
    lines = String[]
    push!(lines, "{")
    push!(lines, "  \"section\": \"sec7_2_tube_mpc layer B (CSTR)\",")
    push!(lines, "  \"platform\": \"julia\",")
    push!(lines, "  \"ancillary\": \"per-step linearization LQR\",")
    for w_max in (0.005, 0.01, 0.02)
        for ff in (true, false)
            tag = "w" * replace(string(w_max), "." => "p") * "_" * (ff ? "fb" : "open")
            h2 = halton(NSTEPS, 2)
            wseq = w_max .* (2.0 .* h2 .- 1.0)
            r = run_loop(Ks, x_nom, u_nom, (3.0 / 7.0, 3.0), wseq, 3.0 / 7.0, 3.0, ff)
            push!(lines, @sprintf("  \"%s\": {\"T_peak\": %.9f, \"violations\": %d, \"T_final\": %.9f},",
                tag, r.T_peak, r.violations, r.final))
            open(joinpath(RES, "traj_ctube_$(tag)_julia.csv"), "w") do f
                println(f, "time,c,T,u")
                for k in 1:NSTEPS
                    println(f, @sprintf("%.12e,%.12e,%.12e,%.12e",
                        (k - 1) * TS, r.xs[k, 1], r.xs[k, 2], r.us[k]))
                end
            end
            # parameter-error MC (32 CRN scenarios)
            mc = [one_mc((w_max, ff, i)) for i in 0:31]
            tpk = maximum(m[1] for m in mc)
            vt = sum(m[2] for m in mc)
            tfm = sum(m[3] for m in mc) / 32
            push!(lines, @sprintf("  \"%s_mc\": {\"T_peak_max\": %.9f, \"violations_total\": %d, \"T_final_mean\": %.9f},",
                tag, tpk, vt, tfm))
            println("w=$w_max fb=$ff: Tpk=", @sprintf("%.4f", r.T_peak),
                    " viol=", r.violations, " | mc32: Tpk_max=", @sprintf("%.4f", tpk),
                    " viol=", vt)
            ff || (z_sum += r.final)
        end
    end
    push!(lines, @sprintf("  \"z_sum\": \"%.12f\",", z_sum))
    push!(lines, @sprintf("  \"wall_s\": %.1f", (time_ns() - t0) / 1e9))
    push!(lines, "}")
    open(joinpath(RES, "summary_ctube_julia_h2.json"), "w") do f
        for ln in lines
            println(f, ln)
        end
    end
    println("z_sum=", @sprintf("%.12f", z_sum))
    println("done in ", @sprintf("%.1f", (time_ns() - t0) / 1e9), " s")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
