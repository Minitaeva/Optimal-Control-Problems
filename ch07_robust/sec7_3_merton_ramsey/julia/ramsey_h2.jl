# Ramsey optimal growth (ch7 sec7.3, layer C) - Julia production path.
# Turnpike (analytic); saddle path by shooting on the Pontryagin canonical system
# (fixed-step RK4 integration + bisection on c(0), the ch2 machinery); grid value
# iteration on k with the poverty floor (the ch3-style blind numerics, matching the
# Python section); closed loops from k0 = 1 under both feedbacks.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using Printf, LinearAlgebra

const A_, AK, DELTA, RHO = 0.5, 0.3, 0.05, 0.03
const K0 = 1.0
const TEND = 40.0
const NK = 400
const DT = 0.01
const NC = 60

const KSTAR = (A_ * AK / (RHO + DELTA))^(1.0 / (1.0 - AK))
const CSTAR = A_ * KSTAR^AK - DELTA * KSTAR

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

function canon_rhs(k, c)
    # k is clamped at zero: bisection probes may push the trial states negative
    kp = max(k, 0.0)
    dk = A_ * kp^AK - c - DELTA * kp
    dc = c * (A_ * AK * max(kp, 1e-12)^(AK - 1.0) - RHO - DELTA)
    return (dk, dc)
end

"""Forward integration of the canonical system from (k0, c0); fixed-step RK4."""
function canon_run(k0, c0, t_end, dt)
    n = round(Int, t_end / dt)
    k, c = k0, c0
    for _ in 1:n
        k1 = canon_rhs(k, c)
        k2 = canon_rhs(k + 0.5dt * k1[1], c + 0.5dt * k1[2])
        k3 = canon_rhs(k + 0.5dt * k2[1], c + 0.5dt * k2[2])
        k4 = canon_rhs(k + dt * k3[1], c + dt * k3[2])
        k += dt / 6.0 * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
        c += dt / 6.0 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
        k <= 1e-12 && return -1e-12, c
    end
    return k, c
end

"""Saddle feedback c(k0) by bisection on c(0) (miss = k(60) - k*)."""
function shooting_feedback(k0; dt = 0.001, iters = 50)
    lo, hi = 0.05 * CSTAR, 2.0 * CSTAR
    for _ in 1:iters
        mid = 0.5 * (lo + hi)
        ke, _ = canon_run(k0, mid, 60.0, dt)
        # higher c0 drives k(60) DOWN, so k(60) < k* means the trial c0 is too high
        if ke < KSTAR
            hi = mid
        else
            lo = mid
        end
        hi - lo < 1e-12 && break
    end
    return 0.5 * (lo + hi)
end

"""Grid value iteration on k (poverty floor below KMIN); vectorized transitions."""
function value_iteration()
    KMIN = 0.02 * KSTAR
    KMAX = 3.0 * KSTAR
    KG = collect(range(KMIN, KMAX, length = NK))
    h = KG[2] - KG[1]
    vfloor = log(A_ * KMIN^AK - DELTA * KMIN + 1e-12) / RHO
    disc = exp(-RHO * DT)
    CS = collect(range(0.05 * CSTAR, 2.0 * CSTAR, length = NC))
    V = log.(max.(fill(sum(CS) / length(CS), NK), 1e-9)) ./ RHO
    # transition targets: KP[i,j] = k_i + (A k_i^a - c_j - delta k_i) dt
    KP = [KG[i] + (A_ * KG[i]^AK - CS[j] - DELTA * KG[i]) * DT for i in 1:NK, j in 1:NC]
    below = KP .< KG[1]
    KPc = clamp.(KP, KG[1], KG[end])
    idx = [clamp(searchsortedfirst(KG, KPc[i, j]) - 1, 1, NK - 1) for i in 1:NK, j in 1:NC]
    frac = [(KPc[i, j] - KG[idx[i, j]]) / h for i in 1:NK, j in 1:NC]
    interp_term = (Vv, i, j) -> (1 - frac[i, j]) * Vv[idx[i, j]] + frac[i, j] * Vv[idx[i, j] + 1]
    iters = 0
    Vn = Matrix{Float64}(undef, NK, NC)
    Vmax = Vector{Float64}(undef, NK)
    for iter in 1:60000
        iters = iter
        for j in 1:NC
            lc = log(CS[j]) * DT
            for i in 1:NK
                Vn[i, j] = lc + disc * (below[i, j] ? vfloor :
                            (1 - frac[i, j]) * V[idx[i, j]] + frac[i, j] * V[idx[i, j] + 1])
            end
        end
        for i in 1:NK
            m = Vn[i, 1]
            for j in 2:NC
                m = max(m, Vn[i, j])
            end
            Vmax[i] = m
        end
        dmax = 0.0
        for i in 1:NK
            d = abs(Vmax[i] - V[i])
            d > dmax && (dmax = d)
            V[i] = Vmax[i]
        end
        dmax < 1e-10 && break
    end
    Q = [log(CS[j]) * DT + disc * (below[i, j] ? vfloor : interp_term(V, i, j))
         for i in 1:NK, j in 1:NC]
    cpol = [CS[argmax(Q[i, :])] for i in 1:NK]
    return KG, cpol, iters
end

function main()
    mkpath(RES)
    if "--bench" in ARGS
        ref = nothing
        workers = Threads.nthreads()
        times = Float64[]
        chk = ""
        for _ in 1:3
            t0 = time_ns()
            results = Vector{Float64}(undef, 32)
            Threads.@threads for i in 1:32
                c0 = shooting_feedback(K0)
                k, c = canon_run(K0, c0, TEND, 0.001)
                # accumulate the full trajectory sum (deterministic work unit)
                kk, cc = K0, c0
                ssum = 0.0
                for _ in 1:round(Int, TEND / 0.001)
                    k1 = canon_rhs(kk, cc)
                    k2 = canon_rhs(kk + 0.5e-3 * k1[1], cc + 0.5e-3 * k1[2])
                    k3 = canon_rhs(kk + 0.5e-3 * k2[1], cc + 0.5e-3 * k2[2])
                    k4 = canon_rhs(kk + 1e-3 * k3[1], cc + 1e-3 * k3[2])
                    kk += 1e-3 / 6.0 * (k1[1] + 2k2[1] + 2k3[1] + k4[1])
                    cc += 1e-3 / 6.0 * (k1[2] + 2k2[2] + 2k3[2] + k4[2])
                    ssum += kk + cc
                end
                results[i] = ssum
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
        path = joinpath(RES, "speedup_73b_julia_h2.csv")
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
        return
    end
    t0 = time_ns()
    println("turnpike: k* = ", KSTAR, "  c* = ", CSTAR)

    # saddle feedback at the comparison points + the sampled grid
    cmp_ks = [0.5 * KSTAR, KSTAR, 2.0 * KSTAR]
    saddle = Float64[shooting_feedback(k) for k in cmp_ks]
    println("shooting feedback: c(0.5k*)=", @sprintf("%.6f", saddle[1]),
            " c(k*)=", @sprintf("%.6f", saddle[2]), " c(2k*)=", @sprintf("%.6f", saddle[3]))
    KMIN = 0.02 * KSTAR
    KMAX = 3.0 * KSTAR
    full_ks = [KMIN + (i - 1) * (KMAX - KMIN) / (NK - 1) for i in 1:NK if
               KMIN + (i - 1) * (KMAX - KMIN) / (NK - 1) > 0.15 * KSTAR]
    full_ks = full_ks[1:10:end]
    open(joinpath(RES, "saddle_julia_h2.csv"), "w") do f
        println(f, "k,c_saddle")
        for k in full_ks
            println(f, @sprintf("%.12e,%.12e", k, shooting_feedback(k; dt = 0.002)))
        end
    end

    # grid VI policy + comparison
    KG, cpol, iters = value_iteration()
    open(joinpath(RES, "vi_policy_julia_h2.csv"), "w") do f
        println(f, "k,c_vi")
        for i in 1:NK
            println(f, @sprintf("%.12e,%.12e", KG[i], cpol[i]))
        end
    end
    hstep = KG[2] - KG[1]
    candstep = 2.0 * CSTAR * 0.95 / NC
    diffs = Float64[]
    for (kf, cs_ref) in zip(cmp_ks, saddle)
        iv = searchsortedfirst(KG, kf)
        push!(diffs, cpol[iv] - cs_ref)
    end
    println("VI - shooting diffs: ", [@sprintf("%+.4f", d) for d in diffs],
            " (candidate step ", @sprintf("%.4f", candstep), ")")

    # closed loops from K0 under both feedbacks (dt = 0.01)
    saddle_rows = Dict{Float64,Float64}()
    for k in full_ks
        saddle_rows[k] = shooting_feedback(k; dt = 0.002)
    end
    c_of_k_s = kk -> begin
        best_d = Inf
        best_k = first(keys(saddle_rows))
        for (k, v) in saddle_rows
            d = abs(k - kk)
            if d < best_d
                best_d = d
                best_k = k
            end
        end
        return saddle_rows[best_k]
    end
    c_of_k_v = kk -> begin
        i = clamp(searchsortedfirst(KG, kk), 1, NK - 1)
        t = (kk - KG[i]) / hstep
        return cpol[i] * (1 - t) + cpol[i+1] * t
    end
    traj = Dict{String,Vector{Tuple{Float64,Float64,Float64}}}()
    for (nm, cf) in (("shoot", c_of_k_s), ("vi", c_of_k_v))
        k, c = K0, cf(K0)
        rows = [(0.0, k, c)]
        for i in 1:round(Int, TEND / DT)
            k += (A_ * max(k, 0.0)^AK - c - DELTA * k) * DT
            c = cf(k)
            push!(rows, (i * DT, k, c))
        end
        traj[nm] = rows
        println("closed loop from k0=$K0 [$nm]: k(40)=", @sprintf("%.6f", k),
                " (k* = ", @sprintf("%.6f", KSTAR), ", half grid step ",
                @sprintf("%.4f", 0.5 * hstep), ")")
    end
    open(joinpath(RES, "traj_ramsey_julia_h2.csv"), "w") do f
        println(f, "time,k_shoot,c_shoot,k_vi,c_vi")
        rs, rv = traj["shoot"], traj["vi"]
        for i in 1:100:length(rs)
            println(f, @sprintf("%.12e,%.12e,%.12e,%.12e,%.12e",
                rs[i][1], rs[i][2], rs[i][3], rv[i][2], rv[i][3]))
        end
    end

    zsum = sum(cpol)
    open(joinpath(RES, "summary_ramsey_julia_h2.json"), "w") do f
        println(f, "{")
        println(f, "  \"section\": \"sec7_3_merton_ramsey (Ramsey)\",")
        println(f, "  \"platform\": \"julia\",")
        println(f, @sprintf("  \"turnpike\": {\"k_star\": %.9f, \"c_star\": %.9f},", KSTAR, CSTAR))
        println(f, @sprintf("  \"shooting_feedback\": [%.9f, %.9f, %.9f],", saddle...))
        println(f, @sprintf("  \"vi_vs_shooting\": [%.9f, %.9f, %.9f],", diffs...))
        println(f, @sprintf("  \"vi_iters\": %d, \"vi_candidate_step\": %.9f, \"h_step\": %.9f,",
            iters, candstep, hstep))
        println(f, @sprintf("  \"k_end_shooting\": %.9f, \"k_end_vi\": %.9f,",
            traj["shoot"][end][2], traj["vi"][end][2]))
        println(f, @sprintf("  \"z_sum\": \"%.12f\",", zsum))
        println(f, @sprintf("  \"wall_s\": %.1f", (time_ns() - t0) / 1e9))
        println(f, "}")
    end
    println("z_sum=", @sprintf("%.12f", zsum))
    println("done in ", @sprintf("%.1f", (time_ns() - t0) / 1e9), " s")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
