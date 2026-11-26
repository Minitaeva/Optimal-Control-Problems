# Merton portfolio problem (ch7 sec7.3, layers A-B) - Julia production path.
# The CRRA homogeneity reduction, the g(sigma) value iteration on a sigma grid,
# the Feynman-Kac Monte Carlo cross-check, and the policy parameterization
# optimized by an own deterministic Nelder-Mead on the CRN Monte Carlo objective.
# The CRN streams are DETERMINISTIC: Halton bases 2/3 + Box-Muller, identical on
# all platforms (the platform-independent common-random-numbers protocol).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using Printf, LinearAlgebra, Statistics

const R, MU, RHO = 0.02, 0.08, 0.05
const SIG0, SBAR, THETA, XI = 0.25, 0.25, 2.0, 0.05
const AMAX = 3.0
const NS = 201
const SGRID = collect(range(0.05, 0.80, length = NS))
const DT = 0.01
const XG = [-2.8569700342, -1.3556262383, 0.0, 1.3556262383, 2.8569700342]
const WG = [0.0112574113, 0.2220759220, 0.5333333333, 0.2220759220, 0.0112574113]
const NMCT, NPMT, DTMC = 20.0, 4096, 0.005
const NMSTEPS = round(Int, NMCT / DTMC)

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

invest_foc(sig) = clamp((MU - R) / sig^2, 0.0, AMAX)

function drift_term(sig)
    a = invest_foc(sig)
    return R + a * (MU - R) - a^2 * sig^2 / 2.0
end

const STRIDE_JL = 7919   # prime stride on the flat (path, step) index (see python)
function halton_block(npath, steps, base, start = 0)
    # vectorized radical-inverse (digit loop over the whole block at once)
    n = npath * steps
    k = start .+ STRIDE_JL .* collect(1:n)
    out = zeros(n)
    f = 1.0 / base
    while any(k .> 0)
        out .+= f .* (k .% base)
        k = k .÷ base
        f /= base
    end
    return reshape(out, npath, steps)
end

function box_muller(u1, u2)
    # radius from u1, angle from u2 (the Python convention; keep the pairing fixed)
    u1c = clamp.(u1, 1e-300, 1.0)
    r = sqrt.(-2.0 .* log.(u1c))
    return r .* cos.(2pi .* u2), r .* sin.(2pi .* u2)
end

const GOLD_U = 0x9E3779B97F4A7C15
const M1_U = 0xBF58476D1CE4E5B9
const M2_U = 0x94D049BB133111EB

"""Two SplitMix64 rounds per state (vectorized uint64, wraps like hardware);
returns the advanced states and two 53-bit uniforms per state. Path SIMULATION
uses a true PRNG: quasi-random sequences balance their partial sums and kill
the diffusion (documented in the chapter)."""
function splitmix_normals(states)
    s1 = states .+ GOLD_U
    z1 = xor.(s1, s1 .>> 30) .* M1_U
    z1 = xor.(z1, z1 .>> 27) .* M2_U
    z1 = xor.(z1, z1 .>> 31)
    s2 = s1 .+ GOLD_U
    z2 = xor.(s2, s2 .>> 30) .* M1_U
    z2 = xor.(z2, z2 .>> 27) .* M2_U
    z2 = xor.(z2, z2 .>> 31)
    u1 = min.(Float64.(z1 .>> 11) / 2.0^53, 1.0 - 1e-16)
    u2 = min.(Float64.(z2 .>> 11) / 2.0^53, 1.0 - 1e-16)
    return s2, u1, u2
end

"""Euler-Maruyama paths; normals from the per-path SplitMix64 streams."""
function mc_paths(alpha_of, cw_of, seed, npath, sig_stoch::Bool)
    steps = round(Int, NMCT / DTMC)
    sq = sqrt(DTMC)
    states = UInt64(seed) .* UInt64(2)^32 .+ UInt64.(2 .* collect(1:npath) .- 1)
    W = ones(npath)
    S = fill(SIG0, npath)
    U = zeros(npath)
    for k in 1:steps
        states, u1, u2 = splitmix_normals(states)
        r = sqrt.(-2.0 .* log.(u1))
        n1 = r .* cos.(2pi .* u2)
        n2v = r .* sin.(2pi .* u2)
        a = alpha_of.(S)
        c = cw_of.(S) .* W
        U .+= exp(-RHO * (k - 1) * DTMC) .* log.(max.(c, 1e-300)) .* DTMC
        W = W .+ ((R .+ a .* (MU - R)) .* W .- c) .* DTMC .+
            a .* S .* W .* sq .* n1
        if sig_stoch
            S = S .+ THETA .* (SBAR .- S) .* DTMC .+ XI .* sq .* n2v
            S = clamp.(S, 0.02, 1.5)
        end
    end
    U .+= exp(-RHO * NMCT) .* log.(max.(W, 1e-300))
    return U, W
end

function interp_grid(V, s)
    s < SGRID[1] && return V[1]
    s > SGRID[end] && return V[end]
    i = min(searchsortedfirst(SGRID, s) - 1, NS - 1)
    t = (s - SGRID[i]) / (SGRID[i+1] - SGRID[i])
    return V[i] * (1 - t) + V[i+1] * t
end

"""g(sigma) by discounted value iteration on the sigma grid."""
function value_iteration_g()
    src = log(RHO) .+ [(drift_term(s) - RHO) / RHO for s in SGRID]
    disc = exp(-RHO * DT)
    M = zeros(NS, NS)
    sq = sqrt(DT)
    for i in 1:NS, (xg, wgt) in zip(XG, WG)
        sp = clamp(SGRID[i] + THETA * (SBAR - SGRID[i]) * DT + XI * sq * xg,
                   SGRID[1], SGRID[end])
        j = clamp(searchsortedfirst(SGRID, sp) - 1, 1, NS - 1)
        t = (sp - SGRID[j]) / (SGRID[j+1] - SGRID[j])
        M[i, j] += wgt * (1 - t)
        M[i, j+1] += wgt * t
    end
    g = zeros(NS)
    Mg = zeros(NS)
    for _ in 1:60000
        mul!(Mg, M, g)
        g .= src .* DT .+ disc .* Mg
    end
    return g, src
end

function feynman_kac_mc(g, src)
    npt, tmc, dtmc = 20000, 60.0, 0.005
    steps = round(Int, tmc / dtmc)
    sq = sqrt(dtmc)
    chunk = 500                      # path chunk: bounds the temporary arrays
    acc_total = 0.0
    acc2_total = 0.0
    for c0 in 1:chunk:npt
        n = min(chunk, npt - c0 + 1)
        u2 = halton_block(n, steps, 2, c0 - 1)
        u3 = halton_block(n, steps, 3, c0 - 1)
        _, n2 = box_muller(u2, u3)
        S = fill(SBAR, n)
        acc = zeros(n)
        for k in 1:steps
            for i in 1:n
                acc[i] += exp(-RHO * (k - 1) * dtmc) * interp_grid(src, S[i]) * dtmc
            end
            S = S .+ THETA .* (SBAR .- S) .* dtmc .+ XI .* sq .* n2[:, k]
            S = clamp.(S, 0.02, 1.5)
        end
        for i in 1:n
            acc[i] += exp(-RHO * tmc) * interp_grid(g, S[i])
        end
        m = sum(acc) / n
        acc_total += sum(acc)
        acc2_total += sum(v -> (v - m)^2 * (n / npt), acc)
    end
    m = acc_total / npt
    sd = sqrt(acc2_total / npt)
    return m, 1.96 * sd / sqrt(npt)
end

# ---------------- policy parameterization (Chebyshev) ----------------
function cheb_design_matrix(sig::Vector{Float64}, deg)
    z = 2.0 .* (sig .- SGRID[1]) ./ (SGRID[end] - SGRID[1]) .- 1.0
    cols = Vector{Vector{Float64}}([ones(length(z)), z])
    for i in 3:deg+1
        push!(cols, 2.0 .* z .* cols[i-1] .- cols[i-2])
    end
    return hcat(cols[1:deg+1]...)
end

function cheb_eval(theta, s::Float64, deg)
    z = 2.0 * (s - SGRID[1]) / (SGRID[end] - SGRID[1]) - 1.0
    Tm1, T = 1.0, z
    val = theta[1] + theta[2] * z
    for i in 3:deg+1
        Tm1, T = T, 2.0 * z * T - Tm1
        val += theta[i] * T
    end
    return val
end

function build_policy(theta, deg)
    na = deg + 1
    theta_a = theta[1:na]
    theta_c = theta[na+1:2na]
    return (s -> clamp(cheb_eval(theta_a, s, deg), 0.0, AMAX)),
           (s -> exp(clamp(cheb_eval(theta_c, s, deg), -7.0, 1.0)))
end

function crn_objective(theta, deg, npath = 512)
    a_of, c_of = build_policy(theta, deg)
    U, _ = mc_paths(a_of, c_of, 7, npath, true)
    return -sum(U) / npath
end

"""Deterministic textbook Nelder-Mead (identical implementation on all platforms)."""
function own_nelder_mead(f, x0; step = 0.05, tol = 1e-7, max_iter = 250)
    n = length(x0)
    xs = [collect(Float64, x0)]
    for i in 1:n
        p = collect(Float64, x0)
        p[i] += step
        push!(xs, p)
    end
    vals = Float64[f(x) for x in xs]
    it = 0
    for iter in 1:max_iter
        it = iter
        ord = sortperm(vals)
        xs = xs[ord]; vals = vals[ord]
        vals[end] - vals[1] < tol && break
        centroid = sum(xs[1:n]) ./ n
        xr = centroid .+ (centroid .- xs[end])
        fr = f(xr)
        if fr < vals[1]
            xe = centroid .+ 2.0 .* (centroid .- xs[end])
            fe = f(xe)
            if fe < fr
                xs[end] = xe; vals[end] = fe
            else
                xs[end] = xr; vals[end] = fr
            end
        elseif fr < vals[n]
            xs[end] = xr; vals[end] = fr
        else
            xc = centroid .+ 0.5 .* (xs[end] .- centroid)
            fc = f(xc)
            if fc < vals[end]
                xs[end] = xc; vals[end] = fc
            else
                for i in 2:n+1
                    xs[i] = xs[1] .+ 0.5 .* (xs[i] .- xs[1])
                    vals[i] = f(xs[i])
                end
            end
        end
    end
    ord = sortperm(vals)
    return xs[ord[1]], vals[ord[1]], it
end

function main()
    mkpath(RES)
    if "--bench" in ARGS
        # parallel bench: 32 path blocks of the optimized policy (Threads)
        theta = Float64[]
        for line in eachline(joinpath(RES, "theta_star_julia.csv"))
            push!(theta, parse(Float64, strip(line)))
        end
        deg = (length(theta) / 2 |> Int) - 1   # infer the policy degree from the file
        tasks = [(theta, deg, 9000 + i, NPMT / 32) for i in 0:31]
        ref = nothing
        workers = Threads.nthreads()
        times = Float64[]
        chk = ""
        for _ in 1:3
            t0 = time_ns()
            results = Vector{Float64}(undef, 32)
            Threads.@threads for i in 1:32
                th, dg, sd, np = tasks[i]
                a_of, c_of = build_policy(th, dg)
                U, W = mc_paths(a_of, c_of, sd, Int(np), true)
                results[i] = sum(log.(max.(W, 1e-300)))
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
        path = joinpath(RES, "speedup_73_julia_h2.csv")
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
    # ---------------- layer A: constant sigma analytics + MC ----------------
    a_star = (MU - R) / SIG0^2
    println("layer A: alpha* = ", a_star, " (analytic), c/w = rho = ", RHO)
    U0, W0 = mc_paths(s -> a_star, s -> RHO, 20260704, 4096, false)
    g0 = (log(RHO) + (R + a_star * (MU - R) - a_star^2 * SIG0^2 / 2.0 - RHO) / RHO) / RHO
    println("layer A: V(1) analytic = ", g0, ", MC finite-horizon U = ", sum(U0) / 4096)

    # ---------------- layer B i: g(sigma) VI + Feynman-Kac MC ----------------
    g, src = value_iteration_g()
    fk, fkc = feynman_kac_mc(g, src)
    open(joinpath(RES, "g_sigma_julia_h2.csv"), "w") do f
        println(f, "sigma,g")
        for i in 1:NS
            println(f, @sprintf("%.12e,%.12e", SGRID[i], g[i]))
        end
    end
    println("layer B: g(sbar) = ", interp_grid(g, SBAR), ", Feynman-Kac MC = ",
            fk, " +- ", fkc)

    # ---------------- layer B ii: policy parameterization + Nelder-Mead ----------------
    deg = 1   # linear-in-z policy class (deg 3 overfits the quasi-random CRN sample)
    theta0 = zeros(2 * (deg + 1))
    theta0[1] = (MU - R) / SBAR^2
    theta0[deg+2] = log(RHO)
    progress = Float64[]
    theta_star, val_star, nit = own_nelder_mead(theta0; step = 0.02) do th
        v = crn_objective(th, deg)
        push!(progress, v)
        return v
    end
    open(joinpath(RES, "theta_star_julia_h2.csv"), "w") do f
        for v in theta_star
            println(f, @sprintf("%.12e", v))
        end
    end
    open(joinpath(RES, "nm_progress_julia_h2.csv"), "w") do f
        println(f, "iter,objective")
        for (i, v) in enumerate(progress)
            println(f, i, ",", @sprintf("%.10f", v))
        end
    end
    a_of, c_of = build_policy(theta_star, deg)
    println("layer B: Nelder-Mead ", nit, " iters, CRN objective ", -val_star)
    sels = [1, 51, 101, 151, 201]
    open(joinpath(RES, "policies_julia_h2.csv"), "w") do f
        println(f, "sigma,alpha_foc,alpha_poly,cw_foc,cw_poly")
        for i in sels
            s = SGRID[i]
            println(f, @sprintf("%.12e,%.12e,%.12e,%.12e,%.12e",
                s, invest_foc(s), a_of(s), RHO, c_of(s)))
        end
    end
    err_a = maximum(abs(invest_foc(SGRID[i]) - a_of(SGRID[i])) for i in sels)
    err_c = maximum(abs(RHO - c_of(SGRID[i])) for i in sels)
    println("layer B: policy agreement alpha ", err_a, ", c/w ", err_c)

    # ---------------- wealth distributions under three policies ----------------
    dists = Dict{String,Vector{Float64}}()
    for (name, pa, pc) in (("analytic", s -> invest_foc(s), s -> RHO),
                           ("parameterized", s -> a_of(s), s -> c_of(s)),
                           ("allbond", s -> 0.0, s -> RHO))
        ws = Float64[]
        for sd in 11:14
            _, W = mc_paths(pa, pc, sd, Int(NPMT / 4), true)
            append!(ws, W)
        end
        qs = [quantile(ws, q) for q in (0.05, 0.25, 0.50, 0.75, 0.95)]
        dists[name] = qs
        println("wealth[$name]: q5=", @sprintf("%.3f", qs[1]), " q50=",
                @sprintf("%.3f", qs[3]), " q95=", @sprintf("%.3f", qs[5]))
    end
    open(joinpath(RES, "wealth_dist_julia_h2.csv"), "w") do f
        println(f, "analytic,parameterized,allbond")
        for i in 1:5
            println(f, @sprintf("%.12e,%.12e,%.12e",
                dists["analytic"][i], dists["parameterized"][i], dists["allbond"][i]))
        end
    end

    zsum = sum(SGRID[i] * g[i] for i in 1:NS)
    open(joinpath(RES, "summary_merton_julia_h2.json"), "w") do f
        println(f, "{")
        println(f, "  \"section\": \"sec7_3_merton_ramsey (Merton)\",")
        println(f, "  \"platform\": \"julia\",")
        println(f, @sprintf("  \"layerA\": {\"alpha_star\": %.6f, \"c_over_w\": %.4f, \"V_analytic_w1\": %.6f},",
            a_star, RHO, g0))
        println(f, @sprintf("  \"layerB_vi\": {\"g_at_sbar\": %.6f, \"feynman_kac\": %.6f, \"feynman_kac_ci\": %.6f, \"vi_iters\": 60000, \"dt\": 0.01, \"n_grid\": %d},",
            interp_grid(g, SBAR), fk, fkc, NS))
        println(f, @sprintf("  \"layerB_nm\": {\"deg\": %d, \"iters\": %d, \"objective\": %.6f, \"alpha_max_err\": %.6f, \"cw_max_err\": %.6f, \"theta_file\": \"theta_star.csv\"},",
            deg, nit, -val_star, err_a, err_c))
        print(f, "  \"wealth_percentiles\": {")
        print(f, "\"analytic\": [", join([@sprintf("%.6f", v) for v in dists["analytic"]], ", "), "], ")
        print(f, "\"parameterized\": [", join([@sprintf("%.6f", v) for v in dists["parameterized"]], ", "), "], ")
        print(f, "\"allbond\": [", join([@sprintf("%.6f", v) for v in dists["allbond"]], ", "), "]},\n")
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
