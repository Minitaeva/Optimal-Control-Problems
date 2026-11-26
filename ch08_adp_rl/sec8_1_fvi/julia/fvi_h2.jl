# Fitted value iteration for the pendulum (ch8 sec 8.1) - Julia production path.
#
# The Bellman operator is the chapter-3 one (forward Euler, zero-order-held torque),
# but the value is carried by function approximators fitted on quasi-random states:
# (a) a partition-of-unity RBF network fitted by linear least squares (an averager in
# the sense of Gordon), (b) an MLP trained by Adam -- by Flux (the Julia production
# stack) and by an own Julia implementation (the cross-platform anchor, bit-comparable
# with the Python and C# own implementations). The problem is the discounted
# minimum-time task WITHOUT the chapter-3 failure cliff: gamma = 0.98, V in
# [0, 0.05/(1-gamma)], and every fit is projected onto that known range.
#
# Modes: default "full" (ladders + rollouts + ethalon files), "parallel W"
# (backup-target batch over the frozen states, W in {1,2,4,8,12,16,20,24}, median of 3).
#
# NOTE: run with `julia -t W fvi_h2.jl parallel W` so Threads.nthreads() == W.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using LinearAlgebra
using Printf
using Statistics

const GAMMA = 0.98
const STEP_COST = 0.05
const VUB = STEP_COST / (1.0 - GAMMA)     # the known value range of the no-cliff problem
const FAILURE = 100.0                     # ch3 constant, quoted for the cliff experiment only
const WMAX, TARGET_TH, TARGET_W = 8.0, 0.15, 0.5
const UMAX = 3.0
const TS, DT_SIM = 0.05, 0.005
const NS = 6000
const NU = 21
const NSWEEP_RBF, NSWEEP_MLP, MLP_EPOCHS = 60, 30, 100
const NTH_C, NW_C = 21, 17
const RBF_S_TH, RBF_S_W = 0.5, 1.8
const SEED = 20260704

# grid points in the SAME arithmetic order as np.linspace(-UMAX, UMAX, NU):
# start + j*step with step = (stop-start)/(n-1)
const US = -UMAX .+ (0:NU - 1) .* (2 * UMAX / (NU - 1))

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

wrap(t) = mod(t + pi, 2.0 * pi) - pi

in_target(x) = abs(x[1]) <= TARGET_TH && abs(x[2]) <= TARGET_W

rhs(x, u) = [x[2], (u - 0.1 * x[2] + 4.905 * sin(x[1])) / 0.25]

function rk4_substeps(x, u, nsub)
    h = TS / nsub
    for _ in 1:nsub
        a = rhs(x, u); b = rhs(x .+ h .* a ./ 2, u)
        c = rhs(x .+ h .* b ./ 2, u); d = rhs(x .+ h .* c, u)
        x = x .+ h .* (a .+ 2 .* b .+ 2 .* c .+ d) ./ 6
        x[1] = wrap(x[1])
    end
    return x
end

function halton(n, base; start = 0)
    out = zeros(n)
    for i in (start + 1):(start + n)
        f, r, k = 1.0, 0.0, i
        while k > 0
            f /= base
            r += f * (k % base)
            k = div(k, base)
        end
        out[i - start] = r
    end
    return out
end

# ---------------- deterministic SplitMix64 streams (ch5-ch7 conventions) --------
const GOLD = 0x9E3779B97F4A7C15
const M1C = 0xBF58476D1CE4E5B9
const M2C = 0x94D049BB133111EB

function seed_states(seed::Integer, n)
    base = UInt64(seed) << UInt64(32)
    return base .+ UInt64.(1:n)
end

function splitmix_uniforms(states::Vector{UInt64})
    s1 = states .+ GOLD
    z1 = (s1 .⊻ (s1 .>> 30)) .* M1C
    z1 = (z1 .⊻ (z1 .>> 27)) .* M2C
    z1 = z1 .⊻ (z1 .>> 31)
    u1 = Float64.(z1 .>> 11) ./ 2.0^53
    return s1, min.(u1, 1.0 - 1e-16)
end

function perm_rng(n, seed)
    _, u = splitmix_uniforms(seed_states(seed, n))
    return sortperm(u; alg = Base.Sort.MergeSort)   # stable, as np.argsort(kind="stable")
end

function sample_states(n)
    h1 = halton(n, 2; start = 1); h2 = halton(n, 3; start = 1)
    return [(-pi .+ 2 * pi .* h1) (-WMAX .+ 2 * WMAX .* h2)]
end

function transition_bank(X)
    """Per-u next states (Euler model, as ch3) with the goal masks."""
    th, w = X[:, 1], X[:, 2]
    thn = wrap.(th .+ TS .* w)
    wn0 = w .+ TS .* (-0.1 .* w .+ 4.905 .* sin.(th)) ./ 0.25
    banks = []
    for u in US
        wn = wn0 .+ TS .* u ./ 0.25
        goal = (abs.(thn) .<= TARGET_TH) .& (abs.(wn) .<= TARGET_W)
        push!(banks, ([thn wn], goal))
    end
    return banks
end

function backup(banks, vnext_list)
    """min over the u-grid of c + gamma V(x'); vnext_list[j] = V at bank j's next states."""
    best = fill(Inf, length(banks[1][2]))
    for j in 1:NU
        vn = ifelse.(banks[j][2], 0.0, clamp.(vnext_list[j], 0.0, VUB))
        best = min.(best, STEP_COST .+ GAMMA .* vn)
    end
    return best
end

# ---------------- ladder (a): partition-of-unity RBF ----------------
# centers in the SAME linear order as the Python row-major ravel: th-major, w-minor
const THC = -pi .+ (0:NTH_C - 1) .* 2 .* pi ./ NTH_C   # (arange*2*pi)/NTH_C, as numpy
const WC_ = -WMAX .+ (0:NW_C - 1) .* (2 * WMAX / (NW_C - 1))
const CT = [THC[i] for i in 1:NTH_C for j in 1:NW_C]
const CW = [WC_[j] for i in 1:NTH_C for j in 1:NW_C]
const NCTR = NTH_C * NW_C

function rbf_features(X)
    n = size(X, 1)
    Phi = Matrix{Float64}(undef, n, NCTR)
    for i in 1:n
        dth = (X[i, 1] .- CT) ./ RBF_S_TH
        dw = (X[i, 2] .- CW) ./ RBF_S_W
        row = @views exp.(-0.5 .* (dth .^ 2 .+ dw .^ 2))
        Phi[i, :] .= row ./ sum(row)
    end
    return Phi
end

function rbf_ladder(X, banks, sweeps)
    PhiX = rbf_features(X)
    Gram = PhiX' * PhiX + 1e-9 * Matrix(I, NCTR, NCTR)
    PhiNext = [Float32.(rbf_features(b[1])) for b in banks]
    c = zeros(NCTR)
    hist = []
    for it in 0:(sweeps - 1)
        t = backup(banks, [PhiNext[j] * c for j in 1:NU])
        c = Gram \ (PhiX' * t)
        if it % 10 == 0 || it == sweeps - 1
            push!(hist, (it, Float64(mean(abs.(t .- PhiX * c)))))
        end
    end
    Vf = Z -> rbf_features(Z) * c
    return c, Vf, hist
end

# ---------------- own Julia MLP (the cross-platform anchor) ----------------
mutable struct OwnMLP
    W::Vector{Matrix{Float64}}
    b::Vector{Vector{Float64}}
    mW::Vector{Matrix{Float64}}
    vW::Vector{Matrix{Float64}}
    mb::Vector{Vector{Float64}}
    vb::Vector{Vector{Float64}}
    cache::Vector{Matrix{Float64}}
    t::Int
end

function OwnMLP(seed)
    dims = [3, 32, 32, 1]
    npar = sum(dims[l] * dims[l + 1] + dims[l + 1] for l in 1:3)
    _, uu = splitmix_uniforms(seed_states(seed, npar))
    vals = 2.0 .* uu .- 1.0
    W, b, idx = [], [], 1
    for l in 1:3
        # row-major reshape (out, in), exactly like numpy/torch C-order
        Wl = [vals[idx + p * dims[l] + q] * sqrt(1.0 / dims[l])
              for p in 0:(dims[l + 1] - 1), q in 0:(dims[l] - 1)]
        push!(W, Wl)
        idx += dims[l] * dims[l + 1]
        push!(b, zeros(dims[l + 1]))
        idx += dims[l + 1]
    end
    OwnMLP(W, b, [zeros(size(w)) for w in W], [zeros(size(w)) for w in W],
           [zeros(length(bb)) for bb in b], [zeros(length(bb)) for bb in b],
           Matrix{Float64}[], 0)
end

function forward!(net::OwnMLP, X)
    net.cache = [X]
    a = X
    for l in 1:2
        a = tanh.(a * net.W[l]' .+ net.b[l]')
        push!(net.cache, a)
    end
    return a * net.W[3]' .+ net.b[3]'
end

function backward!(net::OwnMLP, dOut)
    gradsW = [zeros(size(net.W[l])) for l in 1:3]
    gradsB = [zeros(length(net.b[l])) for l in 1:3]
    d = dOut
    for l in 3:-1:1
        gradsW[l] .= d' * net.cache[l]
        gradsB[l] .= vec(sum(d, dims = 1))
        if l > 1
            d = (d * net.W[l]) .* (1.0 .- net.cache[l] .^ 2)
        end
    end
    return gradsW, gradsB
end

function adam_step!(net::OwnMLP, gradsW, gradsB; lr = 3e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8)
    net.t += 1
    c1 = 1.0 - b1^net.t
    c2 = 1.0 - b2^net.t
    for l in 1:3
        for (g, p, m, v) in ((gradsW[l], net.W[l], net.mW[l], net.vW[l]),
                             (gradsB[l], net.b[l], net.mb[l], net.vb[l]))
            m .= b1 .* m .+ (1.0 - b1) .* g
            v .= b2 .* v .+ (1.0 - b2) .* g .* g
            p .-= lr .* (m ./ c1) ./ (sqrt.(v ./ c2) .+ eps)
        end
    end
end

feats_of(X) = [sin.(X[:, 1]) cos.(X[:, 1]) X[:, 2]]

function mlp_ladder_own(X, banks, sweeps; epochs = MLP_EPOCHS, seed = SEED)
    net = OwnMLP(seed)
    feats = feats_of(X)
    bank_feats = [feats_of(b[1]) for b in banks]
    tgt = zeros(size(X, 1))
    hist = []
    n = size(X, 1)
    for it in 0:(sweeps - 1)
        pp = perm_rng(n, seed * 1000 + it)
        for _ep in 1:epochs
            i0 = 1
            while i0 <= n
                mb = pp[i0:min(i0 + 512 - 1, n)]
                out = forward!(net, feats[mb, :])
                gw, gb = backward!(net,
                                   2.0 .* (out .- reshape(tgt[mb], :, 1)) ./ length(mb))
                adam_step!(net, gw, gb)
                i0 += 512
            end
        end
        vnext = [vec(forward!(net, f)) for f in bank_feats]
        tgt = backup(banks, vnext)
        if it % 10 == 0 || it == sweeps - 1
            push!(hist, (it, Float64(mean(abs.(tgt .- vec(forward!(net, feats)))))))
        end
    end
    Vf = Z -> vec(forward!(net, feats_of(Z)))
    return net, Vf, hist
end

# ---------------- Flux MLP (the Julia production stack) ----------------
using Flux

function mlp_ladder_flux(X, banks, sweeps; epochs = MLP_EPOCHS, seed = SEED)
    model = Chain(Dense(3, 32, tanh), Dense(32, 32, tanh), Dense(32, 1))
    # identical splitmix init as torch: W row-major (out, in) scaled sqrt(1/in), b zero
    npar = 3 * 32 + 32 + 32 * 32 + 32 + 32 * 1 + 1
    _, uu = splitmix_uniforms(seed_states(seed, npar))
    vals = 2.0 .* uu .- 1.0
    idx = 1
    for layer in (model[1], model[2], model[3])
        din = size(layer.weight, 2); dout = size(layer.weight, 1)
        for p in 0:(dout - 1), q in 0:(din - 1)
            layer.weight[p + 1, q + 1] = Float32(vals[idx + p * din + q] * sqrt(1.0 / din))
        end
        idx += din * dout
        fill!(layer.bias, 0.0f0)
        idx += dout
    end
    opt = Flux.setup(Adam(3f-3), model)
    feats = Float32.(feats_of(X))
    bank_feats = [Float32.(feats_of(b[1])) for b in banks]
    tgt = zeros(size(X, 1))
    hist = []
    n = size(X, 1)
    for it in 0:(sweeps - 1)
        yt = Float32.(tgt)
        for _ep in 1:epochs
            pp = perm_rng(n, seed * 1000 + it)
            i0 = 1
            while i0 <= n
                mb = pp[i0:min(i0 + 512 - 1, n)]
                Flux.train!(model, [(feats[mb, :]', reshape(yt[mb], 1, :))], opt) do m, x, y
                    mean((m(x) .- y) .^ 2)
                end
                i0 += 512
            end
        end
        vnext = [vec(Float64.(model(f'))) for f in bank_feats]
        tgt = backup(banks, vnext)
        if it % 10 == 0 || it == sweeps - 1
            push!(hist, (it, Float64(mean(abs.(tgt .- vec(Float64.(model(feats'))))))))
        end
    end
    Vf = Z -> vec(Float64.(model(Float32.(feats_of(Z))')))
    return model, Vf, hist
end

function eval_grid(; nth = 101, nw = 81)
    th = -pi .+ (0:nth - 1) .* 2 .* pi ./ nth   # (arange*2*pi)/nth, as numpy
    w = -WMAX .+ (0:nw - 1) .* (2 * WMAX / (nw - 1))
    grid = hcat([th[i] for i in 1:nth for j in 1:nw],
                [w[j] for i in 1:nth for j in 1:nw])
    return grid, (nth, nw)
end

function rollout(Vf; x0 = (-pi, 0.0), max_steps = 400)
    x = Float64[x0[1], x0[2]]
    rows = Vector{Vector{Float64}}()
    for k in 0:(max_steps - 1)
        if in_target(x)
            return rows, x, true
        end
        banks = transition_bank(reshape(x, 1, 2))
        best, bu = Inf, 0.0
        for (j, u) in enumerate(US)
            xn, goal = banks[j][1][1, :], banks[j][2][1]
            vn = goal ? 0.0 : clamp(Vf(reshape(xn, 1, 2))[1], 0.0, VUB)
            val = STEP_COST + GAMMA * vn
            if val < best
                best, bu = val, u
            end
        end
        push!(rows, [k * TS, wrap(x[1]), x[2], bu])
        x = rk4_substeps(x, bu, 10)
    end
    return rows, x, in_target(x)
end

# ---------------- parallel backup benchmark (the section's parallel artifact) ----
const NS_PAR = 24000

function backup_chunk_range(X, c, lo, hi)
    """Backup targets for states [lo, hi) under the frozen RBF weights."""
    banks = transition_bank(X[lo:hi, :])
    PhiNext = [Float32.(rbf_features(b[1])) for b in banks]
    t = backup(banks, [PhiNext[j] * c for j in 1:NU])
    return t
end

function parallel_benchmark(X, c, workers, reps = 3)
    n = size(X, 1)
    spans = [(n * k ÷ workers + 1, n * (k + 1) ÷ workers) for k in 0:(workers - 1)]
    times = Float64[]
    checksum = nothing
    for _ in 1:reps
        t0 = time_ns()
        chunks = Vector{Vector{Float64}}(undef, workers)
        Threads.@threads for k in 1:workers
            lo, hi = spans[k]
            chunks[k] = backup_chunk_range(X, c, lo, hi)
        end
        push!(times, (time_ns() - t0) / 1e9)
        all_t = reduce(vcat, chunks)
        s = Float64(sum(sort(all_t)))
        checksum = checksum === nothing ? s : checksum
        @assert abs(s - checksum) < 1e-9 "checksum changed with worker count"
    end
    return Statistics.median(times), checksum
end

const M_RT = r"rollout_time\":\s*([-0-9.eE+]+)"

function ch3_grid_rollout_time()
    p = joinpath(HERE, "..", "..", "..", "ch03_dp", "sec3_1_pendulum", "results",
                 "summary.json")
    m = match(M_RT, read(p, String))
    return parse(Float64, m[1])
end

function save_csv(fname, mat; header = nothing)
    open(joinpath(RES, fname), "w") do f
        if header !== nothing
            println(f, header)
        end
        for i in 1:size(mat, 1)
            for j in 1:size(mat, 2)
                print(f, @sprintf("%.18e", mat[i, j]), j == size(mat, 2) ? "\n" : ",")
            end
        end
    end
end

grid_to_mat(V, nth, nw) = permutedims(reshape(V, nw, nth))   # row i = th_i, col j = w_j

function main(mode, workers_arg)
    mkpath(RES)
    X = sample_states(NS)
    banks = transition_bank(X)

    if mode == "parallel"
        workers = workers_arg
        # the FROZEN RBF weights: the section-level ethalon c_rbf.csv (Python), so the
        # checksum is directly comparable across platforms
        c = [parse(Float64, strip(line)) for line in eachline(joinpath(RES, "c_rbf.csv"))]
        Xp = sample_states(NS_PAR)
        secs, checksum = parallel_benchmark(Xp, c, workers)
        open(joinpath(RES, "parallel_fvi_$(workers)_julia_h2.json"), "w") do f
            println(f, "{")
            println(f, "  \"workers\": $workers,")
            @printf(f, "  \"seconds\": %.6f,\n", secs)
            @printf(f, "  \"checksum\": %.12f,\n", checksum)
            println(f, "  \"n_states\": $NS_PAR")
            println(f, "}")
        end
        println("workers=$workers seconds=", @sprintf("%.3f", secs),
                " checksum=", @sprintf("%.12f", checksum))
        return
    end

    t0 = time_ns()
    c, Vf_rbf, hist_rbf = rbf_ladder(X, banks, NSWEEP_RBF)
    open(joinpath(RES, "c_rbf_julia_h2.csv"), "w") do f
        for x in c
            println(f, @sprintf("%.18e", x))
        end
    end
    rows_rbf, _xf_rbf, ok_rbf = rollout(Vf_rbf)
    grid, (nth, nw) = eval_grid()
    save_csv("value_rbf_julia_h2.csv", grid_to_mat(clamp.(Vf_rbf(grid), 0.0, VUB), nth, nw))

    net_own, Vf_own, hist_own = mlp_ladder_own(X, banks, NSWEEP_MLP)
    rows_own, _xf_own, ok_own = rollout(Vf_own)
    save_csv("value_mlp_own_julia_h2.csv",
             grid_to_mat(clamp.(Vf_own(grid), 0.0, VUB), nth, nw))

    _model_flux, Vf_flux, hist_flux = mlp_ladder_flux(X, banks, NSWEEP_MLP)
    rows_flux, _xf_flux, ok_flux = rollout(Vf_flux)
    save_csv("value_mlp_flux_julia_h2.csv",
             grid_to_mat(clamp.(Vf_flux(grid), 0.0, VUB), nth, nw))

    elapsed = (time_ns() - t0) / 1e9
    save_csv("rollout_rbf_julia_h2.csv", reduce(hcat, rows_rbf)';
             header = "time,theta,omega,torque")
    save_csv("rollout_mlp_own_julia_h2.csv", reduce(hcat, rows_own)';
             header = "time,theta,omega,torque")
    save_csv("rollout_mlp_flux_julia_h2.csv", reduce(hcat, rows_flux)';
             header = "time,theta,omega,torque")
    open(joinpath(RES, "residual_history_julia_h2.csv"), "w") do f
        println(f, "sweep,residual_mean,ladder")
        for (it, m) in hist_rbf
            @printf(f, "%d,%.18e,0\n", it, m)
        end
        for (it, m) in hist_own
            @printf(f, "%d,%.18e,1\n", it, m)
        end
        for (it, m) in hist_flux
            @printf(f, "%d,%.18e,2\n", it, m)
        end
    end

    value_sum_rbf = Float64(sum(clamp.(Vf_rbf(grid), 0.0, VUB)))
    value_sum_own = Float64(sum(clamp.(Vf_own(grid), 0.0, VUB)))
    value_sum_flux = Float64(sum(clamp.(Vf_flux(grid), 0.0, VUB)))
    z_sum_rbf = Float64(sum(reduce(vcat, rows_rbf)))
    z_sum_own = Float64(sum(reduce(vcat, rows_own)))
    z_sum_flux = Float64(sum(reduce(vcat, rows_flux)))
    wnorm = Float64(sum(sum(abs2, w) for w in net_own.W))
    env_str = "Windows-10-$(Sys.windows_version())-SP0"
    open(joinpath(RES, "summary_fvi_julia_h2.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"gamma\": %.4f,\n", GAMMA)
        @printf(f, "  \"step_cost\": %.4f,\n", STEP_COST)
        @printf(f, "  \"vub\": %.12f,\n", VUB)
        println(f, "  \"n_samples\": $NS,")
        println(f, "  \"u_grid\": $NU,")
        println(f, "  \"sweeps_rbf\": $NSWEEP_RBF,")
        println(f, "  \"sweeps_mlp\": $NSWEEP_MLP,")
        @printf(f, "  \"value_sum_rbf\": %.12f,\n", value_sum_rbf)
        @printf(f, "  \"value_sum_mlp_own\": %.12f,\n", value_sum_own)
        @printf(f, "  \"value_sum_mlp_flux\": %.12f,\n", value_sum_flux)
        @printf(f, "  \"z_sum_rbf\": %.12f,\n", z_sum_rbf)
        @printf(f, "  \"z_sum_mlp_own\": %.12f,\n", z_sum_own)
        @printf(f, "  \"z_sum_mlp_flux\": %.12f,\n", z_sum_flux)
        println(f, "  \"rollout_rbf_reached\": $ok_rbf,")
        println(f, "  \"rollout_rbf_steps\": $(length(rows_rbf)),")
        println(f, "  \"rollout_mlp_own_reached\": $ok_own,")
        println(f, "  \"rollout_mlp_own_steps\": $(length(rows_own)),")
        println(f, "  \"rollout_mlp_flux_reached\": $ok_flux,")
        println(f, "  \"rollout_mlp_flux_steps\": $(length(rows_flux)),")
        @printf(f, "  \"residual_final_rbf\": %.12f,\n", hist_rbf[end][2])
        @printf(f, "  \"residual_final_mlp_own\": %.12f,\n", hist_own[end][2])
        @printf(f, "  \"residual_final_mlp_flux\": %.12f,\n", hist_flux[end][2])
        @printf(f, "  \"ch3_grid_rollout_time\": %.12f,\n", ch3_grid_rollout_time())
        @printf(f, "  \"mlp_own_weights_norm\": %.12f,\n", wnorm)
        println(f, "  \"workers\": 1,")
        @printf(f, "  \"elapsed_seconds\": %.3f,\n", elapsed)
        println(f, "  \"platform\": \"julia\",")
        println(f, "  \"environment\": {\"julia\": \"$(string(VERSION))\", " *
                "\"flux\": \"$(string(pkgversion(Flux)))\", \"platform\": \"$env_str\"}")
        println(f, "}")
    end
    open(joinpath(RES, "environment_julia_h2.json"), "w") do f
        println(f, "{")
        println(f, "  \"julia\": \"$(string(VERSION))\",")
        println(f, "  \"flux\": \"$(string(pkgversion(Flux)))\",")
        println(f, "  \"platform\": \"$env_str\",")
        println(f, "  \"machine\": \"Pentium 6405U, 2 cores / 4 threads\",")
        println(f, "  \"note\": \"timings single-host, sequential runs\"")
        println(f, "}")
    end
    println("RBF: reached=$ok_rbf steps=", length(rows_rbf),
            " z_sum=", @sprintf("%.12f", z_sum_rbf),
            " residual=", @sprintf("%.6f", hist_rbf[end][2]))
    println("MLP own: reached=$ok_own steps=", length(rows_own),
            " z_sum=", @sprintf("%.12f", z_sum_own),
            " residual=", @sprintf("%.6f", hist_own[end][2]))
    println("MLP Flux: reached=$ok_flux steps=", length(rows_flux),
            " z_sum=", @sprintf("%.12f", z_sum_flux),
            " residual=", @sprintf("%.6f", hist_flux[end][2]))
    println("elapsed ", @sprintf("%.1f", elapsed), " s")
end

mode = length(ARGS) >= 1 ? ARGS[1] : "full"
workers_arg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
main(mode, workers_arg)
