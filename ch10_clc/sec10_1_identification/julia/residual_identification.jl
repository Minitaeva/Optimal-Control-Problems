# Combined learning-and-control, step 1: hybrid robot model by residual learning.
# - Julia production path (Flux network + own f64 anchor).
#
# The chapter-8 continuous differential-drive robot (unicycle kinematics, three
# zero-order-held commands, tau = 0.5 s, RK4 with 5 substeps, chapter-3 arena)
# is perturbed into a TWIN-EXPERIMENT truth plant: an unknown-to-the-model drift
# (current) field and a turn-rate (odometry) gain error,
#     px' = v cos h + a1,  a1 =  A sin(2 pi px/W) cos(2 pi py/H)
#     py' = v sin h + a2,  a2 = -A cos(2 pi px/W) sin(2 pi py/H)
#     h'  = w (1 + kappa),   A = 1.0, kappa = 0.10.
# The residual network RNN(px,py,sin h,cos h,v,w) -> (dpx,dpy,dh) learns the
# per-step correction truth_step - nominal_step; hybrid map x+ = f_nom + RNN.
# SplitMix64 init and batching follow the chapter-8 protocol so that Python
# (torch), Julia (Flux), and C# (own MLP) agree numerically.
#
# Modes: "full" (default) | "parallel W" (chunk-invariant data generation,
# Threads, W in {1,2,4,8}, median of 3): `julia -t W residual_identification.jl parallel W`.
using LinearAlgebra
using Printf
using Statistics

const W_, H_, HEADINGS = 20, 14, 4
const TAU = 0.5
const V_FWD, V_TURN = 2.0, 0.5
const OMEGA = pi
const N_DATA = 20000
const N_DATA_PAR = 2000000
const EPOCHS = 300
const SEED = 20260704
const A_DRIFT = 1.0
const KAPPA = 0.10
const NSUB = 5

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

wrap(t) = mod(t + pi, 2.0 * pi) - pi

blocked(x, y) = (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10)

function blocked_vec(cx, cy)
    return ((cx .== 9) .& (cy .<= 10) .& (cy .!= 7)) .|
           ((cx .== 14) .& (cy .>= 3) .& (cy .!= 10))
end

# ---------------- deterministic SplitMix64 streams (ch5-ch8 conventions) --------
const GOLD = 0x9E3779B97F4A7C15
const M1C = 0xBF58476D1CE4E5B9
const M2C = 0x94D049BB133111EB

function seed_states(seed::Integer, n, start = 0)
    base = UInt64(seed) << UInt64(32)
    return base .+ UInt64.(start + 1:start + n)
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

function drift(a1, a2, px, py)
    for i in eachindex(px)
        a1[i] = A_DRIFT * sin(2.0 * pi * px[i] / W_) * cos(2.0 * pi * py[i] / H_)
        a2[i] = -A_DRIFT * cos(2.0 * pi * px[i] / W_) * sin(2.0 * pi * py[i] / H_)
    end
    return a1, a2
end

function rhs!(out, S, v, w, truth)
    n = size(S, 1)
    a1 = truth ? zeros(n) : zeros(0)
    a2 = truth ? zeros(n) : zeros(0)
    truth && drift(a1, a2, S[:, 1], S[:, 2])
    kk = truth ? KAPPA : 0.0
    for i in 1:n
        d1 = truth ? a1[i] : 0.0
        d2 = truth ? a2[i] : 0.0
        out[i, 1] = v[i] * cos(S[i, 3]) + d1
        out[i, 2] = v[i] * sin(S[i, 3]) + d2
        out[i, 3] = w[i] * (1.0 + kk)
    end
    return out
end

function dyn_batch(S, v, w, truth; nsub = NSUB)
    single = ndims(S) == 1
    S2 = single ? reshape(S, 1, 3) : S
    n = size(S2, 1)
    vv = v isa AbstractVector ? v : fill(v, n)
    ww = w isa AbstractVector ? w : fill(w, n)
    h = TAU / nsub
    Sn = copy(S2)
    k1, k2, k3, k4 = zeros(n, 3), zeros(n, 3), zeros(n, 3), zeros(n, 3)
    for _ in 1:nsub
        rhs!(k1, Sn, vv, ww, truth)
        rhs!(k2, Sn .+ h .* k1 ./ 2, vv, ww, truth)
        rhs!(k3, Sn .+ h .* k2 ./ 2, vv, ww, truth)
        rhs!(k4, Sn .+ h .* k3, vv, ww, truth)
        Sn = Sn .+ h .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6
    end
    Sn[:, 3] = wrap.(Sn[:, 3])
    return single ? vec(Sn) : Sn
end

function collect_data(ntr, seed = SEED; start = 0)
    """Random rollouts -> X = (px,py,sin h,cos h,v,w), Y = truth - nominal step."""
    s = seed_states(seed, ntr, start)
    us = Vector{Vector{Float64}}()
    for _ in 1:5
        s, u = splitmix_uniforms(s)
        push!(us, u)
    end
    px = 0.5 .+ 19.0 .* us[1]
    py = 0.5 .+ 13.0 .* us[2]
    hh = -pi .+ 2.0 .* pi .* us[3]
    v = 0.5 .+ 1.5 .* us[4]
    w = -OMEGA .+ 2.0 .* OMEGA .* us[5]
    ok = .!blocked_vec(floor.(Int, px), floor.(Int, py))
    px, py, hh, v, w = px[ok], py[ok], hh[ok], v[ok], w[ok]
    S = [px py hh]
    Sn_t = dyn_batch(S, v, w, true)
    Sn_n = dyn_batch(S, v, w, false)
    keep = .!blocked_vec(floor.(Int, Sn_t[:, 1]), floor.(Int, Sn_t[:, 2]))
    S, Sn_t, Sn_n, v, w = S[keep, :], Sn_t[keep, :], Sn_n[keep, :], v[keep], w[keep]
    X = [S[:, 1] S[:, 2] sin.(S[:, 3]) cos.(S[:, 3]) v w]
    Y = [Sn_t[:, 1] .- Sn_n[:, 1] Sn_t[:, 2] .- Sn_n[:, 2] wrap.(Sn_t[:, 3] .- Sn_n[:, 3])]
    return X, Y
end

# ---------------- own Julia MLP (the cross-platform anchor) ----------------
mutable struct OwnMLP
    dims::Vector{Int}
    W::Vector{Matrix{Float64}}
    b::Vector{Vector{Float64}}
    mW::Vector{Matrix{Float64}}
    vW::Vector{Matrix{Float64}}
    mb::Vector{Vector{Float64}}
    vb::Vector{Vector{Float64}}
    cache::Vector{Matrix{Float64}}
    t::Int
end

function OwnMLP(inp, hid, out, seed)
    dims = [inp, hid, hid, out]
    npar = sum(dims[l] * dims[l + 1] + dims[l + 1] for l in 1:3)
    _, uu = splitmix_uniforms(seed_states(seed, npar))
    vals = 2.0 .* uu .- 1.0
    W, b, idx = [], [], 1
    for l in 1:3
        Wl = [vals[idx + p * dims[l] + q] * sqrt(1.0 / dims[l])
              for p in 0:(dims[l + 1] - 1), q in 0:(dims[l] - 1)]
        push!(W, Wl)
        idx += dims[l] * dims[l + 1]
        push!(b, zeros(dims[l + 1]))
        idx += dims[l + 1]
    end
    return OwnMLP(dims, W, b, [zeros(size(x)) for x in W], [zeros(size(x)) for x in W],
                  [zeros(length(x)) for x in b], [zeros(length(x)) for x in b],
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

function adam_step!(net::OwnMLP, gradsW, gradsB; lr = 1e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8)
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
    return net
end

function regress_train(X, Y, epochs, seed; lr = 1e-3)
    net = OwnMLP(size(X, 2), 32, size(Y, 2), seed)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            out = forward!(net, X[mb, :])
            gw, gb = backward!(net, 2.0 .* (out .- Y[mb, :]) ./ length(mb))
            adam_step!(net, gw, gb; lr = lr)
            i0 += 512
        end
    end
    return net
end

# ---------------- Flux residual (the Julia production stack) ----------------
using Flux

function init_flux_model(inp, out, seed)
    model = Chain(Dense(inp, 32, tanh), Dense(32, 32, tanh), Dense(32, out))
    npar = inp * 32 + 32 + 32 * 32 + 32 + 32 * out + out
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
    return model
end

function flux_regress_train(X, Y, epochs, seed; lr = 1e-3)
    model = init_flux_model(size(X, 2), size(Y, 2), seed)
    opt = Flux.setup(Adam(Float32(lr)), model)
    Xt = Float32.(X)
    Yt = Float32.(Y)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            Flux.train!(model, [(Xt[mb, :]', Yt[mb, :]')], opt) do m, x, yb
                mean((m(x) .- yb) .^ 2)
            end
            i0 += 512
        end
    end
    return model
end

function main(mode, workers_arg)
    mkpath(RES)

    if mode == "ensemble"
        # residual ensembles (section 10.5): E = 4 init seeds on the full train
        # split, then 4 chunk nets on disjoint quarters -- the data-diversity check
        X, Y = collect_data(N_DATA)
        cut = Int(floor(0.9 * size(X, 1)))
        Xtr, Ytr, Xte, Yte = X[1:cut, :], Y[1:cut, :], X[cut + 1:end, :], Y[cut + 1:end, :]
        covs, zsums, preds = [], [], []
        mae_nom = mean(abs.(Yte))
        for i in 0:3
            net_i = regress_train(Xtr, Ytr, EPOCHS, SEED + 1000 + i)
            pi = forward!(net_i, Xte)
            push!(preds, pi)
            push!(covs, 1.0 - mean(abs.(pi .- Yte)) / mae_nom)
            push!(zsums, Float64(sum(abs.(pi))))
        end
        spread = 0.0
        for i in 1:4, j in (i + 1):4
            spread = max(spread, Float64(maximum(abs.(preds[i] .- preds[j]))))
        end
        chunk_cov = Float64[]
        for c in 0:3
            lo = cut * c ÷ 4 + 1
            hi = cut * (c + 1) ÷ 4
            net_c = regress_train(X[lo:hi, :], Y[lo:hi, :], EPOCHS, SEED + 2000 + c)
            pc = forward!(net_c, Xte)
            push!(chunk_cov, 1.0 - mean(abs.(pc .- Yte)) / mae_nom)
        end
        open(joinpath(RES, "summary_ensemble_julia.json"), "w") do f
            println(f, "{")
            println(f, "  \"seeds\": [", join([string(SEED + 1000 + i) for i in 0:3], ", "), "],")
            @printf(f, "  \"coverage_seeds\": [%s],\n",
                    join([@sprintf("%.12f", c) for c in covs], ", "))
            @printf(f, "  \"zsum_seeds\": [%s],\n",
                    join([@sprintf("%.12f", z) for z in zsums], ", "))
            @printf(f, "  \"spread_max\": %.3e,\n", spread)
            @printf(f, "  \"coverage_chunks\": [%s],\n",
                    join([@sprintf("%.12f", c) for c in chunk_cov], ", "))
            @printf(f, "  \"mean_coverage_seeds\": %.12f,\n", mean(covs))
            @printf(f, "  \"mean_coverage_chunks\": %.12f,\n", mean(chunk_cov))
            println(f, "  \"platform\": \"julia\"")
            println(f, "}")
        end
        println("ensemble: coverage per seed ", [@sprintf("%.4f", c) for c in covs],
                ", spread_max ", @sprintf("%.2e", spread))
        println("chunk nets: coverage ", [@sprintf("%.4f", c) for c in chunk_cov])
        return
    end

    if mode == "parallel"
        workers = workers_arg
        spans = [(N_DATA_PAR * k ÷ workers, N_DATA_PAR * (k + 1) ÷ workers)
                 for k in 0:(workers - 1)]
        times = Float64[]
        checksum = nothing
        for _ in 1:3
            t0 = time()
            chunks = Vector{Matrix{Float64}}(undef, workers)
            Threads.@threads for k in 1:workers
                lo, hi = spans[k]
                X, _Y = collect_data(hi - lo, SEED; start = lo)
                chunks[k] = X
            end
            push!(times, time() - t0)
            allpx = reduce(vcat, [chunks[k][:, 1] for k in 1:workers])
            s = Float64(sum(sort(allpx)))
            checksum = checksum === nothing ? s : checksum
            @assert abs(s - checksum) < 1e-9 "checksum changed with worker count"
        end
        secs = Statistics.median(times)
        open(joinpath(RES, "parallel_data_$(workers)_julia.json"), "w") do f
            println(f, "{")
            println(f, "  \"workers\": $workers,")
            @printf(f, "  \"seconds\": %.6f,\n", secs)
            @printf(f, "  \"samples\": [%s],\n",
                    join([@sprintf("%.6f", t) for t in times], ", "))
            @printf(f, "  \"checksum\": %.12f,\n", checksum)
            println(f, "  \"n_data\": $N_DATA_PAR")
            println(f, "}")
        end
        println("workers=$workers seconds=", @sprintf("%.3f", secs),
                " checksum=", @sprintf("%.12f", checksum))
        return
    end

    t0 = time()
    X, Y = collect_data(N_DATA)
    cut = Int(floor(0.9 * size(X, 1)))
    Xtr, Ytr, Xte, Yte = X[1:cut, :], Y[1:cut, :], X[cut + 1:end, :], Y[cut + 1:end, :]
    open(joinpath(RES, "residual_train_julia.csv"), "w") do f
        println(f, "px,py,sinh,cosh,v,w,dpx,dpy,dh")
        for i in 1:size(Xtr, 1)
            @printf(f, "%.18e,%.18e,%.18e,%.18e,%.18e,%.18e,%.18e,%.18e,%.18e\n",
                    Xtr[i, 1], Xtr[i, 2], Xtr[i, 3], Xtr[i, 4], Xtr[i, 5], Xtr[i, 6],
                    Ytr[i, 1], Ytr[i, 2], Ytr[i, 3])
        end
    end

    sur_f = flux_regress_train(Xtr, Ytr, EPOCHS, SEED)
    predict_f(Z) = Float64.(sur_f(Float32.(Z)'))
    pred = permutedims(predict_f(Xte))
    err_res = abs.(pred .- Yte)
    mae_nom = mean(abs.(Yte))
    mae_res = mean(err_res)
    coverage = 1.0 - mae_res / mae_nom
    net_own = regress_train(Xtr, Ytr, EPOCHS, SEED)
    pred_own = forward!(net_own, Xte)
    mae_res_own = mean(abs.(pred_own .- Yte))
    agree = maximum(abs.(pred .- pred_own))

    # open-loop drift under the chapter-8 random command stream (SEED + 9)
    s = seed_states(SEED + 9, 180)
    s, u1 = splitmix_uniforms(s)
    s, u2 = splitmix_uniforms(s)
    vv = 0.5 .+ 1.5 .* u1[1:60]
    ww = -OMEGA .+ 2.0 .* OMEGA .* u2[1:60]
    xt = Float64[1.5, 1.5, 0.0]
    xn = copy(xt)
    xh = copy(xt)
    drift_n, drift_h = Float64[], Float64[]
    for k in 1:60
        xt = dyn_batch(xt, vv[k], ww[k], true)
        xn = dyn_batch(xn, vv[k], ww[k], false)
        Z = reshape([xh[1], xh[2], sin(xh[3]), cos(xh[3]), vv[k], ww[k]], 1, 6)
        xh = dyn_batch(xh, vv[k], ww[k], false) .+ vec(predict_f(Z))
        push!(drift_n, sum(abs.(xt .- xn)))
        push!(drift_h, sum(abs.(xt .- xh)))
    end
    open(joinpath(RES, "drift_julia.csv"), "w") do f
        println(f, "step,drift_nominal,drift_hybrid")
        for k in 1:60
            @printf(f, "%d,%.18e,%.18e\n", k, drift_n[k], drift_h[k])
        end
    end

    # learned vs true residual field on a 41 x 29 lattice (heading 0, v = V_FWD, w = 0)
    gx = range(0.5, 19.5, length = 41)
    gy = range(0.5, 13.5, length = 29)
    ngrid = 41 * 29
    GG = zeros(ngrid, 6)
    R_true = zeros(ngrid, 2)
    i = 0
    for xxi in gx, yyi in gy
        i += 1
        GG[i, 1] = xxi; GG[i, 2] = yyi; GG[i, 4] = 1.0; GG[i, 5] = V_FWD
        R_true[i, 1] = A_DRIFT * sin(2.0 * pi * xxi / W_) * cos(2.0 * pi * yyi / H_) * TAU
        R_true[i, 2] = -A_DRIFT * cos(2.0 * pi * xxi / W_) * sin(2.0 * pi * yyi / H_) * TAU
    end
    R_learn = permutedims(predict_f(GG))
    open(joinpath(RES, "field_residual_julia.csv"), "w") do f
        println(f, "px,py,true_a1,true_a2,learned_dpx,learned_dpy")
        for r in 1:ngrid
            @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                    GG[r, 1], GG[r, 2], R_true[r, 1], R_true[r, 2],
                    R_learn[r, 1], R_learn[r, 2])
        end
    end

    elapsed = time() - t0
    zsum = Float64(sum(abs.(pred_own)))
    env_str = "Windows-10-$(Sys.windows_version())-SP0"
    open(joinpath(RES, "summary_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"n_data\": $(size(X, 1)),")
        println(f, "  \"n_train\": $cut,")
        println(f, "  \"epochs\": $EPOCHS,")
        @printf(f, "  \"A_drift\": %.4f,\n", A_DRIFT)
        @printf(f, "  \"kappa\": %.4f,\n", KAPPA)
        @printf(f, "  \"mae_nominal\": %.12f,\n", mae_nom)
        @printf(f, "  \"mae_residual\": %.12f,\n", mae_res)
        @printf(f, "  \"mae_residual_own\": %.12f,\n", mae_res_own)
        @printf(f, "  \"coverage\": %.12f,\n", coverage)
        @printf(f, "  \"flux_vs_own_max_abs\": %.3e,\n", agree)
        @printf(f, "  \"drift_10_30_60_nominal\": [%.12f, %.12f, %.12f],\n",
                drift_n[10], drift_n[30], drift_n[60])
        @printf(f, "  \"drift_10_30_60_hybrid\": [%.12f, %.12f, %.12f],\n",
                drift_h[10], drift_h[30], drift_h[60])
        @printf(f, "  \"zsum_own_pred\": %.12f,\n", zsum)
        @printf(f, "  \"elapsed_seconds\": %.3f,\n", elapsed)
        println(f, "  \"platform\": \"julia\",")
        println(f, "  \"environment\": {\"julia\": \"$(string(VERSION))\", " *
                "\"flux\": \"$(string(pkgversion(Flux)))\", \"platform\": \"$env_str\"}")
        println(f, "}")
    end
    println("residual: nominal MAE=", @sprintf("%.5f", mae_nom),
            ", hybrid MAE=", @sprintf("%.5f", mae_res),
            " (coverage ", @sprintf("%.3f", coverage), "); flux vs own ",
            @sprintf("%.2e", agree))
    println("drift@10/30/60: nominal ", @sprintf("%.2f/%.2f/%.2f", drift_n[10], drift_n[30], drift_n[60]),
            " hybrid ", @sprintf("%.2f/%.2f/%.2f", drift_h[10], drift_h[30], drift_h[60]))
    println("elapsed ", @sprintf("%.1f", elapsed), " s")
    return
end

mode = length(ARGS) >= 1 ? ARGS[1] : "full"
workers_arg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
main(mode, workers_arg)
