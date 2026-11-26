# Continuous differential-drive robot in the chapter-3 arena (ch8 sec 8.3)
# - Julia production path.
#
# Layers: (i) surrogate dynamics: an MLP 6-32-32-3 fitted on random rollouts
# (own Julia anchor + Flux production path); (ii) behavior cloning of the honest
# continuous teacher with DAgger rounds (the honest distribution-shift lesson);
# (iii) model-based planning -- argmin over the three commands of the ch3 grid
# value at the surrogate-predicted next cell.
# Kinematics: px' = v cos h, py' = v sin h, h' = omega; zero-order-held commands
# over tau = 0.5 s, integrated by RK4 (5 substeps). Arena, obstacles, start and
# goal are those of chapter 3; collision = entering a blocked cell.
#
# Modes: "full" (default) | "parallel W" (surrogate-data generation, Threads,
# W in {1,2,4,8}, median of 3). Run parallel with `julia -t W transfer.jl parallel W`.
using LinearAlgebra
using Printf
using Statistics

const W_, H_, HEADINGS = 20, 14, 4
const START = (1.5, 1.5, 0.0)
const GOAL_CELL = (18, 12)
const TAU = 0.5
const V_FWD, V_TURN = 2.0, 0.5
const OMEGA = pi
const CMDS = [(V_FWD, 0.0), (V_TURN, OMEGA), (V_TURN, -OMEGA)]
const N_DATA = 20000
const N_DATA_PAR = 2000000
const N_CLONE = 20000
const EPOCHS = 300
const DAGGER_ROUNDS = 3
const SEED = 20260704

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

wrap(t) = mod(t + pi, 2.0 * pi) - pi

blocked(x, y) = (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10)

function blocked_vec(cx, cy)
    return ((cx .== 9) .& (cy .<= 10) .& (cy .!= 7)) .|
           ((cx .== 14) .& (cy .>= 3) .& (cy .!= 10))
end

reached_goal(px, py) = (floor(Int, px), floor(Int, py)) == GOAL_CELL

function collision(px, py)
    x, y = floor(Int, px), floor(Int, py)
    return !(0 <= x < W_ && 0 <= y < H_) || blocked(x, y)
end

function dyn_batch(S, v, w; nsub = 5)
    n = size(S, 1)
    # v, w may be scalars (single/row rollouts) or per-state vectors (batch data)
    v = v isa AbstractVector ? v : fill(v, n)
    w = w isa AbstractVector ? w : fill(w, n)
    h = TAU / nsub
    Sn = copy(S)
    for _ in 1:nsub
        a = [v .* cos.(Sn[:, 3]) v .* sin.(Sn[:, 3]) w]
        b = [v .* cos.(Sn[:, 3] .+ h .* a[:, 3] ./ 2) v .* sin.(Sn[:, 3] .+ h .* a[:, 3] ./ 2) w]
        c = [v .* cos.(Sn[:, 3] .+ h .* b[:, 3] ./ 2) v .* sin.(Sn[:, 3] .+ h .* b[:, 3] ./ 2) w]
        d = [v .* cos.(Sn[:, 3] .+ h .* c[:, 3]) v .* sin.(Sn[:, 3] .+ h .* c[:, 3]) w]
        Sn = Sn .+ h .* (a .+ 2 .* b .+ 2 .* c .+ d) ./ 6
    end
    Sn[:, 3] = wrap.(Sn[:, 3])
    return Sn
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

function collect_data(ntr = N_DATA, seed = SEED; start = 0)
    """Random rollouts -> (px, py, sin h, cos h, v, w) -> (dpx, dpy, dh).
    Streams are per GLOBAL index (start + i), so any chunking yields identical data."""
    base = UInt64(seed) << UInt64(32)
    s = base .+ UInt64.(start + 1:start + ntr)
    s, u1 = splitmix_uniforms(s)
    s, u2 = splitmix_uniforms(s)
    s, u3 = splitmix_uniforms(s)
    s, u4 = splitmix_uniforms(s)
    s, u5 = splitmix_uniforms(s)
    px = 0.5 .+ 19.0 .* u1
    py = 0.5 .+ 13.0 .* u2
    hh = -pi .+ 2.0 .* pi .* u3
    v = 0.5 .+ 1.5 .* u4
    w = -OMEGA .+ 2.0 .* OMEGA .* u5
    cx, cy = floor.(Int, px), floor.(Int, py)
    ok = .!blocked_vec(cx, cy)
    px, py, hh, v, w = px[ok], py[ok], hh[ok], v[ok], w[ok]
    S = [px py hh]
    Sn = dyn_batch(S, v, w)
    cxn, cyn = floor.(Int, Sn[:, 1]), floor.(Int, Sn[:, 2])
    keep = .!blocked_vec(cxn, cyn)
    S, Sn, v, w = S[keep, :], Sn[keep, :], v[keep], w[keep]
    X = [S[:, 1] S[:, 2] sin.(S[:, 3]) cos.(S[:, 3]) v w]
    Y = [Sn[:, 1] .- S[:, 1] Sn[:, 2] .- S[:, 2] wrap.(Sn[:, 3] .- S[:, 3])]
    return X, Y
end

# ---------------- the chapter-3 value and the honest teacher ----------------
function load_grid_value()
    p = joinpath(HERE, "..", "..", "..", "ch03_dp", "sec3_2_diffrobot", "results",
                 "robot_python.json")
    txt = read(p, String)
    m = match(r"\"values\"\s*:\s*\[([^\]]*)\]", txt)
    vals = [parse(Float64, strip(t)) for t in split(m[1], ',') if !isempty(strip(t))]
    return vals
end

function teacher(VGRID, px, py, hh)
    """One-step lookahead on the CONTINUOUS plant, scored by the ch3 grid value."""
    best, bi = 1e18, 1
    for (i, (v, w)) in enumerate(CMDS)
        xn = dyn_batch(reshape([px, py, hh], 1, 3), v, w)[1, :]
        cx, cy = floor(Int, xn[1]), floor(Int, xn[2])
        if blocked(cx, cy) || !(0 <= cx < W_ && 0 <= cy < H_)
            continue
        end
        ch = mod(round(Int, wrap(xn[3]) / (pi / 2)), 4)
        val = VGRID[(cy * W_ + cx) * HEADINGS + ch + 1]
        if val < best
            best, bi = val, i
        end
    end
    return CMDS[bi]
end

function free_states(n, seed)
    s = seed_states(seed, n)
    s, u1 = splitmix_uniforms(s)
    s, u2 = splitmix_uniforms(s)
    s, u3 = splitmix_uniforms(s)
    px = 0.5 .+ 19.0 .* u1
    py = 0.5 .+ 13.0 .* u2
    hh = -pi .+ 2.0 .* pi .* u3
    cx, cy = floor.(Int, px), floor.(Int, py)
    ok = .!blocked_vec(cx, cy)
    return [px[ok] py[ok] hh[ok]]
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
        # row-major reshape (out, in), exactly like numpy/torch C-order
        Wl = [vals[idx + p * dims[l] + q] * sqrt(1.0 / dims[l])
              for p in 0:(dims[l + 1] - 1), q in 0:(dims[l] - 1)]
        push!(W, Wl)
        idx += dims[l] * dims[l + 1]
        push!(b, zeros(dims[l + 1]))
        idx += dims[l + 1]
    end
    OwnMLP(dims, W, b, [zeros(size(w)) for w in W], [zeros(size(w)) for w in W],
           [zeros(length(bb)) for bb in b], [zeros(length(bb)) for bb in b],
           Matrix{Float64}[], 0)
end

function forward!(net::OwnMLP, X)
    net.cache = [X]
    a = X
    nl = length(net.W)
    for l in 1:(nl - 1)
        a = tanh.(a * net.W[l]' .+ net.b[l]')
        push!(net.cache, a)
    end
    return a * net.W[nl]' .+ net.b[nl]'
end

function backward!(net::OwnMLP, dOut)
    nl = length(net.W)
    gradsW = [zeros(size(net.W[l])) for l in 1:nl]
    gradsB = [zeros(length(net.b[l])) for l in 1:nl]
    d = dOut
    for l in nl:-1:1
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
    for l in 1:length(net.W)
        for (g, p, m, v) in ((gradsW[l], net.W[l], net.mW[l], net.vW[l]),
                             (gradsB[l], net.b[l], net.mb[l], net.vb[l]))
            m .= b1 .* m .+ (1.0 - b1) .* g
            v .= b2 .* v .+ (1.0 - b2) .* g .* g
            p .-= lr .* (m ./ c1) ./ (sqrt.(v ./ c2) .+ eps)
        end
    end
end

function softmax_ce_train(X, T, epochs, seed; lr = 1e-3, nclass = 3)
    """Classification net (cross-entropy + softmax) with the own implementation."""
    net = OwnMLP(size(X, 2), 32, nclass, seed)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            Z = forward!(net, X[mb, :])
            Z = Z .- maximum(Z, dims = 2)
            P = exp.(Z)
            P ./= sum(P, dims = 2)
            dZ = similar(P)
            for (r, t) in enumerate(mb)
                for c in 1:nclass
                    dZ[r, c] = (P[r, c] - (T[t] == c - 1 ? 1.0 : 0.0)) / length(mb)
                end
            end
            gw, gb = backward!(net, dZ)
            adam_step!(net, gw, gb; lr = lr)
            i0 += 512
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

# ---------------- Flux networks (the Julia production stack) ----------------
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

function flux_ce_train(X, T, epochs, seed; lr = 1e-3, nclass = 3)
    model = init_flux_model(size(X, 2), nclass, seed)
    opt = Flux.setup(Adam(Float32(lr)), model)
    Xt = Float32.(X)
    n = size(X, 1)
    Yt = Flux.onehotbatch(T, 0:(nclass - 1))
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            Flux.train!(model, [(Xt[mb, :]', Yt[:, mb])], opt) do m, x, yb
                Flux.logitcrossentropy(m(x), yb)
            end
            i0 += 512
        end
    end
    return model
end

row_argmax(A) = [argmax(view(A, i, :)) for i in 1:size(A, 1)]   # 1-based class per row
col_argmax(A) = [argmax(view(A, :, i)) for i in 1:size(A, 2)]   # 1-based class per column

function rollout_true(policy_fn; x0 = START, max_steps = 100)
    x = Float64[x0[1], x0[2], x0[3]]
    path = [copy(x)]
    for _k in 0:(max_steps - 1)
        if reached_goal(x[1], x[2])
            return path, true
        end
        if collision(x[1], x[2])
            return path, false
        end
        v, w = policy_fn(x[1], x[2], x[3])
        x = dyn_batch(reshape(x, 1, 3), v, w)[1, :]
        push!(path, copy(x))
    end
    return path, reached_goal(x[1], x[2])
end

function main(mode, workers_arg)
    mkpath(RES)
    VGRID = load_grid_value()

    if mode == "parallel"
        workers = workers_arg
        # surrogate-data generation as the parallel artifact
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
        open(joinpath(RES, "parallel_transfer_$(workers)_julia.json"), "w") do f
            println(f, "{")
            println(f, "  \"workers\": $workers,")
            @printf(f, "  \"seconds\": %.6f,\n", secs)
            @printf(f, "  \"checksum\": %.12f,\n", checksum)
            println(f, "  \"n_data\": $N_DATA_PAR")
            println(f, "}")
        end
        println("workers=$workers seconds=", @sprintf("%.3f", secs),
                " checksum=", @sprintf("%.12f", checksum))
        return
    end

    t0 = time()
    # ---- layer A: surrogate dynamics ----
    X, Y = collect_data()
    open(joinpath(RES, "surrogate_data_julia.csv"), "w") do f
        println(f, "px,py,sinh,cosh,v,w,dpx,dpy,dh")
        for i in 1:size(X, 1)
            @printf(f, "%.18e,%.18e,%.18e,%.18e,%.18e,%.18e,%.18e,%.18e,%.18e\n",
                    X[i, 1], X[i, 2], X[i, 3], X[i, 4], X[i, 5], X[i, 6],
                    Y[i, 1], Y[i, 2], Y[i, 3])
        end
    end
    cut = Int(floor(0.9 * size(X, 1)))
    sur = regress_train(X[1:cut, :], Y[1:cut, :], EPOCHS, SEED)
    pred = forward!(sur, X[cut + 1:end, :])
    err = abs.(pred .- Y[cut + 1:end, :])
    surrogate_mae = mean(err)
    surrogate_max_err = maximum(err)
    # Flux surrogate (production role)
    sur_f = flux_regress_train(X[1:cut, :], Y[1:cut, :], EPOCHS, SEED)
    sur_f_forward = (px, py, hh, v, w) -> begin
        Z = Float32.(reshape([px, py, sin(hh), cos(hh), v, w], 6, 1))
        Float64.(sur_f(Z))
    end
    pred_f = Float64.(sur_f(Float32.(X[cut + 1:end, :])'))
    mae_f = mean(abs.(permutedims(pred_f) .- Y[cut + 1:end, :]))
    # multi-step drift: same command sequence, surrogate vs true world
    x0 = Float64[START[1], START[2], START[3]]
    xt = copy(x0)
    drift = Float64[]
    rng_s = seed_states(SEED + 9, 3 * 60)
    for _k in 0:59
        _, u1 = splitmix_uniforms(rng_s[1:3])
        rng_s = rng_s[4:end]
        v, w = 0.5 + 1.5 * u1[1], -OMEGA + 2.0 * OMEGA * u1[2]
        push!(drift, sum(abs.(x0 .- xt)))
        x0 = dyn_batch(reshape(x0, 1, 3), v, w)[1, :]
        Z = reshape([xt[1], xt[2], sin(xt[3]), cos(xt[3]), v, w], 1, 6)
        d = forward!(sur, Z)[1, :]
        xt = [xt[1] + d[1], xt[2] + d[2], wrap(xt[3] + d[3])]
    end
    open(joinpath(RES, "drift_julia.csv"), "w") do f
        println(f, "drift")
        for d in drift
            @printf(f, "%.18e\n", d)
        end
    end

    # ---- layer B: behavior cloning + DAgger (the honest lesson) ----
    S = free_states(N_CLONE, SEED + 1)
    acts = zeros(Int, size(S, 1))
    for i in 1:size(S, 1)
        v, w = teacher(VGRID, S[i, 1], S[i, 2], S[i, 3])
        acts[i] = v > 1.0 ? 0 : (w > 0 ? 1 : 2)
    end
    Sf = [S[:, 1] S[:, 2] sin.(S[:, 3]) cos.(S[:, 3])]
    clone = softmax_ce_train(Sf, acts, EPOCHS, SEED + 2)

    clone_act = (px, py, hh) -> begin
        z = forward!(clone, reshape([px, py, sin(hh), cos(hh)], 1, 4))[1, :]
        CMDS[argmax(z)]
    end
    agree0 = mean(row_argmax(forward!(clone, Sf)) .== acts .+ 1)

    # Flux clone (production role)
    clone_f = flux_ce_train(Sf, acts, EPOCHS, SEED + 2)
    clone_f_act = (px, py, hh) -> begin
        z = clone_f(Float32.(reshape([px, py, sin(hh), cos(hh)], 4, 1)))
        CMDS[argmax(Float64.(z))]
    end
    agree0_f = mean(col_argmax(clone_f(Float32.(Sf'))) .== acts .+ 1)

    dag_hist = [agree0]
    dag_hist_f = [agree0_f]
    starts = free_states(60, SEED + 3)
    for rnd in 0:(DAGGER_ROUNDS - 1)
        newS = Vector{Vector{Float64}}()
        newA = Vector{Int}()
        for xs in eachrow(starts)
            x = Float64[xs[1], xs[2], xs[3]]
            for _k in 0:39
                if collision(x[1], x[2]) || reached_goal(x[1], x[2])
                    break
                end
                v, w = teacher(VGRID, x[1], x[2], x[3])
                push!(newS, [x[1], x[2], sin(x[3]), cos(x[3])])
                push!(newA, v > 1.0 ? 0 : (w > 0 ? 1 : 2))
                x = dyn_batch(reshape(x, 1, 3), v, w)[1, :]
            end
        end
        Sf = [Sf; reduce(vcat, [reshape(s, 1, 4) for s in newS])]
        acts = [acts; newA]
        clone = softmax_ce_train(Sf, acts, EPOCHS, SEED + 2 + rnd)
        clone_f = flux_ce_train(Sf, acts, EPOCHS, SEED + 2 + rnd)
        nnew = length(newA)
        push!(dag_hist, mean(row_argmax(forward!(clone, Sf[end - nnew + 1:end, :])) .==
                             acts[end - nnew + 1:end] .+ 1))
        push!(dag_hist_f, mean(col_argmax(clone_f(Float32.(Sf[end - nnew + 1:end, :]'))) .==
                               acts[end - nnew + 1:end] .+ 1))
    end
    path_clone, ok_clone = rollout_true(clone_act)
    path_clone_f, ok_clone_f = rollout_true(clone_f_act)

    # ---- layer C: model-based planning on the surrogate ----
    policy_mb = (px, py, hh) -> begin
        best, bi = 1e18, 1
        for (i, (v, w)) in enumerate(CMDS)
            Z = reshape([px, py, sin(hh), cos(hh), v, w], 1, 6)
            d = forward!(sur, Z)[1, :]
            xn = [px + d[1], py + d[2], wrap(hh + d[3])]
            cx, cy = floor(Int, xn[1]), floor(Int, xn[2])
            if blocked(cx, cy) || !(0 <= cx < W_ && 0 <= cy < H_)
                continue
            end
            ch = mod(round(Int, wrap(xn[3]) / (pi / 2)), 4)
            val = VGRID[(cy * W_ + cx) * HEADINGS + ch + 1]
            if val < best
                best, bi = val, i
            end
        end
        return CMDS[bi]
    end
    policy_mb_f = (px, py, hh) -> begin
        best, bi = 1e18, 1
        for (i, (v, w)) in enumerate(CMDS)
            d = sur_f_forward(px, py, hh, v, w)
            xn = [px + d[1], py + d[2], wrap(hh + d[3])]
            cx, cy = floor(Int, xn[1]), floor(Int, xn[2])
            if blocked(cx, cy) || !(0 <= cx < W_ && 0 <= cy < H_)
                continue
            end
            ch = mod(round(Int, wrap(xn[3]) / (pi / 2)), 4)
            val = VGRID[(cy * W_ + cx) * HEADINGS + ch + 1]
            if val < best
                best, bi = val, i
            end
        end
        return CMDS[bi]
    end

    path_mb, ok_mb = rollout_true(policy_mb)
    okn = 0
    for xs in eachrow(free_states(32, SEED + 4))
        _p, ok2 = rollout_true(policy_mb; x0 = (xs[1], xs[2], xs[3]), max_steps = 80)
        okn += ok2
    end
    path_mb_f, ok_mb_f = rollout_true(policy_mb_f)
    okn_f = 0
    for xs in eachrow(free_states(32, SEED + 4))
        _p, ok2 = rollout_true(policy_mb_f; x0 = (xs[1], xs[2], xs[3]), max_steps = 80)
        okn_f += ok2
    end
    path_teacher, ok_teacher = rollout_true((px, py, hh) -> teacher(VGRID, px, py, hh))

    elapsed = time() - t0
    save_path(fname, path) = open(joinpath(RES, fname), "w") do f
        println(f, "px,py,h,time")
        for (i, row) in enumerate(path)
            @printf(f, "%.18e,%.18e,%.18e,%.18e\n", row[1], row[2], row[3], (i - 1) * TAU)
        end
    end
    save_path("path_true_mb_julia.csv", path_mb)
    save_path("path_teacher_julia.csv", path_teacher)
    save_path("path_true_mb_flux_julia.csv", path_mb_f)
    z_sum_mb_path = Float64(sum(reduce(vcat, path_mb)))
    env_str = "Windows-10-$(Sys.windows_version())-SP0"
    open(joinpath(RES, "summary_transfer_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"n_data\": $(size(X, 1)),")
        @printf(f, "  \"surrogate_mae\": %.12f,\n", surrogate_mae)
        @printf(f, "  \"surrogate_max_err\": %.12f,\n", surrogate_max_err)
        @printf(f, "  \"surrogate_mae_flux\": %.12f,\n", mae_f)
        @printf(f, "  \"clone_agreement_uniform\": %.12f,\n", agree0)
        @printf(f, "  \"clone_agreement_uniform_flux\": %.12f,\n", agree0_f)
        @printf(f, "  \"dagger_agreement\": [%s],\n",
                join([@sprintf("%.12f", d) for d in dag_hist], ", "))
        @printf(f, "  \"dagger_agreement_flux\": [%s],\n",
                join([@sprintf("%.12f", d) for d in dag_hist_f], ", "))
        println(f, "  \"clone_reached\": $ok_clone,")
        println(f, "  \"clone_steps\": $(length(path_clone)),")
        println(f, "  \"clone_flux_reached\": $ok_clone_f,")
        println(f, "  \"clone_flux_steps\": $(length(path_clone_f)),")
        println(f, "  \"mb_reached\": $ok_mb,")
        println(f, "  \"mb_steps\": $(length(path_mb)),")
        println(f, "  \"mb_flux_reached\": $ok_mb_f,")
        println(f, "  \"mb_flux_steps\": $(length(path_mb_f)),")
        println(f, "  \"mb_success_random32\": $okn,")
        println(f, "  \"mb_success_random32_flux\": $okn_f,")
        println(f, "  \"teacher_reached\": $ok_teacher,")
        println(f, "  \"teacher_steps\": $(length(path_teacher)),")
        @printf(f, "  \"drift_10_30_60\": [%.12f, %.12f, %.12f],\n",
                drift[10], drift[30], drift[60])
        @printf(f, "  \"z_sum_mb_path\": %.12f,\n", z_sum_mb_path)
        println(f, "  \"workers\": 1,")
        @printf(f, "  \"elapsed_seconds\": %.3f,\n", elapsed)
        println(f, "  \"platform\": \"julia\",")
        println(f, "  \"environment\": {\"julia\": \"$(string(VERSION))\", " *
                "\"flux\": \"$(string(pkgversion(Flux)))\", \"platform\": \"$env_str\"}")
        println(f, "}")
    end
    open(joinpath(RES, "environment_julia.json"), "w") do f
        println(f, "{")
        println(f, "  \"julia\": \"$(string(VERSION))\",")
        println(f, "  \"flux\": \"$(string(pkgversion(Flux)))\",")
        println(f, "  \"platform\": \"$env_str\",")
        println(f, "  \"machine\": \"Pentium 6405U, 2 cores / 4 threads\",")
        println(f, "  \"note\": \"timings single-host, sequential runs\"")
        println(f, "}")
    end
    println("surrogate: MAE=", @sprintf("%.6f", surrogate_mae),
            " max=", @sprintf("%.6f", surrogate_max_err),
            " | flux MAE=", @sprintf("%.6f", mae_f))
    println("teacher: reached=$ok_teacher steps=$(length(path_teacher))")
    println("clone own: reached=$ok_clone steps=$(length(path_clone)) agree0=",
            @sprintf("%.4f", agree0))
    println("clone flux: reached=$ok_clone_f steps=$(length(path_clone_f)) agree0=",
            @sprintf("%.4f", agree0_f))
    println("MB own: reached=$ok_mb steps=$(length(path_mb)) success=$okn/32")
    println("MB flux: reached=$ok_mb_f steps=$(length(path_mb_f)) success=$okn_f/32")
    println("elapsed ", @sprintf("%.1f", elapsed), " s")
end

mode = length(ARGS) >= 1 ? ARGS[1] : "full"
workers_arg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
main(mode, workers_arg)
