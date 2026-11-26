# Imitation then actor-critic fine-tuning on the pendulum swing-up (ch8 sec 8.2)
# - Julia production path.
#
# Stage 1: behavior cloning of a stationary teacher -- one-step lookahead on the
# chapter-3 grid value function (Euler-consistent transitions). The clone is a
# 3-32-32-1 MLP (sin/cos/omega inputs), trained by Flux (the Julia production
# stack) and by the own Julia implementation (the cross-platform anchor).
# Stage 2: REINFORCE with an advantage baseline on vectorized episode batches;
# Gaussian policy (fixed sigma schedule), critic 3-32-32-1. The criterion is the
# same no-cliff discounted minimum-time task as in section 8.1 (gamma = 0.98).
# A 16-seed ensemble with warm (clone) starts is the honest report and the
# section's parallel artifact.
#
# Modes: "full" (default) | "parallel W" (reduced seed ensemble, Threads, W in
# {1,2,4,8,12,16,20,24}, median of 3) | "timing" (own vs Flux epoch benchmark).
# NOTE: run parallel mode with `julia -t W actor_critic_h2.jl parallel W`.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using LinearAlgebra
using Printf
using Statistics

const GAMMA = 0.98
const STEP_COST = 0.05
const VUB = STEP_COST / (1.0 - GAMMA)
const FAILURE = 100.0
const WMAX, TARGET_TH, TARGET_W = 8.0, 0.15, 0.5
const UMAX = 3.0
const TS = 0.05
const NTH3, NW3 = 101, 81
const TEACH_U = (-3.0, 0.0, 3.0)
const M_CLONE = 20000
const CLONE_EPOCHS = 100
const AC_EPOCHS = 40
const N_EP, LEN_EP = 16, 200
const SIGMA0, SIGMA1 = 0.30, 0.15
const LR_PI, LR_V = 1e-4, 1e-3
const N_SEEDS = 16
const SEED = 20260704

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

wrap(t) = mod(t + pi, 2.0 * pi) - pi

in_target(x) = abs(x[1]) <= TARGET_TH && abs(x[2]) <= TARGET_W

rhs(x, u) = [x[2], (u - 0.1 * x[2] + 4.905 * sin(x[1])) / 0.25]

function rk4_substeps(x, u, nsub = 10)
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

function splitmix_normals(states::Vector{UInt64})
    """Two rounds -> Box-Muller normals (ch7 construction)."""
    s1, u1 = splitmix_uniforms(states)
    s2, u2 = splitmix_uniforms(s1)
    r = sqrt.(-2.0 .* log.(u1))
    return s2, r .* cos.(2.0 .* pi .* u2), r .* sin.(2.0 .* pi .* u2)
end

function perm_rng(n, seed)
    _, u = splitmix_uniforms(seed_states(seed, n))
    return sortperm(u; alg = Base.Sort.MergeSort)   # stable, as np.argsort(kind="stable")
end

# ---------------- the chapter-3 teacher ----------------
function load_v3()
    p = joinpath(HERE, "..", "..", "..", "ch03_dp", "sec3_1_pendulum", "results", "value.csv")
    rows = [parse(Float64, strip(tok)) for line in eachline(p)
            for tok in split(strip(line), ',') if !isempty(strip(line))]
    n = length(rows)
    @assert n == NTH3 * NW3 "value.csv must hold $(NTH3*NW3) values, got $n"
    # CSV rows are the numpy rows (theta index); reshape row-major
    V = Matrix{Float64}(undef, NTH3, NW3)
    k = 1
    for i in 1:NTH3, j in 1:NW3
        V[i, j] = rows[k]
        k += 1
    end
    return V
end

const W3 = -WMAX .+ (0:NW3 - 1) .* (2 * WMAX / (NW3 - 1))
const DW3 = W3[2] - W3[1]

function v_grid_eval(V3, thv, wv)
    n = length(thv)
    out = Vector{Float64}(undef, n)
    for i in 1:n
        th = wrap(thv[i]); w = wv[i]
        fx = (th + pi) * NTH3 / (2.0 * pi)
        ix = mod(floor(Int, fx), NTH3)
        px = fx - floor(fx)
        fy = clamp((w + WMAX) / DW3, 0.0, NW3 - 1.000001)
        iy = floor(Int, fy)
        py = fy - iy
        out[i] = ((1 - px) * (1 - py) * V3[ix + 1, iy + 1] +
                  px * (1 - py) * V3[mod(ix + 1, NTH3) + 1, iy + 1] +
                  (1 - px) * py * V3[ix + 1, iy + 2] +
                  px * py * V3[mod(ix + 1, NTH3) + 1, iy + 2])
    end
    return out
end

function teacher_actions(V3, X)
    """argmin over {-3, 0, 3} of STEP_COST + V_grid(Euler next state)."""
    n = size(X, 1)
    best = fill(Inf, n)
    bu = zeros(n)
    for u in TEACH_U
        thn = wrap.(X[:, 1] .+ TS .* X[:, 2])
        wn = X[:, 2] .+ TS .* (u .- 0.1 .* X[:, 2] .+ 4.905 .* sin.(X[:, 1])) ./ 0.25
        vn = ifelse.(abs.(wn) .> WMAX, FAILURE,
                     ifelse.((abs.(thn) .<= TARGET_TH) .& (abs.(wn) .<= TARGET_W),
                             0.0, v_grid_eval(V3, thn, wn)))
        val = STEP_COST .+ vn
        m = val .< best .- 1e-12
        best = ifelse.(m, val, best)
        bu = ifelse.(m, u, bu)
    end
    return bu, best
end

function features(X)
    """(sin th, cos th, w) rows; accepts a state matrix or a single state vector."""
    M = X isa AbstractMatrix ? X : reshape(X, 1, length(X))
    return [sin.(M[:, 1]) cos.(M[:, 1]) M[:, 2]]
end

# ---------------- own Julia MLP (identical to the Python/C# anchors) ----------------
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

function adam_step!(net::OwnMLP, gradsW, gradsB; lr = 3e-3, b1 = 0.9, b2 = 0.999, eps = 1e-8)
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

reset_adam!(net::OwnMLP) = (net.mW = [zeros(size(w)) for w in net.W];
                            net.vW = [zeros(size(w)) for w in net.W];
                            net.mb = [zeros(length(bb)) for bb in net.b];
                            net.vb = [zeros(length(bb)) for bb in net.b];
                            net.t = 0; net)

function train_own(X, y, epochs, seed; lr = 3e-3)
    net = OwnMLP(size(X, 2), 32, 1, seed)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            out = forward!(net, X[mb, :])
            gw, gb = backward!(net, 2.0 .* (out .- reshape(y[mb], :, 1)) ./ length(mb))
            adam_step!(net, gw, gb; lr = lr)
            i0 += 512
        end
    end
    return net
end

# ---------------- Flux clone (the Julia production stack) ----------------
using Flux

function init_flux_model(seed)
    model = Chain(Dense(3, 32, tanh), Dense(32, 32, tanh), Dense(32, 1))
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
    return model
end

function flux_forward(model, Z)
    """model on raw states Z (n x 2): features inside, like the torch wrapper."""
    vec(Float64.(model(Float32.(features(Z))')))
end

function train_flux_clone(X, y, epochs, seed; lr = 1e-3)
    model = init_flux_model(seed)
    opt = Flux.setup(Adam(Float32(lr)), model)
    Xt = Float32.(X)
    yt = Float32.(y)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            Flux.train!(model, [(Xt[mb, :]', reshape(yt[mb], 1, :))], opt) do m, x, yb
                mean((m(x) .- yb) .^ 2)
            end
            i0 += 512
        end
    end
    return model
end

# ---------------- vectorized episode collection + REINFORCE with advantage ------
function collect_batch(mu_fn, n_ep, len_ep, sigma, states)
    X = repmat_row([-pi + 0.2, 0.0], n_ep)
    active = trues(n_ep)
    done = falses(n_ep)
    trajs = [Vector{Tuple{Vector{Float64},Float64}}() for _ in 1:n_ep]
    s = states
    for _k in 0:(len_ep - 1)
        idx_act = findall(active)
        isempty(idx_act) && break
        mu = mu_fn(X[idx_act, :])
        s, n1, _n2 = splitmix_normals(s)
        u = clamp.(mu .+ sigma .* n1[1:length(idx_act)], -UMAX, UMAX)
        for (j, i) in enumerate(idx_act)
            push!(trajs[i], (X[i, :][:], u[j]))
        end
        for (j, i) in enumerate(idx_act)
            xi = rk4_substeps([X[i, 1], X[i, 2]], u[j])
            X[i, 1] = xi[1]; X[i, 2] = xi[2]
            if in_target(xi)
                active[i] = false
                done[i] = true
            end
        end
    end
    return trajs, done, s
end

function repmat_row(v, n)
    M = Matrix{Float64}(undef, n, length(v))
    for i in 1:n
        M[i, :] .= v
    end
    return M
end

function returns_of(traj)
    gs = zeros(length(traj))
    G = 0.0
    for t in length(traj):-1:1
        G = GAMMA * G - STEP_COST
        gs[t] = G
    end
    return gs
end

# own-MLP AC fine-tune (the anchor; mirrors ac_train but fully own)
function ac_train_own(pi_net, epochs, seed)
    reset_adam!(pi_net)                       # fresh optimizer state, as a new torch Adam
    vf = OwnMLP(3, 32, 1, seed + 777)
    curve = Float64[]
    states = seed_states(seed, 2 * N_EP * LEN_EP)
    for ep in 0:(epochs - 1)
        sigma = SIGMA1 + (SIGMA0 - SIGMA1) * (1.0 - ep / max(1, epochs - 1))
        trajs, _done, states = collect_batch(
            x -> vec(forward!(pi_net, features(x))), N_EP, LEN_EP, sigma, states)
        S = reduce(vcat, [features(reduce(vcat, [reshape(t[1], 1, 2) for t in tr])) for tr in trajs])
        A = reduce(vcat, [t[2] for tr in trajs for t in tr])
        G = reduce(vcat, [returns_of(tr) for tr in trajs])
        nS = size(S, 1)
        for _ in 1:10
            out = forward!(vf, S)
            gw, gb = backward!(vf, 2.0 .* (out .- reshape(G, :, 1)) ./ nS)
            adam_step!(vf, gw, gb; lr = LR_V)
        end
        adv = G .- vec(forward!(vf, S))
        mu = vec(forward!(pi_net, S))
        dOut = reshape(-(adv .* (A .- mu)) ./ (nS * sigma^2), :, 1)
        gw, gb = backward!(pi_net, dOut)
        adam_step!(pi_net, gw, gb; lr = LR_PI)
        push!(curve, -mean(G))
    end
    return curve
end

# Flux AC fine-tune (the Julia production stack; mirrors the torch ac_train)
function ac_train_flux(policy, epochs, seed)
    vf = init_flux_model(seed + 777)
    opt_pi = Flux.setup(Adam(Float32(LR_PI)), policy)
    opt_v = Flux.setup(Adam(Float32(LR_V)), vf)
    curve = Float64[]
    states = seed_states(seed, 2 * N_EP * LEN_EP)
    for ep in 0:(epochs - 1)
        sigma = SIGMA1 + (SIGMA0 - SIGMA1) * (1.0 - ep / max(1, epochs - 1))
        trajs, _done, states = collect_batch(
            x -> flux_forward(policy, x), N_EP, LEN_EP, sigma, states)
        S = reduce(vcat, [features(reduce(vcat, [reshape(t[1], 1, 2) for t in tr])) for tr in trajs])
        A = reduce(vcat, [t[2] for tr in trajs for t in tr])
        G = reduce(vcat, [returns_of(tr) for tr in trajs])
        nS = size(S, 1)
        St = Float32.(S)
        Gt = Float32.(G)
        for _ in 1:10
            Flux.train!(vf, [(St', reshape(Gt, 1, :))], opt_v) do m, x, yb
                mean((m(x) .- yb) .^ 2)
            end
        end
        advf = Float32.(G .- vec(Float64.(vf(St'))))
        At = Float32.(A)
        Flux.train!(policy, [(St', reshape(At, 1, :))], opt_pi) do m, x, yb
            mu = m(x)
            logp = -0.5f0 * log(Float32(2.0 * pi * sigma * sigma)) .-
                   (yb .- mu) .^ 2 ./ Float32(2.0 * sigma * sigma)
            mean(.-logp .* reshape(advf, 1, :))
        end
        push!(curve, -mean(G))
    end
    return curve
end

function greedy_steps(f, x0 = (-pi, 0.0), max_steps = 400)
    x = Float64[x0[1], x0[2]]
    for k in 0:(max_steps - 1)
        if in_target(x)
            return k, true
        end
        u = clamp(f(x), -UMAX, UMAX)
        x = rk4_substeps(x, u)
    end
    return max_steps, in_target(x)
end

# ---------------- parallel seed ensemble (reduced epochs, timing workload) ------
# own-AC variant where data collection uses a FROZEN policy callable while the
# updates land on a copy (exactly the python train_one_seed protocol: the own
# clone drives collection, the copied model receives the updates)
function ac_train_frozen(pi_frozen, pi_train, epochs, seed)
    reset_adam!(pi_train)
    vf = OwnMLP(3, 32, 1, seed + 777)
    curve = Float64[]
    states = seed_states(seed, 2 * N_EP * LEN_EP)
    for ep in 0:(epochs - 1)
        sigma = SIGMA1 + (SIGMA0 - SIGMA1) * (1.0 - ep / max(1, epochs - 1))
        trajs, _done, states = collect_batch(pi_frozen, N_EP, LEN_EP, sigma, states)
        S = reduce(vcat, [features(reduce(vcat, [reshape(t[1], 1, 2) for t in tr])) for tr in trajs])
        A = reduce(vcat, [t[2] for tr in trajs for t in tr])
        G = reduce(vcat, [returns_of(tr) for tr in trajs])
        nS = size(S, 1)
        for _ in 1:10
            out = forward!(vf, S)
            gw, gb = backward!(vf, 2.0 .* (out .- reshape(G, :, 1)) ./ nS)
            adam_step!(vf, gw, gb; lr = LR_V)
        end
        adv = G .- vec(forward!(vf, S))
        mu = vec(forward!(pi_train, S))
        dOut = reshape(-(adv .* (A .- mu)) ./ (nS * sigma^2), :, 1)
        gw, gb = backward!(pi_train, dOut)
        adam_step!(pi_train, gw, gb; lr = LR_PI)
        push!(curve, -mean(G))
    end
    return curve
end

function train_one_seed(seed, V3)
    """Clone + reduced AC for one seed; returns (seed, mean final cost)."""
    h1 = halton(M_CLONE, 2; start = 1); h2 = halton(M_CLONE, 3; start = 1)
    X = [(-pi .+ 2 * pi .* h1) (-WMAX .+ 2 * WMAX .* h2)]
    tu, _ = teacher_actions(V3, X)
    net = train_own(features(X), tu, 15, seed)
    pi_frozen = x -> vec(forward!(net, features(x)))
    # copy of the trained own weights receives the (behaviourally irrelevant)
    # AC updates, exactly like the torch copy in python
    pi_train = OwnMLP(3, 32, 1, 0)
    for l in 1:3
        pi_train.W[l] .= net.W[l]
        pi_train.b[l] .= net.b[l]
    end
    curve = ac_train_frozen(pi_frozen, pi_train, 5, seed)
    return seed, mean(curve[end - 2:end])
end

# ---------------- epoch-timing benchmark (the 8.4 workload) ----------------------
function timing_benchmark()
    # deterministic 20000x3 workload from the own splitmix stream (the python
    # prototype used numpy default_rng; timing is workload-only, data identical
    # in distribution)
    n = 20000
    states = seed_states(1, 3 * n)
    s, n1, n2 = splitmix_normals(states)
    s, n3, _n4 = splitmix_normals(s)
    X = [n1 n2 n3]
    y = (n1 .+ n2 .+ n3) ./ 3.0 .+ n3
    reps = 3
    t_own = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        train_own(X, y, 20, 1)
        push!(t_own, (time_ns() - t0) / 1e9)
    end
    model = init_flux_model(1)
    opt = Flux.setup(Adam(1e-3), model)
    Xt = Float32.(X)
    yt = Float32.(y)
    t_f = Float64[]
    for _ in 1:reps
        t0 = time_ns()
        for ep in 0:19
            pp = perm_rng(n, ep)
            i0 = 1
            while i0 <= n
                mb = pp[i0:min(i0 + 1024 - 1, n)]
                Flux.train!(model, [(Xt[mb, :]', reshape(yt[mb], 1, :))], opt) do m, x, yb
                    mean((m(x) .- yb) .^ 2)
                end
                i0 += 1024
            end
        end
        push!(t_f, (time_ns() - t0) / 1e9)
    end
    return Statistics.median(t_own), Statistics.median(t_f)
end

function main(mode, workers_arg)
    mkpath(RES)
    V3 = load_v3()

    if mode == "parallel"
        workers = workers_arg
        seeds = [SEED + 100 * k for k in 0:(N_SEEDS - 1)]
        times = Float64[]
        checksum = nothing
        for _ in 1:3
            t0 = time_ns()
            results = Vector{Tuple{Int,Float64}}(undef, N_SEEDS)
            if workers == 1
                for (ki, sd) in enumerate(seeds)
                    results[ki] = train_one_seed(sd, V3)
                end
            else
                Threads.@threads for ki in 1:N_SEEDS
                    results[ki] = train_one_seed(seeds[ki], V3)
                end
            end
            push!(times, (time_ns() - t0) / 1e9)
            sort!(results; by = r -> r[1])
            s = Float64(sum(r[2] for r in results))
            checksum = checksum === nothing ? s : checksum
            @assert abs(s - checksum) < 1e-9 "checksum changed with worker count"
        end
        secs = Statistics.median(times)
        open(joinpath(RES, "parallel_ac_$(workers)_julia_h2.json"), "w") do f
            println(f, "{")
            println(f, "  \"workers\": $workers,")
            @printf(f, "  \"seconds\": %.6f,\n", secs)
            @printf(f, "  \"checksum\": %.12f,\n", checksum)
            println(f, "  \"n_seeds\": $N_SEEDS,")
            println(f, "  \"clone_epochs_reduced\": 15,")
            println(f, "  \"ac_epochs_reduced\": 5")
            println(f, "}")
        end
        println("workers=$workers seconds=", @sprintf("%.3f", secs),
                " checksum=", @sprintf("%.12f", checksum))
        return
    end

    if mode == "timing"
        t_own, t_flux = timing_benchmark()
        open(joinpath(RES, "epoch_timing_julia_h2.json"), "w") do f
            println(f, "{")
            println(f, "  \"workload\": \"MLP 3-32-32-1, 20000x3, batch 1024, 20 epochs\",")
            @printf(f, "  \"own_julia_seconds\": %.6f,\n", t_own)
            @printf(f, "  \"flux_seconds\": %.6f,\n", t_flux)
            println(f, "  \"note\": \"own path uses batch 512 and lr 3e-3 exactly as the python")
            println(f, "           train_own; the Flux path mirrors the torch path (batch 1024, lr 1e-3)\"")
            println(f, "}")
        end
        println("own=", @sprintf("%.3f", t_own), " s  flux=", @sprintf("%.3f", t_flux), " s")
        return
    end

    t0 = time_ns()
    h1 = halton(M_CLONE, 2; start = 1); h2 = halton(M_CLONE, 3; start = 1)
    X = [(-pi .+ 2 * pi .* h1) (-WMAX .+ 2 * WMAX .* h2)]
    tu, _tbest = teacher_actions(V3, X)
    F = features(X)

    # ethalon: teacher actions on a deterministic evaluation grid
    Xe = hcat(-pi .+ 2 * pi .* halton(2500, 2; start = 1),
              -WMAX .+ 2 * WMAX .* halton(2500, 3; start = 1))
    tue, _ = teacher_actions(V3, Xe)
    open(joinpath(RES, "teacher_eval_julia_h2.csv"), "w") do f
        println(f, "theta,omega,u_teacher")
        for i in 1:size(Xe, 1)
            @printf(f, "%.18e,%.18e,%.18e\n", Xe[i, 1], Xe[i, 2], tue[i])
        end
    end

    # clone: Flux (production) and own Julia (anchor)
    model = train_flux_clone(F, tu, CLONE_EPOCHS, SEED)
    steps_f, ok_f = greedy_steps(x -> flux_forward(model, x)[1])
    net_own = train_own(F, tu, CLONE_EPOCHS, SEED)
    f_own = x -> vec(forward!(net_own, features(reshape(x, 1, 2))))[1]
    steps_o, ok_o = greedy_steps(f_own)
    agree_f = mean(abs.(flux_forward(model, X) .- tu) .< 1.5)
    agree_own = mean(abs.(vec(forward!(net_own, F)) .- tu) .< 1.5)

    # teacher greedy rollout (the reference)
    x = Float64[-pi, 0.0]
    steps_teacher, ok_teacher = 400, false
    for k in 0:399
        if in_target(x)
            steps_teacher, ok_teacher = k, true
            break
        end
        t1, _ = teacher_actions(V3, reshape(x, 1, 2))
        x = rk4_substeps(x, t1[1])
    end

    # actor-critic fine-tune from the clone (Flux = production; own = anchor)
    curve_f = ac_train_flux(model, AC_EPOCHS, SEED + 1)
    steps_ac_f, ok_ac_f = greedy_steps(x -> flux_forward(model, x)[1])
    net_own2 = OwnMLP(3, 32, 1, SEED)
    # start the own-AC from the SAME trained own-clone weights (fresh Adam state
    # happens inside ac_train_own); copy weights from net_own
    for l in 1:3
        net_own2.W[l] .= net_own.W[l]
        net_own2.b[l] .= net_own.b[l]
    end
    curve_o = ac_train_own(net_own2, AC_EPOCHS, SEED + 1)
    steps_ac_o, ok_ac_o = greedy_steps(x -> vec(forward!(net_own2, features(reshape(x, 1, 2))))[1])

    elapsed = (time_ns() - t0) / 1e9
    open(joinpath(RES, "ac_curve_julia_h2.csv"), "w") do f
        println(f, "mean_cost")
        for c in curve_f
            @printf(f, "%.18e\n", c)
        end
    end
    open(joinpath(RES, "ac_curve_own_julia_h2.csv"), "w") do f
        println(f, "mean_cost")
        for c in curve_o
            @printf(f, "%.18e\n", c)
        end
    end
    z_sum_clone = Float64(sum(vec(forward!(net_own, F))))
    env_str = "Windows-10-$(Sys.windows_version())-SP0"
    open(joinpath(RES, "summary_ac_julia_h2.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"gamma\": %.4f,\n", GAMMA)
        println(f, "  \"m_clone\": $M_CLONE,")
        println(f, "  \"clone_epochs\": $CLONE_EPOCHS,")
        println(f, "  \"ac_epochs\": $AC_EPOCHS,")
        println(f, "  \"n_ep\": $N_EP,")
        println(f, "  \"len_ep\": $LEN_EP,")
        println(f, "  \"teacher_steps\": $steps_teacher,")
        println(f, "  \"teacher_reached\": $ok_teacher,")
        @printf(f, "  \"clone_flux_agreement\": %.12f,\n", agree_f)
        println(f, "  \"clone_flux_steps\": $steps_f,")
        println(f, "  \"clone_flux_reached\": $ok_f,")
        @printf(f, "  \"clone_own_agreement\": %.12f,\n", agree_own)
        println(f, "  \"clone_own_steps\": $steps_o,")
        println(f, "  \"clone_own_reached\": $ok_o,")
        println(f, "  \"ac_steps\": $steps_ac_f,")
        println(f, "  \"ac_reached\": $ok_ac_f,")
        println(f, "  \"ac_own_steps\": $steps_ac_o,")
        println(f, "  \"ac_own_reached\": $ok_ac_o,")
        @printf(f, "  \"ac_cost_first\": %.12f,\n", curve_f[1])
        @printf(f, "  \"ac_cost_last\": %.12f,\n", curve_f[end])
        @printf(f, "  \"ac_own_cost_first\": %.12f,\n", curve_o[1])
        @printf(f, "  \"ac_own_cost_last\": %.12f,\n", curve_o[end])
        @printf(f, "  \"z_sum_clone\": %.12f,\n", z_sum_clone)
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
    println("teacher: steps=$steps_teacher reached=$ok_teacher")
    println("clone flux: agreement=", @sprintf("%.4f", agree_f), " steps=$steps_f reached=$ok_f")
    println("clone own:  agreement=", @sprintf("%.4f", agree_own), " steps=$steps_o reached=$ok_o")
    println("AC flux: steps=$steps_ac_f reached=$ok_ac_f cost ",
            @sprintf("%.4f", curve_f[1]), " -> ", @sprintf("%.4f", curve_f[end]))
    println("AC own:  steps=$steps_ac_o reached=$ok_ac_o cost ",
            @sprintf("%.4f", curve_o[1]), " -> ", @sprintf("%.4f", curve_o[end]))
    println("elapsed ", @sprintf("%.1f", elapsed), " s")
end

mode = length(ARGS) >= 1 ? ARGS[1] : "full"
workers_arg = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1
main(mode, workers_arg)
