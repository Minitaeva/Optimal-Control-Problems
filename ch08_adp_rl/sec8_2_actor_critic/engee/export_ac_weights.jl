# Export of the Engee-trained clone weights for the block model (sec 8.2).
# This script REPRODUCES the deterministic Flux clone of julia/actor_critic.jl
# inside the Engee Julia session (own SplitMix64 init fed to Flux as constants,
# frozen dataset + teacher from the frozen ch3 value.csv), verifies it against
# the frozen summary numbers, and writes the trained weights to /user.
# It does NOT import any pretrained weights: the training happens HERE.

using Flux
using Printf
using DelimitedFiles
using Statistics

const GAMMA = 0.98
const STEP_COST = 0.05
const FAILURE = 100.0
const WMAX, TARGET_TH, TARGET_W = 8.0, 0.15, 0.5
const UMAX = 3.0
const TS = 0.05
const NTH3, NW3 = 101, 81
const TEACH_U = (-3.0, 0.0, 3.0)
const M_CLONE = 20000
const CLONE_EPOCHS = 100
const SEED = 20260704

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
    return sortperm(u; alg = Base.Sort.MergeSort)
end

function load_v3()
    p = "/user/ch03_dp/sec3_1_pendulum/results/value.csv"
    rows = [parse(Float64, strip(tok)) for line in eachline(p)
            for tok in split(strip(line), ',') if !isempty(strip(line))]
    n = length(rows)
    @assert n == NTH3 * NW3 "value.csv must hold $(NTH3*NW3) values, got $n"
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

features(X) = (X isa AbstractMatrix ?
               [sin.(X[:, 1]) cos.(X[:, 1]) X[:, 2]] :
               [sin(X[1]) cos(X[1]) X[2]])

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

meanx(v) = sum(v) / length(v)

# ---------------- main ----------------
V3 = load_v3()
h1 = halton(M_CLONE, 2; start = 1); h2 = halton(M_CLONE, 3; start = 1)
X = [(-pi .+ 2 * pi .* h1) (-WMAX .+ 2 * WMAX .* h2)]
tu, _tbest = teacher_actions(V3, X)
F = features(X)

model = train_flux_clone(F, tu, CLONE_EPOCHS, SEED)
steps_f, ok_f = greedy_steps(x -> flux_forward(model, x)[1])
agree_f = meanx(abs.(flux_forward(model, X) .- tu) .< 1.5)
println("clone: agreement=", @sprintf("%.4f", agree_f), " steps=", steps_f, " ok=", ok_f)
@assert ok_f "clone rollout must reach the target"
@assert abs(agree_f - 0.841) < 0.02 "clone agreement must match the frozen 0.841"

# export weights (Float64 text; Dense stores y = W * x + b with W (out x in))
outdir = "/user/ch08_adp_rl/sec8_2_actor_critic/engee"
W1 = Float64.(model[1].weight); b1 = Float64.(model[1].bias)
W2 = Float64.(model[2].weight); b2 = Float64.(model[2].bias)
W3e = Float64.(model[3].weight); b3 = Float64.(model[3].bias)
writedlm(joinpath(outdir, "ac_clone_W1.csv"), W1, ',')
writedlm(joinpath(outdir, "ac_clone_b1.csv"), b1, ',')
writedlm(joinpath(outdir, "ac_clone_W2.csv"), W2, ',')
writedlm(joinpath(outdir, "ac_clone_b2.csv"), b2, ',')
writedlm(joinpath(outdir, "ac_clone_W3.csv"), W3e, ',')
writedlm(joinpath(outdir, "ac_clone_b3.csv"), b3, ',')
println("WEIGHTS_EXPORTED sizes: ", size(W1), " ", size(b1), " ", size(W2), " ",
        size(b2), " ", size(W3e), " ", size(b3))
