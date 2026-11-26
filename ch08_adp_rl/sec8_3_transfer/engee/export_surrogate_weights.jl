# Export of the Engee-trained surrogate weights and the MB-planner command
# sequence for the block model (sec 8.3). Reproduces the deterministic Flux
# surrogate of julia/transfer.jl inside the Engee session (own SplitMix64 init,
# frozen dataset protocol), verifies it against the frozen summary numbers, and
# writes the weights plus the model-based planner's command sequence to /user.
# No pretrained weights are imported: the training happens HERE.

using Flux
using Printf
using DelimitedFiles
using Statistics

const W_, H_, HEADINGS = 20, 14, 4
const START = (1.5, 1.5, 0.0)
const GOAL_CELL = (18, 12)
const TAU = 0.5
const V_FWD, V_TURN = 2.0, 0.5
const OMEGA = pi
const CMDS = [(V_FWD, 0.0), (V_TURN, OMEGA), (V_TURN, -OMEGA)]
const N_DATA = 20000
const EPOCHS = 300
const SEED = 20260704

wrap(t) = mod(t + pi, 2.0 * pi) - pi

blocked(x, y) = (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10)

function collision(px, py)
    x, y = floor(Int, px), floor(Int, py)
    return !(0 <= x < W_ && 0 <= y < H_) || blocked(x, y)
end

function blocked_vec(cx, cy)
    return ((cx .== 9) .& (cy .<= 10) .& (cy .!= 7)) .|
           ((cx .== 14) .& (cy .>= 3) .& (cy .!= 10))
end

reached_goal(px, py) = (floor(Int, px), floor(Int, py)) == GOAL_CELL

function dyn_batch(S, v, w; nsub = 5)
    n = size(S, 1)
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

function collect_data(ntr = N_DATA, seed = SEED; start = 0)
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

function load_grid_value()
    p = "/user/ch03_dp/sec3_2_diffrobot/results/robot_python.json"
    txt = read(p, String)
    m = match(r"\"values\"\s*:\s*\[([^\]]*)\]", txt)
    vals = [parse(Float64, strip(t)) for t in split(m[1], ',') if !isempty(strip(t))]
    return vals
end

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

function rollout_true(policy_fn; x0 = START, max_steps = 100)
    x = Float64[x0[1], x0[2], x0[3]]
    path = Vector{Vector{Float64}}()
    cmds = Vector{Tuple{Float64,Float64}}()
    push!(path, copy(x))
    for _k in 0:(max_steps - 1)
        if collision(x[1], x[2]) || reached_goal(x[1], x[2])
            break
        end
        v, w = policy_fn(x[1], x[2], x[3])
        push!(cmds, (v, w))
        x = dyn_batch(reshape(x, 1, 3), v, w)[1, :]
        push!(path, copy(x))
    end
    return path, cmds, reached_goal(x[1], x[2]) && !collision(path[end][1], path[end][2])
end

meanx(v) = sum(v) / length(v)

# ---------------- main ----------------
X, Y = collect_data()
cut = Int(floor(0.9 * size(X, 1)))
sur_f = flux_regress_train(X[1:cut, :], Y[1:cut, :], EPOCHS, SEED)
pred_f = Float64.(sur_f(Float32.(X[cut + 1:end, :])'))
mae_f = meanx(abs.(permutedims(pred_f) .- Y[cut + 1:end, :]))
println("surrogate: mae=", @sprintf("%.6f", mae_f), " (frozen 0.00412)")
@assert mae_f < 0.008 "surrogate one-step MAE must match the frozen scale"

VGRID = load_grid_value()

policy_mb_f = (px, py, hh) -> begin
    best, bi = 1e18, 1
    for (i, (v, w)) in enumerate(CMDS)
        Z = Float32.(reshape([px, py, sin(hh), cos(hh), v, w], 6, 1))
        d = Float64.(sur_f(Z))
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

path_mb_f, cmds_f, ok_mb_f = rollout_true(policy_mb_f)
println("MB planner: steps=", length(cmds_f), " ok=", ok_mb_f, " (frozen 34)")
@assert ok_mb_f "MB planner rollout must reach the goal"

outdir = "/user/ch08_adp_rl/sec8_3_transfer/engee"
W1 = Float64.(sur_f[1].weight); b1 = Float64.(sur_f[1].bias)
W2 = Float64.(sur_f[2].weight); b2 = Float64.(sur_f[2].bias)
W3e = Float64.(sur_f[3].weight); b3 = Float64.(sur_f[3].bias)
writedlm(joinpath(outdir, "surrogate_W1.csv"), W1, ',')
writedlm(joinpath(outdir, "surrogate_b1.csv"), b1, ',')
writedlm(joinpath(outdir, "surrogate_W2.csv"), W2, ',')
writedlm(joinpath(outdir, "surrogate_b2.csv"), b2, ',')
writedlm(joinpath(outdir, "surrogate_W3.csv"), W3e, ',')
writedlm(joinpath(outdir, "surrogate_b3.csv"), b3, ',')
# command sequence of the Engee-trained MB planner (v, w) per 0.5 s step
open(joinpath(outdir, "mb_commands.csv"), "w") do f
    println(f, "v,w")
    for (v, w) in cmds_f
        @printf(f, "%.12e,%.12e\n", v, w)
    end
end
println("SURROGATE_EXPORTED sizes: ", size(W1), " ", size(b1), " ", size(W2), " ",
        size(b2), " ", size(W3e), " ", size(b3), " steps=", length(cmds_f))
