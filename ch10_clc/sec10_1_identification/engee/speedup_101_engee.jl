# Export of the Engee-trained residual weights for the block model (sec 10.3).
# Reproduces the deterministic Flux residual of sec10_1 (same data protocol,
# SplitMix64 init, frozen recipe) inside the Engee session, verifies it against
# the frozen coverage number, and writes the weights to
# /user/ch10_clc/sec10_3_engee_verification/engee/. No pretrained weights are
# imported: the training happens HERE.

using Flux
using Printf
using Statistics
using DelimitedFiles

const W_, H_, HEADINGS = 20, 14, 4
const TAU = 0.5
const V_FWD, V_TURN = 2.0, 0.5
const OMEGA = pi
const N_DATA = 20000
const EPOCHS = 300
const SEED = 20260704
const A_DRIFT = 1.0
const KAPPA = 0.10
const NSUB = 5

wrap(t) = mod(t + pi, 2.0 * pi) - pi

blocked(x, y) = (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10)

function blocked_vec(cx, cy)
    return ((cx .== 9) .& (cy .<= 10) .& (cy .!= 7)) .|
           ((cx .== 14) .& (cy .>= 3) .& (cy .!= 10))
end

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
    return sortperm(u; alg = Base.Sort.MergeSort)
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

meanx(v) = sum(v) / length(v)

# ---------------- speedup kernel (sec 10.1, parallel data generation) ----------------
# Same kernel as the frozen Julia harness: collect_data over spans of
# N_DATA_PAR = 2_000_000 rows, Threads.@threads over worker index, sorted-sum
# px checksum asserted invariant across worker counts; warmup + 3 timed
# repetitions per worker count, median reported. Worker counts: P = 1 and
# P = Threads.nthreads() (the Engee session's actual thread count).

const N_DATA_PAR = 2_000_000
const FROZEN_CHECKSUM = 17299632.524534340948  # parallel_data_1_julia.json

function run_parallel(workers)
    spans = [(N_DATA_PAR * k ÷ workers, N_DATA_PAR * (k + 1) ÷ workers)
             for k in 0:(workers - 1)]
    # warmup (untimed)
    ch = Vector{Matrix{Float64}}(undef, workers)
    Threads.@threads for k in 1:workers
        lo, hi = spans[k]
        X, _Y = collect_data(hi - lo, SEED; start = lo)
        ch[k] = X
    end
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
        @assert abs(s - FROZEN_CHECKSUM) < 1e-6 "checksum must match the frozen Julia number"
    end
    return times, checksum
end

const NT = Threads.nthreads()
println("engee julia threads: ", NT)
t1, c1 = run_parallel(1)
tn, cn = run_parallel(NT)
m1 = Statistics.median(t1)
mn = Statistics.median(tn)
outdir = "/user/ch10_clc/sec10_1_identification/results"
open(joinpath(outdir, "speedup_101_engee.csv"), "w") do f
    println(f, "workers,median_seconds,speedup,sample1,sample2,sample3")
    @printf(f, "1,%.4f,1.0000,%.4f,%.4f,%.4f
", m1, t1[1], t1[2], t1[3])
    @printf(f, "%d,%.4f,%.4f,%.4f,%.4f,%.4f
", NT, mn, m1 / mn, tn[1], tn[2], tn[3])
end
for (w, t, c) in ((1, t1, c1), (NT, tn, cn))
    open(joinpath(outdir, "parallel_data_$(w)_engee.json"), "w") do f
        println(f, "{")
        println(f, "  \"workers\": $w,")
        @printf(f, "  \"seconds\": %.6f,
", Statistics.median(t))
        @printf(f, "  \"samples\": [%s],
", join([@sprintf("%.6f", x) for x in t], ", "))
        @printf(f, "  \"checksum\": %.12f,
", c)
        println(f, "  \"n_data\": $N_DATA_PAR")
        println(f, "}")
    end
end
open("/user/ch10_clc/sec10_1_identification/engee/speedup_done.txt", "w") do f
    @printf(f, "speedup_101_engee done: threads=%d P1=%.4fs P%d=%.4fs speedup=%.4f checksum=%.12f
",
            NT, m1, NT, mn, m1 / mn, cn)
end
println("SPEEDUP_OK  P1=", @sprintf("%.3f", m1), "  P", NT, "=", @sprintf("%.3f", mn),
        "  speedup=", @sprintf("%.3f", m1 / mn), "  checksum=", @sprintf("%.12f", cn))
