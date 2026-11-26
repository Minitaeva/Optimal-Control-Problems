# GPU epoch timing for the Table 8.4 workload: Flux on CUDA.
#
# The exact 8.4 workload (MLP 3-32-32-1, 20000x3 inputs, batch 1024, 20 Adam
# epochs, lr 1e-3) moved to the CUDA GPU of the host-2 machine. Data and the
# per-epoch permutation streams are produced on the CPU with the same
# SplitMix64 helpers as the host-1 timing mode (identical formulas, copied
# from actor_critic.jl); only the model and the training loop run on the GPU.
#
# Protocol: one warmup pass + three timed repetitions, median reported,
# CUDA.synchronize() brackets.
#
# Run:  julia gpu_epochs_flux.jl
# Writes results/gpu_82_julia.csv.
using Flux
using CUDA
using Statistics
using Printf

const GOLD = 0x9E3779B97F4A7C15
const M1C = 0xBF58476D1CE4E5B9
const M2C = 0x94D049BB133111EB

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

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

function train_epochs_gpu(model, opt, X32, y32, n)
    for ep in 0:19
        pp = perm_rng(n, ep)                      # CPU permutation vector
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 1024 - 1, n)]
            xb = CuArray(X32[mb, :]')             # (features x batch) on the GPU
            yb = CuArray(reshape(y32[mb], 1, :))
            Flux.train!(model, [(xb, yb)], opt) do m, x, ybatch
                mean((m(x) .- ybatch) .^ 2)
            end
            i0 += 1024
        end
    end
end

function main()
    @assert CUDA.functional()
    n = 20000
    states = seed_states(1, 3 * n)
    s, n1, n2 = splitmix_normals_like(states)
    s, n3, _n4 = splitmix_normals_like(s)
    X = [n1 n2 n3]
    y = (n1 .+ n2 .+ n3) ./ 3.0 .+ n3
    model = init_flux_model(1) |> gpu
    opt = Flux.setup(Adam(1e-3), model)
    X32 = Float32.(X)
    y32 = Float32.(y)

    train_epochs_gpu(model, opt, X32, y32, n)   # warmup (kernel compilation)
    times = Float64[]
    for _ in 1:3
        CUDA.synchronize()
        t0 = time()
        train_epochs_gpu(model, opt, X32, y32, n)
        CUDA.synchronize()
        push!(times, time() - t0)
    end
    med = Statistics.median(times)

    mkpath(RES)
    open(joinpath(RES, "gpu_82_julia.csv"), "w") do f
        println(f, "stack,dtype,seconds_median,seconds_s1,seconds_s2,seconds_s3")
        println(f, "Flux CUDA ", name(CUDA.device()), ",fp32,",
                @sprintf("%.4f", med), ",",
                join([@sprintf("%.4f", t) for t in times], ","))
    end
    println("Flux CUDA epoch set (20 epochs): median ", @sprintf("%.3f", med),
            " s (samples ", join([@sprintf("%.3f", t) for t in times], ", "), ")")
    println("wrote ", joinpath(RES, "gpu_82_julia.csv"))
end

# splitmix_normals equivalent (two chained rounds -> Box-Muller normals)
function splitmix_normals_like(states::Vector{UInt64})
    s1, u1 = splitmix_uniforms(states)
    s2, u2 = splitmix_uniforms(s1)
    r = sqrt.(-2.0 .* log.(u1))
    return s2, r .* cos.(2.0 .* pi .* u2), r .* sin.(2.0 .* pi .* u2)
end

main()
