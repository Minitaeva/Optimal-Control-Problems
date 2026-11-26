# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
# grid 1..24). Protocol otherwise identical to the host-1 benchmark.
# Parallel speedup benchmark for sec4_2 (LQG). The parallel unit is ONE FULL
# 32-run Monte-Carlo ensemble; worker counts {1,2,4,8,12,16,20,24}; median of 3 reps;
# aggregate checksums asserted identical across worker counts.
#
# Base.Threads fixes the thread count at startup, so the parent process spawns
# itself as a child per worker count:  julia -t W julia/bench_parallel_h2.jl child
# The parent collects medians and writes results/speedup_42_julia_h2.csv.
# Run from the section root (sec4_2_lqg/):  julia julia/bench_parallel_h2.jl
using Printf

ENV["LQG_BENCH"] = "1"                          # make include() skip run()
include(joinpath(@__DIR__, "lqg_cartpole.jl"))

const MREPS = 3
const WORKERS = (1, 2, 4, 8, 12, 16, 20, 24)

function child()
    # One benchmark child: warm up (JIT), then time MREPS full ensembles.
    # Machine-readable output, one key=value line per key.
    _, Ad, Bd, _, K, _, _, _, _, Wd = design()
    noise = load_noise("results/noise")
    run_ensemble(noise, Ad, Bd, K, Wd)          # warm-up / JIT, untimed
    times = Float64[]
    local akf, aekf
    for _ in 1:MREPS
        t = @elapsed kf, ekf = run_ensemble(noise, Ad, Bd, K, Wd)
        push!(times, t)
        akf, aekf = agg_est(kf), agg_est(ekf)
    end
    @printf("checksum=%.15f,%.15f,%.15f,%.15f\n", akf.rmse_x_sum, akf.rmse_phi_sum,
            aekf.rmse_x_sum, aekf.rmse_phi_sum)
    @printf("median=%.6f\n", sort(times)[2])
    @printf("samples=%.6f,%.6f,%.6f\n", times...)
    @printf("threads=%d\n", nthreads())
end

function parent()
    jl = joinpath(Sys.BINDIR, "julia")
    rows = []
    local med1
    local ref = nothing
    for w in WORKERS
        out = read(setenv(`$jl -t $w $(@__DIR__())/bench_parallel_h2.jl child`), String)
        vals = Dict{String,String}()
        for line in split(strip(out), '\n')
            parts = split(line, '='; limit = 2)
            if length(parts) == 2
                vals[strip(parts[1])] = strip(parts[2])
            end
        end
        med = parse(Float64, vals["median"])
        s = Tuple(parse(Float64, v) for v in split(vals["samples"], ','))
        key = Tuple(parse(Float64, v) for v in split(vals["checksum"], ','))
        if ref === nothing
            ref = key
        elseif key != ref
            error("checksum mismatch at workers=$w: $key vs $ref")
        end
        if w == 1
            med1 = med
        end
        push!(rows, (w, med, s))
        println("workers=$w median_seconds=$med samples=($(s[1]),$(s[2]),$(s[3]))")
    end
    mkpath("results")
    open(joinpath("results", "speedup_42_julia_h2.csv"), "w") do f
        @printf(f, "workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for (w, med, s) in rows
            @printf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w, med, med1 / med, s...)
        end
    end
    println("results/speedup_42_julia_h2.csv written")
end

if length(ARGS) >= 1 && ARGS[1] == "child"
    child()
else
    parent()
end
