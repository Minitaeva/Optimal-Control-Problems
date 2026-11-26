# Parallel experiment benchmark for sec2_4 (book Section 2.4.3, "Parallel
# Shooting and Reproducibility").  The parallel unit is the frozen
# experiment of the section: 64 independent shooting targets
#     q_i = 0.3 + 0.005 i,  i = 1, ..., 64,
# each solved by the bracketed safeguarded Newton on the RK4-integrated
# oscillator residual.  The frozen implementation is owned by numerics.jl
# and included here (its top-level main() call is skipped through the
# BENCH_INCLUDE guard); the strided ensemble(p) spawns exactly P tasks
# writing into a fixed-index array, so it is valid for arbitrary P (e.g.
# 12, 20, 24 on a 24-core host).  Results are collected in index order and
# summed; the checksum
#     S = sum_i root_i
# must be reproduced EXACTLY by every timed repetition (the book value is
# approximately -6.29771872826; bitwise equality across languages is not
# assumed).
#
# Protocol (frozen, as in numerics.main): one sequential reference ensemble
# serves as the checksum source and the JIT warm-up; then for each P one
# untimed warm pass followed by 3 timed ensemble passes; median = middle of
# the 3 samples.  Worker counts are given on the command line (any positive
# integers, several may be swept in one run):
# Run:  julia -t <T> bench_parallel.jl <workers> [<workers> ...]   (T >= max workers)
# The row of each worker count in ../results/speedup_24_julia_h2.csv is
# created/updated (header written on first creation); the speedup column
# is recomputed against the stored workers = 1 median, so run workers = 1
# first.

BENCH_INCLUDE = true
include(joinpath(@__DIR__, "numerics.jl"))   # frozen reference implementation (main guarded)

# Create/update the row of worker count w in the speedup CSV; the speedup
# column is recomputed for all rows against the stored workers = 1 median.
function write_speedup_row(path, w, med, s1, s2, s3)
    rows = Dict{Int,NTuple{4,Float64}}()
    if isfile(path)
        for l in readlines(path)
            isempty(strip(l)) && continue
            startswith(l, "workers") && continue
            p = split(l, ",")
            rows[parse(Int, p[1])] = (parse(Float64, p[2]), parse(Float64, p[4]),
                                      parse(Float64, p[5]), parse(Float64, p[6]))
        end
    end
    rows[w] = (med, s1, s2, s3)
    base = get(rows, 1, (0.0, 0.0, 0.0, 0.0))[1]
    if w != 1 && base <= 0.0
        error("no workers=1 baseline in $path; run `julia -t 1 bench_parallel.jl 1` first")
    end
    open(path, "w") do f
        println(f, "workers,median_seconds,speedup,sample1,sample2,sample3")
        for wv in sort(collect(keys(rows)))
            medv, a, b, c = rows[wv]
            sp = wv == 1 ? 1.0 : base / medv
            @printf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", wv, medv, sp, a, b, c)
        end
    end
end

function main()
    length(ARGS) >= 1 ||
        error("usage: julia -t <T> bench_parallel.jl <workers> [<workers> ...]")
    ps = try
        [parse(Int, a) for a in ARGS]
    catch
        error("worker counts must be integers: $(ARGS)")
    end
    all(p -> p >= 1, ps) || error("worker counts must be >= 1 (got $ps)")
    pmax = maximum(ps)
    pmax <= Threads.nthreads() ||
        error("julia runs with $(Threads.nthreads()) thread(s); restart as julia -t $pmax bench_parallel.jl $(join(ps, " "))")
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)

    # sequential reference ensemble: the checksum source and the JIT warm-up
    checksum = ensemble(1)
    println("reference checksum sum_roots=", @sprintf("%.15g", checksum))

    for w in ps
        ensemble(w)                              # warmup (not timed)
        times = Float64[]
        for _ in 1:3
            local s
            t0 = time_ns()
            s = ensemble(w)
            push!(times, (time_ns() - t0) / 1e9)
            @assert s == checksum "checksum not bit-identical across P / repetitions"
        end
        @printf("workers=%d checksum=%.15g seconds=%s\n", w, checksum,
                join([@sprintf("%.6f", t) for t in sort(times)], " "))
        sort!(times)
        write_speedup_row(joinpath(outdir, "speedup_24_julia_h2.csv") ,
                          w, times[2], times[1], times[2], times[3])
    end
    println("wrote speedup_24_julia_h2.csv")
end

main()
