# Parallel ensemble benchmark for sec2_3 (book Section 2.3, Table
# tab:goddard_speedup).  The parallel unit is one full deterministic
# ensemble of M = 64 members: member i starts the frozen 6x6 shooting
# system at
#     z0_i = z* + 1e-3 (halton(i,j) - 0.5),  j = 1..6,
# with the Halton bases (2, 3, 5, 7, 11, 13); non-converged members retry
# from the exact z* (deterministic fallback).  The frozen implementation is
# owned by goddard.jl and included here (its top-level main() call is
# skipped through the BENCH_INCLUDE guard); the exact z* is re-solved
# deterministically from the frozen start (solve_main).  Checksum
#     S = sum_i (t_1,i + t_2,i + t_f,i + h_i(t_f))
# over the members in fixed index order is bit-identical for every worker
# count P (book value: S = 83.70391090604).
#
# Protocol (frozen, as in goddard.main): one sequential reference ensemble
# serves as the checksum source and the JIT warm-up; then for each P one
# untimed warm pass followed by 3 timed ensemble passes; median = middle of
# the 3 samples.  Worker counts are given on the command line (any positive
# integers, several may be swept in one run):
# Run:  julia -t <T> bench_parallel.jl <workers> [<workers> ...]   (T >= max workers)
# The row of each worker count in ../results/speedup_23_julia_h2.csv is
# created/updated (header written on first creation); the speedup column
# is recomputed against the stored workers = 1 median, so run workers = 1
# first.

BENCH_INCLUDE = true
include(joinpath(@__DIR__, "goddard.jl"))   # frozen reference implementation (main guarded)

# One full ensemble pass with P spawned chunk tasks over rounded bounds --
# for every P dividing M this is exactly the frozen run_ensemble partition
# (chunk = div(M, P)), and the form stays valid for arbitrary P (e.g. 12,
# 20, 24 on a 24-core host).  The checksum is accumulated in fixed member
# order.
function bench_ensemble(P::Int, z_star::Vector{Float64})
    results = Vector{NTuple{4, Float64}}(undef, M)
    bounds = [round(Int, M * p / P) for p in 0:P]
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in (bounds[p] + 1):bounds[p + 1]
                results[i] = member_solve(i, z_star)
            end
        end
    end
    fetch.(tasks)
    checksum = 0.0
    for i in 1:M
        t1i, t2i, tfi, hi = results[i]
        checksum += t1i + t2i + tfi + hi
    end
    return checksum
end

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

    # exact z* from the FROZEN start (deterministic, as in goddard.main)
    conv, z, iters, R = solve_main()
    conv || error("base-problem Newton did not converge (iters=$iters)")
    z_star = copy(z)

    # sequential reference ensemble: the checksum source and the JIT warm-up
    ref = 0.0
    for i in 1:M
        t1i, t2i, tfi, hi = member_solve(i, z_star)
        ref += t1i + t2i + tfi + hi
    end
    @printf("reference checksum S=%.11f\n", ref)

    for w in ps
        bench_ensemble(w, z_star)                # warmup (not timed)
        times = Float64[]
        for _ in 1:3
            t0 = time_ns()
            cks = bench_ensemble(w, z_star)
            push!(times, (time_ns() - t0) / 1e9)
            cks == ref || error("checksum drift across reps/worker counts: $cks vs $ref")
        end
        @printf("workers=%d checksum=%.11f seconds=%s\n", w, ref,
                join([@sprintf("%.6f", t) for t in sort(times)], " "))
        sort!(times)
        write_speedup_row(joinpath(outdir, "speedup_23_julia_h2.csv") ,
                          w, times[2], times[1], times[2], times[3])
    end
    println("wrote speedup_23_julia_h2.csv")
end

main()
