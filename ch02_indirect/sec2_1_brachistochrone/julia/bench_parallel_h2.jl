# Parallel ensemble benchmark for sec2_1 (book Section 2.1, Table
# tab:brach_speedup).  The parallel unit is one full deterministic ensemble
# of M = 256 Halton-perturbed brachistochrone problems: member i perturbs
# the endpoints
#     x1_i = x1 (1 + 0.1 (u_i - 0.2)),  y1_i = y1 (1 + 0.1 (v_i - 0.2)),
# u_i = Halton(i, 2), v_i = Halton(i, 3) (radical inversion), then runs the
# full safeguarded Newton shooting solve AND the full golden-section alpha*
# optimization for that member.  The frozen implementation is owned by
# brachistochrone.jl and included here (its top-level main() call is
# skipped through the BENCH_INCLUDE guard).  Checksum
#     S = sum_i (T*_i + 0.01 alpha*_i)
# is accumulated in fixed member order, so it is bit-identical for every
# worker count P (book value: S = 148.952...).
#
# Protocol (frozen, as in brachistochrone.main): one sequential reference
# ensemble serves as the checksum source and the JIT warm-up; then for each
# P one untimed warm pass followed by 3 timed ensemble passes; median =
# middle of the 3 samples.  Worker counts are given on the command line
# (any positive integers, several may be swept in one run):
# Run:  julia -t <T> bench_parallel.jl <workers> [<workers> ...]   (T >= max workers)
# The row of each worker count in ../results/speedup_21_julia_h2.csv is
# created/updated (header written on first creation); the speedup column
# is recomputed against the stored workers = 1 median, so run workers = 1
# first.

BENCH_INCLUDE = true
include(joinpath(@__DIR__, "brachistochrone.jl"))   # frozen reference implementation (main guarded)

# One full ensemble pass with P spawned chunk tasks over rounded bounds --
# for every P dividing M this is exactly the frozen run_ensemble partition
# (chunk = div(M, P)), and the form stays valid for arbitrary P (e.g. 12,
# 20, 24 on a 24-core host).  The checksum is accumulated in fixed member
# order, so it is bit-identical for every P.
function bench_ensemble(P::Int)
    Tstars = Vector{Float64}(undef, M)
    alphas = Vector{Float64}(undef, M)
    bounds = [round(Int, M * p / P) for p in 0:P]
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in (bounds[p] + 1):bounds[p + 1]
                Tstars[i], alphas[i] = member_solve(i)
            end
        end
    end
    fetch.(tasks)
    checksum = 0.0
    for i in 1:M
        checksum += Tstars[i] + 0.01 * alphas[i]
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

    # sequential reference ensemble: the checksum source and the JIT warm-up
    ref = 0.0
    for i in 1:M
        t_i, a_i = member_solve(i)
        ref += t_i + 0.01 * a_i
    end
    @printf("reference checksum S=%.11e\n", ref)

    for w in ps
        bench_ensemble(w)                        # warmup (not timed)
        times = Float64[]
        for _ in 1:3
            t0 = time_ns()
            cks = bench_ensemble(w)
            push!(times, (time_ns() - t0) / 1e9)
            cks == ref || error("checksum drift across reps/worker counts: $cks vs $ref")
        end
        @printf("workers=%d checksum=%.11e seconds=%s\n", w, ref,
                join([@sprintf("%.6f", t) for t in sort(times)], " "))
        sort!(times)
        write_speedup_row(joinpath(outdir, "speedup_21_julia_h2.csv") ,
                          w, times[2], times[1], times[2], times[3])
    end
    println("wrote speedup_21_julia_h2.csv")
end

main()
