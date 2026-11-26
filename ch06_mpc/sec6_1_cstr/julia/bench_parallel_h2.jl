# Parallel ensemble benchmark for sec6_1 (_work/ch06/SPEC.md 0/1, "Parallel
# artifact"). The parallel unit is one 32-run ensemble of the MYOPIC
# ceiling-riding scenario (N = 3, Q = diag(500, 1), R = 0.05) truncated to the
# FIRST 10 closed-loop steps: perturbed initial states
#     x0 = (0.9, 1.0) + 1e-2*(Halton(i,2)-0.5, Halton(i,3)-0.5),  i = 1..32
# (deterministic Halton, standard radical inversion, bases 2 and 3). Each run:
# Ts = 0.1, RK4 with 4 substeps per control period, the deterministic
# two-start protocol of SPEC 0 (warm guess + full-heat guess u = +USAT, lower
# objective wins; on the first step the warm guess is zeros), plant =
# prediction (nominal). Checksum = sum over the ensemble of c after step 10,
# printed with %.12f; it is invariant to the worker count because every task
# writes its result into a fixed index and the reduction is a sequential sum
# over the index-ordered array. BLAS is pinned to 1 thread so the solver's
# internal reductions stay deterministic.
# Run:  julia -t <workers> bench_parallel_h2.jl <workers>
# (workers in 1,2,4,8,12,16,20,24)
# The row of the given worker count in ../results/speedup_61_julia_h2.csv is
# created/updated (header written on first creation); the speedup column is
# recomputed against the stored workers = 1 median, so run workers = 1 first.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
# worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using JuMP, Ipopt, Printf, LinearAlgebra

include(joinpath(@__DIR__, "cstr_mpc.jl"))   # rhs, rk4, build_model, constants, MOI (main guarded)

BLAS.set_num_threads(1)                      # deterministic BLAS reductions inside tasks

const NBENCH_N = 3            # myopic scenario horizon
const NBENCH_QW = (500.0, 1.0)  # Q = diag(500, 1), R = 0.05 (hardcoded in the model)
const NBENCH_STEPS = 10       # closed-loop steps per run

function halton(i, b)
    f = 1.0; r = 0.0
    while i > 0
        f /= b
        r += f * (i % b)
        i = div(i, b)
    end
    r
end

function bench_x0(i)
    (0.9 + 1e-2 * (halton(i, 2) - 0.5), 1.0 + 1e-2 * (halton(i, 3) - 0.5))
end

# One perturbed run: the first 10 closed-loop steps of the myopic scenario;
# returns c after the last (10th) step.
function run_myopic_10(x0)
    m, u, x0c, x0T = build_model(NBENCH_N, NBENCH_QW)
    us = zeros(NBENCH_N)                      # first-step warm guess = zeros
    x = Float64.(collect(x0))
    for k in 1:NBENCH_STEPS
        set_value(x0c, x[1]); set_value(x0T, x[2])
        # deterministic two-start protocol (SPEC ch6 0): warm/shifted guess and
        # the full-heat guess; the lower objective wins
        for j in 1:NBENCH_N; set_start_value(u[j], us[j]); end
        optimize!(m)
        termination_status(m) == MOI.LOCALLY_SOLVED ||
            error("bench warm-start solve failed at step $k for x0 = $x0")
        uv = [value(u[j]) for j in 1:NBENCH_N]
        jbest = objective_value(m)
        for j in 1:NBENCH_N; set_start_value(u[j], USAT); end
        optimize!(m)
        termination_status(m) == MOI.LOCALLY_SOLVED ||
            error("bench full-heat solve failed at step $k for x0 = $x0")
        if objective_value(m) < jbest
            uv = [value(u[j]) for j in 1:NBENCH_N]
        end
        us = vcat(uv[2:end], uv[end])         # warm start: shift by one
        x = rk4(x, uv[1], TS, NSUB)           # plant = prediction (nominal)
    end
    return x[1]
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
        error("no workers=1 baseline in $path; run `julia -t 1 bench_parallel_h2.jl 1` first")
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
    length(ARGS) >= 1 || error("usage: julia -t <workers> bench_parallel_h2.jl <workers>")
    w = parse(Int, ARGS[1])
    w in (1, 2, 4, 8, 12, 16, 20, 24) ||
        error("workers must be one of 1, 2, 4, 8, 12, 16, 20, 24 (got $w)")
    w <= Threads.nthreads() ||
        error("julia runs with $(Threads.nthreads()) thread(s); restart as julia -t $w bench_parallel.jl $w")
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)

    x0s = [bench_x0(i) for i in 1:32]
    # sequential reference ensemble: the checksum source and the JIT warm-up
    ref = 0.0
    for i in 1:32
        ref += run_myopic_10(x0s[i])
    end
    @printf("reference checksum sum_c10=%.12f\n", ref)

    cs = zeros(32)
    times = Float64[]
    for rep in 1:3
        fill!(cs, 0.0)
        t0 = time_ns()
        if w == 1
            for i in 1:32                       # sequential loop (workers = 1)
                cs[i] = run_myopic_10(x0s[i])
            end
        else
            Threads.@threads for i in 1:32      # each task = an independent closed loop
                cs[i] = run_myopic_10(x0s[i])
            end
        end
        push!(times, (time_ns() - t0) / 1e9)
        chk = sum(cs)          # sequential reduction over the index-ordered array
        if abs(chk - ref) > 1e-9 * (1.0 + abs(ref))
            error("checksum drift across reps/worker counts: $chk vs $ref")
        end
        @printf("workers=%d rep=%d checksum=%.12f seconds=%.6f\n", w, rep, chk, times[end])
    end
    sort!(times)
    write_speedup_row(joinpath(outdir, "speedup_61_julia_h2.csv"),
                      w, times[2], times[1], times[2], times[3])
    println("wrote speedup_61_julia_h2.csv (workers=$w)")
end

main()
