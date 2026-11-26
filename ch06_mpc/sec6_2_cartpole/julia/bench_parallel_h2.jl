# Parallel ensemble benchmark for sec6_2 (_work/ch06/SPEC.md 0/2/2b, "Parallel
# artifact"). The parallel unit is one 32-run ensemble of the bound-riding
# terminal-P design: perturbed initial angles
#     phi0 = 0.5 + 5e-3*(Halton(i,2)-0.5),  i = 1..32
# (deterministic Halton, standard radical inversion, base 2; x0 = (0, 0, phi0, 0)),
# each run = the FIRST 100 closed-loop steps of the baseline setting
# (N = 20, Ts = 0.01, terminal weight P = DARE solution, plant = nonlinear
# RK4 one step per period). The condensed QP matrices (H, T, Sfree, Qbar from
# build_condensed, with P from dare) are built inside every task -- dare and
# build_condensed are cheap; each task is fully independent. Checksum = sum
# over the ensemble of phi after step 100, printed with %.12f; it is
# invariant to the worker count because every task writes its result into a
# fixed index and the reduction is a sequential sum over the index-ordered
# array. BLAS is pinned to 1 thread so the linear-algebra reductions stay
# deterministic.
# Run:  julia -t <workers> bench_parallel_h2.jl <workers>
# (workers in 1,2,4,8,12,16,20,24)
# The row of the given worker count in ../results/speedup_62_julia_h2.csv is
# created/updated (header written on first creation); the speedup column is
# recomputed against the stored workers = 1 median, so run workers = 1 first.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
# worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using LinearAlgebra, Printf

include(joinpath(@__DIR__, "cartpole_mpc.jl"))   # rhs/rk4, discretize, dare, build_condensed, gi_qp (main guarded)

BLAS.set_num_threads(1)                          # deterministic BLAS reductions inside tasks

const NBENCH_N = 20          # baseline setting horizon
const NBENCH_TS = 0.01       # baseline setting control period
const NBENCH_STEPS = 100     # closed-loop steps per run

function halton(i, b)
    f = 1.0; r = 0.0
    while i > 0
        f /= b
        r += f * (i % b)
        i = div(i, b)
    end
    r
end

function bench_phi0(i)
    0.5 + 5e-3 * (halton(i, 2) - 0.5)   # 0.5 = the bound-riding start (SPEC 2b)
end

# One perturbed run: the first 100 closed-loop steps of the baseline setting;
# returns phi after the last (100th) step. The condensed design is rebuilt per
# task (dare + build_condensed are cheap and the tasks stay independent).
function run_phi100(phi0)
    N = NBENCH_N; ts = NBENCH_TS
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, ts)
    P, _K = dare(Ad, Bd, Qd, Rd)         # terminal weight = DARE solution
    H, T, Sfree, Qbar, _Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    C = vcat(Matrix{Float64}(I, N, N), -Matrix{Float64}(I, N, N))
    d = fill(USAT, 2 * N)
    x = [0.0, 0.0, phi0, 0.0]
    for k in 1:NBENCH_STEPS
        g = T' * Qbar * (Sfree * x)
        u, _nact, ok = gi_qp(H, g, C, d)
        ok || error("bench QP failed at step $k for phi0 = $phi0")
        u1 = clamp(u[1], -USAT, USAT)    # defensive clip (QP respects the bound)
        x = rk4(x, u1, ts)               # plant = nonlinear RK4, one step per period
    end
    return x[3]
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
        error("julia runs with $(Threads.nthreads()) thread(s); restart as julia -t $w bench_parallel_h2.jl $w")
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)

    phi0s = [bench_phi0(i) for i in 1:32]
    # sequential reference ensemble: the checksum source and the JIT warm-up
    ref = 0.0
    for i in 1:32
        ref += run_phi100(phi0s[i])
    end
    @printf("reference checksum sum_phi100=%.12f\n", ref)

    ps = zeros(32)
    times = Float64[]
    for rep in 1:3
        fill!(ps, 0.0)
        t0 = time_ns()
        if w == 1
            for i in 1:32                       # sequential loop (workers = 1)
                ps[i] = run_phi100(phi0s[i])
            end
        else
            Threads.@threads for i in 1:32      # each task = an independent closed loop
                ps[i] = run_phi100(phi0s[i])
            end
        end
        push!(times, (time_ns() - t0) / 1e9)
        chk = sum(ps)          # sequential reduction over the index-ordered array
        if abs(chk - ref) > 1e-9 * (1.0 + abs(ref))
            error("checksum drift across reps/worker counts: $chk vs $ref")
        end
        @printf("workers=%d rep=%d checksum=%.12f seconds=%.6f\n", w, rep, chk, times[end])
    end
    sort!(times)
    write_speedup_row(joinpath(outdir, "speedup_62_julia_h2.csv"),
                      w, times[2], times[1], times[2], times[3])
    println("wrote speedup_62_julia_h2.csv (workers=$w)")
end

main()
