# Parallel speedup benchmark (parallel artifact, _work/ch05/SPEC.md 0/2).
# The parallel unit is the ensemble of 32 perturbed Goddard NLPs: q_max scaled
# by 1 + 0.02*(Halton(i,2) - 0.5), i = 1..32, each solved with JuMP + Ipopt
# (trapezoid collocation, free tf). Workers 1/2/4/8 via Threads.@spawn batches,
# median of 3; checksum = sum of h(tf) over the 32 problems, asserted identical
# across worker counts. Honest note: the ensemble is solved at the REDUCED size
# N = 120 (production is N = 400) so the full 12-rep benchmark fits the 2-core
# machine; the scaling story is identical (32 independent NLP solves).
# Run: JULIA_NUM_THREADS=8 julia bench_speedup.jl
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
# worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using JuMP, Ipopt, Printf, DelimitedFiles
const MOI = JuMP.MOI

# q_max = 0.95 * max_t q along the ch2 shooting trajectory, computed ONCE from
# Repository/ch02_indirect/sec2_3_goddard/python/trajectory.csv (columns h, v):
# max_t q = 3.73461370691811e-4 -> q_max = 3.5478830215722045e-4 (ACTIVE by design).
const QMAX = 3.5478830215722045e-4
const N_BENCH = 120

function halton(i, b)
    f = 1.0; r = 0.0
    while i > 0
        f /= b
        r += f * (i % b)
        i = div(i, b)
    end
    r
end

function goddard_rhs(x, T)
    h, v, m = x
    D = 310.0*v^2*exp(-500.0*(h-1.0))
    [v, (T-D)/m - 1.0/h^2, -T/0.5]
end

function lininterp(t, y, tq)
    out = zeros(length(tq))
    for (j, tv) in enumerate(tq)
        if tv <= t[1]; out[j] = y[1]; continue; end
        if tv >= t[end]; out[j] = y[end]; continue; end
        k = 1
        while t[k+1] < tv; k += 1; end
        w = (tv - t[k])/(t[k+1]-t[k])
        out[j] = y[k] + w*(y[k+1]-y[k])
    end
    out
end

function goddard_guess(N)
    here = dirname(@__DIR__)
    csv = joinpath(here, "..", "..", "ch02_indirect", "sec2_3_goddard",
                   "python", "trajectory.csv")
    d = readdlm(csv, ',', Float64; header=true)[1]
    tf0 = d[end, 1]
    tk = collect(range(0.0, tf0, length=N+1))
    gxs = hcat(lininterp(d[:, 1], d[:, 2], tk), lininterp(d[:, 1], d[:, 3], tk),
               lininterp(d[:, 1], d[:, 4], tk), lininterp(d[:, 1], d[:, 5], tk))
    gxs, tf0
end

# one perturbed Goddard solve; returns h(tf) (and throws on failure)
function solve_goddard_h(N, qmax, gxs, tf0)
    m = Model(Ipopt.Optimizer)
    set_optimizer_attribute(m, "print_level", 0)
    set_optimizer_attribute(m, "tol", 1e-8)
    set_optimizer_attribute(m, "constr_viol_tol", 1e-8)
    set_optimizer_attribute(m, "max_iter", 3000)
    # explicit tf bounds (sec5_1 lesson: a free tf must be boxed)
    @variable(m, 0.01 <= tf <= 5.0, start = tf0)
    @variable(m, x[1:N+1, 1:3])
    @variable(m, 0 <= T[1:N] <= 3.5)
    for k in 1:N+1, i in 1:3; set_start_value(x[k, i], gxs[k, i]); end
    for k in 1:N; set_start_value(T[k], gxs[k, 4]); end
    dt = tf / N
    @objective(m, Max, x[N+1, 1])
    for k in 1:N
        @NLconstraint(m, [i=1:3], (x[k+1, i]-x[k, i])/dt ==
            0.5*(goddard_rhs(x[k, :], T[k])[i] + goddard_rhs(x[k+1, :], T[k])[i]))
    end
    @constraint(m, x[1, 1] == 1.0)
    @constraint(m, x[1, 2] == 0.0)
    @constraint(m, x[1, 3] == 1.0)
    @constraint(m, x[N+1, 3] == 0.6)
    @NLconstraint(m, [k=1:N+1], 0.155*x[k, 2]^2*exp(-500.0*(x[k, 1]-1.0)) <= qmax)
    optimize!(m)
    if termination_status(m) != MOI.LOCALLY_SOLVED
        error("goddard bench solve failed: ", termination_status(m))
    end
    value(x[N+1, 1])
end

function main()
    out = joinpath(dirname(@__DIR__), "results"); mkpath(out)
    gxs, tf0 = goddard_guess(N_BENCH)
    qmaxs = [QMAX*(1.0 + 0.02*(halton(i, 2) - 0.5)) for i in 1:32]
    println("threads=", Threads.nthreads())
    hs0 = zeros(32)
    for i in 1:32   # sequential reference solves (also the checksum source)
        hs0[i] = solve_goddard_h(N_BENCH, qmaxs[i], gxs, tf0)
    end
    checksum0 = sum(hs0)
    @printf("reference checksum sum_h=%.12f\n", checksum0)
    rows = []
    for w in (1, 2, 4, 8, 12, 16, 20, 24)
        times = Float64[]; chk = 0.0
        for rep in 1:3
            hs = zeros(32)
            idx = [collect(i:w:32) for i in 1:w]
            t0 = time_ns()
            Threads.@sync for c in 1:w
                Threads.@spawn for i in idx[c]
                    hs[i] = solve_goddard_h(N_BENCH, qmaxs[i], gxs, tf0)
                end
            end
            push!(times, (time_ns() - t0) / 1e9)
            chk = sum(hs)
            if abs(chk - checksum0) > 1e-9 * (1.0 + abs(checksum0))
                error("checksum drift across worker counts: ", chk, " vs ", checksum0)
            end
        end
        sort!(times)
        push!(rows, (w, times[2], times[1], times[2], times[3]))
        @printf("workers=%d median_seconds=%.6f checksum=%.12f\n", w, times[2], chk)
    end
    open(joinpath(out, "speedup_52_julia_h2.csv"), "w") do f
        println(f, "workers,median_seconds,speedup,sample1,sample2,sample3")
        for (w, med, s1, s2, s3) in rows
            @printf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w, med, rows[1][2]/med, s1, s2, s3)
        end
    end
    println("wrote speedup_52_julia_h2.csv")
end
main()
