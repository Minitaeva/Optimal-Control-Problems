# Consensus-based optimization on the Rastrigin and Ackley benchmarks (ch9 sec 9.1)
# - Julia port of python/cbo_benchmarks.jl (own SplitMix64, Halton, Box-Muller).
#
# CBO is tested for globality against three deterministic baselines (PSO,
# simulated annealing, multistart gradient descent). All stochastic ingredients
# are deterministic streams shared with Python/C# (common random numbers):
# SplitMix64 uniforms, Box-Muller pairs interleaved into components, Halton
# initial particles (run r starts at radical-inverse index r*NPAR), stream seeds
# CBO 1e9*run, PSO 2e9*run + 1e5*it, SA 3e9*run with state 2*(it*npair+q)+1/+2,
# acceptance 4e9*run + it.
#
# Modes: full (default, writes results/summary_julia_h2.json) |
#        bench <workers> (warmup + 3 timed repetitions, prints "median s1 s2 s3";
#        run as `julia -t W cbo_benchmarks_h2.jl bench W`).
# NOTE: the same file ships as the Engee notebook engee/cbo_benchmarks.ngscript.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using Printf

const SEED = 20260704
const NPAR = 50
const NITER = 300
const R = 32
const MSTART = 16
const DT = 0.05
const LAM = 1.0
const SIG0 = 2.5
const ALPHA = 0.5
const BETA0 = 1.0
const GAMMA = 1.0
const FD_H = 1e-6
const GD_STEP0 = 0.05
const GD_DECAY = 0.999
const W_PSO = 0.729844
const C1 = 1.496180
const C2 = 1.496180
const T0_SA = 1.0
const RHO_SA = 0.99
const SQDT = sqrt(DT)
const BASES = (2, 3, 5, 7, 11, 13, 17, 19)
const TOL_RASTRIGIN = 0.5
const TOL_ACKLEY = 1e-2

# ---------------- deterministic kit ----------------
seed_base(seed) = UInt64(seed) * 0x0000000100000000  # (seed * 2^32) mod 2^64

function uniform(state::UInt64)
    s1 = state + 0x9E3779B97F4A7C15
    z = xor(s1, s1 >> 30)
    z = z * 0xBF58476D1CE4E5B9
    z = xor(z, z >> 27)
    z = z * 0x94D049BB133111EB
    z = xor(z, z >> 31)
    u = Float64(z >> 11) / 9007199254740992.0
    return min(u, 1.0 - 1e-16)
end

function box_muller(u1::Float64, u2::Float64)
    a = u1 < 1e-300 ? 1e-300 : u1
    r = sqrt(-2.0 * log(a))
    return r * cos(2.0 * pi * u2), r * sin(2.0 * pi * u2)
end

function halton(index::Int, bas::Int)   # radical inverse of index+1
    f = 1.0
    r = 0.0
    k = index + 1
    while k > 0
        f /= bas
        r += f * (k % bas)
        k = div(k, bas)
    end
    return r
end

# ---------------- problems ----------------
function rastrigin(x::Vector{Float64})
    s = 0.0
    for c in eachindex(x)
        s += x[c] * x[c] - 10.0 * cos(2.0 * pi * x[c])
    end
    return 10.0 * length(x) + s
end

function ackley(x::Vector{Float64})
    n = length(x)
    q1 = 0.0
    q2 = 0.0
    for c in 1:n
        q1 += x[c] * x[c]
        q2 += cos(2.0 * pi * x[c])
    end
    s1 = sqrt(q1 / n)
    s2 = q2 / n
    return 20.0 - 20.0 * exp(-0.2 * s1) + MathConstants.e - exp(s2)
end

jval(fname, x) = fname == "rastrigin" ? rastrigin(x) : ackley(x)

function boxof(fname)
    if fname == "rastrigin"
        return (-5.12, 5.12)
    else
        return (-32.768, 32.768)
    end
end

clipbox(v, lo, hi) = v < lo ? lo : (v > hi ? hi : v)

# ---------------- methods ----------------
function cbo_run(run::Int, fname::String, dim::Int)
    lo, hi = boxof(fname)
    npair = div(dim + 1, 2)
    X = [zeros(dim) for _ in 1:NPAR]
    Xn = [zeros(dim) for _ in 1:NPAR]
    for i in 1:NPAR, c in 1:dim
        X[i][c] = lo + (hi - lo) * halton(run * NPAR + i - 1, BASES[c])
    end
    nbase = seed_base(SEED + 1000000000 * run)
    best = Inf
    Jarr = zeros(NPAR)
    vg = zeros(dim)
    z = zeros(dim)
    for it in 0:NITER-1
        for i in 1:NPAR
            Jarr[i] = jval(fname, X[i])
        end
        jm = minimum(Jarr)
        if jm < best
            best = jm
        end
        beta = BETA0 * (1.0 + it)             # GAMMA = 1: exact, no libm pow
        sig = SIG0 / sqrt(1.0 + it)           # ALPHA = 1/2: IEEE-exact sqrt
        zsig = sig * SQDT
        wsum = 0.0
        fill!(vg, 0.0)
        for i in 1:NPAR
            wi = exp(-beta * (Jarr[i] - jm))
            wsum += wi
            for c in 1:dim
                vg[c] += wi * X[i][c]
            end
        end
        for c in 1:dim
            vg[c] /= wsum
        end
        for i in 1:NPAR
            for q in 0:npair-1
                m = (i - 1) * (NITER * npair) + it * npair + q
                zc, zs = box_muller(uniform(nbase + UInt64(2 * m + 1)),
                                    uniform(nbase + UInt64(2 * m + 2)))
                z[2 * q + 1] = zc
                if 2 * q + 2 <= dim
                    z[2 * q + 2] = zs
                end
            end
            for c in 1:dim
                Xn[i][c] = clipbox(X[i][c] - LAM * DT * (X[i][c] - vg[c]) + zsig * z[c], lo, hi)
            end
        end
        for i in 1:NPAR, c in 1:dim
            X[i][c] = Xn[i][c]
        end
    end
    return best
end

function pso_run(run::Int, fname::String, dim::Int)
    lo, hi = boxof(fname)
    X = [zeros(dim) for _ in 1:NPAR]
    V = [zeros(dim) for _ in 1:NPAR]
    p = [zeros(dim) for _ in 1:NPAR]
    pJ = zeros(NPAR)
    for i in 1:NPAR
        for c in 1:dim
            h = lo + (hi - lo) * halton(run * NPAR + i - 1, BASES[c])
            X[i][c] = h
            p[i][c] = h
        end
        pJ[i] = jval(fname, X[i])
    end
    garg = 1
    gj = pJ[1]
    for i in 2:NPAR
        if pJ[i] < gj
            gj = pJ[i]
            garg = i
        end
    end
    best = gj
    npd = NPAR * dim
    gv = zeros(dim)
    for it in 0:NITER-1
        b = seed_base(SEED + 2000000000 * run + 100000 * it)
        for c in 1:dim
            gv[c] = p[garg][c]   # frozen g of this iteration
        end
        for i in 1:NPAR, c in 1:dim
            e = (i - 1) * dim + c
            r1 = uniform(b + UInt64(e))
            r2 = uniform(b + UInt64(npd + e))
            V[i][c] = W_PSO * V[i][c] + C1 * r1 * (p[i][c] - X[i][c]) +
                      C2 * r2 * (gv[c] - X[i][c])
        end
        for i in 1:NPAR, c in 1:dim
            X[i][c] = clipbox(X[i][c] + V[i][c], lo, hi)
        end
        for i in 1:NPAR
            ji = jval(fname, X[i])
            if ji < pJ[i]
                pJ[i] = ji
                for c in 1:dim
                    p[i][c] = X[i][c]
                end
            end
        end
        gnew = 1
        gjnew = pJ[1]
        for i in 2:NPAR
            if pJ[i] < gjnew
                gjnew = pJ[i]
                gnew = i
            end
        end
        if gjnew < gj
            gj = gjnew
            garg = gnew
        end
        if gj < best
            best = gj
        end
    end
    return best
end

function sa_run(run::Int, fname::String, dim::Int)
    lo, hi = boxof(fname)
    npair = div(dim + 1, 2)
    x = zeros(dim)
    for c in 1:dim
        x[c] = lo + (hi - lo) * halton(run, BASES[c])
    end
    cur = jval(fname, x)
    best = cur
    T = T0_SA
    z = zeros(dim)
    xp = zeros(dim)
    pb = seed_base(SEED + 3000000000 * run)
    for it in 0:NITER-1
        for q in 0:npair-1
            zc, zs = box_muller(uniform(pb + UInt64(2 * (it * npair + q) + 1)),
                                uniform(pb + UInt64(2 * (it * npair + q) + 2)))
            z[2 * q + 1] = zc
            if 2 * q + 2 <= dim
                z[2 * q + 2] = zs
            end
        end
        for c in 1:dim
            xp[c] = clipbox(x[c] + T * z[c], lo, hi)
        end
        Jp = jval(fname, xp)
        d = Jp - cur
        if d <= 0.0
            for c in 1:dim
                x[c] = xp[c]
            end
            cur = Jp
        else
            acc = uniform(seed_base(SEED + 4000000000 * run + it) + UInt64(1))
            if acc < exp(-d / T)
                for c in 1:dim
                    x[c] = xp[c]
                end
                cur = Jp
            end
        end
        if cur < best
            best = cur
        end
        T *= RHO_SA
    end
    return best
end

function grad_run(fname::String, dim::Int)
    lo, hi = boxof(fname)
    best = Inf
    x = zeros(dim)
    g = zeros(dim)
    e = zeros(dim)
    xp = zeros(dim)
    xm = zeros(dim)
    for s in 0:MSTART-1
        for c in 1:dim
            x[c] = lo + (hi - lo) * halton(s, BASES[c])
        end
        step = GD_STEP0
        for it in 1:NITER
            for c in 1:dim
                fill!(e, 0.0)
                e[c] = FD_H
                for k in 1:dim
                    xp[k] = clipbox(x[k] + e[k], lo, hi)
                    xm[k] = clipbox(x[k] - e[k], lo, hi)
                end
                g[c] = (jval(fname, xp) - jval(fname, xm)) / (2.0 * FD_H)
            end
            for k in 1:dim
                x[k] = clipbox(x[k] - step * g[k], lo, hi)
            end
            step *= GD_DECAY
        end
        vfin = jval(fname, x)
        if vfin < best
            best = vfin
        end
    end
    return best
end

# ---------------- suite driver ----------------
struct CTask
    meth::String
    fname::String
    dim::Int
    run::Int
end

function build_tasks()
    tasks = CTask[]
    for meth in ("cbo", "pso", "sa", "grad"), fname in ("rastrigin", "ackley"),
        dim in (2, 5)
        if meth == "grad" && dim != 2
            continue
        end
        for run in 0:R-1
            push!(tasks, CTask(meth, fname, dim, run))
        end
    end
    return tasks
end

run_task(t::CTask) = t.meth == "grad" ? grad_run(t.fname, t.dim) :
                     t.meth == "cbo" ? cbo_run(t.run, t.fname, t.dim) :
                     t.meth == "pso" ? pso_run(t.run, t.fname, t.dim) :
                     sa_run(t.run, t.fname, t.dim)

function bench(workers::Int)
    tasks = build_tasks()
    res = zeros(length(tasks))
    warm() = if workers <= 1
        for k in eachindex(tasks)
            res[k] = run_task(tasks[k])
        end
    else
        Threads.@threads for k in eachindex(tasks)
            res[k] = run_task(tasks[k])
        end
    end
    warm()                                   # warmup
    samples = zeros(3)
    for rep in 1:3
        t0 = time_ns()
        warm()
        samples[rep] = (time_ns() - t0) / 1e9
    end
    sort!(samples)
    return samples[2], samples
end

function full_run()
    tasks = build_tasks()
    vals = [run_task(t) for t in tasks]
    groups = ("rastrigin_2d", "rastrigin_5d", "ackley_2d", "ackley_5d")
    io = IOBuffer()
    println(io, "{")
    println(io, " \"seed\": $SEED, \"npar\": $NPAR, \"niter\": $NITER, \"dt\": $DT,")
    println(io, " \"lam\": $LAM, \"sig0\": $SIG0, \"alpha\": $ALPHA,")
    println(io, " \"beta0\": $BETA0, \"gamma\": $GAMMA, \"R\": $R,")
    println(io, " \"problems\": {")
    firstg = true
    for (gi, group) in enumerate(groups)
        parts = split(group, "_")
        fname = parts[1]
        dim = parse(Int, replace(parts[2], "d" => ""))
        tol = fname == "rastrigin" ? TOL_RASTRIGIN : TOL_ACKLEY
        firstg || print(io, ",")
        firstg = false
        println(io, "\n  \"$group\": {")
        firstm = true
        for meth in ("cbo", "pso", "sa", "grad")
            vs = [vals[k] for (k, t) in enumerate(tasks)
                  if t.fname == fname && t.dim == dim && t.meth == meth]
            isempty(vs) && continue
            ssum = 0.0
            mn = Inf
            mx = -Inf
            succ = 0
            for v in vs            # fixed-order checksum
                ssum += v
                mn = min(mn, v)
                mx = max(mx, v)
                succ += v <= tol ? 1 : 0
            end
            sorted = sort(vs)
            med = sorted[div(length(sorted) + 1, 2)]
            firstm || print(io, ",\n")
            firstm = false
            println(io, "   \"$meth\": {\"mean\": $(@sprintf("%.17g", ssum / length(vs))), " *
                        "\"median\": $(@sprintf("%.17g", med)),")
            print(io, "    \"best\": $(@sprintf("%.17g", mn)), " *
                      "\"worst\": $(@sprintf("%.17g", mx)), \"success\": $succ, " *
                      "\"checksum\": $(@sprintf("%.17g", ssum))}")
        end
        print(io, "\n  }")
        gi == length(groups) ? println(io, "\n }") : println(io, "")
    end
    println(io, "}")
    outdir = joinpath(@__DIR__, "..", "results")
    open(joinpath(outdir, "summary_julia_h2.json"), "w") do fh
        write(fh, String(take!(io)))
    end
    # machine-readable per-run values for the cross-platform diff
    for (k, t) in enumerate(tasks)
        println("CHECKSUM $(t.fname)_$(t.dim)d $(t.meth) $(t.run) $(@sprintf("%.17g", vals[k]))")
    end
end

function main()
    mode = length(ARGS) >= 1 ? ARGS[1] : "full"
    if mode == "bench"
        workers = parse(Int, ARGS[2])
        med, samples = bench(workers)
        @printf("%.3f %.3f %.3f %.3f\n", med, samples[1], samples[2], samples[3])
    else
        full_run()
    end
end

main()
