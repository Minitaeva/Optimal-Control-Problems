# Statistics of success for CBO / PSO / SA on the 5-D benchmarks (ch9 sec 9.3)
# - Julia port of python/cbo_stats.py (own SplitMix64, Halton, Box-Muller).
#
# M = 100 runs per method per problem; per-run final best-so-far J, success
# rates at the sec9_1 tolerances, and a CBO budget study on 5-D Rastrigin
# (NITER in {50, 100, 200, 400}, M = 100 independent runs each). The
# deterministic kit and all constants are the sec9_1 ones, unchanged.
# Python = C# bitwise; Julia within ~1e-9 relative (openlibm last-ulp).
#
# NOTE: the same file ships as the Engee notebook engee/cbo_stats.ngscript.
using Printf

const SEED = 20260704
const NPAR = 50
const NITER = 300
const M = 100
const DIM = 5
const DT = 0.05
const LAM = 1.0
const SIG0 = 2.5
const ALPHA = 0.5
const BETA0 = 1.0
const GAMMA = 1.0
const BUDGETS = (50, 100, 200, 400)
const W_PSO = 0.729844
const C1 = 1.496180
const C2 = 1.496180
const T0_SA = 1.0
const RHO_SA = 0.99
const SQDT = sqrt(DT)
const BASES = (2, 3, 5, 7, 11, 13, 17, 19)
const TOL_RASTRIGIN = 0.5
const TOL_ACKLEY = 1e-2

# ---------------- deterministic kit (identical to sec9_1) ----------------
seed_base(seed) = UInt64(seed) * 0x0000000100000000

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

function halton(index::Int, bas::Int)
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
function cbo_run(run::Int, fname::String, niter::Int)
    lo, hi = boxof(fname)
    npair = div(DIM + 1, 2)
    X = [zeros(DIM) for _ in 1:NPAR]
    Xn = [zeros(DIM) for _ in 1:NPAR]
    for i in 1:NPAR, c in 1:DIM
        X[i][c] = lo + (hi - lo) * halton(run * NPAR + i - 1, BASES[c])
    end
    nbase = seed_base(SEED + 1000000000 * run)
    best = Inf
    Jarr = zeros(NPAR)
    vg = zeros(DIM)
    z = zeros(DIM)
    for it in 0:niter-1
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
            for c in 1:DIM
                vg[c] += wi * X[i][c]
            end
        end
        for c in 1:DIM
            vg[c] /= wsum
        end
        for i in 1:NPAR
            for q in 0:npair-1
                m = (i - 1) * (niter * npair) + it * npair + q
                zc, zs = box_muller(uniform(nbase + UInt64(2 * m + 1)),
                                    uniform(nbase + UInt64(2 * m + 2)))
                z[2 * q + 1] = zc
                if 2 * q + 2 <= DIM
                    z[2 * q + 2] = zs
                end
            end
            for c in 1:DIM
                Xn[i][c] = clipbox(X[i][c] - LAM * DT * (X[i][c] - vg[c]) + zsig * z[c], lo, hi)
            end
        end
        for i in 1:NPAR, c in 1:DIM
            X[i][c] = Xn[i][c]
        end
    end
    return best
end

function pso_run(run::Int, fname::String)
    lo, hi = boxof(fname)
    X = [zeros(DIM) for _ in 1:NPAR]
    V = [zeros(DIM) for _ in 1:NPAR]
    p = [zeros(DIM) for _ in 1:NPAR]
    pJ = zeros(NPAR)
    for i in 1:NPAR
        for c in 1:DIM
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
    npd = NPAR * DIM
    gv = zeros(DIM)
    for it in 0:NITER-1
        b = seed_base(SEED + 2000000000 * run + 100000 * it)
        for c in 1:DIM
            gv[c] = p[garg][c]
        end
        for i in 1:NPAR, c in 1:DIM
            e = (i - 1) * DIM + c
            r1 = uniform(b + UInt64(e))
            r2 = uniform(b + UInt64(npd + e))
            V[i][c] = W_PSO * V[i][c] + C1 * r1 * (p[i][c] - X[i][c]) +
                      C2 * r2 * (gv[c] - X[i][c])
        end
        for i in 1:NPAR, c in 1:DIM
            X[i][c] = clipbox(X[i][c] + V[i][c], lo, hi)
        end
        for i in 1:NPAR
            ji = jval(fname, X[i])
            if ji < pJ[i]
                pJ[i] = ji
                for c in 1:DIM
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

function sa_run(run::Int, fname::String)
    lo, hi = boxof(fname)
    npair = div(DIM + 1, 2)
    x = zeros(DIM)
    for c in 1:DIM
        x[c] = lo + (hi - lo) * halton(run, BASES[c])
    end
    cur = jval(fname, x)
    best = cur
    T = T0_SA
    z = zeros(DIM)
    xp = zeros(DIM)
    pb = seed_base(SEED + 3000000000 * run)
    for it in 0:NITER-1
        for q in 0:npair-1
            zc, zs = box_muller(uniform(pb + UInt64(2 * (it * npair + q) + 1)),
                                uniform(pb + UInt64(2 * (it * npair + q) + 2)))
            z[2 * q + 1] = zc
            if 2 * q + 2 <= DIM
                z[2 * q + 2] = zs
            end
        end
        for c in 1:DIM
            xp[c] = clipbox(x[c] + T * z[c], lo, hi)
        end
        Jp = jval(fname, xp)
        d = Jp - cur
        if d <= 0.0
            for c in 1:DIM
                x[c] = xp[c]
            end
            cur = Jp
        else
            acc = uniform(seed_base(SEED + 4000000000 * run + it) + UInt64(1))
            if acc < exp(-d / T)
                for c in 1:DIM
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

# ---------------- driver ----------------
function full_run()
    methods = ("cbo", "pso", "sa")
    problems = ("rastrigin", "ackley")
    vals = Dict{Tuple{String, String}, Vector{Float64}}()
    for meth in methods, fname in problems
        v = Vector{Float64}(undef, M)
        for run in 0:M-1
            v[run + 1] = meth == "cbo" ? cbo_run(run, fname, NITER) :
                         meth == "pso" ? pso_run(run, fname) :
                         sa_run(run, fname)
        end
        vals[(meth, fname)] = v
    end
    budget = Dict{Int, Vector{Float64}}()
    for b in BUDGETS
        v = Vector{Float64}(undef, M)
        for run in 0:M-1
            v[run + 1] = cbo_run(run, "rastrigin", b)
        end
        budget[b] = v
    end
    io = IOBuffer()
    println(io, "{")
    println(io, " \"seed\": $SEED, \"M\": $M, \"dim\": $DIM, \"npar\": $NPAR,")
    println(io, " \"sig0\": $SIG0, \"alpha\": $ALPHA,")
    println(io, " \"problems\": {")
    firstg = true
    for fname in problems
        tol = fname == "rastrigin" ? TOL_RASTRIGIN : TOL_ACKLEY
        firstg || print(io, ",")
        firstg = false
        println(io, "\n  \"$(fname)_5d\": {")
        firstm = true
        for meth in methods
            vs = vals[(meth, fname)]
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
    end
    println(io, "\n },")
    println(io, " \"budget\": {")
    firstb = true
    for b in BUDGETS
        vs = budget[b]
        ssum = 0.0
        succ = 0
        for v in vs
            ssum += v
            succ += v <= TOL_RASTRIGIN ? 1 : 0
        end
        firstb || print(io, ",\n")
        firstb = false
        println(io, "  \"$b\": {\"mean\": $(@sprintf("%.17g", ssum / length(vs))), " *
                    "\"success\": $succ, \"checksum\": $(@sprintf("%.17g", ssum))}")
    end
    println(io, " }")
    println(io, "}")
    outdir = joinpath(@__DIR__, "..", "results")
    open(joinpath(outdir, "summary_julia.json"), "w") do fh
        write(fh, String(take!(io)))
    end
    println("summary_julia.json written")
    # machine-readable per-run values for the cross-platform diff
    for fname in problems, meth in methods
        for (k, v) in enumerate(vals[(meth, fname)])
            println("CHECKSUM $(fname)_5d $(meth) $(k - 1) $(@sprintf("%.17g", v))")
        end
    end
end

full_run()
