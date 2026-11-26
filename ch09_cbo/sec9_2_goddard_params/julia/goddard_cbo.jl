# CBO on a polynomial thrust parameterization of the Goddard ascent (ch9 sec 9.2)
# - Julia port of python/goddard_cbo.py (own SplitMix64, Halton, Box-Muller).
#
# ch2 Goddard benchmark, final time FROZEN at the shooting value
# tf* = 0.19885626210374738, thrust program = degree-7 polynomial
# T(tau) = sum_k theta_k tau^k clipped to [0, 3.5]; apogee v(tf) = 0 and the
# fuel constraint m(tf) >= 0.6 enter as quadratic penalties:
#   J(theta) = -h(tf) + 1e3 max(0, 0.6 - m(tf))^2 + 1e2 v(tf)^2.
# Own fixed-step RK4 (800 steps), same rhs as ch2; the exp argument is clamped
# at 700 (overflow guard, identical on all platforms). CBO uses the sec9_1
# deterministic kit unchanged. Reference values quoted: ch2 shooting
# h* = 1.0128369183192143 (t1 = 0.0235097, t2 = 0.0726707); ch5 collocation
# h_tf = 1.012816770904. Python = C# bitwise; Julia ~1e-9 relative (openlibm).
#
# NOTE: the same file ships as the Engee notebook engee/goddard_cbo.ngscript.
using Printf

const SEED = 20260704
const TF = 0.19885626210374738
const NSTEPS = 800
const HDT = TF / NSTEPS
const DC = 310.0
const KK = 500.0
const CC = 0.5
const TMAX = 3.5
const MF = 0.6
const NDIM = 8
const NPAR = 50
const NITER = 400
const R = 16
const DT = 0.05
const LAM = 1.0
const BETA0 = 1.0
const SIG0 = 2.5
const THLO = -10.0
const THHI = 10.0
const MU_M = 1e3
const MU_V = 1e2
const HSTAR = 1.0128369183192143
const SQDT = sqrt(DT)
const BASES = (2, 3, 5, 7, 11, 13, 17, 19)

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

clipbox(v, lo, hi) = v < lo ? lo : (v > hi ? hi : v)

# ---------------- Goddard evaluation ----------------
function thrust(th::Vector{Float64}, tau::Float64)
    s = 0.0
    p = 1.0
    for k in 1:NDIM
        s += th[k] * p
        p *= tau
    end
    return clipbox(s, 0.0, TMAX)
end

# one CBO particle trajectory; state (h, v, m); returns (h, v, m) at tf
function integrate(th::Vector{Float64})
    h = 1.0
    v = 0.0
    m = 1.0
    for step in 0:NSTEPS-1
        t = step * HDT
        T1 = thrust(th, t / TF)
        T2 = thrust(th, (t + HDT / 2.0) / TF)
        T4 = thrust(th, (t + HDT) / TF)

        function rhs(hh, vv, mm, TT)
            a = min(-KK * (hh - 1.0), 700.0)
            D = DC * vv * vv * exp(a)
            g = 1.0 / (hh * hh)
            return vv, (TT - D) / mm - g, -TT / CC
        end

        a1 = rhs(h, v, m, T1)
        b1 = rhs(h + HDT / 2.0 * a1[1], v + HDT / 2.0 * a1[2],
                 m + HDT / 2.0 * a1[3], T2)
        c1 = rhs(h + HDT / 2.0 * b1[1], v + HDT / 2.0 * b1[2],
                 m + HDT / 2.0 * b1[3], T2)
        d1 = rhs(h + HDT * c1[1], v + HDT * c1[2], m + HDT * c1[3], T4)
        h += HDT * (a1[1] + 2.0 * b1[1] + 2.0 * c1[1] + d1[1]) / 6.0
        v += HDT * (a1[2] + 2.0 * b1[2] + 2.0 * c1[2] + d1[2]) / 6.0
        m += HDT * (a1[3] + 2.0 * b1[3] + 2.0 * c1[3] + d1[3]) / 6.0
    end
    return h, v, m
end

function objective(th::Vector{Float64})
    h, v, m = integrate(th)
    pm = max(0.0, MF - m)
    return -h + MU_M * pm * pm + MU_V * v * v
end

# ---------------- CBO over theta ----------------
function cbo_run(run::Int)
    X = [zeros(NDIM) for _ in 1:NPAR]
    for i in 1:NPAR, c in 1:NDIM
        X[i][c] = THLO + (THHI - THLO) * halton(run * NPAR + i - 1, BASES[c])
    end
    nbase = seed_base(SEED + 1000000000 * run)
    npair = div(NDIM + 1, 2)
    best = Inf
    Jarr = zeros(NPAR)
    vg = zeros(NDIM)
    z = zeros(NDIM)
    Xn = [zeros(NDIM) for _ in 1:NPAR]
    for it in 0:NITER-1
        for i in 1:NPAR
            Jarr[i] = objective(X[i])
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
            for c in 1:NDIM
                vg[c] += wi * X[i][c]
            end
        end
        for c in 1:NDIM
            vg[c] /= wsum
        end
        for i in 1:NPAR
            for q in 0:npair-1
                mm = (i - 1) * (NITER * npair) + it * npair + q
                zc, zs = box_muller(uniform(nbase + UInt64(2 * mm + 1)),
                                    uniform(nbase + UInt64(2 * mm + 2)))
                z[2 * q + 1] = zc
                if 2 * q + 2 <= NDIM
                    z[2 * q + 2] = zs
                end
            end
            for c in 1:NDIM
                Xn[i][c] = clipbox(X[i][c] - LAM * DT * (X[i][c] - vg[c]) +
                                   zsig * z[c], THLO, THHI)
            end
        end
        for i in 1:NPAR, c in 1:NDIM
            X[i][c] = Xn[i][c]
        end
    end
    return best
end

# ---------------- driver ----------------
function full_run()
    res = [cbo_run(run) for run in 0:R-1]
    checksum = 0.0
    hbest = -Inf
    hworst = Inf
    hsum = 0.0
    succ = 0
    for j in res            # fixed-order checksum over run order
        checksum += j
        h = -j
        hsum += h
        hbest = max(hbest, h)
        hworst = min(hworst, h)
        succ += h >= HSTAR - 5e-4 ? 1 : 0
    end
    io = IOBuffer()
    println(io, "{")
    println(io, " \"seed\": $SEED, \"ndim\": $NDIM, \"npar\": $NPAR, \"niter\": $NITER,")
    println(io, " \"dt\": $DT, \"lam\": $LAM, \"sig0\": $SIG0, \"R\": $R,")
    println(io, " \"tf\": $TF, \"nsteps\": $NSTEPS, \"mu_m\": $MU_M, \"mu_v\": $MU_V,")
    println(io, " \"hstar_ch2\": $HSTAR,")
    println(io, " \"h_final_mean\": $(@sprintf("%.17g", hsum / R)),")
    println(io, " \"h_final_best\": $(@sprintf("%.17g", hbest)),")
    println(io, " \"h_final_worst\": $(@sprintf("%.17g", hworst)),")
    println(io, " \"success_5e-4\": $succ,")
    println(io, " \"checksum\": $(@sprintf("%.17g", checksum))")
    println(io, "}")
    outdir = joinpath(@__DIR__, "..", "results")
    open(joinpath(outdir, "summary_julia.json"), "w") do fh
        write(fh, String(take!(io)))
    end
    println("summary_julia.json written")
    for (run, j) in enumerate(res)
        println("CHECKSUM run $(run - 1) $(@sprintf("%.17g", j))")
    end
end

full_run()
