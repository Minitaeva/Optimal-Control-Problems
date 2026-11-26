# brachistochrone.jl — sec 2.1 reference implementation: indirect method /
# cycloid shooting for the brachistochrone problem (Julia 1.13, stdlib only).
#
# Plain Julia script, no packages. Run with:
#   julia -t 8 brachistochrone.jl
#
# Implements SPEC sections 1-4:
#   1. safeguarded Newton solve of F(tau) = (tau - sin tau) - r (1 - cos tau) = 0
#      on the bracket [pi, 2*pi - 0.1] with a bisection fallback, cycloid
#      reconstruction, and an independent Simpson quadrature verification of T*
#      over tau (N = 401 points, removable singularity at tau = 0 guarded by
#      the analytical limit sqrt(a/g)).
#   2. Benchmarks: analytic chord time T_line, and golden-section minimization
#      of the trial family y = y1 (x/x1)^alpha using Simpson quadrature with
#      the substitution x = x1 sin^2(phi), 400 panels.
#   3. Deterministic Halton(2,3) ensemble (M = 256, manual radical inverse);
#      per-member full Newton + golden-section solve; checksum = sum(T*_i +
#      0.01 alpha*_i) must be bit-identical for all P; P in {1,2,4,8}
#      implemented as P spawned tasks over M/P chunks; warmup + 3 repetitions,
#      median wall time, speedup = t(1)/t(P).
#   4. Output labels identical to the other platform implementations.
#
# Deterministic: no RNG at all; the checksum is accumulated in fixed index
# order i = 1..M, independent of the number of tasks P.

using Printf

# ---------------------------------------------------------------- constants
const X1 = 1.0   # endpoint B x-coordinate [m]
const Y1 = 0.5   # endpoint B y-coordinate [m], y positive downward
const G  = 9.81  # gravity [m/s^2]
const M  = 256   # ensemble size

# Fixed Simpson grid phi_j = j * (pi/2)/400, j = 0..400, for the trial-family
# quadrature; the sine/cosine values are independent of alpha and of the
# member endpoints, so they are precomputed once (deterministic, read-only).
const NGRID = 400
const HGRID = (pi / 2.0) / NGRID
const SP = [sin(j * HGRID) for j in 0:NGRID]
const CP = [cos(j * HGRID) for j in 0:NGRID]

# ------------------------------------------------- section 1: cycloid solve
# Reduced boundary-value problem: F(tau) = (tau - sin tau) - r (1 - cos tau),
# r = x1 / y1. Safeguarded Newton from scratch (no library root-finders).
F(tau, r)  = (tau - sin(tau)) - r * (1.0 - cos(tau))
dF(tau, r) = (1.0 - cos(tau)) - r * sin(tau)

# Solve F(tau) = 0 with tau0 = pi on the bracket [pi, 2*pi - 0.1].
# Newton step; if a Newton iterate leaves the bracket, fall back to a
# bisection step. Stop when |F| < 1e-13 or |dtau| < 1e-14 (max 100 iters).
# Returns (tau_f, niter, history) with history = (k, tau_k, F(tau_k)) tuples.
function solve_tau_f(r::Float64)
    lo, hi = pi, 2.0 * pi - 0.1
    @assert F(lo, r) < 0.0 && F(hi, r) > 0.0 "bracket must satisfy F(lo) < 0 < F(hi)"
    tau = pi   # initial guess tau0
    hist = Tuple{Int, Float64, Float64}[(0, tau, F(tau, r))]
    niter = 0
    for k in 1:100
        tau_new = tau - F(tau, r) / dF(tau, r)
        if tau_new < lo || tau_new > hi
            tau_new = 0.5 * (lo + hi)   # bisection fallback (safeguard)
        end
        f_new = F(tau_new, r)
        if f_new < 0.0
            lo = tau_new
        else
            hi = tau_new
        end
        dtau = tau_new - tau
        tau = tau_new
        niter = k
        push!(hist, (k, tau, f_new))
        if abs(f_new) < 1e-13 || abs(dtau) < 1e-14
            break
        end
    end
    return tau, niter, hist
end

# Minimal descent time along the reconstructed cycloid:
#   x(tau) = a (tau - sin tau), y(tau) = a (1 - cos tau),  T* = tau_f sqrt(a/g).
function cycloid_T_star(tau_f::Float64, y1::Float64)
    a = y1 / (1.0 - cos(tau_f))
    return a, tau_f * sqrt(a / G)
end

# Independent Simpson verification quadrature of T along the cycloid,
# tau in [0, tau_f], N = 401 points (400 panels). Raw integrand
#   ds/v = sqrt(x'(tau)^2 + y'(tau)^2) / sqrt(2 g y(tau)),
# with x' = a (1 - cos tau), y' = a sin tau, y = a (1 - cos tau).
# NOTE (removable singularity, deliberate teaching point): at tau = 0 the raw
# quotient is 0/0. Analytically sqrt(x'^2+y'^2) = 2 a sin(tau/2) and
# sqrt(2 g y) = 2 sqrt(g a) sin(tau/2), so ds/v = sqrt(a/g) = const along the
# whole cycloid; we therefore evaluate the analytical limit sqrt(a/g) at the
# left endpoint and the raw quotient at every interior point.
function cycloid_time_quad(tau_f::Float64, a::Float64)
    N = 401
    h = tau_f / (N - 1)
    s = 0.0
    for j in 0:(N - 1)
        tau = j * h
        if j == 0
            f = sqrt(a / G)   # analytical limit of the raw 0/0 integrand
        else
            dx = a * (1.0 - cos(tau))
            dy = a * sin(tau)
            y  = a * (1.0 - cos(tau))
            f = sqrt(dx * dx + dy * dy) / sqrt(2.0 * G * y)
        end
        w = (j == 0 || j == N - 1) ? 1 : (j % 2 == 1 ? 4 : 2)
        s += w * f
    end
    return s * h / 3.0
end

# ------------------------------------------------- section 2: benchmarks
# Straight chord y = (y1/x1) x: analytic descent time
#   T_line = sqrt( 2 x1 (1 + k^2) / (g k) ),  k = y1 / x1.
function T_line_chord(x1::Float64, y1::Float64)
    k = y1 / x1
    return sqrt(2.0 * x1 * (1.0 + k * k) / (G * k))
end

# Descent time of the trial family y_alpha(x) = y1 (x/x1)^alpha by Simpson
# quadrature after the substitution x = x1 sin^2(phi), phi in [0, pi/2],
# dx = 2 x1 sin(phi) cos(phi) dphi; 400 panels.
# The raw integrand is sqrt((1 + y'^2) / (2 g y)) * dx/dphi with
# y = y1 sin(phi)^(2 alpha), y' = (alpha y1 / x1) sin(phi)^(2 alpha - 2).
#
# IMPORTANT DEVIATION (documented): the SPEC states the substituted
# integrand is "smooth (finite) at phi = 0 for every alpha > 0". That is not
# correct: for alpha < 1 it diverges like phi^(alpha - 1) (integrable but
# NOT finite), and a raw 400-panel Simpson sum then underestimates T(alpha)
# by up to several 1e-2, which drives the golden-section minimum to the
# search boundary alpha = 0.3 and makes T(alpha*) come out BELOW T* —
# violating the SPEC's own mandatory check "T(alpha*) must be slightly ABOVE
# T*". (For alpha >= 2 the descent time itself diverges logarithmically, so
# no quadrature can be correct there; the golden section never visits that
# region since T(alpha) is far above T*.)
#
# We therefore remove the endpoint singularity analytically for 0 < alpha < 1
# by SUBTRACTING its exact asymptotic profile
#   g(phi) = A cos(phi) sin(phi)^(alpha - 1),  A = 2 alpha sqrt(y1 / (2 g)),
# whose integral over [0, pi/2] is A/alpha = 2 sqrt(y1 / (2 g)) exactly
# (antiderivative A sin(phi)^alpha / alpha). The remainder
# f - g = O(sin(phi)^(3 - 3 alpha)) is smooth at phi = 0, so the plain
# Simpson sum is accurate. For alpha >= 1 the raw integrand is used: the true
# limit at phi = 0 is taken where it exists (0 for alpha > 1, a finite value
# for alpha == 1, which makes T(1) match the analytic T_line to machine
# precision). All conventions are fixed and deterministic, hence reproducible
# on every platform that applies the same subtraction.
function T_trial(alpha::Float64, x1::Float64, y1::Float64)
    n = 400
    h = (pi / 2.0) / n
    c = alpha * y1 / x1
    if alpha < 1.0
        # Singularity-subtracted quadrature for 0 < alpha < 1.
        A = 2.0 * alpha * sqrt(y1 / (2.0 * G))   # asymptotic amplitude
        s = 0.0
        for j in 0:n
            sp = SP[j + 1]
            if j == 0
                f = 0.0   # limit of (f_raw - g) at phi = 0
            else
                y    = y1 * sp^(2.0 * alpha)
                dydx = c * sp^(2.0 * alpha - 2.0)
                dxdp = 2.0 * x1 * sp * CP[j + 1]
                f_raw = sqrt((1.0 + dydx * dydx) / (2.0 * G * y)) * dxdp
                f = f_raw - A * CP[j + 1] * sp^(alpha - 1.0)
            end
            w = (j == 0 || j == n) ? 1 : (j % 2 == 1 ? 4 : 2)
            s += w * f
        end
        return s * h / 3.0 + A / alpha   # add back the analytic integral of g
    else
        # Raw Simpson quadrature for alpha >= 1 (integrand is finite there:
        # limit 0 for alpha > 1, finite for alpha == 1).
        s = 0.0
        for j in 0:n
            sp = SP[j + 1]
            if j == 0
                f = alpha > 1.0 ? 0.0 : 2.0 * x1 * sqrt((1.0 + c * c) / (2.0 * G * y1))
            else
                y    = y1 * sp^(2.0 * alpha)
                dydx = c * sp^(2.0 * alpha - 2.0)
                dxdp = 2.0 * x1 * sp * CP[j + 1]
                f = sqrt((1.0 + dydx * dydx) / (2.0 * G * y)) * dxdp
            end
            w = (j == 0 || j == n) ? 1 : (j % 2 == 1 ? 4 : 2)
            s += w * f
        end
        return s * h / 3.0
    end
end

# Golden-section minimization of f on [a, b], tol 1e-10 on the bracket width,
# max 200 iterations. Returns (x_min, f(x_min), niter).
function golden_section(f, a::Float64, b::Float64, tol::Float64, maxiter::Int)
    gr = (sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = f(c)
    fd = f(d)
    it = 0
    while (b - a) > tol && it < maxiter
        if fc < fd
            b = d; d = c; fd = fc
            c = b - gr * (b - a)
            fc = f(c)
        else
            a = c; c = d; fc = fd
            d = a + gr * (b - a)
            fd = f(d)
        end
        it += 1
    end
    x = 0.5 * (a + b)
    return x, f(x), it
end

# --------------------------------------- section 3: deterministic ensemble
# Halton radical inverse in the given base, implemented manually.
function radical_inverse(i::Int, base::Int)
    r = 0.0
    f = 1.0 / base
    while i > 0
        r += f * (i % base)
        i = i ÷ base
        f /= base
    end
    return r
end

# One ensemble member: perturbed endpoints from Halton(2,3), index i = 1..M,
#   x1_i = x1 (1 + 0.1 (u_i - 0.2)),  y1_i = y1 (1 + 0.1 (v_i - 0.2)),
# then the full safeguarded Newton solve AND the full golden-section alpha*
# optimization for that member. Returns (T*_i, alpha*_i).
function member_solve(i::Int)
    u = radical_inverse(i, 2)
    v = radical_inverse(i, 3)
    x1i = X1 * (1.0 + 0.1 * (u - 0.2))
    y1i = Y1 * (1.0 + 0.1 * (v - 0.2))
    r = x1i / y1i
    tau_f, _, _ = solve_tau_f(r)
    _, Tstar = cycloid_T_star(tau_f, y1i)
    alpha_opt, _, _ = golden_section(al -> T_trial(al, x1i, y1i), 0.3, 3.0, 1e-10, 200)
    return Tstar, alpha_opt
end

# Run the whole ensemble with P independent spawned tasks over M/P chunks
# (M is divisible by all P in {1,2,4,8}). Every member is computed
# independently; the checksum is then accumulated in fixed index order i =
# 1..M, so the result is bit-identical for every P (no reduction-order races).
function run_ensemble(P::Int)
    Tstars = Vector{Float64}(undef, M)
    alphas = Vector{Float64}(undef, M)
    chunk = M ÷ P
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in ((p - 1) * chunk + 1):(p * chunk)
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

# ------------------------------------------------------------- section 4: IO
fmt(x::Float64) = @sprintf("%.12g", x)

function main()
    println("=== Brachistochrone: indirect method / cycloid shooting (sec 2.1) ===")
    println("base problem: x1=1.0 y1=0.5 g=9.81")

    # --- section 1: base problem ---
    r = X1 / Y1
    tau_f, niter, hist = solve_tau_f(r)
    a, Tstar = cycloid_T_star(tau_f, Y1)
    Tquad = cycloid_time_quad(tau_f, a)

    println("tau_f        = ", fmt(tau_f))
    println("a            = ", fmt(a))
    println("T_star       = ", fmt(Tstar))
    println("|F(tau_f)|   = ", fmt(abs(F(tau_f, r))))
    println("x(tf)-x1     = ", fmt(a * (tau_f - sin(tau_f)) - X1))
    println("y(tf)-y1     = ", fmt(a * (1.0 - cos(tau_f)) - Y1))
    println("T_quad       = ", fmt(Tquad), "   (independent Simpson verification)")

    # --- section 2: benchmarks ---
    Tline = T_line_chord(X1, Y1)
    alpha_opt, Topt, _ = golden_section(al -> T_trial(al, X1, Y1), 0.3, 3.0, 1e-10, 200)
    println("T_line       = ", fmt(Tline))
    println("T_line/T_star= ", fmt(Tline / Tstar))
    println("alpha*       = ", fmt(alpha_opt), "  T(alpha*) = ", fmt(Topt), "  (above T_star)")
    println("newton_iters = ", niter)

    # Newton iteration history for the base problem -> convergence figure.
    open("newton_history.csv", "w") do io
        println(io, "k,tau,F")
        for (k, tau, fv) in hist
            println(io, k, ",", @sprintf("%.17e", tau), ",", @sprintf("%.17e", fv))
        end
    end

    # Trial family on the grid alpha = 0.4, 0.5, ..., 2.0 (17 values).
    open("trial_family.csv", "w") do io
        println(io, "alpha,T")
        for j in 0:16
            al = 0.4 + 0.1 * j
            println(io, @sprintf("%.17e", al), ",", @sprintf("%.17e", T_trial(al, X1, Y1)))
        end
    end

    # --- section 3: parallel ensemble, timing protocol ---
    # One small warmup run first (not timed).
    run_ensemble(8)

    Ps = (1, 2, 4, 8)
    med = Dict{Int, Float64}()
    all_checksums = Float64[]
    for P in Ps
        ts = Float64[]
        for _ in 1:3
            t0 = time_ns()
            c = run_ensemble(P)
            push!(ts, (time_ns() - t0) / 1e9)
            push!(all_checksums, c)
        end
        sort!(ts)
        med[P] = ts[2]   # median of 3 repetitions
    end
    # Determinism check: the checksum must be bit-identical for all P and
    # across all repetitions (it is accumulated in fixed member order).
    for c in all_checksums
        @assert c == all_checksums[1] "checksum not bit-identical across P / repetitions"
    end
    checksum = all_checksums[1]

    println("ensemble: M=256 checksum = ", @sprintf("%.12e", checksum),
            "  (must be identical for all P)")
    t1 = med[1]
    for P in Ps
        @printf "P=%d  t=%.3fs  speedup=%.2fx\n" P med[P] t1 / med[P]
    end
end

# Bench mode: bench_parallel.jl defines BENCH_INCLUDE = true before including
# this file, so the top-level main() call is skipped there (direct runs and
# the Engee notebook are unaffected).
if !@isdefined(BENCH_INCLUDE)
    main()
end
