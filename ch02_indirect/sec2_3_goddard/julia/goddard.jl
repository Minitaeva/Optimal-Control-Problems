# goddard.jl — sec 2.3 reference implementation: maximum-altitude Goddard
# ascent with bounded thrust (Julia 1.13, stdlib only: Printf).
#
# Plain Julia script, no packages. Run with:
#   julia -t 8 goddard.jl
#
# This file is ALSO the Engee notebook source (the .ngscript is built from it):
# keep it a clean linear script with the section banners below.
#
# Vehicle: state x = (h, v, m), control T; maximize h(tf) with free final
# time tf:
#   h' = v;  v' = (T - D(h,v))/m - g(h);  m' = -T/c;  0 <= T <= T_max
#   D(h,v) = D_c v^2 exp(-k(h-1))  (D_c = 310, k = 500);  g(h) = 1/h^2
#   c = 0.5, T_max = 3.5;  h(0) = 1, v(0) = 0, m(0) = 1,
#   m(tf) = m_f = 0.6, v(tf) = 0 (apogee, from H(tf) = 0).
#
# Implements SPEC.md (frozen after Python prototype verification):
#   1. 6x6 indirect shooting over the canonical 3-arc structure
#      ([0,t1] bang at T_max, [t1,t2] singular arc with the closed-form
#      state feedback T_s(h,v,m), [t2,tf] coast after fuel exhaustion),
#      unknowns z = (p_h0, p_v0, p_m0, t1, t2, tf); arc-by-arc fixed-step
#      RK4 (steps_per_unit = 4000, deterministic). Residuals: sigma(t1) = 0,
#      sigma_dot(t1) = 0 (tangential junction), m(t2) = m_f, p_h(tf) = -1,
#      p_v(tf) = 0, v(tf) = 0. Newton: central-difference Jacobian
#      (eps = 1e-6), backtracking (<= 12 halvings, reject worse or non-finite
#      residuals), tol 1e-10, max 60 iterations, single deterministic start
#      z0 = (-1, -0.2, 0, 0.03, 0.075, 0.19). (The prototype's drag-homotopy
#      ladder is OBSOLETE — do not reintroduce it.)
#   2. Guards: the exp exponent is clamped at 600 in drag and in its
#      derivatives; the ordering guard 1e-6 < t1 < t2-1e-6, t2 < tf-1e-6,
#      tf < 10 and non-finite states both return the penalty residual
#      1e3*(1+|z|) in all 6 components; Gaussian elimination with partial
#      pivoting and an exactly-zero-pivot guard (the Newton step then fails).
#   3. Diagnostics by dense re-integration (2000/8000/6000 samples per arc):
#      max|H| and max|sigma| per arc (bang |sigma| up to 4.98e-02, singular
#      ~1e-11, coast positive up to 1.88e-01, max|H| ~5.6e-11); trajectory.csv
#      with columns t,h,v,m,T,sigma.
#   4. Naive demos for the book: wrong-switch (a sign detector coasts from
#      the tangential touch t1, 0.23543 of fuel stranded, loss 1.08e-02) and
#      bang-coast straight to fuel exhaustion (misses the singular arc,
#      loss 3.32e-04).
#   5. Deterministic Halton(2,3,5,7,11,13) ensemble (M = 64): member guesses
#      z* + 1e-3*(halton(i,j) - 0.5), j = 1..6; per-member full 6x6 Newton
#      with an exact-z* deterministic fallback; checksum = sum over members
#      of (t1 + t2 + tf + h(tf)), printed %.11f, bit-identical for every
#      worker count P; timing protocol P in {1,2,4,8} as P spawned chunk
#      tasks; warmup + 3 repetitions, median wall time, speedup = t(1)/t(P).
#   6. Output labels identical to the other platform implementations.
#
# Deterministic: no RNG at all; the checksum is accumulated in fixed member
# order i = 1..M, independent of the number of tasks P.

using Printf

# ---------------------------------------------------------------- constants
const DC    = 310.0    # drag coefficient D_c
const K     = 500.0    # air-density decay rate k
const C     = 0.5      # effective exhaust velocity c
const TMAX  = 3.5      # maximum thrust T_max
const MF    = 0.6      # prescribed final mass m_f

const SPU     = 4000   # RK4 steps per time unit on the shooting arcs
const FD_EPS  = 1e-6   # central-difference step for the Newton Jacobian
const TOL     = 1e-10  # Newton residual inf-norm tolerance
const MAXITER = 60     # Newton iteration cap
const MAXHALV = 12     # max step halvings in backtracking
const M       = 64     # ensemble size
const HALTON_B = (2, 3, 5, 7, 11, 13)  # Halton bases for the 6 unknowns
const Z_START = (-1.0, -0.2, 0.0, 0.03, 0.075, 0.19)  # frozen deterministic start
const NAN3 = (NaN, NaN, NaN)   # sentinel arc endpoints for penalty residuals

# --------------------------------------- section 1: model functions
# Aerodynamic drag D(h,v) = D_c v^2 exp(-k(h-1)); the exponent is clamped
# at 600 so Newton wanderings below h = 1 stay finite (SPEC guard).
function drag(h, v)
    e = exp(min(600.0, -K * (h - 1.0)))
    return DC * v * v * e
end

# Gravity g(h) = 1/h^2.
grav(h) = 1.0 / (h * h)

# Drag derivatives and g'(h), exact at v = 0 (D ~ v^2); the same exp clamp.
function dphi(h, v)
    e = exp(min(600.0, -K * (h - 1.0)))
    return (-K * DC * v * v * e, 2.0 * DC * v * e, -2.0 / (h * h * h))
end

# Closed-form singular thrust (SPEC; derived symbolically and verified — it
# keeps sigma ~1e-11 on the arc). State feedback, no costates; uses
# r = v^2/D = exp(k(h-1))/D_c, exact and safe at v = 0. c = 0.5, k = 500
# are substituted into the coefficients.
function T_singular(h, v, m)
    D = drag(h, v)
    r = exp(K * (h - 1.0)) / DC          # = v^2 / D exactly
    B = (125.0 * m * v * v + 250.0 * m * v * v * v + 0.5 * m / (h * h) +
         m * v / (h * h) - 0.5 * m * m * r / (h * h * h))
    return D + B / (v * v + 2.0 * v + 0.5)
end

# Switching function sigma = p_v/m - p_m/c (T = T_max for sigma < 0,
# T = 0 for sigma > 0, singular at sigma = 0) and its exact total time
# derivative sigma_dot = -p_h/m + p_v D_v/m^2 + p_v D/(c m^2).
sigma(x, p) = p[2] / x[3] - p[3] / C

function sigma_dot(x, p)
    _, Dv, _ = dphi(x[1], x[2])
    D = drag(x[1], x[2])
    m = x[3]
    return -p[1] / m + p[2] * Dv / (m * m) + p[2] * D / (C * m * m)
end

# Hamiltonian H = p_h v + p_v((T - D)/m - g) - p_m T/c; autonomous problem,
# so H === 0 along the whole optimal trajectory (SPEC: H(tf) = 0, and the
# free final time makes H constant).
function H(x, p, u)
    h, v, m = x
    return p[1] * v + p[2] * ((u - drag(h, v)) / m - grav(h)) - p[3] * u / C
end

# Arc controls (state feedback, re-evaluated at every RK stage point).
u_bang(x) = TMAX
u_coast(x) = 0.0
u_sing(x) = T_singular(x[1], x[2], x[3])

# --------------------------- section 2: 6x6 indirect shooting
# Combined state-costate right-hand side at control u:
#   h' = v;  v' = (u - D)/m - g;  m' = -u/c
#   p_h' = p_v D_h/m + p_v g'(h);  p_v' = -p_h + p_v D_v/m;
#   p_m' = p_v (u - D)/m^2.
function rhs(x, p, u)
    h, v, m = x
    ph, pv, pm = p
    Dh, Dv, gp = dphi(h, v)
    g = grav(h)
    D = drag(h, v)
    return (v, (u - D) / m - g, -u / C),
           (pv * Dh / m + pv * gp, -ph + pv * Dv / m, pv * (u - D) / (m * m))
end

# One arc of fixed-step RK4 from t0 to t1 (steps set by the caller,
# max(1, trunc(t*steps_per_unit)) per SPEC); ufun(x) is the state-feedback
# control, evaluated at every RK stage point (deterministic).
function rk4_arc(x0, p0, t0, t1, ufun, steps)
    x = x0
    p = p0
    dt = (t1 - t0) / steps
    sdt = 0.5 * dt
    for _ in 1:steps
        k1x, k1p = rhs(x, p, ufun(x))
        xt = x .+ sdt .* k1x
        pt = p .+ sdt .* k1p
        k2x, k2p = rhs(xt, pt, ufun(xt))
        xt = x .+ sdt .* k2x
        pt = p .+ sdt .* k2p
        k3x, k3p = rhs(xt, pt, ufun(xt))
        xt = x .+ dt .* k3x
        pt = p .+ dt .* k3p
        k4x, k4p = rhs(xt, pt, ufun(xt))
        x = x .+ (dt / 6.0) .* (k1x .+ 2.0 .* k2x .+ 2.0 .* k3x .+ k4x)
        p = p .+ (dt / 6.0) .* (k1p .+ 2.0 .* k2p .+ 2.0 .* k3p .+ k4p)
    end
    return x, p
end

# 6-vector residual for z = (p_h0, p_v0, p_m0, t1, t2, tf): integrate the
# three arcs in order (bang, singular, coast) and close the junction,
# mass, transversality and apogee conditions. The ordering guard and the
# non-finite-state guard both return the penalty residual 1e3*(1+|z|) in
# all 6 components (with NaN arc sentinels).
function residual(z::Vector{Float64})
    ph0, pv0, pm0, t1, t2, tf = z
    if !(1e-6 < t1 < t2 - 1e-6 && t2 < tf - 1e-6 && tf < 10.0)
        big = 1e3 * (1.0 + sum(abs, z))
        return (R = fill(big, 6), a1 = (NAN3, NAN3), a2 = (NAN3, NAN3),
                a3 = (NAN3, NAN3))
    end
    x1, p1 = rk4_arc((1.0, 0.0, 1.0), (ph0, pv0, pm0), 0.0, t1, u_bang,
                     max(1, trunc(Int, t1 * SPU)))
    x2, p2 = rk4_arc(x1, p1, t1, t2, u_sing,
                     max(1, trunc(Int, (t2 - t1) * SPU)))
    x3, p3 = rk4_arc(x2, p2, t2, tf, u_coast,
                     max(1, trunc(Int, (tf - t2) * SPU)))
    if !(all(isfinite, x1) && all(isfinite, x2) && all(isfinite, x3))
        big = 1e3 * (1.0 + sum(abs, z))
        return (R = fill(big, 6), a1 = (NAN3, NAN3), a2 = (NAN3, NAN3),
                a3 = (NAN3, NAN3))
    end
    return (R = [sigma(x1, p1),
                 sigma_dot(x1, p1),
                 x2[3] - MF,
                 p3[1] + 1.0,
                 p3[2],
                 x3[2]],
            a1 = (x1, p1), a2 = (x2, p2), a3 = (x3, p3))
end

# Hand-rolled 6x6 linear solver (Gaussian elimination, partial pivoting,
# exactly-zero-pivot guard): solves J*dz = b with J stored row-major in a
# 36-element vector; returns nothing on an exactly-zero pivot (the Newton
# step then fails).
function gauss6(J::Vector{Float64}, b::Vector{Float64})
    n = 6
    aug = Matrix{Float64}(undef, n, n + 1)
    for i in 1:n
        for j in 1:n
            aug[i, j] = J[(i - 1) * n + j]
        end
        aug[i, n + 1] = b[i]
    end
    for col in 1:n
        piv = col
        for r in (col + 1):n
            if abs(aug[r, col]) > abs(aug[piv, col])
                piv = r
            end
        end
        if piv != col
            for j in col:(n + 1)
                tmp = aug[col, j]
                aug[col, j] = aug[piv, j]
                aug[piv, j] = tmp
            end
        end
        if aug[col, col] == 0.0
            return nothing
        end
        for r in (col + 1):n
            f = aug[r, col] / aug[col, col]
            for j in col:(n + 1)
                aug[r, j] -= f * aug[col, j]
            end
        end
    end
    dz = Vector{Float64}(undef, n)
    for i in n:-1:1
        acc = aug[i, n + 1]
        for j in (i + 1):n
            acc -= aug[i, j] * dz[j]
        end
        dz[i] = acc / aug[i, i]
    end
    return dz
end

# 6x6 shooting Newton, an exact port of the verified prototype: numerical
# Jacobian by central differences (eps = FD_EPS, each probe = one full
# 3-arc integration), Gaussian solve J*dz = -R, backtracking (halve the
# step while the residual inf-norm does not decrease, max MAXHALV
# halvings; the last trial is taken regardless), stop at ||R||_inf < TOL,
# max MAXITER iterations.  Returns (converged, z, iterations, R).
function newton6(z0::Vector{Float64})
    z = copy(z0)
    R = residual(z).R
    n = 0
    while maximum(abs.(R)) > TOL && n < MAXITER
        n += 1
        J = Vector{Float64}(undef, 36)
        for j in 1:6
            zp = copy(z)
            zm = copy(z)
            zp[j] += FD_EPS
            zm[j] -= FD_EPS
            Rp = residual(zp).R
            Rm = residual(zm).R
            for i in 1:6
                J[(i - 1) * 6 + j] = (Rp[i] - Rm[i]) / (2.0 * FD_EPS)
            end
        end
        dz = gauss6(J, -R)            # solve J * dz = -R; the step is z + dz
        dz === nothing && return (false, z, n, R)
        nrm = maximum(abs.(R))
        a = 1.0
        zn = z
        Rn = R
        for _ in 1:MAXHALV
            zn = z .+ a .* dz
            Rn = residual(zn).R
            if maximum(abs.(Rn)) < nrm
                break
            end
            a *= 0.5
        end
        z = zn
        R = Rn
    end
    return (maximum(abs.(R)) <= TOL, z, n, R)
end

# --------------------------- section 3: main solve + diagnostics + demos
# Base-problem solve from the frozen deterministic start (SPEC).
solve_main() = newton6(collect(Z_START))

# Sample one arc at N equally spaced points: record (t, h, v, m, u, sigma,
# H) at every sample start and advance one RK4 step between samples.
# Returns (end states, max|sigma| on the arc, max|H| on the arc).
function sample_arc(a, b, ufun, N, x, p, rows)
    dt = (b - a) / N
    xa = x
    pa = p
    msig = 0.0
    mH = 0.0
    for i in 0:(N - 1)
        u = ufun(xa)
        Hv = H(xa, pa, u)
        sg = sigma(xa, pa)
        msig = max(msig, abs(sg))
        mH = max(mH, abs(Hv))
        push!(rows, (a + i * dt, xa[1], xa[2], xa[3], u, sg, Hv))
        xa, pa = rk4_arc(xa, pa, a + i * dt, a + (i + 1) * dt, ufun, 1)
    end
    return xa, pa, msig, mH
end

# Dense diagnostic re-integration of the converged 3-arc trajectory with
# N1/N2/N3 samples per arc; returns per-arc max|sigma|, the global max|H|
# and all sampled rows (t, h, v, m, T, sigma, H).
function sample_trajectory(z, N1::Int, N2::Int, N3::Int)
    x = (1.0, 0.0, 1.0)
    p = (z[1], z[2], z[3])
    rows = Vector{NTuple{7, Float64}}()
    x, p, ms1, mh1 = sample_arc(0.0, z[4], u_bang, N1, x, p, rows)
    x, p, ms2, mh2 = sample_arc(z[4], z[5], u_sing, N2, x, p, rows)
    x, p, ms3, mh3 = sample_arc(z[5], z[6], u_coast, N3, x, p, rows)
    return (maxsig_bang = ms1, maxsig_sing = ms2, maxsig_coast = ms3,
            maxH = max(mh1, mh2, mh3), rows = rows)
end

# Coast from the state x to apogee (v = 0): bisection on the coast duration
# in [0, 0.2] (80 halvings), then one final coast to the midpoint — the
# exact reference demo scheme (costates are irrelevant for the states).
function coast_to_apogee(x)
    lo, hi = 0.0, 0.2
    for _ in 1:80
        mid = 0.5 * (lo + hi)
        xc, _ = rk4_arc(x, (0.0, 0.0, 0.0), 0.0, mid, u_coast,
                        max(1, trunc(Int, mid * SPU)))
        if xc[2] > 0.0
            lo = mid
        else
            hi = mid
        end
    end
    tm = 0.5 * (lo + hi)
    xc, _ = rk4_arc(x, (0.0, 0.0, 0.0), 0.0, tm, u_coast,
                    max(1, trunc(Int, tm * SPU)))
    return xc[1]
end

# Naive demo 1 (book): a sign-based switching detector is WRONG at the
# tangential touch — sigma touches zero with zero slope, so the detector
# fires only after the singular arc should have begun, and the rocket
# coasts from t1 with 0.23543 of fuel stranded.  Bang to t1, coast to
# apogee; returns the apogee altitude.
function naive_wrong_switch(t1)
    x, _ = rk4_arc((1.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0, t1, u_bang,
                   max(1, trunc(Int, t1 * SPU)))
    return coast_to_apogee(x)
end

# Naive demo 2 (book): bang all the way to fuel exhaustion (m = m_f),
# missing the singular arc entirely, then coast to apogee; returns the
# apogee altitude.
function naive_bang_coast()
    tb = C * (1.0 - MF) / TMAX     # = 0.057142857..., m(tb) = m_f exactly
    x, _ = rk4_arc((1.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0, tb, u_bang,
                   max(1, trunc(Int, tb * SPU)))
    return coast_to_apogee(x)
end

# --------------------------- section 4: ensemble + output
# Halton radical inverse in the given base (deterministic, no RNG).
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

# One ensemble member (index i = 1..M): initial guess z* + 1e-3*(halton(i,j)
# - 0.5), j = 1..6, full 6x6 Newton; if it does not converge, retry from
# the exact z* (deterministic fallback — the exact root needs zero
# iterations).  Returns (t1, t2, tf, h(tf)) of the member shooting solution.
function member_solve(i::Int, z_star::Vector{Float64})
    z0 = [z_star[j] + 1e-3 * (radical_inverse(i, HALTON_B[j]) - 0.5)
          for j in 1:6]
    conv, z, n, R = newton6(z0)
    if !conv
        conv, z, n, R = newton6(copy(z_star))
    end
    @assert conv "ensemble member $i did not converge even from exact z*"
    a3 = residual(z).a3
    return (z[4], z[5], z[6], a3[1][1])
end

# Run the whole ensemble with P independent spawned tasks over M/P chunks
# (M is divisible by all P in {1,2,4,8}).  Results are stored per member
# index; the checksum is accumulated in fixed order i = 1..M, so it is
# bit-identical for every P (no reduction-order races).
function run_ensemble(P::Int, z_star::Vector{Float64})
    results = Vector{NTuple{4, Float64}}(undef, M)
    chunk = M ÷ P
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in ((p - 1) * chunk + 1):(p * chunk)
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

f12(x::Float64) = @sprintf("%.12f", x)
e3(x::Float64) = @sprintf("%.3e", x)

function write_trajectory_csv(path, rows)
    # rows are (t, h, v, m, T, sigma, H); the CSV keeps (t,h,v,m,T,sigma)
    open(path, "w") do io
        println(io, "t,h,v,m,T,sigma")
        for r in rows
            println(io, @sprintf("%.10e,%.10e,%.10e,%.10e,%.10e,%.10e",
                                 r[1], r[2], r[3], r[4], r[5], r[6]))
        end
    end
end

function write_summary_json(path, h_star, z, v_burnout, Ts_entry, Ts_exit,
                            maxH, msb, mss, msc, checksum, med)
    open(path, "w") do io
        println(io, "{")
        println(io, "  \"h_star\": ", @sprintf("%.12g", h_star), ",")
        println(io, "  \"t1\": ", f12(z[4]), ",")
        println(io, "  \"t2\": ", f12(z[5]), ",")
        println(io, "  \"tf\": ", f12(z[6]), ",")
        println(io, "  \"p0\": [", f12(z[1]), ", ", f12(z[2]), ", ",
                f12(z[3]), "],")
        println(io, "  \"v_burnout\": ", f12(v_burnout), ",")
        println(io, "  \"Ts_entry\": ", f12(Ts_entry), ",")
        println(io, "  \"Ts_exit\": ", f12(Ts_exit), ",")
        println(io, "  \"max_H\": ", @sprintf("%.3e", maxH), ",")
        println(io, "  \"max_sigma_bang\": ", @sprintf("%.3e", msb), ",")
        println(io, "  \"max_sigma_sing\": ", @sprintf("%.3e", mss), ",")
        println(io, "  \"max_sigma_coast\": ", @sprintf("%.3e", msc), ",")
        println(io, "  \"checksum\": ", @sprintf("%.11f", checksum), ",")
        println(io, "  \"speedup\": {\"1\": ", @sprintf("%.3f", med[1]),
                ", \"2\": ", @sprintf("%.3f", med[2]),
                ", \"4\": ", @sprintf("%.3f", med[4]),
                ", \"8\": ", @sprintf("%.3f", med[8]), "}")
        println(io, "}")
    end
end

function main()
    println("=== Goddard ascent: maximum altitude with bounded thrust (sec 2.3) ===")
    println("base problem: D_c=310 k=500 c=0.5 T_max=3.5 m_f=0.6")

    # --- base problem: 6x6 shooting from the frozen deterministic start ---
    conv, z, iters, R = solve_main()
    @assert conv "base-problem Newton did not converge (iters=$iters, max|R|=$(maximum(abs.(R))))"
    res = residual(z)
    x1e, p1e = res.a1
    x2e, p2e = res.a2
    x3e, p3e = res.a3
    z_star = copy(z)
    Ts_entry = T_singular(x1e[1], x1e[2], x1e[3])
    Ts_exit = T_singular(x2e[1], x2e[2], x2e[3])

    println("T_star       = ", f12(x3e[1]))
    println("t1           = ", f12(z[4]))
    println("t2           = ", f12(z[5]))
    println("tf           = ", f12(z[6]))
    println("v_burnout    = ", f12(x2e[2]))
    println("Ts_entry     = ", f12(Ts_entry))
    println("Ts_exit      = ", f12(Ts_exit))

    # --- diagnostics: dense re-integration (2000/8000/6000 samples/arc) ---
    diag = sample_trajectory(z, 2000, 8000, 6000)
    @assert diag.maxH < 1e-9 "Hamiltonian not conserved: max|H| = $(diag.maxH)"
    @assert diag.maxsig_sing < 1e-9 "singular arc switching function not ~0: $(diag.maxsig_sing)"
    println("max_H        = ", e3(diag.maxH))
    println("max_sigma_bang  = ", e3(diag.maxsig_bang))
    println("max_sigma_sing  = ", e3(diag.maxsig_sing))
    println("max_sigma_coast = ", e3(diag.maxsig_coast))

    # --- trajectory.csv: 2000 rows (250 + 1000 + 750), t,h,v,m,T,sigma ---
    traj = sample_trajectory(z, 250, 1000, 750)
    @assert length(traj.rows) == 2000
    write_trajectory_csv("trajectory.csv", traj.rows)

    # --- parallel ensemble, timing protocol (warmup + 3 repetitions per P,
    #     median wall time, speedup = t(1)/t(P)) ---
    Ps = (1, 2, 4, 8)
    med = Dict{Int, Float64}()
    all_checksums = Float64[]
    for P in Ps
        run_ensemble(P, z_star)   # warmup (not timed)
        ts = Float64[]
        for _ in 1:3
            t0 = time_ns()
            c = run_ensemble(P, z_star)
            push!(ts, (time_ns() - t0) / 1e9)
            push!(all_checksums, c)
        end
        sort!(ts)
        med[P] = ts[2]   # median of 3 repetitions
    end
    # Determinism check: the checksum must be bit-identical for all P and
    # across all repetitions.
    for c in all_checksums
        @assert c == all_checksums[1] "checksum not bit-identical across P / repetitions"
    end
    checksum = all_checksums[1]

    # --- naive demos for the book (deterministic bisection schemes) ---
    h_wrong = naive_wrong_switch(z[4])
    h_bc = naive_bang_coast()

    println("checksum     = ", @sprintf("%.11f", checksum))
    println("naive_wrong_switch_loss = ", @sprintf("%.6e", x3e[1] - h_wrong))
    println("naive_bangcoast_loss    = ", @sprintf("%.6e", x3e[1] - h_bc))

    t1m = med[1]
    for P in Ps
        @printf "P=%d  t=%.3fs  speedup=%.2fx\n" P med[P] t1m / med[P]
    end

    write_summary_json("summary.json", x3e[1], z, x2e[2], Ts_entry, Ts_exit,
                       diag.maxH, diag.maxsig_bang, diag.maxsig_sing,
                       diag.maxsig_coast, checksum, med)
end

# Bench mode: bench_parallel.jl defines BENCH_INCLUDE = true before including
# this file, so the top-level main() call is skipped there (direct runs and
# the Engee notebook are unaffected).
if !@isdefined(BENCH_INCLUDE)
    main()
end
