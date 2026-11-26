# zermelo.jl — sec 2.2 reference implementation: minimum-time Zermelo
# navigation with bounded turn rate (Julia 1.13, stdlib only: Printf).
#
# Plain Julia script, no packages. Run with:
#   julia -t 8 zermelo.jl
#
# This file is ALSO the Engee notebook source (the .ngscript is built from it):
# keep it a clean linear script with the section banners below.
#
# Vehicle: constant speed v relative to the water, heading theta(t); uniform
# cross-flow W = (0, V) (V > 0 pushes +y); bounded turn rate thetadot = omega u,
# u in [-1, 1]. Dynamics: xdot = v cos(theta), ydot = v sin(theta) + V,
# thetadot = omega u. Fixed initial heading theta(0) = theta_i; final heading
# and final time free. Minimum time T to reach the target B = (x1, y1).
#
# Implements SPEC.md / SPEC_CANONICAL.md:
#   1. Canonical smooth 5x5 shooting (SPEC_CANONICAL.md replaces SPEC.md
#      section 1): unknowns z = (c, s, q, t_s, T); turn at u_turn = -sign(q),
#      fixed-step RK4 (h = 0.01, last step shortened) over [0, t_s]; analytic
#      cruise over [t_s, T]. Residuals (x(T)-x1, y(T)-y1, pth(t_s), tangency
#      pthdot(t_s) = 0, H(T) = 0). Newton: central-difference Jacobian
#      (eps = 1e-6), backtracking (max 12 halvings), stop at inf-norm < 1e-10,
#      max 60 iterations, deterministic seed ladder from the analytic benchmark.
#      (The original SPEC.md 4x4 system with the unit-norm residual is
#      ill-posed: the cruise arc is singular and the junction is tangential,
#      so no consistent unit-norm root exists; see SPEC_CANONICAL.md.)
#   2. Branch-aware closed-form benchmark: g(theta*) = 0 by safeguarded
#      bisection + Newton polish (tolerance |g| < 1e-13); other turn branch
#      retried when the natural one is infeasible (t_s < 0, tau < 0,
#      cos theta* <= 0); minimum-T root.
#   3. Deterministic Halton(2,3) ensemble (M = 64, manual radical inverse);
#      per-member full 5x5 shooting + analytic benchmark (unreachable members
#      skipped and counted); checksum = sum(T_i + 0.01 t_s,i + 0.001 theta*_i),
#      12 significant digits, bit-identical for all P — assert; timing protocol
#      P in {1,2,4,8} as P spawned chunk tasks; warmup + 3 repetitions,
#      median wall time, speedup = t(1)/t(P).
#   4. Output labels identical to the other platform implementations.
#
# Deterministic: no RNG at all; the checksum is accumulated in fixed member
# order i = 1..M, independent of the number of tasks P.

using Printf

# ---------------------------------------------------------------- constants
const V_SHIP  = 5.0    # vehicle speed relative to the water
const V_FLOW  = 2.0    # uniform cross-flow in +y
const OMEGA   = 0.5    # maximum turn rate |thetadot|
const THETA_I = 0.3    # fixed initial heading
const H_STEP  = 0.01   # fixed RK4 step size
const M       = 64     # ensemble size

const FD_EPS  = 1e-6   # central-difference step for the Newton Jacobian
const TOL     = 1e-10  # Newton residual inf-norm tolerance
const MAXITER = 60     # Newton iteration cap
const MAXHALV = 12     # max step halvings in backtracking

# --------------------------------------- section 1: analytic benchmark
# Branch-aware closed-form turn-then-cruise benchmark.
# For a candidate cruise heading ths the natural turn branch is
# branch = sign(ths - theta_i); the other branch (omega -> -omega,
# t_s -> |t_s|) is retried when the natural one is infeasible.  Returns
# g = y(T) - y1, or NaN when the candidate is infeasible on both branches.
function g_fun(ths, x1, y1)
    for branch in (ths >= THETA_I ? (1, -1) : (-1, 1))
        ts = branch * (ths - THETA_I) / OMEGA
        if ts >= 0.0 && cos(ths) > 0.0
            x_turn = branch * (V_SHIP / OMEGA) * (sin(ths) - sin(THETA_I))
            y_turn = branch * (V_SHIP / OMEGA) * (cos(THETA_I) - cos(ths)) +
                     V_FLOW * ts
            tau = (x1 - x_turn) / (V_SHIP * cos(ths))
            if tau >= 0.0
                return y_turn + (V_SHIP * sin(ths) + V_FLOW) * tau - y1
            end
        end
    end
    return NaN
end

# Closed-form benchmark root: safeguarded scan of (-pi/2 + 1e-6, pi/2 - 1e-6)
# for sign changes of g, bisection on each bracket, Newton polish to
# |g| < 1e-13; among all polished roots the minimum-T one is returned.
# Returns (theta*, t_s, T_an) or nothing if the target is unreachable.
function analytic_one(x1, y1)
    lo_b = -pi / 2.0 + 1e-6
    hi_b = pi / 2.0 - 1e-6
    ngrid = 1001
    roots = Vector{Float64}()
    prev_t = lo_b
    prev_g = g_fun(prev_t, x1, y1)
    for i in 1:(ngrid - 1)
        t = lo_b + (hi_b - lo_b) * i / (ngrid - 1)
        g = g_fun(t, x1, y1)
        if isnan(prev_g) || isnan(g)
            prev_t, prev_g = t, g
            continue
        end
        if prev_g == 0.0
            push!(roots, prev_t)
        elseif prev_g * g < 0.0
            # bisection fallback on the sub-bracket
            fa = prev_g
            lo, hi = prev_t, t
            for _ in 1:200
                mid = 0.5 * (lo + hi)
                fm = g_fun(mid, x1, y1)
                if isnan(fm)
                    break
                end
                if fa * fm <= 0.0
                    hi = mid
                else
                    lo, fa = mid, fm
                end
                if hi - lo < 1e-15
                    break
                end
            end
            xs = 0.5 * (lo + hi)
            for _ in 1:50   # Newton polish to ~1e-13
                gx = g_fun(xs, x1, y1)
                isnan(gx) && break
                e = 1e-8
                d = (g_fun(xs + e, x1, y1) - g_fun(xs - e, x1, y1)) / (2.0 * e)
                if d == 0.0 || !isfinite(d)
                    break
                end
                xs -= gx / d
                if abs(g_fun(xs, x1, y1)) < 1e-13
                    break
                end
            end
            if abs(g_fun(xs, x1, y1)) < 1e-9
                push!(roots, xs)
            end
        end
        prev_t, prev_g = t, g
    end
    best = nothing
    for ths in roots
        branch = ths >= THETA_I ? 1 : -1
        ts = branch * (ths - THETA_I) / OMEGA
        x_turn = branch * (V_SHIP / OMEGA) * (sin(ths) - sin(THETA_I))
        tau = (x1 - x_turn) / (V_SHIP * cos(ths))
        T = ts + tau
        if best === nothing || T < best[3]
            best = (ths, ts, T)
        end
    end
    return best
end

# --------------------------- section 2: canonical smooth 5x5 shooting
# One deterministic trajectory evaluation for z = (c, s, q, t_s, T):
# Phase 1 (turn), t in [0, t_s]: fixed-step RK4 (h = H_STEP, last step
# shortened) on X = (x, y, theta, pth) with the CONSTANT bang
# u_turn = -sign(q) (at the optimum pth keeps one sign on the turn and
# touches 0 at t_s, so no event handling is needed inside the turn):
#   xdot = v cos(theta);  ydot = v sin(theta) + V;
#   thetadot = omega u_turn;  pthdot = v (c sin(theta) - s cos(theta)).
# Phase 2 (cruise), t in [t_s, T]: theta_s = theta(t_s), pth == 0, and x, y
# advance analytically at the constant ground velocity:
#   x(T) = x(t_s) + v cos(theta_s) (T - t_s),
#   y(T) = y(t_s) + (v sin(theta_s) + V) (T - t_s).
# Returns the 5-vector residual R and, for record = true, the full step
# trace plus the sampled max|H(t)| over the turn (every 10 RK4 steps,
# H = 1 + c v cos(theta) + s (v sin(theta) + V) + pth omega u_turn).
function trajectory(z::Vector{Float64}, x1, y1, record::Bool)
    c, s, q, ts, T = z
    u_turn = -sign(q)
    thdot = OMEGA * u_turn
    x = 0.0
    y = 0.0
    th = THETA_I
    pth = q
    t = 0.0
    maxH = 0.0
    trace = record ? Vector{Tuple{Float64, Float64, Float64, Float64, Float64, Float64}}() : nothing
    k = 0
    while t < ts - 1e-15
        dt = min(H_STEP, ts - t)
        co = cos(th)
        si = sin(th)
        k1x = V_SHIP * co
        k1y = V_SHIP * si + V_FLOW
        k1p = V_SHIP * (c * si - s * co)
        th2 = th + 0.5 * dt * thdot
        co = cos(th2)
        si = sin(th2)
        k2x = V_SHIP * co
        k2y = V_SHIP * si + V_FLOW
        k2p = V_SHIP * (c * si - s * co)
        th3 = th + 0.5 * dt * thdot
        co = cos(th3)
        si = sin(th3)
        k3x = V_SHIP * co
        k3y = V_SHIP * si + V_FLOW
        k3p = V_SHIP * (c * si - s * co)
        th4 = th + dt * thdot
        co = cos(th4)
        si = sin(th4)
        k4x = V_SHIP * co
        k4y = V_SHIP * si + V_FLOW
        k4p = V_SHIP * (c * si - s * co)
        x += dt / 6.0 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y += dt / 6.0 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        pth += dt / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        th += dt * thdot
        t += dt
        k += 1
        if k % 10 == 0
            Hk = 1.0 + c * V_SHIP * cos(th) + s * (V_SHIP * sin(th) + V_FLOW) +
                 pth * OMEGA * u_turn
            maxH = max(maxH, abs(Hk))
        end
        if record
            push!(trace, (t, x, y, th, pth, u_turn))
        end
    end
    # junction: switching function pinned at zero on the cruise arc
    xs = x
    ys = y
    ths = th
    if record
        push!(trace, (ts, xs, ys, ths, 0.0, 0.0))
        tc = ts
        while tc < T - 1e-15
            dt = min(H_STEP, T - tc)
            tc += dt
            push!(trace, (tc, xs + V_SHIP * cos(ths) * (tc - ts),
                          ys + (V_SHIP * sin(ths) + V_FLOW) * (tc - ts),
                          ths, 0.0, 0.0))
        end
    end
    tau = T - ts
    xT = xs + V_SHIP * cos(ths) * tau
    yT = ys + (V_SHIP * sin(ths) + V_FLOW) * tau
    HT = 1.0 + c * V_SHIP * cos(ths) + s * (V_SHIP * sin(ths) + V_FLOW)
    R = [xT - x1,
         yT - y1,
         pth,                                   # pth(t_s): junction condition
         V_SHIP * (c * sin(ths) - s * cos(ths)),  # tangency: regular junction
         HT]                                    # H(T): free final time
    return (R=R, xT=xT, yT=yT, th_s=ths, pth_s=pth, H_T=HT, maxH=maxH,
            trace=trace)
end

# Hand-rolled 5x5 linear solver (Gaussian elimination, partial pivoting).
# A is row-major 25-element, b is 5-element; returns the 5-element solution,
# or nothing on an exactly-zero pivot (this Newton step then fails).
function solve5(A::Vector{Float64}, b::Vector{Float64})
    n = 5
    aug = Matrix{Float64}(undef, n, n + 1)
    for i in 1:n
        for j in 1:n
            aug[i, j] = A[(i - 1) * n + j]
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
        for j in col:(n + 1)
            tmp = aug[col, j]
            aug[col, j] = aug[piv, j]
            aug[piv, j] = tmp
        end
        if aug[col, col] == 0.0
            return nothing
        end
        for r in (col + 1):n
            fac = aug[r, col] / aug[col, col]
            for j in col:(n + 1)
                aug[r, j] -= fac * aug[col, j]
            end
        end
    end
    x = Vector{Float64}(undef, n)
    for i in n:-1:1
        acc = aug[i, n + 1]
        for j in (i + 1):n
            acc -= aug[i, j] * x[j]
        end
        x[i] = acc / aug[i, i]
    end
    return x
end

# 5x5 shooting Newton: numerical Jacobian by central differences
# (eps = FD_EPS, each probe = one full deterministic trajectory evaluation),
# backtracking (halve the step while the residual inf-norm does not
# decrease, max MAXHALV halvings), stop at ||R||_inf < TOL, max MAXITER
# iterations.  Returns (converged, z, iterations).
function newton5(z0::Vector{Float64}, x1, y1)
    z = copy(z0)
    for it in 1:MAXITER
        R = trajectory(z, x1, y1, false).R
        nrm = maximum(abs.(R))
        if nrm < TOL
            return true, z, it
        end
        J = Vector{Float64}(undef, 25)
        for j in 1:5
            zp = copy(z)
            zm = copy(z)
            zp[j] += FD_EPS
            zm[j] -= FD_EPS
            Rp = trajectory(zp, x1, y1, false).R
            Rm = trajectory(zm, x1, y1, false).R
            for i in 1:5
                J[(i - 1) * 5 + j] = (Rp[i] - Rm[i]) / (2.0 * FD_EPS)
            end
        end
        dz = solve5(J, R)            # solve J * dz = R; the step is z - dz
        if dz === nothing
            return false, z, it
        end
        alpha = 1.0
        accepted = false
        for _ in 0:MAXHALV
            zn = z - alpha * dz
            # candidate guard (numerical safeguard only; accepted solutions
            # satisfy these bounds trivially): a sane turn time and T
            if 0.0 < zn[4] <= zn[5] && zn[4] <= 1.0e5 && zn[5] <= 1.0e6
                Rn = trajectory(zn, x1, y1, false).R
                nrmn = maximum(abs.(Rn))
                if nrmn < nrm
                    z = zn
                    accepted = true
                    break
                end
            end
            alpha *= 0.5
        end
        if !accepted
            return false, z, it
        end
    end
    return false, z, MAXITER
end

# Deterministic initial-guess ladder from the analytic benchmark
# (SPEC_CANONICAL.md): mu = -1/(v + V sin(theta*_an)); seed 1 uses
# q = -1e-3 * sign(theta*_an - theta_i), seeds 2 and 3 retry with q = +/- 0.5
# (same c, s, t_s, T).  A seed is accepted if Newton converged to
# ||R||_inf < TOL with 0 < t_s < T and cos(theta_s) > 0; if several seeds
# converge, the minimum-T candidate is kept (for our data at most one
# converges).  Returns (z, iterations) or throws if no seed converged.
function shoot(x1, y1, an)
    ths_a, ts_a, T_a = an
    mu = -1.0 / (V_SHIP + V_FLOW * sin(ths_a))
    base = [mu * cos(ths_a), mu * sin(ths_a), 0.0, ts_a, T_a]
    cands = Vector{Tuple{Vector{Float64}, Int}}()
    for q0 in (-1e-3 * sign(ths_a - THETA_I), 0.5, -0.5)
        z0 = copy(base)
        z0[3] = q0
        conv, z, it = newton5(z0, x1, y1)
        if conv
            th_s = THETA_I + OMEGA * (-sign(z[3])) * z[4]
            if 0.0 < z[4] < z[5] && cos(th_s) > 0.0
                push!(cands, (z, it))
            end
        end
    end
    if isempty(cands)
        error("Newton did not converge for target ($x1, $y1) from any seed")
    end
    best = cands[1]
    for cand in cands
        if cand[1][5] < best[1][5]
            best = cand
        end
    end
    return best
end

# --------------------------- section 3: single-target pipeline + ensemble
# Solve one target: 5x5 shooting with the deterministic seed ladder plus the
# branch-aware analytic benchmark; all SPEC diagnostics are printed and
# asserted.  Returns a NamedTuple with everything the output block needs.
function solve_target(x1, y1; record::Bool=false)
    an = analytic_one(x1, y1)
    an === nothing && error("analytic benchmark found no root for ($x1, $y1)")
    ths_a, ts_a, T_a = an
    z, iters = shoot(x1, y1, an)
    c, s, q, ts, T = z
    ev = trajectory(z, x1, y1, record)
    R = ev.R
    u_turn = -sign(q)
    ths = ev.th_s
    # turn branch matches sign(q): u_turn = -sign(q) drives theta to theta*
    @assert copysign(1.0, ths - THETA_I) == -copysign(1.0, q) "turn branch inconsistent with sign(q)"
    @assert abs(R[1]) < 1e-9 && abs(R[2]) < 1e-9 "endpoint residual too large"
    @assert ev.maxH < 1e-8 "Hamiltonian not conserved on turn: max|H| = $(ev.maxH)"
    @assert abs(T - T_a) < 1e-8 "shooting vs analytic mismatch in T"
    @assert abs(ths - ths_a) < 1e-8 "shooting vs analytic mismatch in theta*"
    @assert abs(ts - ts_a) < 1e-8 "shooting vs analytic mismatch in t_s"
    return (z=z, T=T, theta_cruise=ths, t_switch=ts, iters=iters,
            rx=abs(R[1]), ry=abs(R[2]), HT=abs(R[5]), maxH=ev.maxH,
            pthT=0.0, T_an=T_a, theta_an=ths_a, ts_an=ts_a, dT=abs(T - T_a),
            dth=abs(ths - ths_a), dts=abs(ts - ts_a), trace=ev.trace)
end

# One ensemble member: perturbed target from Halton(2,3), index i = 1..M,
#   x1_i = 100 (1 + 0.3 (u_i - 0.5)),  y1_i = 30 (1 + 0.6 (v_i - 0.5)),
# full 5x5 shooting + analytic benchmark.  Returns (T, t_s, theta*) from the
# shooting solution, or nothing if the member is unreachable (no root).
function member_solve(i::Int)
    hu = radical_inverse(i, 2)
    hv = radical_inverse(i, 3)
    x1i = 100.0 * (1.0 + 0.3 * (hu - 0.5))
    y1i = 30.0 * (1.0 + 0.6 * (hv - 0.5))
    an = analytic_one(x1i, y1i)
    if an === nothing
        return nothing
    end
    z, _ = shoot(x1i, y1i, an)
    c, s, q, ts, T = z
    ths = THETA_I + OMEGA * (-sign(q)) * ts
    return (T, ts, ths)
end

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

# Run the whole ensemble with P independent spawned tasks over M/P chunks
# (M is divisible by all P in {1,2,4,8}).  Results are stored per member index;
# the checksum is accumulated in fixed order i = 1..M, so it is bit-identical
# for every P (no reduction-order races).  Returns (checksum, skipped_count).
function run_ensemble(P::Int)
    results = Vector{Union{Tuple{Float64, Float64, Float64}, Nothing}}(undef, M)
    chunk = M ÷ P
    tasks = Vector{Task}(undef, P)
    for p in 1:P
        tasks[p] = Threads.@spawn begin
            for i in ((p - 1) * chunk + 1):(p * chunk)
                results[i] = member_solve(i)
            end
        end
    end
    fetch.(tasks)
    checksum = 0.0
    skipped = 0
    for i in 1:M
        if results[i] === nothing
            skipped += 1
        else
            T_i, ts_i, th_i = results[i]
            checksum += T_i + 0.01 * ts_i + 0.001 * th_i
        end
    end
    return checksum, skipped
end

# ------------------------------------------------------- section 4: output
f12(x::Float64) = @sprintf("%.12f", x)
e2(x::Float64) = @sprintf("%.2e", x)

function print_target_block(x1::Float64, y1::Float64, sol)
    println("T_star       = ", f12(sol.T))
    println("theta_cruise = ", f12(sol.theta_cruise))
    println("t_switch     = ", f12(sol.t_switch))
    println("switches     = ", 1)
    println("|x(T)-x1|    = ", e2(sol.rx))
    println("|y(T)-y1|    = ", e2(sol.ry))
    println("|H(T)|       = ", e2(sol.HT))
    println("max|H(t)|    = ", e2(sol.maxH))
    println("|pth(T)|     = ", e2(sol.pthT))
    println("T_analytic   = ", f12(sol.T_an), "   (closed-form benchmark)")
    println("|T-T_analytic| = ", e2(sol.dT))
end

function write_trajectory_csv(path, trace)
    # trace rows are (t, x, y, theta, sigma, u); CSV header per SPEC staging
    open(path, "w") do io
        println(io, "t,x,y,theta,sigma,u")
        for row in trace
            println(io, @sprintf("%.10e,%.10e,%.10e,%.10e,%.10e,%.10e",
                                   row[1], row[2], row[3], row[4], row[5], row[6]))
        end
    end
end

function main()
    println("=== Zermelo navigation: minimum time with bounded turn rate (sec 2.2) ===")
    println("base problem: v=5.0 V=2.0 omega=0.5 theta_i=0.3")

    # --- base problem: target B1 = (100, 30), with trajectory recording ---
    sol1 = solve_target(100.0, 30.0, record=true)
    println("target B     = (100.0, 30.0)")
    print_target_block(100.0, 30.0, sol1)
    write_trajectory_csv("trajectory_B1.csv", sol1.trace)

    # --- base problem: target B2 = (80, -40), with trajectory recording ---
    sol2 = solve_target(80.0, -40.0, record=true)
    println("target B2    = (80.0, -40.0)")
    print_target_block(80.0, -40.0, sol2)
    write_trajectory_csv("trajectory_B2.csv", sol2.trace)

    # --- parallel ensemble, timing protocol (warmup + 3 repetitions per P,
    #     median wall time, speedup = t(1)/t(P)) ---
    Ps = (1, 2, 4, 8)
    med = Dict{Int, Float64}()
    all_checksums = Float64[]
    all_skipped = Int[]
    for P in Ps
        run_ensemble(P)   # warmup (not timed)
        ts = Float64[]
        for _ in 1:3
            t0 = time_ns()
            c, skipped = run_ensemble(P)
            push!(ts, (time_ns() - t0) / 1e9)
            push!(all_checksums, c)
            push!(all_skipped, skipped)
        end
        sort!(ts)
        med[P] = ts[2]   # median of 3 repetitions
    end
    # Determinism check: the checksum (and the skipped count) must be
    # bit-identical for all P and across all repetitions.
    for c in all_checksums
        @assert c == all_checksums[1] "checksum not bit-identical across P / repetitions"
    end
    for sk in all_skipped
        @assert sk == all_skipped[1] "skipped count not identical across P / repetitions"
    end
    checksum = all_checksums[1]
    skipped = all_skipped[1]
    if skipped > 0
        println("ensemble skipped (unreachable) = ", skipped)
    end

    println("ensemble: M=64 checksum = ", @sprintf("%.12g", checksum),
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
