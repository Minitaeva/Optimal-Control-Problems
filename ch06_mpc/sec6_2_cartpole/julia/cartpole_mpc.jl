# Constrained linear MPC of the cart-pendulum (SPEC ch6 2): the receding-horizon
# problem is condensed to a strictly convex BOX-CONSTRAINED QP in the N future
# controls (the state equation is substituted out) and solved by the OWN
# Goldfarb-Idnani dual active-set method (no feasible start needed, finite
# termination). Design model: analytic upright linearization, Taylor-2 ZOH
# discretization, the ch4 discrete criterion, and the DARE solution as the
# TERMINAL weight -- with no active bounds the MPC sequence coincides with the
# ch4 LQR, and the bounds are exactly where MPC differs. Plant: nonlinear RK4,
# one step per control period, the same rhs as ch4/ch5.
using LinearAlgebra, Statistics, Printf

# ---------------- plant (ch4 sec4_1 constants; phi from the UPRIGHT) ----------------
const M = 1.0
const MPOLE = 0.1
const L = 0.5
const G = 9.81
const USAT = 10.0

function rhs(x, u)
    s, c = sin(x[3]), cos(x[3])
    den = M + MPOLE * s * s
    ddx = (u + MPOLE * L * x[4]^2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[4]^2 * s) + (M + MPOLE) * G * s) / (L * den)
    [x[2], ddx, x[4], ddphi]
end
function rk4(x, u, dt)
    k1 = rhs(x, u); k2 = rhs(x .+ 0.5dt .* k1, u)
    k3 = rhs(x .+ 0.5dt .* k2, u); k4 = rhs(x .+ dt .* k3, u)
    x .+ dt .* (k1 .+ 2k2 .+ 2k3 .+ k4) ./ 6.0
end
function linear_ab()
    A = [0.0 1.0 0.0 0.0;
         0.0 0.0 -MPOLE * G / M 0.0;
         0.0 0.0 0.0 1.0;
         0.0 0.0 (M + MPOLE) * G / (L * M) 0.0]
    B = [0.0, 1.0 / M, 0.0, -1.0 / (L * M)]
    A, B
end
const QMAT = [1.0 0.0 0.0 0.0; 0.0 0.1 0.0 0.0; 0.0 0.0 10.0 0.0; 0.0 0.0 0.0 0.1]
const RVAL = 1.0

function discretize(A, B, ts)
    # ZOH by the 2nd-order Taylor truncation (ch4 design formulas)
    A2 = A * A
    Ad = Matrix{Float64}(I, 4, 4) .+ ts .* A .+ 0.5 * ts * ts .* A2
    Bd = ts .* B .+ 0.5 * ts * ts .* (A * B)
    Qd = ts .* QMAT .+ 0.5 * ts * ts .* (A' * QMAT .+ QMAT * A)
    Rd = ts * RVAL
    Ad, Bd, Qd, Rd
end

function dare(Ad, Bd, Qd, Rd)
    # DARE by value iteration from P=0 (ch4); returns P and K
    P = zeros(4, 4)
    for _ in 1:20000
        v = Bd' * P
        S = Rd + (v * Bd)[1]
        K = (v * Ad) ./ S
        Pn = Qd .+ Ad' * P * (Ad .- Bd .* K)
        Pn = 0.5 .* (Pn .+ Pn')   # symmetrize: kill the floating-point asymmetric mode
        if maximum(abs.(Pn .- P)) < 1e-12 * max(1.0, maximum(abs.(P)))
            P = Pn
            break
        end
        P = Pn
    end
    v = Bd' * P
    K = (v * Ad) ./ (Rd + (v * Bd)[1])
    P, K
end

# ---------------- own Goldfarb-Idnani dual active-set QP ----------------
function gauss_jordan_inv(A)
    n = size(A, 1)
    W = copy(A)
    iv = Matrix{Float64}(I, n, n)
    for k in 1:n
        p = k - 1 + argmax(abs.(W[k:n, k]))
        if abs(W[p, k]) < 1e-300
            error("singular")
        end
        if p != k
            W[[k, p], :] = W[[p, k], :]
            iv[[k, p], :] = iv[[p, k], :]
        end
        piv = W[k, k]
        W[k, :] ./= piv
        iv[k, :] ./= piv
        for i in 1:n
            i == k && continue
            c = W[i, k]
            if c != 0.0
                W[i, :] .-= c .* W[k, :]
                iv[i, :] .-= c .* iv[k, :]
            end
        end
    end
    iv
end

function solve_small(A, b)
    # small dense solve by Gauss-Jordan (own, matches the Python/C# ports)
    gauss_jordan_inv(A) * b
end

function gi_qp(H, g, C, d; tol=1e-10, max_iter=1000)
    n = length(g)
    m = size(C, 1)
    Hinv = gauss_jordan_inv(H)
    x = -Hinv * g
    act = Int[]
    mult = Float64[]
    ok = false
    for _ in 1:max_iter
        viol = C * x .- d
        p = -1; vp = tol
        for i in 1:m
            (i in act) && continue
            if viol[i] > vp
                vp = viol[i]; p = i
            end
        end
        if p < 0
            ok = true
            break
        end
        npr = copy(C[p, :])
        u_p = 0.0
        advanced = false
        while !advanced
            z = Hinv * npr
            r = zeros(0)
            if !isempty(act)
                Aact = C[act, :]
                r = solve_small(Aact * Hinv * Aact', Aact * (Hinv * npr))
                z = z - Hinv * (Aact' * r)
            end
            if maximum(abs.(z)) < 1e-13
                if isempty(act) || minimum(mult) >= -1e-12
                    break                       # infeasible
                end
                _, j = findmin(mult)
                t = r[j] > 1e-16 ? mult[j] / r[j] : 0.0
                for jj in eachindex(act)
                    mult[jj] -= t * r[jj]
                end
                u_p += t
                deleteat!(act, j); deleteat!(mult, j)
                continue
            end
            nz = npr' * z
            if nz <= 1e-14
                break                           # unreachable bound
            end
            t2 = vp / nz
            t1 = Inf; jdrop = -1
            for j in eachindex(act)
                if r[j] > 1e-16
                    tt = mult[j] / r[j]
                    if tt < t1
                        t1 = tt; jdrop = j
                    end
                end
            end
            t = min(t1, t2)
            x = x .- t .* z
            for jj in eachindex(act)
                mult[jj] -= t * r[jj]
            end
            u_p += t
            vp -= t * nz
            if t2 <= t1
                push!(act, p); push!(mult, u_p)
                advanced = true
            else
                deleteat!(act, jdrop); deleteat!(mult, jdrop)
            end
        end
        ok && break
    end
    x, length(act), ok
end

# ---------------- condensed QP for one MPC step ----------------
function build_condensed(Ad, Bd, Qd, Rd, P, N)
    # H = T' Qbar T + Rbar; Qbar has N+1 state blocks: Qd at the period starts
    # k = 0..N-1 and the terminal weight P at x_N. The linear term is added
    # per step from the measured state.
    nx = 4
    T = zeros((N + 1) * nx, N)
    Sfree = zeros((N + 1) * nx, nx)
    Sfree[1:nx, :] = Matrix{Float64}(I, nx, nx)
    Ak = Matrix{Float64}(I, nx, nx)
    for k in 1:N
        Ak = Ak * Ad
        Sfree[k*nx+1:(k+1)*nx, :] = Ak
        for j in 1:k-1
            T[k*nx+1:(k+1)*nx, j] = Ad * T[(k-1)*nx+1:k*nx, j]
        end
        T[k*nx+1:(k+1)*nx, k] = Bd
    end
    Qbar = zeros((N + 1) * nx, (N + 1) * nx)
    for k in 1:N
        Qbar[k*nx+1:(k+1)*nx, k*nx+1:(k+1)*nx] = Qd
    end
    Qbar[N*nx+1:end, N*nx+1:end] = P
    Rbar = Rd .* Matrix{Float64}(I, N, N)
    H = T' * Qbar * T + Rbar
    H, T, Sfree, Qbar, Rbar
end

function run(setting, phi0, terminal, outdir=nothing, tag=nothing)
    (N, ts) = setting
    T_END = 5.0
    nstep = Int(round(T_END / ts))
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, ts)
    if terminal
        P, Klqr = dare(Ad, Bd, Qd, Rd)
        # stability flag: the ch4 design criterion rho(Ad - Bd K) < 1
        rho = maximum(abs.(eigvals(Ad .- Bd .* Klqr)))
        stable = rho < 1.0
    else
        P = zeros(4, 4); Klqr = nothing
        rho = NaN
        stable = false   # re-evaluated after the loop from the final state
    end
    H, T, Sfree, Qbar, Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    C = vcat(Matrix{Float64}(I, N, N), -Matrix{Float64}(I, N, N))
    d = fill(USAT, 2 * N)
    xs = zeros(nstep + 1, 4)
    us_hist = zeros(nstep)
    act_steps = 0
    solve_t = zeros(nstep)
    dev_lqr = 0.0
    x = [0.0, 0.0, phi0, 0.0]
    xs[1, :] .= x
    for k in 1:nstep
        gvec = T' * Qbar * (Sfree * x)
        t0 = time_ns()
        u, nact, ok = gi_qp(H, gvec, C, d)
        solve_t[k] = (time_ns() - t0) / 1e9
        ok || error("QP failed at step $k")
        if terminal
            # LQR agreement: with terminal P and inactive bounds the condensed
            # QP reproduces the ch4 LQR control AT THE SAME STATE (measured)
            ulqr = -(Klqr * x)[1]
            if abs(ulqr) < USAT - 1e-9
                dev_lqr = max(dev_lqr, abs(u[1] - ulqr))
            end
        end
        u1 = clamp(u[1], -USAT, USAT)      # defensive clip (QP respects the bound)
        if abs(abs(u[1]) - USAT) < 1e-9
            act_steps += 1
        end
        us_hist[k] = u1
        x = rk4(x, u1, ts)
        xs[k + 1, :] .= x
    end
    j_cl = sum(ts * (QMAT[1, 1] * xs[k, 1]^2 + QMAT[2, 2] * xs[k, 2]^2
                     + QMAT[3, 3] * xs[k, 3]^2 + QMAT[4, 4] * xs[k, 4]^2
                     + RVAL * us_hist[k]^2) for k in 1:nstep)
    stab = maximum(maximum(abs.(xs[nstep-9:nstep, :])))
    if !terminal
        stable = abs(xs[nstep + 1, 3]) < 1e-3 && abs(xs[nstep + 1, 1]) < 1e-2
    end
    res = (N=N, ts=ts, phi0=phi0, terminal=terminal, J=j_cl,
           maxu=maximum(abs.(us_hist)), active=act_steps, stable=stable,
           margin=stab, dev=dev_lqr, rho=rho,
           solve_med=median(solve_t[2:end]))
    if tag === nothing
        # per-step solve times (merged by sec6_3_timing)
        tname = "$(N)_$(ts)_$(terminal ? "term" : "noterm")_julia"
        open(joinpath(outdir, "step_times_cartpole_$(tname).csv"), "w") do f
            println(f, "step,solve_time_s,status")
            for k in 1:nstep
                @printf(f, "%d,%.9e,%s\n", k, solve_t[k], "solved")
            end
        end
        return res
    end
    s2 = tag == "julia" ? "" : (tag == "constr_julia" ? "_constr" : "_$tag")
    open(joinpath(outdir, "step_times_cartpole_$(tag).csv"), "w") do f
        println(f, "step,solve_time_s,status")
        for k in 1:nstep
            @printf(f, "%d,%.9e,%s\n", k, solve_t[k], "solved")
        end
    end
    open(joinpath(outdir, "traj_mpc$(s2)_julia.csv"), "w") do f
        println(f, "time,x,dotx,phi,dotphi,u")
        for k in 1:nstep
            @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                    (k - 1) * ts, xs[k, 1], xs[k, 2], xs[k, 3], xs[k, 4], us_hist[k])
        end
        @printf(f, "%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                T_END, xs[nstep + 1, 1], xs[nstep + 1, 2], xs[nstep + 1, 3],
                xs[nstep + 1, 4], us_hist[nstep])
    end
    open(joinpath(outdir, "summary_mpc$(s2)_julia.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"setting\": \"N=%d Ts=%g phi0=%g terminal=%s\", \"Q\": \"diag(1,0.1,10,0.1)\", \"R\": 1,\n",
                N, ts, phi0, terminal)
        println(f, "  \"solver\": \"own Goldfarb-Idnani dual active-set QP (condensed)\",")
        @printf(f, "  \"J_closed_loop\": %.12f,\n", j_cl)
        @printf(f, "  \"max_abs_u\": %.12f,\n", maximum(abs.(us_hist)))
        @printf(f, "  \"active_bound_steps\": %d,\n", act_steps)
        @printf(f, "  \"rho_Ad_BdK\": %.12f, \"stability_margin_last10\": %.3e, \"stable\": %s,\n",
                rho, stab, stable ? "true" : "false")
        @printf(f, "  \"max_dev_from_LQR_inactive_steps\": %.3e,\n", dev_lqr)
        @printf(f, "  \"solve_median_s\": %.6e, \"solve_max_s\": %.6e\n",
                median(solve_t[2:end]), maximum(solve_t[2:end]))
        println(f, "}")
    end
    @printf("N=%d Ts=%g phi0=%g term=%s: J=%.9f max|u|=%.4f active=%d stable=%s devLQR=%.2e solve_med=%.2es\n",
            N, ts, phi0, terminal, j_cl, maximum(abs.(us_hist)), act_steps,
            stable, dev_lqr, median(solve_t[2:end]))
    res
end

if abspath(PROGRAM_FILE) == @__FILE__
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    SETTINGS = [(20, 0.01), (5, 0.01), (10, 0.01), (40, 0.01), (10, 0.02), (20, 0.02)]
    # (a) baseline ethalon: terminal-P design from phi0 = 0.2 (the handoff task)
    run((20, 0.01), 0.2, true, outdir, "julia")
    # (b) constraint demonstration: phi0 = 0.5 makes the bound active
    run((20, 0.01), 0.5, true, outdir, "constr_julia")
    # (c) settings study WITH terminal P at phi0 = 0.2
    rows = [run(s, 0.2, true, outdir) for s in SETTINGS]
    open(joinpath(outdir, "summary_settings_study_julia.json"), "w") do f
        println(f, "{
  \"design\": \"terminal P = DARE solution, phi0 = 0.2\",
  \"runs\": [")
        for (i, r) in enumerate(rows)
            @printf(f, "    {\"N\": %d, \"Ts\": %g, \"J\": %.12f, \"max_abs_u\": %.12f, \"active_bound_steps\": %d, \"dev_from_LQR\": %.3e}%s
",
                    r.N, r.ts, r.J, r.maxu, r.active, r.dev, i < length(rows) ? "," : "")
        end
        println(f, "  ]
}")
    end
    # (d) horizon study WITHOUT terminal weight at phi0 = 0.5
    rows = [run(s, 0.5, false, outdir) for s in [(2, 0.01), (5, 0.01), (10, 0.01), (20, 0.01), (40, 0.01), (10, 0.02), (20, 0.02)]]
    open(joinpath(outdir, "summary_horizon_study_julia.json"), "w") do f
        println(f, "{
  \"design\": \"NO terminal weight, phi0 = 0.5 (unstable plant)\",
  \"runs\": [")
        for (i, r) in enumerate(rows)
            @printf(f, "    {\"N\": %d, \"Ts\": %g, \"J_over_5s\": %.6f, \"max_abs_u\": %.6f, \"active_bound_steps\": %d, \"stable\": %s}%s
",
                    r.N, r.ts, r.J, r.maxu, r.active, r.stable ? "true" : "false", i < length(rows) ? "," : "")
        end
        println(f, "  ]
}")
    end
end
