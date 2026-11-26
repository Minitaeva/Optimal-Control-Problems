# Tube MPC of the cart-pendulum (ch7 sec7.2, Layer A) - Julia production path.
#
# The structure of Langson et al. (2004): a NOMINAL loop solves the ch6 condensed
# box-QP (own Goldfarb-Idnani dual active-set QP, the exact ch6 code) for the nominal
# design dynamics; the PLANT runs the same first control plus the ancillary LQR
# correction on the measured error e = x - x_nom (u = u_nom - K_anc * e, the ch4
# sign convention); the error dynamics under a bounded force disturbance stay in an
# ellipsoidal RPI set (K_anc = the ch4 LQR gain). Control bounds are TIGHTENED by
# kappa = w_max * sqrt(K_anc * Sig * K_anc'). A BOX tube does not exist for this
# plant (rho(|Acl|) > 1 for every LQR tested) - documented in the chapter.
#
# Modes: default (the w_max study + MC-32), "--bench" (32 MC loops, Threads).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using Printf, LinearAlgebra

const TS = 0.01
const N = 20
const NSTEPS = 500
const MCART, MPOLE, L, G, USAT = 1.0, 0.1, 0.5, 9.81, 10.0
const QMAT = (1.0, 0.1, 10.0, 0.1)
const RVAL = 1.0
const X0 = (0.0, 0.0, 0.2, 0.0)
const BETAS = [0.002 * i for i in 1:6]

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

# ---------------- plant and design model ----------------
function rhs(x, u)
    s, c = sin(x[3]), cos(x[3])
    den = MCART + MPOLE * s * s
    ddx = (u + MPOLE * L * x[4]^2 * s - MPOLE * G * s * c) / den
    ddphi = (-c * (u + MPOLE * L * x[4]^2 * s) + (MCART + MPOLE) * G * s) / (L * den)
    return (x[2], ddx, x[4], ddphi)
end

function rk4(x, u, dt)
    h = dt
    k1 = rhs(x, u)
    k2 = rhs(x .+ 0.5 * h .* collect(k1), u)
    k3 = rhs(x .+ 0.5 * h .* collect(k2), u)
    k4 = rhs(x .+ h .* collect(k3), u)
    return x .+ h / 6.0 .* (collect(k1) .+ 2 .* collect(k2) .+ 2 .* collect(k3) .+ collect(k4))
end

function linear_ab()
    A = [0.0 1.0 0.0 0.0;
         0.0 0.0 -MPOLE * G / MCART 0.0;
         0.0 0.0 0.0 1.0;
         0.0 0.0 (MCART + MPOLE) * G / (L * MCART) 0.0]
    B = [0.0, 1.0 / MCART, 0.0, -1.0 / (L * MCART)]
    return A, B
end

function discretize(A, B, ts)
    Ad = Matrix(1.0I, 4, 4) .+ ts .* A .+ 0.5 * ts^2 .* (A * A)
    Bd = ts .* B .+ 0.5 * ts^2 .* (A * B)
    Qm = diagm(0=>collect(QMAT))
    Qd = ts .* Qm .+ 0.5 * ts^2 .* (A' * Qm .+ Qm * A)
    Rd = ts * RVAL
    return Ad, Bd, Qd, Rd
end

function dare(Ad, Bd, Qd, Rd)
    P = zeros(4, 4)
    K = zeros(4)
    for _ in 1:20000
        vn = P * Bd                     # symmetric P; the ch6 row vector v = Bd'P
        S = Rd + dot(Bd, vn)
        K = (Ad' * vn) / S
        Pn = Qd .+ Ad' * P * (Ad .- Bd * K')
        Pn = 0.5 * (Pn .+ Pn')
        if maximum(abs.(Pn .- P)) < 1e-12 * max(1.0, maximum(abs.(P)))
            P = Pn
            break
        end
        P = Pn
    end
    vn = P * Bd
    K = (Ad' * vn) / (Rd + dot(Bd, vn))
    return P, K
end

# ---------------- own Goldfarb-Idnani dual active-set QP (exact ch6 port) ----------------
function gauss_jordan_inv(A)
    n = size(A, 1)
    W = copy(A)
    iv = Matrix(1.0I, n, n)
    for k in 1:n
        p = k
        best = abs(W[k, k])
        for i in k+1:n
            if abs(W[i, k]) > best
                best = abs(W[i, k]); p = i
            end
        end
        if best < 1e-300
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
            c == 0.0 && continue
            W[i, :] .-= c .* W[k, :]
            iv[i, :] .-= c .* iv[k, :]
        end
    end
    return iv
end

function gi_qp(H, g, C, d; tol = 1e-10, max_iter = 1000)
    n = length(g)
    m = size(C, 1)
    Hinv = gauss_jordan_inv(H)
    x = -(Hinv * g)
    act = Int[]
    mult = Float64[]
    ok = false
    for _ in 1:max_iter
        viol = C * x .- d
        p, vp = -1, tol
        for i in 1:m
            i in act && continue
            if viol[i] > vp
                vp = viol[i]; p = i
            end
        end
        if p < 0
            return x, length(act), true
        end
        npr = C[p, :]
        u_p = 0.0
        advanced = false
        while !advanced
            z = Hinv * npr
            r = Float64[]
            if !isempty(act)
                Aact = C[act, :]
                r = gauss_jordan_inv(Aact * Hinv * Aact') * (Aact * (Hinv * npr))
                z .-= Hinv * (Aact' * r)
            end
            if maximum(abs.(z)) < 1e-13
                if isempty(act) || minimum(mult) >= -1e-12
                    return x, length(act), false
                end
                j = argmin(mult)
                t = r[j] > 1e-16 ? mult[j] / r[j] : 0.0
                for jj in 1:length(mult)
                    mult[jj] -= t * r[jj]
                end
                u_p += t
                deleteat!(act, j)
                deleteat!(mult, j)
                continue
            end
            nz = dot(npr, z)
            if nz <= 1e-14
                return x, length(act), false
            end
            t2 = vp / nz
            t1 = Inf
            jdrop = -1
            for j in 1:length(act)
                if r[j] > 1e-16
                    tt = mult[j] / r[j]
                    if tt < t1
                        t1 = tt; jdrop = j
                    end
                end
            end
            t = min(t1, t2)
            x .-= t .* z
            for jj in 1:length(mult)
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
    end
    return x, length(act), false
end

function build_condensed(Ad, Bd, Qd, Rd, P, N)
    nx = 4
    T = zeros((N + 1) * nx, N)
    Sfree = zeros((N + 1) * nx, nx)
    Sfree[1:nx, 1:nx] = Matrix(1.0I, nx, nx)
    Ak = Matrix(1.0I, nx, nx)
    for k in 1:N
        Ak = Ak * Ad
        Sfree[(k+1)*nx-nx+1:(k+1)*nx, :] = Ak
        for j in 1:k-1
            T[(k+1)*nx-nx+1:(k+1)*nx, j] = Ad * T[k*nx-nx+1:k*nx, j]
        end
        T[(k+1)*nx-nx+1:(k+1)*nx, k] = Bd
    end
    Qbar = zeros((N + 1) * nx, (N + 1) * nx)
    for k in 1:N
        Qbar[(k-1)*nx+1:k*nx, (k-1)*nx+1:k*nx] = Qd
    end
    Qbar[N*nx+1:(N+1)*nx, N*nx+1:(N+1)*nx] = P
    Rbar = Matrix(Rd * I, N, N)
    H = T' * Qbar * T .+ Rbar
    return H, T, Sfree, Qbar, Rbar
end

# ---------------- ellipsoidal RPI tube ----------------
function build_tube(Ad, Bd, K_anc, w_max)
    Acl = Ad .- Bd * K_anc'
    rho = maximum(abs.(eigvals(Acl)))
    best = nothing
    for beta in BETAS
        lim = 1.0 - beta
        lim <= rho * rho && continue
        P0 = Matrix(1.0I, 4, 4)
        for _ in 1:50000
            Pn = Acl' * P0 * Acl ./ lim .+ Matrix(1.0I, 4, 4)
            if maximum(abs.(Pn .- P0)) < 1e-12 * max(1.0, maximum(abs.(P0)))
                P0 = Pn
                break
            end
            P0 = Pn
        end
        lam = Bd' * P0 * Bd     # scalar (positive since P0 sympositive)
        # scalar disturbance channel; S-procedure bound (verified in the study)
        gamma = lam * w_max^2 * (1.0 + sqrt(1.0 - beta))^2 / beta^2
        Sig = gamma * inv(P0)
        kap = w_max * sqrt(dot(K_anc, Sig * K_anc))
        if best === nothing || kap < best["kappa"]
            best = Dict("beta" => beta, "kappa" => kap, "Sig" => Sig,
                        "radii" => sqrt.(diag(Sig)), "rho" => rho)
        end
    end
    return best
end

function halton(n, base)
    out = zeros(n)
    for i in 1:n
        f, r, k = 1.0, 0.0, i
        while k > 0
            f /= base
            r += f * (k % base)
            k = div(k, base)
        end
        out[i] = r
    end
    return out
end

function run_loop(Ad, Bd, Qd, Rd, P, K_anc, H, T, Sfree, Qbar, tube, w_max, tighten,
                  mode, seed_offset = 0, x_start = nothing)
    kap = tube["kappa"]
    ub_val = tighten ? max(USAT - kap, 0.0) : USAT
    C = vcat(Matrix(1.0I, N, N), -Matrix(1.0I, N, N))
    d = fill(ub_val, 2N)
    hu = halton(NSTEPS + seed_offset, 13)[seed_offset+1:end]
    wseq = mode == "worst" ? fill(w_max, NSTEPS) : w_max .* (2.0 .* hu .- 1.0)
    x0v = x_start === nothing ? collect(X0) : collect(x_start)
    xn = copy(x0v)
    x = copy(x0v)
    Sig = tube["Sig"]
    Siginv = inv(Sig)
    maxu = 0.0
    viol_u = 0
    emax = zeros(4)
    viol_tube = 0
    us = zeros(NSTEPS)
    xs = zeros(NSTEPS + 1, 4)
    xs[1, :] .= x
    for k in 1:NSTEPS
        g = T' * Qbar * (Sfree * xn)
        useq, _, ok = gi_qp(H, g, C, d)
        ok || error("QP failed")
        u_nom = useq[1]
        e = x .- xn
        u = u_nom - sum(K_anc[i] * e[i] for i in 1:4)   # ancillary: u_err = -K'e (ch4 sign)
        maxu = max(maxu, abs(u))
        abs(u) > USAT + 1e-9 && (viol_u += 1)
        x = rk4(x, u, TS)
        x[2] += wseq[k] / MCART * TS
        xn = rk4(xn, u_nom, TS)   # nominal = the same nonlinear model, undisturbed
        emax = max.(emax, abs.(x .- xn))
        dev = dot(x .- xn, Siginv * (x .- xn))
        dev > 1.0 + 1e-9 && (viol_tube += 1)
        us[k] = u
        xs[k+1, :] .= x
    end
    J = sum(TS * (QMAT[1] * xs[k, 1]^2 + QMAT[2] * xs[k, 2]^2 + QMAT[3] * xs[k, 3]^2 +
                  QMAT[4] * xs[k, 4]^2 + RVAL * us[k]^2) for k in 1:NSTEPS)
    return (J = J, maxu = maxu, viol_u = viol_u, viol_tube = viol_tube,
            emax = emax, us = us, xs = xs)
end

function one_mc(args)
    w_max, tighten, off = args[1], args[2], args[3]
    x_start = length(args) > 3 ? args[4] : nothing
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, TS)
    P, K_lqr = dare(Ad, Bd, Qd, Rd)
    tube = build_tube(Ad, Bd, K_lqr, w_max)
    H, T, Sfree, Qbar, Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    r = run_loop(Ad, Bd, Qd, Rd, P, K_lqr, H, T, Sfree, Qbar, tube, w_max, tighten, "mc", off, x_start)
    return (r.J, r.viol_u, r.viol_tube, sum(r.xs[:, 3]))
end

function bench(w_max)
    tasks = [(w_max, true, 100 * i) for i in 0:31]
    ref = nothing
    workers = Threads.nthreads()
    times = Float64[]
    chk = ""
    for _ in 1:3
        t0 = time_ns()
        results = Vector{Any}(undef, 32)
        Threads.@threads for i in 1:32
            results[i] = one_mc(tasks[i])
        end
        push!(times, (time_ns() - t0) / 1e9)
        s = 0.0
        for r in results
            s += r[4]
        end
        chk = @sprintf("%.10f", s)
        if ref === nothing
            ref = chk
        end
        chk == ref || error("checksum changed with worker count")
    end
    sort!(times)
    med = @sprintf("%.3f", times[2])
    println("  workers=$workers: median ", med, " s checksum ", chk)
    # Host-2: one row per invocation at the real thread count; replaced on re-runs, appended when missing
    path = joinpath(RES, "speedup_72_julia_h2.csv")
    prev = isfile(path) ? readlines(path) : String[]
    out = String[]
    replaced = false
    for ln in prev
        if !replaced && startswith(ln, "$workers,")
            push!(out, "$workers,$med,$chk")
            replaced = true
        else
            push!(out, ln)
        end
    end
    replaced || (isempty(prev) && push!(out, "workers,median_s,checksum"))
    replaced || push!(out, "$workers,$med,$chk")
    open(path, "w") do f
        for r in out
            println(f, r)
        end
    end
end

function main()
    mkpath(RES)
    if "--bench" in ARGS
        bench(0.02)
        return
    end
    t0 = time_ns()
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, TS)
    P, K_lqr = dare(Ad, Bd, Qd, Rd)
    tube_ref = build_tube(Ad, Bd, K_lqr, 1.0)
    open(joinpath(RES, "tube_radii_julia_h2.csv"), "w") do f
        println(f, "state,radius_per_unit_w")
        for i in 1:4
            println(f, @sprintf("%d,%.12e", i - 1, tube_ref["radii"][i]))
        end
    end
    H, T, Sfree, Qbar, Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    z_sum = 0.0
    summary_lines = String[]
    push!(summary_lines, "{")
    push!(summary_lines, "  \"section\": \"sec7_2_tube_mpc layer A (cart-pole)\",")
    push!(summary_lines, "  \"platform\": \"julia\", \"N\": $N, \"Ts\": $TS,")
    push!(summary_lines, "  \"ancillary\": \"ch4 LQR gain (K_lqr)\",")
    push!(summary_lines, @sprintf("  \"beta\": %.6f, \"rho_Acl\": %.6f,", tube_ref["beta"], tube_ref["rho"]))
    for w_max in (0.01, 0.02, 0.05)
        tube = build_tube(Ad, Bd, K_lqr, w_max)
        push!(summary_lines, @sprintf("  \"kappa_%g\": %.9f,", w_max, tube["kappa"]))
        for tighten in (false, true)
            tag = "w" * replace(string(w_max), "." => "p") * "_" * (tighten ? "tight" : "raw")
            r = run_loop(Ad, Bd, Qd, Rd, P, K_lqr, H, T, Sfree, Qbar, tube, w_max, tighten, "worst")
            push!(summary_lines, @sprintf("  \"%s_worst\": {\"J\": %.6f, \"maxu\": %.6f, \"viol_u\": %d, \"viol_tube\": %d},",
                tag, r.J, r.maxu, r.viol_u, r.viol_tube))
            open(joinpath(RES, "traj_tube_$(tag)_worst_julia.csv"), "w") do f
                println(f, "time,x,dx,phi,dphi,u")
                for k in 1:NSTEPS
                    println(f, @sprintf("%.12e,%.12e,%.12e,%.12e,%.12e,%.12e",
                        (k - 1) * TS, r.xs[k, 1], r.xs[k, 2], r.xs[k, 3], r.xs[k, 4], r.us[k]))
                end
            end
            z_sum += r.xs[end, 3]
            mc = [one_mc((w_max, tighten, 100 * i)) for i in 0:31]
            vu = sum(m[2] for m in mc)
            vt = sum(m[3] for m in mc)
            push!(summary_lines, @sprintf("  \"%s_mc\": {\"viol_u_total\": %d, \"viol_tube_total\": %d},",
                tag, vu, vt))
            println("w=$w_max tighten=$tighten: worst J=", @sprintf("%.4f", r.J),
                    " maxu=", @sprintf("%.4f", r.maxu), " viol_u=", r.viol_u,
                    " viol_tube=", r.viol_tube, " | mc32: viol_u=", vu, " viol_tube=", vt)
        end
    end
    # bound-active study: phi0 = 0.5 (the ch6 riding scenario), w_max = 0.02
    tube5 = build_tube(Ad, Bd, K_lqr, 0.02)
    x5 = (0.0, 0.0, 0.5, 0.0)
    for tighten in (false, true)
        tag = "phi5_" * (tighten ? "tight" : "raw")
        r = run_loop(Ad, Bd, Qd, Rd, P, K_lqr, H, T, Sfree, Qbar, tube5,
                     0.02, tighten, "worst", 0, x5)
        push!(summary_lines, @sprintf("  \"%s_worst\": {\"J\": %.6f, \"maxu\": %.6f, \"viol_u\": %d, \"viol_tube\": %d},",
            tag, r.J, r.maxu, r.viol_u, r.viol_tube))
        open(joinpath(RES, "traj_tube_$(tag)_worst_julia.csv"), "w") do f
            println(f, "time,x,dx,phi,dphi,u")
            for k in 1:NSTEPS
                println(f, @sprintf("%.12e,%.12e,%.12e,%.12e,%.12e,%.12e",
                    (k - 1) * TS, r.xs[k, 1], r.xs[k, 2], r.xs[k, 3], r.xs[k, 4], r.us[k]))
            end
        end
        z_sum += r.xs[end, 3]
        mc = [one_mc((0.02, tighten, 100 * i, x5)) for i in 0:31]
        vu = sum(m[2] for m in mc)
        vt = sum(m[3] for m in mc)
        push!(summary_lines, @sprintf("  \"%s_mc\": {\"viol_u_total\": %d, \"viol_tube_total\": %d},",
            tag, vu, vt))
        println("phi0=0.5 tighten=$tighten: worst J=", @sprintf("%.4f", r.J),
                " maxu=", @sprintf("%.4f", r.maxu), " viol_u=", r.viol_u,
                " viol_tube=", r.viol_tube, " | mc32: viol_u=", vu, " viol_tube=", vt)
    end
    # no trailing comma on the last entry line
    push!(summary_lines, @sprintf("  \"z_sum\": \"%.12f\"", z_sum))
    push!(summary_lines, "}")
    open(joinpath(RES, "summary_tube_julia_h2.json"), "w") do f
        for ln in summary_lines
            println(f, ln)
        end
    end
    println("z_sum=", @sprintf("%.12f", z_sum))
    println("done in ", @sprintf("%.1f", (time_ns() - t0) / 1e9), " s")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
