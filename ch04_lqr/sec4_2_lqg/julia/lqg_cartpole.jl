# LQG control of a cart-pendulum: Kalman filter, EKF, stochastic closed loop.
# Single source of truth: _work/ch04/SPEC.md sections 0, 1, 2 (mirrors python/lqg_cartpole.py).
#   x = [x, dx, phi, dphi], phi measured from the UPRIGHT (phi=0 upright);
#   force disturbance d(t) enters the cart like the control: u_total = u + d, u = -K*xhat;
#   measurements y = [x, phi] + v, noise realizations READ from the shared CSV files
#   results/noise/run{01..32}_{dist,meas}.csv (generated once by python/gen_noise.py,
#   seed 20260704) — no run-time randomness on any platform.
# LQR gain K: the sec4_1 design path — ZOH Taylor-2 discretization at Ts = 0.01 s
# (Ad = I + Ts*A + Ts^2/2*A^2, Bd = Ts*B + Ts^2/2*A*B, Qd = Ts*Q + Ts^2/2*(A'Q+QA),
# Rd = Ts*R) + discrete DARE by value iteration from P=0.
# KF  : predict xhat- = Ad*xhat + Bd*u_applied; P- = Ad*P*Ad' + Wd,
#       Wd = sig_d^2*Ts*(Gd Gd'), Gd = Ts*G + Ts^2/2*A*G, G = B; standard update,
#       C = [[1,0,0,0],[0,0,1,0]], R_kf = diag(sig_x^2, sig_phi^2).
# EKF : prediction through the nonlinear rhs by RK4 (ZOH control, dt = 0.01);
#       Jacobian by central differences (h = 1e-6) AT THE PREDICTED state;
#       Fd = I + Ts*F + Ts^2/2*F*F; P- = Fd*P*Fd' + Wd; update identical to the KF.
# The estimator is fed the APPLIED (post-saturation) control; d is unknown to it.
# Cost: the SELF-STANDING DISCRETE criterion J_d = sum_k Ts*(x'Qx + u'Ru) (rectangle
# sum); exact ZOH discretization of the continuous criterion would add an x-u cross
# term, negligible at Ts = 0.01 s.
# Run from the section root (sec4_2_lqg/) so that results/noise is resolvable,
# with JULIA_NUM_THREADS=W for the parallel ensemble (parallel unit = 32-run Monte-Carlo).
using Printf
using LinearAlgebra
using Base.Threads

const MM = 1.0; const MPOLE = 0.1; const LEL = 0.5; const GRAV = 9.81
const USAT = 10.0
const QM = [1.0 0.0 0.0 0.0; 0.0 0.1 0.0 0.0; 0.0 0.0 10.0 0.0; 0.0 0.0 0.0 0.1]
const RR = 1.0
const TS = 0.01; const T_SIM = 10.0
const NSTEPS = 1000
const MRUNS = 32
const X0_TRUE = [0.0, 0.0, 0.2, 0.0]   # true initial state, every run
const SIGD = 0.5; const SIGX = 0.01; const SIGPHI = 0.01
const NRIC = 20000; const TOLRIC = 1e-12
const KRMSE = 100                       # estimation RMSE over t >= 1 s (k >= 100)
const PSAMPLES = (100, 500, 1000)       # V4 sample indices (t = 1, 5, 10 s)
const CC = [1.0 0.0 0.0 0.0; 0.0 0.0 1.0 0.0]
const RKF = [SIGX*SIGX 0.0; 0.0 SIGPHI*SIGPHI]
const I4 = Matrix(1.0I, 4, 4)

function rhs(x, u)
    # Nonlinear right-hand side f(x,u), u = TOTAL cart force (control + disturbance).
    s, c = sin(x[3]), cos(x[3])
    den = MM + MPOLE*s*s
    ddx = (u + MPOLE*LEL*x[4]^2*s - MPOLE*GRAV*s*c)/den
    ddphi = (-c*(u + MPOLE*LEL*x[4]^2*s) + (MM + MPOLE)*GRAV*s)/(LEL*den)
    [x[2], ddx, x[4], ddphi]
end

function linear_ab()
    # Analytic linearization at the upright equilibrium (same as sec4_1).
    A = [0.0 1.0 0.0 0.0
         0.0 0.0 -MPOLE*GRAV/MM 0.0
         0.0 0.0 0.0 1.0
         0.0 0.0 (MM + MPOLE)*GRAV/(LEL*MM) 0.0]
    B = [0.0, 1.0/MM, 0.0, -1.0/(LEL*MM)]
    A, B
end

function jac_numeric(x, u, h=1e-6)
    # Central-difference Jacobian of rhs at (x, u); used by the EKF (and check V1).
    F = zeros(4, 4)
    for j in 1:4
        e = zeros(4); e[j] = h
        F[:, j] = (rhs(x .+ e, u) .- rhs(x .- e, u)) ./ (2*h)
    end
    F
end

function discretize(A, B)
    # ZOH discretization by the 2nd-order Taylor truncation (fixed design formulas).
    Ad = I4 .+ TS .* A .+ 0.5 .* TS^2 .* (A*A)
    Bd = TS .* B .+ 0.5 .* TS^2 .* (A*B)
    Qd = TS .* QM .+ 0.5 .* TS^2 .* (A'QM .+ QM*A)
    Rd = TS * RR
    Ad, Bd, Qd, Rd
end

function dare(Ad, Bd, Qd, Rd)
    # Discrete DARE by value iteration from P=0. Converges monotonically to the
    # stabilizing solution provided (Ad,Bd) is stabilizable and (Ad, Qd^0.5) detectable;
    # callers verify the tolerance (iters < NRIC), the DARE residual (V2), and
    # rho(Ad - Bd K) (V3).
    P = zeros(4, 4)
    iters = 0
    local K
    for _ in 1:NRIC
        iters += 1
        S = Rd + (Bd' * P * Bd)
        K = (Bd' * P * Ad) ./ S
        Pn = Qd .+ Ad' * P * (Ad .- Bd * K)
        err = norm(Pn - P) / max(norm(P), 1e-300)
        P = Pn
        err < TOLRIC && break
    end
    S = Rd + (Bd' * P * Bd)
    K = (Bd' * P * Ad) ./ S
    P, K, iters
end

function rk4(x, u, dt)
    # One fixed-step RK4 step with ZOH control (u held constant over the step).
    k1 = rhs(x, u)
    k2 = rhs(x .+ 0.5 .* dt .* k1, u)
    k3 = rhs(x .+ 0.5 .* dt .* k2, u)
    k4 = rhs(x .+ dt .* k3, u)
    x .+ dt .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6.0
end

function kf_update(xhatm, Pm, y1, y2)
    # Standard KF/EKF measurement update with the fixed C and R_kf.
    S2 = CC * Pm * CC' .+ RKF
    det = S2[1, 1]*S2[2, 2] - S2[1, 2]*S2[2, 1]
    invS = [S2[2, 2] -S2[1, 2]; -S2[2, 1] S2[1, 1]] ./ det   # analytic 2x2 inverse
    Kg = Pm * CC' * invS
    innov = [y1 - (CC*xhatm)[1], y2 - (CC*xhatm)[2]]
    xhat = xhatm .+ Kg * innov
    P = (I4 .- Kg * CC) * Pm
    xhat, P, maximum(abs.(P - transpose(P)))
end

function design()
    A, B = linear_ab()
    v1 = maximum(abs.(A - jac_numeric(zeros(4), 0.0)))
    Ad, Bd, Qd, Rd = discretize(A, B)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = norm(Qd .+ Ad'P*Ad .- P .- Ad'P*Bd*K)
    v3 = maximum(abs.(eigvals(Ad .- Bd*K)))
    # Disturbance input matrix G enters exactly like the control (G = B here).
    Gd = TS .* B .+ 0.5 .* TS^2 .* (A*B)
    Wd = SIGD^2 * TS * (Gd * Gd')
    A, Ad, Bd, P, K, iters, v1, v2, v3, Wd
end

function simulate_run(dist, xn, phin, Ad, Bd, K, Wd)
    # One Monte-Carlo run: true plant + KF loop + EKF loop on identical noise.
    out = Vector{NTuple{6,Float64}}(undef, 2)
    for (i, est) in enumerate((:kf, :ekf))
        x = copy(X0_TRUE)
        xhat = zeros(4)
        P = copy(I4)
        J = 0.0; sx = 0.0; sph = 0.0; nrm = 0
        asym_max = 0.0; mineig_min = Inf; trace_min = Inf
        for k in 1:NSTEPS
            u_raw = -(K * xhat)[1]
            J += TS * ((x' * QM * x) + RR * u_raw^2)
            u = clamp(u_raw, -USAT, USAT)          # applied control (post-saturation)
            x = rk4(x, u + dist[k], TS)            # true plant with the disturbance
            y1 = x[1] + xn[k]; y2 = x[3] + phin[k] # noisy measurement of x and phi
            if est == :kf
                xhatm = Ad * xhat .+ Bd .* u
                Pm = Ad * P * Ad' .+ Wd
            else
                xhatm = rk4(xhat, u, TS)           # nonlinear prediction, ZOH control
                F = jac_numeric(xhatm, u)          # Jacobian AT THE PREDICTED state
                Fd = I4 .+ TS .* F .+ 0.5 .* TS^2 .* (F*F)
                Pm = Fd * P * Fd' .+ Wd
            end
            xhat, P, asym = kf_update(xhatm, Pm, y1, y2)
            asym_max = max(asym_max, asym)
            if k in PSAMPLES
                mineig_min = min(mineig_min, eigmin(Symmetric(P)))
                trace_min = min(trace_min, tr(P))
            end
            if k >= KRMSE                          # estimation error over t >= 1 s
                ex = x[1] - xhat[1]
                eph = x[3] - xhat[3]
                sx += ex*ex
                sph += eph*eph
                nrm += 1
            end
        end
        out[i] = (sqrt(sx/nrm), sqrt(sph/nrm), J, asym_max, mineig_min, trace_min)
    end
    out[1], out[2]
end

function load_noise(dir)
    # Shared noise realizations from the CSV files (generated once by gen_noise.py).
    noise = Vector{NTuple{3,Vector{Float64}}}(undef, MRUNS)
    for r in 1:MRUNS
        dlines = readlines(joinpath(dir, @sprintf("run%02d_dist.csv", r)))
        d = [parse(Float64, l) for l in dlines[2:end]]
        mlines = readlines(joinpath(dir, @sprintf("run%02d_meas.csv", r)))
        xn = Float64[]; phin = Float64[]
        for l in mlines[2:end]
            parts = split(l, ',')
            push!(xn, parse(Float64, parts[1]))
            push!(phin, parse(Float64, parts[2]))
        end
        noise[r] = (d, xn, phin)
    end
    noise
end

function run_ensemble(noise, Ad, Bd, K, Wd)
    # The parallel unit: one full 32-run ensemble (deterministic for any thread count).
    kf = Vector{NTuple{6,Float64}}(undef, MRUNS)
    ekf = Vector{NTuple{6,Float64}}(undef, MRUNS)
    @threads for r in 1:MRUNS
        d, xn, phin = noise[r]
        a, b = simulate_run(d, xn, phin, Ad, Bd, K, Wd)
        kf[r] = a
        ekf[r] = b
    end
    kf, ekf
end

function agg_est(mets)
    # Checksums/aggregates over the ensemble (sums and means in run order).
    rx = [m[1] for m in mets]
    rp = [m[2] for m in mets]
    Js = [m[3] for m in mets]
    mx = sum(rx)/MRUNS
    mp = sum(rp)/MRUNS
    (rmse_x_sum = sum(rx), rmse_x_mean = mx,
     rmse_x_std = sqrt(sum((rx .- mx) .^ 2)/MRUNS),
     rmse_phi_sum = sum(rp), rmse_phi_mean = mp,
     rmse_phi_std = sqrt(sum((rp .- mp) .^ 2)/MRUNS),
     J_mean = sum(Js)/MRUNS,
     asym_max = maximum(m[4] for m in mets),
     mineig_min = minimum(m[5] for m in mets),
     trace_min = minimum(m[6] for m in mets))
end

function print_checksums(akf, aekf)
    @printf("rmse_x_sum_kf=%.12f\n", akf.rmse_x_sum)
    @printf("rmse_phi_sum_kf=%.12f\n", akf.rmse_phi_sum)
    @printf("J_mean_kf=%.12f\n", akf.J_mean)
    @printf("rmse_x_sum_ekf=%.12f\n", aekf.rmse_x_sum)
    @printf("rmse_phi_sum_ekf=%.12f\n", aekf.rmse_phi_sum)
    @printf("J_mean_ekf=%.12f\n", aekf.J_mean)
    @printf("rmse_x_mean_kf=%.12f\n", akf.rmse_x_mean)
    @printf("rmse_x_std_kf=%.12f\n", akf.rmse_x_std)
    @printf("rmse_phi_mean_kf=%.12f\n", akf.rmse_phi_mean)
    @printf("rmse_phi_std_kf=%.12f\n", akf.rmse_phi_std)
    @printf("rmse_x_mean_ekf=%.12f\n", aekf.rmse_x_mean)
    @printf("rmse_x_std_ekf=%.12f\n", aekf.rmse_x_std)
    @printf("rmse_phi_mean_ekf=%.12f\n", aekf.rmse_phi_mean)
    @printf("rmse_phi_std_ekf=%.12f\n", aekf.rmse_phi_std)
    @printf("asym_max_kf=%.3e\n", akf.asym_max)
    @printf("asym_max_ekf=%.3e\n", aekf.asym_max)
    @printf("mineig_min_kf=%.3e\n", akf.mineig_min)
    @printf("mineig_min_ekf=%.3e\n", aekf.mineig_min)
end

function write_csv(path, kf, ekf)
    open(path, "w") do f
        @printf(f, "run,rmse_x_kf,rmse_phi_kf,J_kf,rmse_x_ekf,rmse_phi_ekf,J_ekf\n")
        for r in 1:MRUNS
            @printf(f, "%d,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",
                    r, kf[r][1], kf[r][2], kf[r][3], ekf[r][1], ekf[r][2], ekf[r][3])
        end
    end
end

function write_summary(path, K, P, iters, v1, v2, v3, akf, aekf, kf, ekf)
    open(path, "w") do f
        @printf(f, "{\n")
        @printf(f, "  \"checks\": {\"V1\": %.6e, \"V2\": %.6e, \"V3\": %.12f, \"riccati_iters\": %d},\n", v1, v2, v3, iters)
        @printf(f, "  \"K_baseline\": [%.15f, %.15f, %.15f, %.15f],\n", K[1], K[2], K[3], K[4])
        @printf(f, "  \"K_sum\": %.12f,\n", sum(K))
        @printf(f, "  \"P_sum\": %.12f,\n", sum(P))
        for (tag, a) in (("kf", akf), ("ekf", aekf))
            @printf(f, "  \"rmse_x_sum_%s\": %.12f,\n", tag, a.rmse_x_sum)
            @printf(f, "  \"rmse_x_mean_%s\": %.12f,\n", tag, a.rmse_x_mean)
            @printf(f, "  \"rmse_x_std_%s\": %.12f,\n", tag, a.rmse_x_std)
            @printf(f, "  \"rmse_phi_sum_%s\": %.12f,\n", tag, a.rmse_phi_sum)
            @printf(f, "  \"rmse_phi_mean_%s\": %.12f,\n", tag, a.rmse_phi_mean)
            @printf(f, "  \"rmse_phi_std_%s\": %.12f,\n", tag, a.rmse_phi_std)
            @printf(f, "  \"J_mean_%s\": %.12f,\n", tag, a.J_mean)
            @printf(f, "  \"asym_max_%s\": %.6e,\n", tag, a.asym_max)
            @printf(f, "  \"mineig_min_%s\": %.6e,\n", tag, a.mineig_min)
            @printf(f, "  \"trace_min_%s\": %.6e,\n", tag, a.trace_min)
        end
        write(f, "  \"per_run\": [\n")
        for r in 1:MRUNS
            @printf(f, "    {\"run\": %d, \"rmse_x_kf\": %.12e, \"rmse_phi_kf\": %.12e, \"J_kf\": %.12e, \"rmse_x_ekf\": %.12e, \"rmse_phi_ekf\": %.12e, \"J_ekf\": %.12e}%s\n",
                    r, kf[r][1], kf[r][2], kf[r][3], ekf[r][1], ekf[r][2], ekf[r][3], r < MRUNS ? "," : "")
        end
        @printf(f, "  ]\n}\n")
    end
end

function run()
    A, Ad, Bd, P, K, iters, v1, v2, v3, Wd = design()
    @printf("V1_linearization_max=%.3e\n", v1)
    @printf("V2_riccati_residual=%.3e\n", v2)
    @printf("V3_spectral_radius=%.12f\n", v3)
    @printf("riccati_iters=%d\n", iters)
    @printf("dare_tol_reached=%s\n", iters < NRIC ? "true" : "false")
    @printf("K_sum=%.12f P_sum=%.12f\n", sum(K), sum(P))
    noise = load_noise("results/noise")
    kf, ekf = run_ensemble(noise, Ad, Bd, K, Wd)
    akf, aekf = agg_est(kf), agg_est(ekf)
    print_checksums(akf, aekf)
    mkpath("results")
    write_csv(joinpath("results", "lqg_julia.csv"), kf, ekf)
    write_summary(joinpath("results", "summary_julia.json"), K, P, iters, v1, v2, v3, akf, aekf, kf, ekf)
    println("results/lqg_julia.csv and results/summary_julia.json written")
end

# Skip the normal run when this file is included by bench_parallel.jl.
if get(ENV, "LQG_BENCH", "") != "1"
    run()
end