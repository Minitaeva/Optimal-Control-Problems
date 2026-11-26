# LQR stabilization of relative orbital motion (Hill-Clohessy-Wiltshire), book exercise.
# Model (single source of truth: _work/ch04/SPEC.md section 3.2):
#   Chief: circular orbit r0 = 7000 km, mu = 3.986004418e14 m^3/s^2, n = sqrt(mu/r0^3).
#   LVLH relative state z = [x,y,z, dx,dy,dz] (m, m/s; x radial, y along-track,
#   z cross-track); thrust acceleration a, |a_i| <= 0.1 m/s^2 (simulation only):
#     x_dd = 3n^2*x + 2n*dy + a_x,  y_dd = -2n*dx + a_y,  z_dd = -n^2*z + a_z.
#   Q_cw = diag(1,1,1,100,100,100), R_cw = 1e4*I, T_s = 1.0 s (Taylor-2 ZOH design).
#   IC z0 = [50,-30,20, 0.05,-0.02,0.01]; T_sim = 2 orbital periods (T_orb = 2*pi/n).
# DARE by value iteration (N=20000, tol 1e-12 relative) as in sec 4.1.
using Printf
using LinearAlgebra

const MU = 3.986004418e14
const R0 = 7.0e6
const NORB = sqrt(MU / R0^3)
const TORB = 2.0*pi / NORB
const ASAT = 0.1
const QCW = diagm([1.0, 1.0, 1.0, 100.0, 100.0, 100.0])
const RCW = 1e4 * Matrix(1.0I, 3, 3)
const DTRIC, NRIC, TOLRIC = 1.0, 20000, 1e-12
const DTSIM = 1.0
const NSTEPS = Int(round(2.0*TORB / DTSIM))
const Z0 = [50.0, -30.0, 20.0, 0.05, -0.02, 0.01]

function cw_ab()
    n2 = NORB*NORB
    A = zeros(6, 6)
    A[1, 4] = 1.0; A[2, 5] = 1.0; A[3, 6] = 1.0
    A[4, 1] = 3.0*n2; A[4, 5] = 2.0*NORB
    A[5, 4] = -2.0*NORB
    A[6, 3] = -n2
    B = zeros(6, 3); B[4, 1] = 1.0; B[5, 2] = 1.0; B[6, 3] = 1.0
    A, B
end

# ZOH discretization by the 2nd-order Taylor truncation (fixed design formulas):
#   Ad = I + ts*A + ts^2/2*A^2, Bd = ts*B + ts^2/2*A*B,
#   Qd = ts*Q + ts^2/2*(A'Q + Q*A), Rd = ts*R.
function discretize(A, B, Q, R, ts)
    A2 = A*A
    Ad = Matrix(1.0I, size(A)...) + ts*A + 0.5*ts*ts*A2
    Bd = ts*B + 0.5*ts*ts*(A*B)
    Qd = ts*Q + 0.5*ts*ts*(A'*Q + Q*A)
    Rd = ts*R
    Ad, Bd, Qd, Rd
end

# Discrete DARE by value iteration from P=0; converges monotonically to the
# stabilizing solution provided (Ad,Bd) is stabilizable and (Ad, Qd^(1/2)) detectable;
# callers verify the tolerance, the DARE residual, and rho(Ad - Bd K). The discrete
# criterion J_d = sum T_s*(x'Qx + u'Ru) is a self-standing formulation (the exact
# continuous-criterion ZOH discretization adds a state-control cross term, neglected
# at T_s = 0.01 s / 1 s respectively).
function dare(Ad, Bd, Qd, Rd)
    P = zeros(size(Ad)); iters = 0
    for _ in 1:NRIC
        iters += 1
        S = Rd + Bd'*P*Bd
        K = S\(Bd'*P*Ad)
        Pn = Qd + Ad'*P*(Ad - Bd*K)
        err = norm(Pn - P)/max(norm(P), 1e-300)
        P = Pn
        err < TOLRIC && break
    end
    S = Rd + Bd'*P*Bd
    K = S\(Bd'*P*Ad)
    P, K, iters
end

riccati_residual(Ad, Bd, Qd, Rd, P, K) =
    norm(Qd + Ad'*P*Ad - P - Ad'*P*Bd*K)

function rhs_cw(z, u)
    n2 = NORB*NORB
    [z[4]; z[5]; z[6];
     3.0*n2*z[1] + 2.0*NORB*z[5] + u[1];
     -2.0*NORB*z[4] + u[2];
     -n2*z[3] + u[3]]
end

# One RK4 step of the (linear) CW plant with ZOH acceleration.
function rk4_cw(z, u, dt)
    k1 = rhs_cw(z, u)
    k2 = rhs_cw(z + 0.5*dt*k1, u)
    k3 = rhs_cw(z + 0.5*dt*k2, u)
    k4 = rhs_cw(z + dt*k3, u)
    z + dt*(k1 + 2.0*k2 + 2.0*k3 + k4)/6.0
end

# Closed-loop CW trajectory; a stored/costed pre-saturation, J = rectangle sum.
function rollout(K, z0)
    zs = Matrix{Float64}(undef, NSTEPS+1, 6)
    us = Matrix{Float64}(undef, NSTEPS+1, 3)
    z = copy(z0)
    zs[1, :] = z
    J = 0.0
    for k in 1:NSTEPS
        u_raw = -(K*z)
        J += DTSIM*((z'*QCW*z) + (u_raw'*RCW*u_raw))
        u = max.(-ASAT, min.(ASAT, u_raw))
        z = rk4_cw(z, u, DTSIM)
        zs[k+1, :] = z; us[k, :] = u_raw
    end
    us[NSTEPS+1, :] = -(K*z)
    zs, us, J
end

function write_traj(path, zs, us)
    open(path, "w") do f
        @printf(f, "time,x,y,z,dotx,doty,dotz,ax,ay,az\n")
        for k in 0:NSTEPS
            @printf(f, "%.12e,", k*DTSIM)
            for v in zs[k+1, :]; @printf(f, "%.12e,", v); end
            for j in 1:2; @printf(f, "%.12e,", us[k+1, j]); end
            @printf(f, "%.12e\n", us[k+1, 3])
        end
    end
end

function run()
    outdir = length(ARGS) >= 1 ? ARGS[1] : "results"
    isdir(outdir) || mkpath(outdir)

    @printf("n_orbital=%.12e T_orb=%.12f n_steps=%d\n", NORB, TORB, NSTEPS)

    # Design: ZOH discretization at T_s = 1 s, discrete DARE.
    A, B = cw_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, QCW, RCW, DTRIC)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = riccati_residual(Ad, Bd, Qd, Rd, P, K)
    v3 = maximum(abs.(eigvals(Ad - Bd*K)))
    @assert iters < NRIC "DARE tolerance not reached within N iterations"
    @assert v3 < 1.0 "closed loop unstable: rho(Ad - Bd K) >= 1"
    @printf("dare_tol_reached=%d\n", iters < NRIC ? 1 : 0)
    @printf("V2_riccati_residual=%.3e\n", v2)
    @printf("V3_spectral_radius=%.12f\n", v3)
    @printf("riccati_iters=%d\n", iters)

    zs, us, J = rollout(K, Z0)
    @printf("K_sum=%.12f P_sum=%.12f J_cost=%.12f\n", sum(K), sum(P), J)
    @printf("z_final=[%.12f,%.12f,%.12f,%.12f,%.12f,%.12f]\n",
            zs[end, 1], zs[end, 2], zs[end, 3], zs[end, 4], zs[end, 5], zs[end, 6])
    @printf("a_max_abs=%.12f\n", maximum(abs.(us)))

    write_traj(joinpath(outdir, "traj_cw_julia.csv"), zs, us)
end
run()