# LQR attitude control of a rigid satellite: rest-to-rest slew, closed-loop RK4.
# Model (single source of truth: _work/ch04/SPEC.md section 3.1):
#   J = diag(200,150,100) kg m^2, J*w_dot = u - w x (J w), q_dot = 0.5*q (x) [0;w]
#   (scalar-first, body->inertial); design state X = [2*qv; w] with
#   A = [[0,I],[0,0]], B = [[0],[J^-1]], Q = diag(10,10,10,1,1,1), R = I, T_s = 0.01 s
#   (A^2 = 0 => Taylor-2 ZOH exact). DARE by value iteration (N=20000, tol 1e-12 rel).
# Feedback on the nonlinear plant: u = -K*[2*sign(q0)*qv; w], clipped to +-2 N m.
# Maneuver: slew from 0.3 rad about (1,1,1)/sqrt(3) to identity, dt = 0.01, T = 40 s.
using Printf
using LinearAlgebra

const JD = (200.0, 150.0, 100.0)
const USAT = 2.0
const QATT = diagm([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
const RATT = Matrix(1.0I, 3, 3)
const DTRIC, NRIC, TOLRIC = 0.01, 20000, 1e-12
const DTSIM = 0.01
const NSTEPS = Int(round(40.0 / DTSIM))
const THETA0 = 0.3
const AXIS0 = (1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0))
const THETAS = (0.1, 0.2, 0.3, 0.4)
const AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
              (1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0)))

function qmul(a, b)
    [a[1]*b[1]-a[2]*b[2]-a[3]*b[3]-a[4]*b[4];
     a[1]*b[2]+a[2]*b[1]+a[3]*b[4]-a[4]*b[3];
     a[1]*b[3]-a[2]*b[4]+a[3]*b[1]+a[4]*b[2];
     a[1]*b[4]+a[2]*b[3]-a[3]*b[2]+a[4]*b[1]]
end

function design_ab()
    A = zeros(6, 6); A[1:3, 4:6] = Matrix(1.0I, 3, 3)
    B = zeros(6, 3); B[4, 1] = 1.0/JD[1]; B[5, 2] = 1.0/JD[2]; B[6, 3] = 1.0/JD[3]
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

function rhs_att(q, w, u)
    qd = 0.5*qmul(q, [0.0, w[1], w[2], w[3]])
    jw = (JD[1]*w[1], JD[2]*w[2], JD[3]*w[3])
    wd = [(u[1]-(w[2]*jw[3]-w[3]*jw[2]))/JD[1];
          (u[2]-(w[3]*jw[1]-w[1]*jw[3]))/JD[2];
          (u[3]-(w[1]*jw[2]-w[2]*jw[1]))/JD[3]]
    qd, wd
end

# One RK4 step with ZOH control; quaternion normalized AFTER the full step
# (fixed order of operations on all platforms).
function rk4_att(q, w, u, dt)
    q1, w1 = rhs_att(q, w, u)
    q2, w2 = rhs_att(q + 0.5*dt*q1, w + 0.5*dt*w1, u)
    q3, w3 = rhs_att(q + 0.5*dt*q2, w + 0.5*dt*w2, u)
    q4, w4 = rhs_att(q + dt*q3, w + dt*w3, u)
    qn = q + dt*(q1 + 2.0*q2 + 2.0*q3 + q4)/6.0
    wn = w + dt*(w1 + 2.0*w2 + 2.0*w3 + w4)/6.0
    qn = qn / sqrt(qn[1]^2 + qn[2]^2 + qn[3]^2 + qn[4]^2)
    qn, wn
end

# X = [2*sign(q0)*qv; w]: error attitude kept in the nearest hemisphere.
design_state(q, w) = [2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[2]; 2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[3];
                      2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[4]; w[1]; w[2]; w[3]]

# Closed-loop slew; u stored/costed pre-saturation, J = running-cost rectangle sum.
function rollout(K, q0, w0)
    qs = Matrix{Float64}(undef, NSTEPS+1, 4)
    ws = Matrix{Float64}(undef, NSTEPS+1, 3)
    us = Matrix{Float64}(undef, NSTEPS+1, 3)
    q = copy(q0); w = copy(w0)
    qs[1, :] = q; ws[1, :] = w
    J = 0.0
    for k in 1:NSTEPS
        X = design_state(q, w)
        u_raw = -(K*X)
        J += DTSIM*((X'*QATT*X) + (u_raw'*RATT*u_raw))
        u = max.(-USAT, min.(USAT, u_raw))
        q, w = rk4_att(q, w, u, DTSIM)
        qs[k+1, :] = q; ws[k+1, :] = w; us[k, :] = u_raw
    end
    us[NSTEPS+1, :] = -(K*design_state(q, w))
    qs, ws, us, J
end

# V1 consistency check: max |2*acos(|q0|) - ||2*qv||| over the trajectory.
function v1_quat_angle(qs)
    m = 0.0
    for i in 1:size(qs, 1)
        q = qs[i, :]
        c = min(1.0, abs(q[1]))
        m = max(m, abs(2.0*acos(c) - 2.0*sqrt(q[2]^2 + q[3]^2 + q[4]^2)))
    end
    m
end

function write_traj(path, qs, ws, us)
    open(path, "w") do f
        @printf(f, "time,q0,q1,q2,q3,w1,w2,w3,u1,u2,u3\n")
        for k in 0:NSTEPS
            @printf(f, "%.12e,", k*DTSIM)
            for v in qs[k+1, :]; @printf(f, "%.12e,", v); end
            for v in ws[k+1, :]; @printf(f, "%.12e,", v); end
            for j in 1:2; @printf(f, "%.12e,", us[k+1, j]); end
            @printf(f, "%.12e\n", us[k+1, 3])
        end
    end
end

function run()
    outdir = length(ARGS) >= 1 ? ARGS[1] : "results"
    isdir(outdir) || mkpath(outdir)

    # Design: linear model, ZOH discretization, discrete DARE.
    A, B = design_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, QATT, RATT, DTRIC)
    P, K, iters = dare(Ad, Bd, Qd, Rd)
    v2 = riccati_residual(Ad, Bd, Qd, Rd, P, K)
    v3 = maximum(abs.(eigvals(Ad - Bd*K)))
    @assert iters < NRIC "DARE tolerance not reached within N iterations"
    @assert v3 < 1.0 "closed loop unstable: rho(Ad - Bd K) >= 1"
    @printf("dare_tol_reached=%d\n", iters < NRIC ? 1 : 0)
    @printf("V2_riccati_residual=%.3e\n", v2)
    @printf("V3_spectral_radius=%.12f\n", v3)
    @printf("riccati_iters=%d\n", iters)

    # Nominal rest-to-rest slew, 0.3 rad about (1,1,1)/sqrt(3).
    q0 = [cos(0.5*THETA0); AXIS0[1]*sin(0.5*THETA0);
          AXIS0[2]*sin(0.5*THETA0); AXIS0[3]*sin(0.5*THETA0)]
    qs, ws, us, J = rollout(K, q0, zeros(3))
    v1 = v1_quat_angle(qs)
    @printf("V1_quat_angle_max=%.3e\n", v1)
    @printf("K_sum=%.12f P_sum=%.12f J_cost=%.12f\n", sum(K), sum(P), J)
    @printf("q_final=[%.12f,%.12f,%.12f,%.12f]\n", qs[end, 1], qs[end, 2], qs[end, 3], qs[end, 4])
    @printf("w_final=[%.12f,%.12f,%.12f]\n", ws[end, 1], ws[end, 2], ws[end, 3])
    @printf("u_max_abs=%.12f\n", maximum(abs.(us)))

    write_traj(joinpath(outdir, "traj_attitude_julia.csv"), qs, ws, us)

    # Parallel artifact batch: ensemble of 16 slews (4 angles x 4 axes).
    ens = 0.0
    for th in THETAS, ax in AXES
        q0e = [cos(0.5*th); ax[1]*sin(0.5*th); ax[2]*sin(0.5*th); ax[3]*sin(0.5*th)]
        _, _, _, Je = rollout(K, q0e, zeros(3))
        ens += Je
    end
    @printf("ens_J_sum=%.12f\n", ens)
end
run()