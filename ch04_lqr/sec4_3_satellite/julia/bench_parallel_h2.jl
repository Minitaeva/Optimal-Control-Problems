# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
# grid 1..24). Protocol otherwise identical to the host-1 benchmark.
# Parallel speedup benchmark for the Part A ensemble (sec 4.3): 16 closed-loop slews
# = 4 initial angles (0.1,0.2,0.3,0.4 rad) x 4 axes ((1,0,0),(0,1,0),(0,0,1),(1,1,1)/sqrt(3)).
# Thread count is fixed at Julia startup, so the script measures ONE row per run:
#   workers = Threads.nthreads() (@threads; the unconditional sequential workers=1 row
#   of the host-1 script is dropped),
# and merges it into results/speedup_43_julia_h2.csv (dedup by worker count, keeping the
# latest measurement). Run it once with JULIA_NUM_THREADS=1 to store the workers=1
# baseline required by the speedup column, then with the rest of the host-2 grid:
#   JULIA_NUM_THREADS=1 julia bench_parallel_h2.jl <outdir>
#   JULIA_NUM_THREADS=2 julia bench_parallel_h2.jl <outdir>
#   JULIA_NUM_THREADS=4 julia bench_parallel_h2.jl <outdir>
#   JULIA_NUM_THREADS=8 julia bench_parallel_h2.jl <outdir>
#   ... up to JULIA_NUM_THREADS=24 julia bench_parallel_h2.jl <outdir>
# The ensemble checksum (sum of the 16 maneuver costs) is asserted identical across
# worker counts via the side file results/.speedup_43_julia_h2_checksums.txt.
using Printf
using LinearAlgebra
using Base.Threads

const JD = (200.0, 150.0, 100.0)
const USAT = 2.0
const QATT = diagm([10.0, 10.0, 10.0, 1.0, 1.0, 1.0])
const RATT = Matrix(1.0I, 3, 3)
const DTRIC, NRIC, TOLRIC = 0.01, 20000, 1e-12
const DTSIM = 0.01
const NSTEPS = Int(round(40.0 / DTSIM))
const THETAS = (0.1, 0.2, 0.3, 0.4)
const AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
              (1.0 / sqrt(3.0), 1.0 / sqrt(3.0), 1.0 / sqrt(3.0)))
const REPS = 3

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

function discretize(A, B, Q, R, ts)
    A2 = A*A
    Ad = Matrix(1.0I, size(A)...) + ts*A + 0.5*ts*ts*A2
    Bd = ts*B + 0.5*ts*ts*(A*B)
    Qd = ts*Q + 0.5*ts*ts*(A'*Q + Q*A)
    Rd = ts*R
    Ad, Bd, Qd, Rd
end

function dare(Ad, Bd, Qd, Rd)
    P = zeros(size(Ad))
    for _ in 1:NRIC
        S = Rd + Bd'*P*Bd
        K = S\(Bd'*P*Ad)
        Pn = Qd + Ad'*P*(Ad - Bd*K)
        err = norm(Pn - P)/max(norm(P), 1e-300)
        P = Pn
        err < TOLRIC && break
    end
    S = Rd + Bd'*P*Bd
    S\(Bd'*P*Ad)
end

function rhs_att(q, w, u)
    qd = 0.5*qmul(q, [0.0, w[1], w[2], w[3]])
    jw = (JD[1]*w[1], JD[2]*w[2], JD[3]*w[3])
    wd = [(u[1]-(w[2]*jw[3]-w[3]*jw[2]))/JD[1];
          (u[2]-(w[3]*jw[1]-w[1]*jw[3]))/JD[2];
          (u[3]-(w[1]*jw[2]-w[2]*jw[1]))/JD[3]]
    qd, wd
end

function rk4_att(q, w, u, dt)
    q1, w1 = rhs_att(q, w, u)
    q2, w2 = rhs_att(q + 0.5*dt*q1, w + 0.5*dt*w1, u)
    q3, w3 = rhs_att(q + 0.5*dt*q2, w + 0.5*dt*w2, u)
    q4, w4 = rhs_att(q + dt*q3, w + dt*w3, u)
    qn = q + dt*(q1 + 2.0*q2 + 2.0*q3 + q4)/6.0
    wn = w + dt*(w1 + 2.0*w2 + 2.0*w3 + w4)/6.0
    qn / sqrt(qn[1]^2 + qn[2]^2 + qn[3]^2 + qn[4]^2), wn
end

design_state(q, w) = [2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[2]; 2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[3];
                      2.0*(q[1] >= 0.0 ? 1.0 : -1.0)*q[4]; w[1]; w[2]; w[3]]

function rollout(K, q0)
    q = copy(q0); w = zeros(3); J = 0.0
    for _ in 1:NSTEPS
        X = design_state(q, w)
        u_raw = -(K*X)
        J += DTSIM*((X'*QATT*X) + (u_raw'*RATT*u_raw))
        u = max.(-USAT, min.(USAT, u_raw))
        q, w = rk4_att(q, w, u, DTSIM)
    end
    J
end

# One full ensemble pass; tasks = 16 (theta, axis) pairs; mode :seq or :par.
function ensemble(K, q0s, mode)
    js = Vector{Float64}(undef, length(q0s))
    if mode == :seq
        for i in eachindex(q0s)
            js[i] = rollout(K, q0s[i])
        end
    else
        @threads for i in eachindex(q0s)
            js[i] = rollout(K, q0s[i])
        end
    end
    js
end

function measure(K, q0s, mode)
    times = Float64[]
    s = 0.0
    for _ in 1:REPS
        t = @elapsed js = ensemble(K, q0s, mode)
        s = sum(js)
        push!(times, t)
    end
    sort!(times), s
end

function run()
    outdir = length(ARGS) >= 1 ? ARGS[1] : "results"
    isdir(outdir) || mkpath(outdir)

    # Design gain (same code path as satellite_attitude.jl).
    A, B = design_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, QATT, RATT, DTRIC)
    K = dare(Ad, Bd, Qd, Rd)

    # Warm up (compile) before measuring.
    q0s = [[cos(0.5*th); ax[1]*sin(0.5*th); ax[2]*sin(0.5*th); ax[3]*sin(0.5*th)]
           for th in THETAS for ax in AXES]
    ensemble(K, q0s, :seq); ensemble(K, q0s, :par)

    nt = nthreads()
    par, par_sum = measure(K, q0s, nt == 1 ? :seq : :par)   # one row per run: workers = nt
    @printf("workers=%d median_seconds=%.6f checksum=%.12f\n", nt, par[2], par_sum)

    # Merge the row into the speedup CSV; speedup relative to the workers=1 median.
    csv = joinpath(outdir, "speedup_43_julia_h2.csv")
    chk = joinpath(outdir, ".speedup_43_julia_h2_checksums.txt")
    rows = Dict{Int,Vector{Float64}}()   # workers -> [s1,s2,s3]
    if isfile(chk)
        for line in eachline(chk)
            p = split(line, " ")
            isempty(p[1]) && continue
            w = parse(Int, p[1]); c = parse(Float64, p[2])
            abs(c - par_sum) < 1e-9 * max(1.0, abs(par_sum)) ||
                error("checksum mismatch across runs at workers=$w: $c vs $par_sum")
            rows[w] = [parse(Float64, x) for x in p[3:5]]
        end
    end
    rows[nt] = par
    haskey(rows, 1) ||
        error("no workers=1 baseline in $chk; run JULIA_NUM_THREADS=1 first")
    open(chk, "w") do f
        for w in sort(collect(keys(rows)))
            r = rows[w]
            @printf(f, "%d %.12f %.6f %.6f %.6f\n", w, par_sum, r...)
        end
    end
    base = rows[1][2]
    open(csv, "w") do f
        @printf(f, "workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for w in (1, 2, 4, 8, 12, 16, 20, 24)
            haskey(rows, w) || continue
            r = rows[w]
            med = sort(r)[2]
            @printf(f, "%d,%.6f,%.6f,%.6f,%.6f,%.6f\n", w, med, base/med, r...)
        end
    end
    @printf("ens_J_sum=%.12f\n", par_sum)
    println("wrote $csv")
end
run()
