# Section 4.3 — Satellite: attitude LQR (main) + Clohessy–Wiltshire orbit stabilization (exercise)

The design uses discrete-time LQR at the
control period `T_s` with zero-order hold; ZOH discretization by the 2nd-order Taylor
truncation (`A_d = I + T_s A + T_s²/2 A²`, `B_d = T_s B + T_s²/2 AB`, `Q_d = T_s Q + T_s²/2 (AᵀQ + QA)`,
`R_d = T_s R`). Discrete DARE by value iteration from `P = 0` (N = 20000, stop at
`‖P⁺−P‖_F < 1e-12 ‖P‖_F`). The discrete criterion `J_d = Σ T_s (xᵀQx + uᵀRu)` is a
self-standing formulation; the exact continuous-criterion ZOH discretization would add a
state–control cross term (negligible at these `T_s`, stated explicitly in the book).
Feedback sign: `u = −K x`. Closed-loop stability is verified on the nonlinear plant
(RK4, ZOH control), and `ρ(A_d − B_d K) < 1` is printed (V3) together with the DARE
residual (V2) and an explicit "tolerance reached within N" flag, per parameter set.

## Part A — attitude control (rest-to-rest slew)

Rigid body in principal axes, `J = diag(200, 150, 100)` kg·m², reaction wheels `u ∈ ℝ³`
clipped to ±2 N·m in simulation only (design ignores saturation):

    J·ω̇ = u − ω × (J ω)                     (Euler dynamics, body frame)
    q̇  = ½ q ⊗ [0; ω]                       (quaternion, scalar-first, body→inertial)

Design state `X = [2 qv; ω]`, linearization at identity attitude: `A = [[0, I],[0, 0]]`,
`B = [[0],[J⁻¹]]` (A² = 0, so the Taylor-2 ZOH discretization is EXACT);
`Q_att = diag(10,10,10,1,1,1)`, `R_att = I₃`, `T_s = 0.01 s`.
Feedback on the nonlinear quaternion plant: `u = −K [2·sign(q0)·qv; ω]` (the sign unwrap
keeps the error quaternion in the nearest hemisphere). Maneuver: slew from a rotation by
`θ0 = 0.3 rad` about `a = (1,1,1)/√3` to identity, `dt = 0.01 s`, `T = 40 s` (4001 points).
The quaternion is normalized after every full RK4 step, in the same order of operations
on all platforms.

## Part B — CW orbit stabilization (book exercise)

Circular chief orbit `r0 = 7000 km`, `μ = 3.986004418e14 m³/s²`, `n = √(μ/r0³) =
1.078007612873e-03 rad/s`, `T_orb = 2π/n = 5828.52 s`.
LVLH relative state `z = [x,y,z, ẋ,ẏ,ż]` (m, m/s; x radial, y along-track, z cross-track):

    ẍ = 3n²x + 2nẏ + a_x,   ÿ = −2nẋ + a_y,   z̈ = −n²z + a_z

`A_cw`, `B_cw = [[0₃],[I₃]]`; `Q_cw = diag(1,1,1,100,100,100)`, `R_cw = 1e4·I₃`,
`T_s = 1 s`. IC `z0 = [50, −30, 20, 0.05, −0.02, 0.01]`; `dt = 1 s`, `T_sim = 2 orbital
periods` = 11657 steps. Thrust clipped to |a_i| ≤ 0.1 m/s² in simulation only.

## How to run

    # Python (3.14, NumPy; -I isolates from the environment)
    cd Repository/ch04_lqr/sec4_3_satellite/python
    python -I satellite_attitude.py --output ../results          # add --bench for the speedup benchmark
    python -I satellite_cw.py        --output ../results

    # Julia (1.13.3, stdlib only; same file runs as an Engee .ngscript notebook)
    cd Repository/ch04_lqr/sec4_3_satellite/julia
    julia satellite_attitude.jl ../results
    julia satellite_cw.jl        ../results
    # parallel benchmark (thread count is fixed at startup; run 4 times, one per count):
    JULIA_NUM_THREADS=1 julia bench_parallel.jl ../results
    JULIA_NUM_THREADS=2 julia bench_parallel.jl ../results
    JULIA_NUM_THREADS=4 julia bench_parallel.jl ../results
    JULIA_NUM_THREADS=8 julia bench_parallel.jl ../results

    # C# (net9.0, no NuGet; own matrix code; both parts + bench in one program)
    cd Repository/ch04_lqr/sec4_3_satellite/csharp
    dotnet run -- att   ../results
    dotnet run -- cw    ../results
    dotnet run -- bench ../results

Each program prints `key=value` checksum lines (reproducible: two consecutive runs give
byte-identical stdout except the timing value), writes its trajectory CSV to `results/`,
and the Python scripts maintain `results/summary.json` (both parts).

## Checksums across platforms (this machine, 2026-11-10)

| checksum | meaning | Python | Julia | C# |
|---|---|---|---|---|
| att `K_sum` | Σ of 18 gain entries | 100.994386279506 | 100.994386279506 | 100.994386279506 |
| att `P_sum` | Σ_ij P | 17390.945419712694 | 17390.945419712691 | 17390.945419712683 |
| att `J_cost` | ∫(XᵀQX + uᵀRu)dt, rectangle, u pre-saturation | 8.651617146903 | 8.651617146903 | 8.651617146903 |
| att `q_final` | q(40 s) | [0.999992812968, −0.003148825059, −0.002080412369, −0.000361658280] | same | same |
| att `u_max_abs` | max pre-saturation torque | 0.545185753773 | 0.545185753773 | 0.545185753773 |
| att `ens_J_sum` | Σ J over the 16-maneuver ensemble | 115.242171732650 | 115.242171732650 | 115.242171732650 |
| att `V1` | max |2·acos(\|q0\|) − ‖2qv‖| over trajectory | 1.124e-03 | 1.124e-03 | 1.124e-03 |
| att `V2` | DARE residual ‖·‖_F | 8.881e-09 | 8.881e-09 | 8.881e-09 |
| att `V3` | ρ(A_d − B_d K) | 0.999110904411 | 0.999110904411 | 0.999110904411 |
| att `riccati_iters` | DARE iterations to tol | 12492 | 12492 | 12492 |
| cw `K_sum` | Σ of 36 gain entries | 0.518196265533 | 0.518196265533 | 0.518196265533 |
| cw `P_sum` | Σ_ij P | 6010.920889030021 | 6010.920889030021 | 6010.920889030020 |
| cw `J_cost` | ∫(zᵀQz + aᵀRa)dt, rectangle, a pre-saturation | 100660.988911581677 | 100660.988911581677 | 100660.988911581677 |
| cw `z_final` | z(T_sim) | ~0 (all \|·\| < 1e-12) | same | same |
| cw `a_max_abs` | max pre-saturation thrust | 0.470275082410 | 0.470275082410 | 0.470275082410 |
| cw `V2` | DARE residual ‖·‖_F | 2.574e-09 | 2.574e-09 | 2.574e-09 |
| cw `V3` | ρ(A_d − B_d K) | 0.917643794502 | 0.917643794502 | 0.917643794502 |
| cw `riccati_iters` | DARE iterations to tol | 158 | 158 | 158 |

Worst relative checksum deviation across platforms: **6.3e-16** (cw `P_sum`, last-digit
rounding of the DARE fixed point) — required ≤ 1e-9.

### Trajectory agreement (`results/traj_<part>_<platform>.csv`, max column-wise |Δ| vs Python)

| part | Julia | C# |
|---|---|---|
| attitude (q, w, u columns) | ≤ 1.0e-13 | ≤ 1.0e-13 |
| cw (z, a columns) | ≤ 1.0e-18 | ≤ 1.0e-14 |

Required ≤ 1e-8. Deviations are at the 12th significant digit of the CSV
format, i.e. they are CSV rounding, not dynamics differences.

## Parallel artifact (Part A ensemble, `results/speedup_43_<platform>.csv`)

Unit of work: the ensemble of 16 closed-loop slews = 4 initial angles
{0.1, 0.2, 0.3, 0.4} rad × 4 axes {(1,0,0), (0,1,0), (0,0,1), (1,1,1)/√3}, same gain K.
Median of 3 repetitions; workers {1, 2, 4, 8}; the ensemble checksum `ens_J_sum` is
asserted identical across worker counts by each program (Julia asserts across separate
runs via `results/.speedup_43_julia_checksums.txt`). Measured (Intel Pentium 6405U,
2 cores / 4 threads, 8 GB RAM — see `results/environment.json`):

| workers | Python s (speedup) | Julia s (speedup) | C# s (speedup) |
|---|---|---|---|
| 1 | 21.28 (1.00) | 0.748 (1.00) | 0.518 (1.00) |
| 2 | 8.24 (2.58) | 0.474 (1.58) | 0.835 (0.62) |
| 4 | 11.99 (1.78) | 0.244 (3.07) | 0.678 (0.76) |
| 8 | 12.11 (1.76) | 0.230 (3.26) | 0.392 (1.32) |

Reading of the numbers: only Julia (threads, no per-task IPC) scales on this 2-core/4-thread
laptop; Python uses `multiprocessing` (process spawn + pickle overhead dominates at
w ≥ 4), C# uses `Parallel.For` whose measured medians at w = 2 and 4 are worse than
sequential on this machine (scheduler/JIT effects on a heavily oversubscribed CPU).
All values are raw medians, not smoothed; each benchmark is cheap (~0.2–21 s per rep).

## Closed-loop behavior (what the numbers show)

- Attitude slew: the 0.3 rad slew converges smoothly, ρ(A_cl) ≈ 0.99911 (time constant
  ≈ 11 s); after 40 s the residual attitude error is ≈ 3 mrad and ω ≈ 5e-4 rad/s, still
  decaying. The nominal slew never reaches the ±2 N·m limit (max 0.545 N·m); larger
  ensemble slews behave identically after rescaling. The error quaternion slightly
  overshoots (q1 crosses zero, final sign flip) — visible as the small negative q_final
  components; V1 = 1.1e-3 rad quantifies the small-angle gap of the design model
  (2·acos(|q0|) vs ‖2qv‖) over the trajectory.
- CW: the relative state decays from [50, −30, 20] m to below 1e-12 m within the 2
  orbital periods (V3 = 0.9176, ρ per step ⇒ decay by e^{-0.086·11657} — the transient
  is effectively dead long before T_sim). Pre-saturation thrust peaks at 0.47 m/s², so
  the ±0.1 m/s² limiter is active only in the first seconds of the transient; the
  printed `a_max_abs` and the cost both use the pre-saturation command.

## Files

    python/satellite_attitude.py   python/satellite_cw.py   python/plot_data_notes.md
    julia/satellite_attitude.jl    julia/satellite_cw.jl    julia/bench_parallel.jl
    csharp/Program.cs + SatelliteLqr.csproj   (att | cw | bench)
    engee/satellite_attitude.ngscript, engee/satellite_cw.ngscript
    results/{summary.json, environment.json, traj_attitude_{python,julia,csharp}.csv,
             traj_cw_{python,julia,csharp}.csv, speedup_43_{python,julia,csharp}.csv}

The `.ngscript` notebooks embed the corresponding `.jl` file verbatim. Russian mirrors live in
`Репозиторий/ch04_lqr/sec4_3_satellite/` with comments/docstrings translated, code identical.

## Caveats

1. `u_max_abs` / `a_max_abs` and the cost integrals use the PRE-saturation command
  ; in Part B the ±0.1 m/s² limiter is active early in the
   transient, so the applied acceleration differs from the recorded one there.
2. V1 for Part A is not a Jacobian check (the design model is linear): per the section
   assignment it is the quaternion angle consistency check described above; its value
   (~1e-3 rad) is the actual size of the small-angle approximation, not an error.
3. Part B's "plant" is the same linear CW model used for design — there is no model
   mismatch by construction; the exercise illustrates the discrete LQR pipeline, not
   robustness. J₂ perturbations, drag, and chief eccentricity are out of scope.
4. The discrete criterion is self-standing: the exact continuous-criterion
   ZOH discretization would add an x–u cross term of relative size O(T_s‖A‖) — ~0.2%
   for the attitude model, negligible for CW (n·T_s ≈ 1.1e-3).
5. C# has no NuGet: eigenvalues are computed by an own real-Hessenberg + complex
   shifted-QR implementation (backward stable). The closed-loop spectrum is tightly
   clustered (three conjugate pairs within 4e-4 in modulus), which makes
   characteristic-polynomial root finding unusable — that is why the QR route was taken.
   Agreement with LAPACK (NumPy/Julia) is at 1e-12 for ρ.
6. Machine: 2 cores / 4 threads, so worker counts 4 and 8 oversubscribe the CPU; the
   speedup table records this.
