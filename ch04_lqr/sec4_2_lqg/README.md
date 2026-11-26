# Section 4.2 — LQG: Kalman filter, EKF, stochastic closed loop

Cart–pendulum stabilization under a force disturbance and noisy measurements, on three
platforms (Python/NumPy, Julia/stdlib, C#/no-NuGet) with one shared noise protocol.

## 1. Problem statement

Plant: the cart–pendulum of §1.1 (M = 1.0 kg, m = 0.1 kg, l = 0.5 m, g = 9.81 m/s²,
state x = [x, ẋ, φ, φ̇]ᵀ, φ from the upright), with a force disturbance d(t) entering the
cart exactly like the control:

    ẍ   = (u + d + m·l·φ̇²·sinφ − m·g·sinφ·cosφ) / (M + m·sin²φ)
    φ̈  = (−cosφ·(u + d + m·l·φ̇²·sinφ) + (M+m)·g·sinφ) / (l·(M + m·sin²φ))

Control: u = −K·x̂ with the **baseline discrete LQR gain from sec4_1**, recomputed by the
same design path (identical code on all platforms):

    A, B   — analytic linearization at the upright (A[1,2] = −0.981, A[3,2] = 21.582)
    ZOH Taylor-2 discretization at T_s = 0.01 s:
        A_d = I + T_s·A + T_s²/2·A²,  B_d = T_s·B + T_s²/2·A·B,
        Q_d = T_s·Q + T_s²/2·(AᵀQ + Q·A),  R_d = T_s·R
    Q = diag(1, 0.1, 10, 0.1), R = 1; discrete DARE by value iteration from P = 0
    (converges monotonically to the stabilizing solution provided (A_d,B_d) is
    stabilizable and (A_d, Q_d^{1/2}) detectable; for every solve we verify the
    tolerance (riccati_iters = 1766 < 20000), the Riccati residual (V2) and
    ρ(A_d − B_d·K) < 1 (V3)).

    K_baseline = [−0.947614559418249, −1.872192876057233, −28.469168455865823, −6.177259135814544]

Measurements: y = [x, φ]ᵀ + v. Cost reported per run: the **self-standing discrete
criterion** J_d = Σ_k T_s·(xᵀQx + uᵀRu) (rectangle sum along the TRUE trajectory,
u = pre-saturation −K·x̂). Exact ZOH discretization of the continuous criterion would add
an x–u cross term; it is neglected at T_s = 0.01 s (noted in the code comments).

## 2. Estimators (period T_s = dt = 0.01 s)

Both start from x̂₀ = 0, P₀ = I₄ and are fed the APPLIED (post-saturation ±10 N) control;
the disturbance d is unknown to the estimator.

**KF (linear).** Predict  x̂⁻ = A_d x̂ + B_d u;  P⁻ = A_d P A_dᵀ + W_d with the disturbance
input matrix G = B (d enters like the control), G_d = T_s·G + T_s²/2·A·G and
W_d = σ_d²·T_s·(G_d G_dᵀ). Update: standard Kalman update with
C = [[1,0,0,0],[0,0,1,0]], R_kf = diag(σ_x², σ_φ²) (analytic 2×2 inverse of
S = C P⁻ Cᵀ + R_kf on all platforms).

**EKF.** State prediction through the nonlinear right-hand side by RK4 (ZOH control,
dt = 0.01); Jacobian F = ∂f/∂x by central differences (h = 1e-6) **at the predicted
state**; discrete transition F_d = I + T_s·F + T_s²/2·F·F (same Taylor-2 convention);
P⁻ = F_d P F_dᵀ + W_d; update identical to the KF.

Noise levels: σ_d = 0.5 N, σ_x = σ_φ = 0.01.

## 3. Shared noise protocol (no run-time randomness)

`python/gen_noise.py` generates `results/noise/run{01..32}_dist.csv` (header `d`) and
`run{01..32}_meas.csv` (header `x_noise,phi_noise`), 1000 samples each, with
`numpy.random.default_rng(seed=20260704)`, drawn **per run in the fixed order: dist
array, then x-noise array, then φ-noise array**. Julia and C# parse the same files
(`%.17e` round-trips doubles exactly); no platform draws random numbers at run time.

Monte-Carlo ensemble: 32 runs, T = 10 s, dt = 0.01 s, true x₀ = [0, 0, 0.2, 0]ᵀ.
Metrics per run: rmse_x, rmse_phi (post-update estimation error over t ≥ 1 s), J_d;
V4 covariance checks (max|P−Pᵀ| and min eigenvalue of P at t = 1, 5, 10 s).

## 4. Run commands

From the section root (`Repository/ch04_lqr/sec4_2_lqg/`); the noise lives in
`results/noise/` relative to the working directory (the Engee notebook expects the same
relative layout):

    python -I python/gen_noise.py --output ../results      # ONCE
    python -I python/lqg_cartpole.py --output results [--workers {1,2,4,8}] [--bench]
    python -I python/verify.py --results results           # cross-platform check
    julia julia/lqg_cartpole.jl                            # JULIA_NUM_THREADS=W for parallel
    julia julia/bench_parallel.jl                          # speedup CSV (spawns -t W children)
    dotnet run --project csharp [-v q] [-- 4]              # argv[1] = workers
    dotnet run --project csharp -v q -- bench [maxWorkers] # speedup CSV

Outputs: `results/{summary.json, summary_julia.json, summary_csharp.json,
lqg_python.csv, lqg_julia.csv, lqg_csharp.csv, speedup_42_python.csv,
speedup_42_julia.csv, speedup_42_csharp.csv, noise/}`. Per-run CSV columns:
`run,rmse_x_kf,rmse_phi_kf,J_kf,rmse_x_ekf,rmse_phi_ekf,J_ekf`.
The parallel unit is one full 32-run ensemble; workers {1,2,4,8}; median of 3 reps;
aggregate checksums asserted identical across worker counts (bitwise — every run is
deterministic and independent).

## 5. Cross-platform checksums

Design and ensemble checksums (printed as `key=value`, stored in the three summary
JSONs). Agreement limits: checksums ≤ 1e−9 relative, per-run metrics ≤ 1e−8 absolute
(SEC 6); every program was run twice with byte-identical stdout.

| checksum          | Python            | Julia             | C#                |
|-------------------|-------------------|-------------------|-------------------|
| K_sum             | −37.466235027156  | −37.466235027156  | −37.466235027156  |
| P_sum             | 190.123758764358  | 190.123758764358  | 190.123758764359  |
| V1 (max ‖ΔA‖)     | 5.752e−12         | 5.752e−12         | 5.752e−12         |
| V2 (Riccati res.) | 9.609e−11         | 9.608e−11         | 9.608e−11         |
| V3 ρ(A_d−B_dK)    | 0.993254638932    | 0.993254638932    | (eigenvalues in Py/Julia only) |
| rmse_x_sum_kf     | 0.251074213092    | 0.251074213092    | 0.251074213092    |
| rmse_phi_sum_kf   | 0.160557248270    | 0.160557248270    | 0.160557248270    |
| J_mean_kf         | 6.334594885259    | 6.334594885259    | 6.334594885259    |
| rmse_x_sum_ekf    | 0.251120159776    | 0.251120159775    | 0.251120159776    |
| rmse_phi_sum_ekf  | 0.160399068645    | 0.160399068645    | 0.160399068645    |
| J_mean_ekf        | 6.330343354909    | 6.330343354909    | 6.330343354911    |
| asym_max_kf       | 2.546e−17         | 2.546e−17         | 2.546e−17         |
| asym_max_ekf      | 2.381e−17         | 2.381e−17         | 2.381e−17         |
| mineig_min_kf     | 1.164e−07         | 1.164e−07         | (trace proxy)     |
| mineig_min_ekf    | 1.161e−07         | 1.161e−07         | (trace proxy)     |
| trace_min_kf/ekf  | 2.413e−04 / same  | 2.413e−04 / same  | 2.413e−04 / same  |

Max relative checksum deviation across platforms (verify.py): 6.6e−10 (population std
of rmse), 4.0e−12 for the six primary checksums — all within the 1e−9 limit (PASS).
Max per-run CSV deviations: KF columns ≤ 1e−15 (typically exactly 0); EKF columns:
rmse_x 5.8e−14, rmse_phi 1.1e−14, J 2.1e−11 (limit 1e−8, PASS).

V4: max|P−Pᵀ| ≤ 2.6e−17 (symmetric update to machine precision) and min eigenvalue of P
≥ 1.16e−07 > 0 at t = 1, 5, 10 s in all 32 runs (min over the ensemble; Python/Julia
print eigenvalues; C# has no eigen-solver and prints the trace > 0 proxy, min 2.41e−04).

## 6. KF vs EKF (32-run ensemble)

| mean over runs | KF       | EKF      |
|----------------|----------|----------|
| rmse_x, m      | 0.007846 | 0.007848 |
| rmse_phi, rad  | 0.005017 | 0.005012 |
| J_d            | 6.3346   | 6.3303   |

**Caveat:** the differences are tiny (≲ 0.4 % of the RMSE level) and well within
run-to-run scatter (std of rmse_x ≈ 0.0017 across runs). The tip angle 0.2 rad keeps the
plant mildly nonlinear, but the dominant error source is the 0.01-level measurement
noise, which both filters handle identically; the linearization error of the KF is
therefore almost invisible, and the EKF's extra computational cost buys essentially
nothing here. The EKF loop is ~10× more expensive (12 rhs evaluations per step vs 4 +
matrix products).

## 7. Parallel speedup (one 32-run ensemble, median of 3)

Machine: Intel Pentium 6405U @ 2.40 GHz, **2 cores / 4 logical processors**, Windows 10
64-bit, Python 3.14.7 + NumPy 2.5.3, Julia 1.13.3, dotnet 9.0.304.

Median seconds over 3 reps (one full 32-run ensemble per rep); speedup relative to the
workers = 1 median. Raw samples are in the `speedup_42_*.csv` files.

| workers | Python, s (speedup) | Julia, s (speedup) | C#, s (speedup)   |
|---------|---------------------|--------------------|-------------------|
| 1       | 24.642  (1.00)      | 0.846  (1.00)      | 1.307  (1.00)     |
| 2       | 15.364  (1.60)      | 1.136  (0.75)      | 0.903  (1.45)     |
| 4       | 13.069  (1.89)      | 0.592  (1.43)      | 0.598  (2.19)     |
| 8       | 9.623   (2.56)      | 0.610  (1.39)      | 0.639  (2.05)     |

Aggregate checksums were asserted bitwise-identical across worker counts in every bench
(all three platforms).

**Caveats:** (a) the CPU throttles strongly under sustained load (the same
Python ensemble measures ~21 s cold and 40–80 s when hot), so each platform's bench was
run alone after a cooldown; speedup RATIOS are less affected than absolute times;
(b) with 2 cores/4 threads the workers = 8 row cannot be faster than workers = 4 and is
reported for completeness; (c) the Julia timings are small (sub-second ensemble) so
scheduler jitter is visible — the workers = 2 median landed above workers = 1 (its
samples span 0.77–1.59 s); treat the Julia speedup column as indicative only;
(d) Python's parallel pool uses processes (ProcessPoolExecutor, spawn on Windows), so
each rep pays pool startup; Julia uses `@threads` over runs; C# uses `Parallel.For` with
`MaxDegreeOfParallelism`.

## 8. RU mirror

`Репозиторий/ch04_lqr/sec4_2_lqg/` holds the same programs with docstrings/comments
translated to Russian (code byte-identical otherwise; no `results/` in the mirror).
Validated: the RU programs' stdout is identical to the EN reference on all three
platforms; the RU `.ngscript` matches its RU `.jl` line-for-line.
