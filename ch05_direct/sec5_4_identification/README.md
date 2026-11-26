# sec5_4_identification — pendulum parameter identification as an NLP (Gauss-Newton IPM)

Section 5.4 of Chapter 5: parameter identification formulated as a bound-constrained
nonlinear program and solved by the chapter's OWN primal-dual interior-point Newton
engine with the EXACT Gauss-Newton Hessian supplied through the engine's `gn_H` hook
(the L-BFGS Hessian path is bypassed). OWN-engine path at FULL data size (no
reduced-size restriction: least-squares problems are the engine's strength).
The source files are self-contained. The engine (`lbfgs_H_apply`, `gauss_jordan_inverse`, `ldl_solve`, `ipm_solve`) is
copied verbatim from sec5_1 into each file.

## Model and data (fixed)

Damped pendulum, theta measured from the DOWNWARD rest position (no cart):

    theta'' = -G*sin(theta) - B*theta'        (G = g/l [1/s^2], B [1/s])

True parameters: G = 19.62, B = 0.35. Data generated ONCE by
`python/gen_data.py` (numpy `default_rng(seed=20260704)`): theta(0) = 1.2 rad,
theta'(0) = 0; RK4 dt = 0.01 s over T = 8 s (800 steps); every 10th sample kept
-> 81 points at t = 0, 0.1, ..., 8.0 s. Noise drawn AT the kept samples in fixed
order: one theta-noise array N(0, 0.005^2), then one dottheta-noise array
N(0, 0.02^2). All platforms READ `results/data_theta.csv` (81 rows,
4802 bytes, sha256 `44703cb91045af830a6dfbdf82d89a52b47b4b773c72fef3ddc0d0a613494e20`,
meas_checksum = -13.757708740677); they never regenerate it.

## NLP

Variables z = (G, B), objective = sum over 162 residuals
(theta_pred - theta_meas)^2 + (dottheta_pred - dottheta_meas)^2, bounds
0.1 <= G <= 50, 0 <= B <= 2 as slacked inequalities (gI >= 0), initial
guess (10.0, 1.0). Predicted trajectory: RK4 dt = 0.01 over the full 8 s
(800 steps), recorded at the kept sample times. Residual Jacobian dR/dp by
forward sensitivities dS/dp = (dF/dx) S + dF/dp (analytic, exact, verified
against central differences: V1_sensitivity_max ~ 1.6e-9 on all platforms).
Gauss-Newton Hessian for the `gn_H` hook: W = 2*J^T J, J = residual Jacobian
(162 x 2). Standard errors from the Gauss-Newton covariance:
sigma^2 = (J^T J)^{-1} * (J_res/(162-2)) diagonal (own 2x2 dense inverse).

## Documented engine limitation

From the initial guess (10, 1) the teaching engine STALLS: the iterate
crosses into the region where the (G, B) -> trajectory map is violently
nonlinear (huge second-order residuals), the Gauss-Newton step stops being a
descent direction for the engine's KKT-residual line-search merit, and with
mE = 0 the feasibility-restoration phase is a no-op — the iterate freezes
(iters = 0, ok = false after the 800-iteration cap; identical frozen point on
all three platforms). The same stall occurs with the engine's default L-BFGS
path, so it is a property of the merit line search, not of the Gauss-Newton
Hessian. The reported solution (stage 2) is the SAME engine, SAME NLP, SAME
exact Gauss-Newton Hessian, restarted from the closed-form small-angle anchor
(see below); it then converges to the 1e-8 tolerance in 28 iterations. The
bootstrap replicates are likewise warm-started from the full-data anchor.
(Alternatives tried and rejected: explicit slack-variable formulation with the
engine's restoration phase active, balanced initial slacks, slacks fixed at
several scales — the stall persisted in every variant from (10, 1).)

## Anchor

Closed-form small-angle linear fit on the same data (sin(theta) ~ theta:
theta'' = -G*theta - B*theta' is linear in (G, B); theta' and theta'' from
central differences of the MEASURED theta at interior samples; 2x2 normal
equations via the own inverse; no NLP):

    G_lin = 17.741255219265,  B_lin = 0.363796207184   (identical on all platforms)

## Checksums (printed and stored in results/summary_<platform>.json)

| quantity | python | julia | csharp |
|---|---|---|---|
| G_est | 19.621930035030 | 19.621930035030 | 19.621930035030 |
| B_est | 0.349977059878 | 0.349977059878 | 0.349977059878 |
| J_res (objective) | 0.035069110083 | 0.035069110083 | 0.035069110083 |
| viol (bound) | 0.00e+00 | 0.00e+00 | 0.00e+00 |
| iters | 28 (ok = true) | 28 (ok = true) | 28 (ok = true) |
| z_sum | 19.971907094908 | 19.971907094908 | 19.971907094908 |
| sigma_G | 2.641590194956e-03 | 2.641590194956e-03 | 2.641590194956e-03 |
| sigma_B | 5.029926380321e-04 | 5.029926380321e-04 | 5.029926380321e-04 |
| bootstrap checksum (sum of G_est, 32 replicates) | 627.907272916305 | 627.907272916305 | 627.907272916305 |
| stage-1 stall (documented) | G = 12.917473207058, B = 2.043766064390, J = 279.883290904542, ok = false — identical on all platforms |

Cross-platform agreement: all reported checksums are IDENTICAL to all 12 printed
decimals (agreement target was 1e-8; actuals are at rounding precision, i.e.
~1e-13 relative or better). Estimates vs truth: G_est = 19.6219 (true 19.62,
sigma_G = 0.0026), B_est = 0.34998 (true 0.35, sigma_B = 0.0005) — both within
one standard error of the true parameters; the small-angle anchor (G_lin = 17.74)
shows the bias the linearization would introduce, which the nonlinear NLP removes.

## Parallel artifact: 32 bootstrap replicates

Case resampling of the 81 samples with replacement using FIXED Halton-derived
index vectors (no RNG at runtime). Index mapping (documented, identical in all
three implementations): replicate rep = 1..32, draw j = 0..80, global draw
counter c = (rep-1)*81 + j + 1; even j draws u = halton(c, 2), odd j draws
u = halton(c, 3) (radical inverse, 1-based); index = floor(81*u) in 0..80.
Each drawn sample KEEPS ITS OWN TIMESTAMP, so a replicate is a weighted least
squares on the SAME 162 residuals with row weights sqrt(multiplicity); each
replicate re-estimates (G, B) by the GN-IPM warm-started from the full-data
anchor. Parallel unit = the 32 NLP re-estimations; checksum = sum of G_est over
the replicates, asserted IDENTICAL across worker counts (and per replicate).
Results: `results/speedup_54_<platform>.csv` (workers 1/2/4/8, median of 3).

| platform | workers=1 (s) | 2 | 4 | 8 | checksum invariant |
|---|---|---|---|---|---|
| julia (Threads.@spawn) | 4.41 | 1.64x | 2.47x | 2.77x | yes (627.907272916305) |
| csharp (Parallel.For, MaxDegreeOfParallelism) | 4.46 | 1.81x | 1.50x | 2.13x | yes (627.907272916305) |
| python (ThreadPoolExecutor, GIL-bound) | 239.9 | 0.78x | 1.14x | 0.70x | yes (627.907272916305) |

Machine: 2 physical / 4 logical cores (Pentium 6405U); the medians were measured
while other section builds were active on the same machine, so they are
indicative, not clean (see results/environment.json).

## Caveats

- The fixed-Halton "bootstrap" is a DETERMINISTIC resampling, not a statistical
  bootstrap in the strict sense: the 32 index vectors are fixed constants, so the
  replicate ensemble is one deterministic sample of the bootstrap distribution,
  useful as a parallel workload and for reproducibility, not for unbiased
  uncertainty quantification.
- The reported solution is the engine's stage-2 restart from the closed-form
  anchor; the initial guess (10, 1) is honored as stage 1 and its documented
  stall is reported, not hidden.
- C#/julia speedup medians were measured on a 2-core machine under load; the
  4-worker median above 2-worker on csharp reflects contention, not scaling.
  The python medians are GIL-bound as expected (no speedup from threads for
  pure-python rollouts); the large absolute times (minutes, vs seconds for
  julia/C#) reflect the same interpreter overhead documented above.

## Run commands

    cd Repository/ch05_direct/sec5_4_identification
    # data (generated ONCE; all platforms read the file)
    cd python && python -I gen_data.py && cd ..
    # per-platform identification + anchor + serial bootstrap reference
    cd python && python -I identification.py                 # summary_python.json
    cd julia && julia identification.jl                      # summary_julia.json
    cd csharp && dotnet run -c Release                       # summary_csharp.json
    # parallel benchmarks (append speedup rows; run workers=1 FIRST)
    python -I identification.py --bench --workers 1   # then --workers 2, 4, 8
    JULIA_NUM_THREADS=1 julia bench_bootstrap.jl      # then 2, 4, 8
    dotnet run -c Release -- bench 1                  # then 2, 4, 8

## Layout

    python/gen_data.py            data generator (run once; writes results/data_theta.csv)
    python/identification.py      engine + NLP + anchor + bootstrap bench (numpy)
    julia/identification.jl       line-for-line port (Base+LinearAlgebra+Printf only)
    julia/bench_bootstrap.jl      Threads.@spawn speedup benchmark (includes identification.jl)
    csharp/Program.cs             line-for-line port (no NuGet)
    csharp/IdentificationPendulum.csproj
    engee/identification.ngscript notebook generated from julia/identification.jl
    results/                      data_theta.csv, summary_<platform>.json,
                                  fit_<platform>.csv, speedup_54_<platform>.csv,
                                  data_gen_info.json, environment.json

RU mirror: `Репозиторий/ch05_direct/sec5_4_identification/` — structurally
identical, comments/docstrings translated only, code byte-identical after
comment stripping; no results/.
