# Section 4.1 — LQR stabilization of the cart–pendulum (discrete-time LQR, ZOH)

Cross-platform ports of one verified design: Python (NumPy, reference), Julia (stdlib only),
C# (net9.0, no NuGet).

## Model

Cart of mass M = 1.0 kg on a frictionless track; pole = point mass m = 0.1 kg on a massless
rod of length l = 0.5 m; g = 9.81 m/s². Force u (N) on the cart. Angle φ from the UPRIGHT
(φ = 0 upright). State x = [x, ẋ, φ, φ̇]:

    ẍ   = (u + m·l·φ̇²·sinφ − m·g·sinφ·cosφ) / (M + m·sin²φ)
    φ̈  = (−cosφ·(u + m·l·φ̇²·sinφ) + (M+m)·g·sinφ) / (l·(M + m·sin²φ))

Linearization at the upright: A[1,3] = −mg/M = −0.981, A[3,3] = (M+m)g/(lM) = 21.582,
B = [0, 1/M, 0, −1/(lM)]ᵀ.

Design: discrete-time LQR at the control period T_s = 0.01 s with zero-order hold.
ZOH discretization by the 2nd-order Taylor truncation
`Ad = I + T_s·A + T_s²/2·A²`, `Bd = T_s·B + T_s²/2·A·B`, `Qd = T_s·Q + T_s²/2·(AᵀQ + Q·A)`,
`Rd = T_s·R` with baseline `Q = diag(1, 0.1, 10, 0.1)`, `R = 1`. The design minimizes the
discrete-time criterion J_d = Σ_k T_s·(xᵀQx + uᵀRu) — a self-standing discrete formulation;
the exact ZOH discretization of the continuous criterion would add a state–control cross
term (Van Loan construction), deliberately not used. The DARE is solved by value iteration
from P = 0 (N = 20000 max, stop at ‖P⁺−P‖_F < 1e−12·‖P‖_F). Convergence to the stabilizing
solution holds under stabilizability/detectability of (Ad,Bd)/(Ad,Qd^{1/2}) and is verified
per parameter set: tolerance reached within N_RIC, DARE residual ‖Qd + AdᵀPAd − P − AdᵀPBdK‖_F
printed, and ρ(Ad − BdK) < 1 asserted.

Baseline closed-loop rollout: RK4, dt = 0.01 s, T = 5 s, from x0 = [0, 0, 0.2, 0],
u = −Kx clipped to ±10 N (u_max = 5.69 N — no saturation hit). Q/R family: 9 DARE solves
q ∈ {0.1,1,10} × r ∈ {0.1,1,10} + rollouts from φ0 = 0.2 rad (the parallel artifact).

## Run commands (this machine: Windows 10, Python 3.14.7/NumPy 2.5.3, Julia 1.13.3, dotnet 9.0.304)

```
cd python && python -I cartpole_lqr.py            # reference; --bench --workers {1,2,4,8} for speedup
cd julia && julia cartpole_lqr.jl                 # or from section root: julia julia/cartpole_lqr.jl
# speedup (four runs, W = 1 first):  JULIA_NUM_THREADS=1|2|4|8 julia julia/bench_parallel.jl
cd csharp && dotnet run -c Release                # run from csharp/ (writes ../results/)
cd csharp && dotnet run -c Release -- 1 bench     # speedup sweep, workers {1,2,4,8} in one run
```

All three write into the shared section-level `results/` folder:
`summary.json` / `summary_julia.json` / `summary_csharp.json`,
`traj_python.csv` / `traj_julia.csv` / `traj_csharp.csv`,
`qr_family.csv` (Python reference) + `qr_family_julia.csv` (cross-check),
`speedup_41_python|julia|csharp.csv`, `environment.json`.
The Engee notebook `engee/cartpole_lqr.ngscript` embeds `julia/cartpole_lqr.jl` verbatim.
RU mirror: `Репозиторий/ch04_lqr/sec4_1_cartpole/` — identical code, comments/docstrings
translated to Russian; no results folder.

## Reference checksums (printed to 12 decimals; full precision in the summary JSONs)

| quantity            | Python (ref)        | Julia               | C#                  | max rel. dev |
|---------------------|---------------------|---------------------|---------------------|--------------|
| V1_linearization_max| 5.752e-12           | 5.752e-12           | 5.752e-12           | —            |
| V2_riccati_residual | 9.609e-11           | 9.608e-11           | 9.609e-11           | (roundoff-scale residual, see caveats) |
| V3_spectral_radius  | 0.993254638932      | 0.993254638932      | skipped (see caveats) | —          |
| riccati_iters       | 1766                | 1766                | 1766                | 0            |
| K_sum               | -37.466235027156    | -37.466235027156    | -37.466235027156    | 7.6e-16      |
| P_sum               | 190.123758764358    | 190.123758764358    | 190.123758764358    | 3.0e-16      |
| J_cost              | 3.850146278093      | 3.850146278093      | 3.850146278093      | 3.5e-16      |
| u_max               | 5.693833691         | 5.693833691         | 5.693833691         | 7.8e-16      |
| K_family_sum        | -411.738937074994   | -411.738937074994   | -411.738937074994   | 4.1e-16      |
| K_family_residual_max| 9.607e-10          | 9.609e-10           | 9.608e-10           | (roundoff-scale) |
| x_final             | 0.004268549495, -0.046474538277, 0.006031201894, -0.003861930275 | same | same | ≤ 2.7e-16 abs |

Trajectory CSVs (501 rows, columns time,x,dotx,phi,dotphi,u): max abs difference vs Python —
Julia: state ≤ 1.0e-14, u ≤ 1.0e-13; C#: state ≤ 1.0e-13, u ≤ 1.0e-14. QR-family gains
(9 solves): max abs diff Python vs Julia 1.0e-13; rho_cl and J_cost bitwise equal.
All values are far inside the agreed tolerances (checksums 1e-9 relative, trajectories 1e-8).

Reproducibility: each program was run twice; stdout is byte-identical between runs after
masking the `rollout_seconds` timing value. `K_family_sum` is asserted identical across all
worker counts in every benchmark (printed in each run; identical to 12 decimals).

## Speedup medians (workers, median of 3 family runs; seconds)

| workers | Python (threads) | Julia (@threads) | C# (Parallel.For) |
|---------|------------------|------------------|-------------------|
| 1 | 5.486122 | 0.129033 | 0.075232 |
| 2 | 2.762111 (1.99×) | 0.104175 (1.24×) | 0.029705 (2.53×) |
| 4 | 3.470152 (1.58×) | 0.075290 (1.71×) | 0.060792 (1.24×) |
| 8 | 2.819316 (1.95×) | 0.061387 (2.10×) | 0.021420 (3.51×) |

Machine: Intel Pentium 6405U (2 cores / 4 threads), 8 GB RAM. Caveats:

- The benchmarks ran while other processes were using the same machine; medians are
  noisy (non-monotone in workers, and C# speedups above 2× on a 2-core CPU are pure
  measurement noise). Treat the numbers as indicative, not as clean scaling data.
- Python uses `ThreadPoolExecutor` (NumPy releases the GIL in BLAS calls). As an extra
  check, `ProcessPoolExecutor` was tried for the same family and worked here
  (`K_family_sum` identical) — unlike the WinError 5 failure seen in ch03 on this machine;
  the script nevertheless keeps threads as the safe default.
- Julia/C# family times (~0.1 s) include no JIT warm-up inside the timed region
  (Julia warms up in a prior sequential family run; C# has already run the sequential
  family before `bench`).

## Known caveats and deviations

1. **V3 in C# is skipped**: no eigenvalue solver is implemented (no NuGet). The program
   prints the comment line `V3_skipped_no_eig_solver` (ρ = 0.993254638932 from Python/Julia)
   and instead verifies stability ρ(Acl) < 1 without an eigensolver by orbit decay: the four
   basis vectors under Acl must shrink below 1e-2 of their initial norm in 5000 steps, which
   holds iff ρ < 0.9991 — a safe margin above the largest measured family value 0.9979.
2. **V2 and K_family_residual_max are roundoff-scale quantities** (≈ 1e-10). Their 4th
   significant digit differs between platforms (9.607/9.608/9.609e-10) because the residual
   itself sits at the accumulation error level; this is expected and not a porting error.
3. **Rounding of printed values**: checksums printed with %.12f are identical on all three
   platforms; the underlying doubles agree to ≤ 8e-16 relative (full precision in the JSONs).
4. Julia's trajectory uses the same operation order as NumPy; residual ≤ 1e-13 differences
   come from libm (`sin/cos`) and BLAS reduction-order variations, not from different
   mathematics.
