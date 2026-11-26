# sec7_2_tube_mpc — tube MPC: nominal loop plus error feedback

Section 7.2 of the book: nominal loop + ancillary error feedback with the control
bounds tightened by a robust positively invariant ellipsoidal tube.

**Layer A (cart–pendulum, exact construction).** Nominal MPC as in sec6_2; ancillary
gain = the Chapter 4 LQR design; the nominal state is propagated by the same nonlinear
model without disturbance (propagating it with the linear design model would leak
linearization error into the error state, where no disturbance-RPI bound can cover it).
Tube: ellipsoid `E = {e : e'Σ⁻¹e ≤ 1}`, `Σ = γP₀⁻¹` from the Lyapunov/S-procedure
construction with `A_cl = A_d − B_d K_anc` (β* = 0.008); tightening margin
κ(w) = w·√(K Σ Kᵀ) = 0.0066 / 0.0266 / 0.1660 N at w_max = 0.01/0.02/0.05 N.
Demonstration at φ₀ = 0.5, w_max = 0.02: without the tube the plant control violates
the ±10 N bound (10 worst-case violations, 151 across the 32-sequence Monte Carlo);
with the tightened bounds — zero violations at a +0.1 % cost premium
(J = 30.29 → 30.32). Verification: worst-case constant push at every level plus
32 common-random-number disturbance sequences on every platform; zero tube
violations in all runs.

**Layer B (reactor, empirical).** No tractable invariant set for the nonlinear plant;
the ancillary layer linearizes along the nominal trajectory per period (frozen 2×2
LQR schedule, diag(10,1), R = 1) and Monte Carlo ensembles (32 common-random-number
runs, temperature disturbances 0.005/0.01/0.02, kinetics from the sec7_1 box) measure
the envelope against the feedback-free replay: feedback consistently lowers the peak
temperature (at w_max = 0.02: 1.1741 open-loop vs 1.1728 with feedback), ceiling never
violated. Local validity: the linearization holds along the nominal neighborhood; the
envelope confirms rather than guarantees.

## Platforms and run

- `python/cartpole_tube.py` (Layer A; `--bench`), `python/cstr_tube.py` (Layer B; `--bench`)
- `julia/cartpole_tube.jl`, `julia/cstr_tube.jl` (`--bench` in ARGS)
- `csharp/Program.cs` + `TubeMpc.csproj` — positional modes: `cartpole` (default),
  `cstr`, `bench`, `bench-cstr`
- `engee/cartpole_tube.ngscript`, `engee/cstr_tube.ngscript` — script notebooks

```
python python/cartpole_tube.py [--bench]
python python/cstr_tube.py [--bench]
julia julia/cartpole_tube.jl [--bench]
dotnet run --project csharp -c Release -- cartpole|cstr|bench|bench-cstr
```

## Results (`results/`, frozen run)

- Cart–pole tube checksum z = 0.051187625556 — identical on Python, Julia and C#
  (fixed sequence of flops). Speedup CSVs `speedup_72{,b}_*.csv`; per-platform
  checksum invariance across worker counts (the C# `speedup_72` checksum field is
  defined over a different reduction and differs from Python/Julia — see the CSV
  header note).
- CSTR tube: per-run envelopes identical across platforms; the aggregate z_sum is
  platform-specific (Python 6.8634, Julia 3.4323, C# 3.4311) while invariant across
  worker counts within each platform — the verified quantities are the envelopes and
  violation counts, which are identical.
- `summary_tube.json` in this section holds the Julia-content copy (per-platform
  full data in `summary_tube_julia.json` / `summary_tube_csharp.json`).
