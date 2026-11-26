# sec7_3_merton_ramsey — Merton's portfolio and Ramsey's growth model

Section 7.3 of the book: two economics problems that exercise the stochastic and the
deterministic machinery of the earlier chapters.

**Merton (stochastic layer).** Constant-volatility case graded against the closed
form (α* = 0.96, c* = ρW, log utility, ρ = 0.05): Euler–Maruyama Monte Carlo under
the analytic policy gives U = −38.0551, bit-identical in Python and Julia and within
one sampling standard error in C# (−38.0827; platform cos/sin differ by ulps and the
wealth path is chaotic). Normals from per-path SplitMix64 streams (quasi-random
sequences balance their partial sums and kill the diffusion — the documented failure
of naive quasi-Monte-Carlo for SDEs). Stochastic volatility (Ornstein–Uhlenbeck,
θ = 2.0, σ̄ = 0.25, ξ = 0.05): the naive 2-D grid VI fails (interpolation noise
dominates the optimality signal); the CRRA homogeneity reduction V(W,σ) = ln W/ρ + g(σ)
collapses the HJB to a linear recursion for g on a 201-point σ-grid (60000 sweeps to
1e-13), verified against an independent Feynman–Kac Monte Carlo (gap ≈ 0.3 in a value
of order −60: grid-edge clipping and interpolation). Policy parameterization against
512 common-random-number paths (Nelder–Mead): the cubic class overfits the
quasi-random sample (documented); the linear class converges near the analytic rule
(objective −34.674270, Python/Julia identical).

**Ramsey (deterministic layer).** Optimal saving (A = 0.5, a = 0.3, δ = 0.05,
ρ = 0.03, k₀ = 1) verified three independent ways: shooting on the canonical saddle
system (c(0.5k*) = 0.359113, c(k*) = c* to 12 digits, c(2k*) = 0.805549), blind grid
value iteration (400-point capital grid, poverty-floor boundary treatment, 60
consumption candidates, 54573 sweeps to 1e-10; agrees with shooting within the
candidate step 0.0168), and closed-loop integration converging to the turnpike
k* = 2.4547191870 within half a grid step. z-checksum 260.125725470482 identical on
Python/Julia/C# (last-digit rounding in C#).

## Platforms and run

- `python/merton.py`, `python/ramsey.py` (`--bench` runs the 32-block parallel
  ensembles), `julia/merton.jl`, `julia/ramsey.jl` (`--bench` in ARGS),
  `csharp/Program.cs` + `MertonRamsey.csproj` — positional modes:
  `merton` (default), `ramsey`, `bench`, `bench-ramsey`.
- `engee/merton.ngscript`, `engee/ramsey.ngscript` — script notebooks.

```
python python/merton.py [--bench]
python python/ramsey.py [--bench]
julia julia/merton.jl [--bench]
dotnet run --project csharp -c Release -- merton|ramsey|bench|bench-ramsey
```

## Results (`results/`, frozen run)

- `summary_merton*.json`: layerA analytic checks; layerB_vi g(σ̄) = −60.0203 (Python)
  vs Feynman–Kac −60.3719 ± 1.3e-4; layerB_nm linear-class optimum −34.674270
  (Python/Julia identical; C# −34.885545 — the chaotic-wealth ulp signature).
- `summary_ramsey*.json`: turnpike, shooting feedback, VI-vs-shooting max deviation
  0.0045, VI iterations 54573 (54574 in Julia), z_sum 260.125725470482.
- Known documented divergences: the Julia fixed-step shooting reference lands at
  k_end = 2.3623 vs the Python/C# 2.4223 (fixed-step integration reference only; no
  verified quantity differs); the Monte-Carlo checksums agree Python ↔ Julia and
  differ from C# in the fourth digit (−5188.25 vs −5106.31) — the guarantee is
  platform-local invariance across worker counts, with the cross-platform gap
  recorded as behavior.
- Parallel ensembles: `speedup_73{,b}_*.csv` (Merton path blocks; Ramsey shooting
  units); checksums invariant across worker counts within each platform.
