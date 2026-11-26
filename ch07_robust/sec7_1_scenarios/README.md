# sec7_1_scenarios — scenario optimization of the reactor

Section 7.1 of the book: the CSTR kinetics pair (k0, ΔH) made uncertain in a box
whose corners change the reaction by up to ±18 % (rate) and ±7 % (temperature);
a frozen deterministic ensemble of K = 32 Halton scenarios (scenario 0 = nominal,
`results/scenarios_32.csv`) drives two layers.

**Layer A** — the robust open-loop epigraph program (M = 20 piecewise-constant
control pieces, worst-case cost row + per-scenario ceiling rows, MC-512 out-of-sample
check). **Layer B** — scenario MPC in the loop: each receding-horizon step (N = 10,
T_s = 0.1 s) becomes an epigraph program over the reduced set K_s = 8; controllers
are scored on the nominal, hot and cold evaluation plants (100 steps each).

## Platforms

- `python/cstr_scenarios.py` (Layer A, SciPy SLSQP ftol 1e-9; `--bench` runs the
  32-problem parallel ensemble), `python/cstr_scenmpc.py` (Layer B).
- `julia/cstr_scenarios.jl` (JuMP + Ipopt; `--bench`), `julia/cstr_scenmpc.jl` (Layer B).
- `csharp/Program.cs` + `CstrScen.csproj` — positional modes: `layerA` (default),
  `layerB`, `bench`; own SQP (as in sec6_1).
- `engee/cstr_scenarios.ngscript`, `engee/cstr_scenmpc.ngscript` — script notebooks;
  `engee/cstr_scenarios.engee` — block model replaying the robust program from
  `results/u_robust.csv` under a chosen scenario (its From Workspace input is
  prepared by the command-window listing of the book's Section 7.1).

## Run

```
python python/cstr_scenarios.py [--bench]
python python/cstr_scenmpc.py
julia julia/cstr_scenarios.jl [--bench]
julia julia/cstr_scenmpc.jl
dotnet run --project csharp -c Release            # layerA | layerB | bench
```

## Results (`results/`, frozen run)

- Layer A, robust epigraph: J_worst = 0.0315712 (Python SLSQP) vs **0.0255469
  (Julia Ipopt)** — the documented nonconvex-basins finding: the interior-point
  step crosses the ignition ridge that traps the SQP line search, and SLSQP returns
  to its own basin even when warm-started at the Ipopt solution. MC-512 out-of-sample:
  J_worst = 0.0318976 (Python robust program), ceiling violations 0 anywhere
  (`mc_violations.json`).
- Layer B (Python): robustness premium measured — nominal plant 0.02395 → 0.02415
  (+0.8 %), hot corner 0.02933 → 0.02819 (−3.9 %), cold corner 0.04617 → 0.04440
  (−3.8 %); all violations 0 (`summary_scenmpc.json`).
- Layer B artifacts exist for the Python platform only (the Julia/C# Layer B scripts
  support the mode, but their artifacts were not frozen).
- Parallel ensemble (`--bench`): `speedup_71_{python,julia,csharp}.csv`; checksum
  asserted identical across worker counts within each platform.

## Known caveats

- Because Layer A is nonconvex, the cross-platform checksums differ by solver class
  (Python/C# SQP-like basins vs Julia Ipopt basin); per-scenario trajectories are
  saved per solver class (`traj_robust_0..31` and `_julia` copies).
- The original [speedup_71_csharp.csv](results/speedup_71_csharp.csv) was
  generated on a host using the ru-RU locale. The median-time field `median_s`
  uses a comma between the integer and fractional parts. The adjacent
  [speedup_71_csharp_decimal_dot.csv](results/speedup_71_csharp_decimal_dot.csv)
  is a copy that uses decimal points in that field.
- The original run used Debug. The separate Release rerun on 2026-11-23
  (.NET SDK 9.0.304) is recorded in
  [speedup_71_csharp_rerun.csv](results/speedup_71_csharp_rerun.csv) and
  [bench_rerun.log](csharp/bench_rerun.log). Its medians for 1, 2, 4 and 8
  workers were 11.614, 10.026, 9.128 and 8.812 s, respectively. A one-worker
  comparison on the same host measured 13.82 s in Debug and 11.61 s in Release.
