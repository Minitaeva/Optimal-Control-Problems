# sec6_1_cstr — nonlinear MPC of the reactor

Section 6.1 of the book: the two-state dimensionless CSTR (Section 3.3 plant) closed
by nonlinear MPC at every period T_s = 0.1 s (horizon N = 10, single-shooting RK4
rollouts, quadratic tracking criterion, control bounds ±0.4, temperature ceiling
T ≤ 1.35 at the horizon knots). Two scenarios: baseline N = 10 (Q = diag(1,1)) and
myopic aggressive N = 3 (Q = diag(500,1)). All platforms apply the deterministic
two-start protocol (shifted previous solution + full-heat guess, lower objective kept).

## Platforms

- `python/cstr_mpc.py` — SciPy SLSQP (ftol 1e-9, maxiter 100, warm-started);
  `python/bench_parallel.py <workers>` — 32-loop Halton ensemble benchmark.
- `julia/cstr_mpc.jl` — JuMP + Ipopt (tol 1e-8); `julia/cstr_mpc_pkg.jl` — the same
  loop through ModelPredictiveControl.jl (NonLinMPC + UnscentedKalmanFilter);
  `julia/bench_parallel.jl <workers>` (run with `-t <workers>`).
- `csharp/Program.cs` + `CstrMpc.csproj` — own SQP (damped-BFGS, ℓ1-merit) with
  own Goldfarb–Idnani QP subproblems; `dotnet run -- bench <workers>`.
- `engee/` — three script notebooks (`cstr_mpc`, `cstr_mpc_pkg`, `bench_parallel`)
  and the block model `cstr_mpc.engee` replaying the baseline trajectory from
  `results/traj_mpc_python.csv` (its From Workspace input `cstr_u_wa` is prepared
  by the command-window listing of the book's Section 6.3).

## Run (from the section directory)

```
python python/cstr_mpc.py                 # both scenarios
python python/bench_parallel.py 4         # ensemble benchmark
julia julia/cstr_mpc.jl
julia julia/cstr_mpc_pkg.jl
julia -t 4 julia/bench_parallel.jl 4
dotnet run --project csharp -c Release    # run from the section root
dotnet run --project csharp -c Release -- bench 4
```

## Results (`results/`, frozen run)

| scenario | platform | J | iters mean | solve median | T_peak | active (T/u) |
|---|---|---|---|---|---|---|
| baseline N=10 | Python | 0.023952686255 | 16.1 | 1.083 s | 1.16238 | 0 / 2 |
| baseline N=10 | Julia | 0.023952745246 | 16.3 | — | 1.1624 | 0 / 2 |
| baseline N=10 | C# | 0.023952670900 | 66.2 | 0.086 s | 1.1624 | 0 / 2 |
| myopic N=3 | Python | 8.070833097841 | 8.2 | 0.212 s | 1.350000 | 1 / 12 |
| myopic N=3 | Julia | 8.070833089964 | 12.0 | — | 1.350000 | 1 / 12 |
| myopic N=3 | C# | 8.070833054770 | 23.2 | 0.0021 s | 1.350000 | 1 / 12 |

- Baseline: the ceiling is never active (T_peak 1.1624, the book's protection result);
  myopic: the trajectory rides the ceiling at T = 1.350000.
- Per-step solve times: `step_times_cstr[_2]_{python,julia,csharp}.csv`; the first
  step is a cold solve (22 s JuMP compilation / first SLSQP call) and is excluded
  from the statistics (see sec6_3_timing).
- Package cross-check (`cstr_mpc_pkg.jl`): NonLinMPC closes the same loop to a
  2.2 % higher objective (J = 0.024474; per-stage output weights instead of
  period-start state weights, no two-start protocol); trajectory differences
  3.0e-3 (c), 7.0e-3 (T).
- Parallel ensemble: `speedup_61_{python,julia,csharp}.csv`; checksum
  Σ(final c) asserted identical across worker counts within each platform.
