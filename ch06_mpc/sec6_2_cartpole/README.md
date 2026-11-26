# sec6_2_cartpole — constrained linear MPC as a quadratic program

Section 6.2 of the book: the cart–pendulum stabilized by constrained linear MPC
(condensed formulation, strictly convex QP in the N future controls, box |u| ≤ 10 N,
terminal weight P_∞ from the Chapter 4 DARE). Baseline φ₀ = 0.2 (bounds inactive),
bound-riding φ₀ = 0.5 (bound active on 11 of 500 steps), settings study
(N ∈ {5,10,20,40}, T_s ∈ {0.01, 0.02}), and the no-terminal-weight horizon study
(N ∈ {2,5,10,20,40} — every horizon diverges). The QP is solved by the same
Goldfarb–Idnani dual active-set method on all three platforms (identical operation
order); the Julia build is additionally cross-checked against JuMP+Ipopt on every
horizon-study setting (active sets and controls agree to 1e-9).

## Platforms

- `python/cartpole_mpc.py` — own NumPy QP + DOP853 replay of the applied controls;
  `python/bench_parallel.py <workers>` — 32-loop Halton ensemble.
- `julia/cartpole_mpc.jl` — stdlib only; `julia/cartpole_mpc_pkg.jl` —
  ModelPredictiveControl.jl LinMPC (OSQP) + SteadyKalmanFilter cross-check;
  `julia/bench_parallel.jl <workers>`.
- `csharp/Program.cs` + `CartpoleMpc.csproj` — `dotnet run -- daretest` prints
  DARE/spectral diagnostics of the terminal weight.
- `engee/` — three script notebooks (`cartpole_mpc`, `cartpole_mpc_pkg`,
  `bench_parallel`); no block models in this section.

## Run (from the section directory)

```
python python/cartpole_mpc.py
python python/bench_parallel.py 4
julia julia/cartpole_mpc.jl
julia julia/cartpole_mpc_pkg.jl
julia -t 4 julia/bench_parallel.jl 4
dotnet run --project csharp -c Release
dotnet run --project csharp -c Release -- bench 4
dotnet run --project csharp -c Release -- daretest
```

## Results (`results/`, frozen run)

| scenario | J | max |u| | active-bound steps | solve median (Py/Jl/C#) |
|---|---|---|---|---|
| baseline φ₀=0.2, N=20, terminal P_∞ | 3.850146278094 | 5.693834 N | 0 | 15.8 ms / 0.139 ms / 0.298 ms |
| bound-riding φ₀=0.5 | 30.026231666367 | 10.000000 N | 11 | 16.5 ms / 0.132 ms / 0.287 ms |

- With the terminal weight and no active bounds the receding-horizon controller IS
  the Chapter 4 LQR: first control equals −Kx to 5e-11 at the same state, and the
  closed loop is horizon-independent (settings study: J identical for all N at
  T_s = 0.01; 3.855526716923 at T_s = 0.02).
- Horizon study without the terminal weight (`summary_horizon_study*.json`): every
  horizon in {2, 5, 10, 20, 40} diverges within the 5 s window (stable = false).
- Package cross-check (`cartpole_mpc_pkg.jl`): LinMPC diverges from the same initial
  state (final state [51.5, 29.3, 22.5, 10.7]) — the package API cannot express the
  terminal state weight; independent confirmation of the terminal-weight finding.
- Parallel ensemble: `speedup_62_{python,julia,csharp}.csv`; checksum
  Σ(final angle) asserted identical across worker counts within each platform.
