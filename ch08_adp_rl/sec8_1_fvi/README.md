# sec8_1_fvi — fitted value iteration for the pendulum

Section 8.1 of the book: the torque-limited pendulum (continuous torque, discounted
minimum-time task γ = 0.98, no failure cliff) solved by fitted value iteration with
two approximator ladders — a partition-of-unity RBF averager (least squares, the
non-expansive class) and a multilayer perceptron 3-32-32-1 on (sinθ, cosθ, ω)
(warm-started Adam). Backups evaluated on N = 6000 Halton states, minimized over a
21-point torque grid; the value range [0, c/(1−γ)] = [0, 2.5] is known a priori and
every fit is projected onto it. The failure-penalty formulation of Chapter 3 is
documented as the stagnating counterexample (residual 0.39 against action gaps ~0.1,
greedy policy never swings up).

## Platforms

- `python/fvi.py` — own NumPy anchor + PyTorch production net.
  Modes: `--mode {full,parallel} --workers {1,2,4,8} --output ../results`.
- `julia/fvi.jl` — own anchor + Flux production net; modes `full | parallel W`
  (run as `julia -t W fvi.jl parallel W`).
- `csharp/Program.cs` + `Fvi.csproj` — own MLP; argv: `full` (default) |
  `parallel <workers>`.
- `engee/fvi.ngscript` — notebook of the Julia source.

## Run

```
python python/fvi.py --mode full
python python/fvi.py --mode parallel --workers 4
julia julia/fvi.jl
julia -t 4 julia/fvi.jl parallel 4
cd csharp && dotnet run -c Release            # full
cd csharp && dotnet run -c Release -- parallel 4
```

## Results (`results/`, frozen run)

| approximator | residual (mean) | rollout steps |
|---|---|---|
| RBF averager (least squares) | 0.0134163 | 46 |
| own MLP f64, warm-started | 0.0092448 | 32 |
| PyTorch MLP, warm-started | 0.0089 | 32 |
| Flux MLP (Julia) | 0.008935 | 31 |
| ch. 3 tabulated grid policy (harder task, orientation) | — | 33 |

- Own f64 anchors (Python/Julia/C#) agree to the last printed digit
  (z_sum_mlp_own = −86.101471116885, z_sum_rbf = 113.491910321438).
- The RBF Gram matrix on the 6000 Halton states is numerically rank-deficient
  (condition ~5.6e17 before regularization): the fitted weights are solver-dependent
  while the fitted function and the greedy rollout are identical in behavior — the
  bit-level comparison rides on the own-MLP ladder (2.5e-9 agreement).
- Parallel mode: chunk-invariant backup batches; checksums
  (`parallel_fvi_{1,2,4,8}*.json`) invariant across worker counts within each
  platform; `speedup_fvi_*.csv` (note: the Julia CSV lacks the header row).
