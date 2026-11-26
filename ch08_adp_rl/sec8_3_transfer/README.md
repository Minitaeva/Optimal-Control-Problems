# sec8_3_transfer — policy transfer and a surrogate dynamics model

Section 8.3 of the book: the differential-drive robot (continuous unicycle
kinematics, three zero-order-held commands, the Chapter 3 arena) carries three
results with three different morals. (1) A surrogate model that works: a residual
MLP learns the per-step correction of the nominal kinematics on 20000 random
rollouts (SplitMix64, filtered to 17774 usable samples); one-step MAE 0.0041 (0.4 %
of a cell). (2) A cloned policy that does not: behavior cloning of a discontinuous
value-lookahead teacher reaches 80 % command agreement but fails at the junctions —
the clone collides at step 9; DAgger (four rounds) partially repairs agreement
(0.80 → 0.73–0.75 on the shifted distribution) without fixing the collisions.
(3) Model-based control that works: one-step planning on the learned surrogate
reaches the goal on the true plant in 34 steps (teacher: 32) and succeeds from
30 of 32 uniformly sampled free starts.

## Platforms

- `python/transfer.py` — own NumPy anchor + torch residual;
  modes `--mode {full,parallel} --workers {1,2,4,8}`.
- `julia/transfer.jl` — own anchor + Flux; modes `full | parallel W`.
- `csharp/Program.cs` + `Transfer.csproj` — own MLP; argv `full | parallel <workers>`.
- `engee/transfer.ngscript` — notebook of the Julia source;
  `engee/robot_surrogate.engee` — block model of the true kinematics plus the
  learned surrogate, driven by the planner's command channels
  (`engee/mb_commands.csv`, produced by `engee/export_surrogate_weights.jl`;
  the From Workspace inputs are prepared by the command-window listing of the
  book's Section 8.3).

## Run

```
python python/transfer.py --mode full
python python/transfer.py --mode parallel --workers 4
julia julia/transfer.jl
julia -t 4 julia/transfer.jl parallel 4
cd csharp && dotnet run -c Release
```

## Results (`results/`, frozen run)

- Surrogate: MAE 0.0041247, max error 0.0317 per component (own f64 anchors agree
  to ~2e-12 across platforms; Flux residual identical in behavior).
- Cloning/DAbber: agreement 0.8017 (uniform distribution); clone_reached = false
  (collision at step 9); DAgger rounds 0.8017/0.7314/0.7502/0.7445.
- Model-based planner: 34 steps from START (teacher 32, the ch3 grid automaton 33),
  success 30/32 random free starts; open-loop surrogate drift at steps 10/30/60:
  0.049/0.181/1.808 cells.
- Parallel mode: chunk-invariant data generation; checksums
  (`parallel_transfer_{1,2,4,8}*.json`) invariant across worker counts within each
  platform; `speedup_transfer_*.csv` (the 8-worker Python point is slower than
  4 workers — recorded as observed behavior).
