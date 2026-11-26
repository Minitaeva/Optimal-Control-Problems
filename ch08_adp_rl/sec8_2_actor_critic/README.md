# sec8_2_actor_critic — imitation, then actor-critic fine-tuning

Section 8.2 of the book: the policy is learned directly in two stages. First,
behavior cloning: a stationary feedback teacher extracted from the Chapter 3 tabulated
value (Euler-model lookahead — the lookahead must use the same Euler model the table
was built on) labels 20000 quasi-random states; a 3-32-32-1 MLP clone reproduces the
teacher's action within the grid tolerance at 84 % (PyTorch) / 93 % (own f64) of the
states. Second, actor-critic fine-tuning: stochastic policy π(u|x) = N(μ_φ(x), σ²)
with fixed exploration anneal σ: 0.30 → 0.15 over 40 epochs, critic of the same shape,
REINFORCE with an advantage baseline, 16 vectorized environments in lockstep.

## Platforms

- `python/actor_critic.py` — own NumPy anchor + PyTorch production net.
  Modes: `--mode {full,parallel,timing} --workers {1,2,4,8}`.
- `julia/actor_critic.jl` — own anchor + Flux; modes `full | parallel W | timing`.
- `csharp/Program.cs` + `Ac.csproj` — own implementation; argv `full | parallel W | timing`.
- `engee/actor_critic.ngscript` — notebook of the Julia source;
  `engee/pendulum_ac.engee` — block model running the clone policy as sampled
  feedback (weights embedded by `engee/export_ac_weights.jl`, run in the Engee
  command window after training the notebook's deterministic Flux protocol).

## Run

```
python python/actor_critic.py --mode full
python python/actor_critic.py --mode timing
julia julia/actor_critic.jl
julia -t 4 julia/actor_critic.jl parallel 4
cd csharp && dotnet run -c Release
```

## Results (`results/`, frozen run)

| stage | agreement / rollout |
|---|---|
| teacher (value lookahead) | reaches target in 32 steps |
| clone (PyTorch) | 84.1 % agreement, greedy rollout 47 steps |
| clone (own f64) | 93.1 % agreement, rollout 44 steps |
| actor-critic after 40 epochs | cost 0.8570 → 0.8516 (−0.6 %) |

- The fine-tuning gain is a fraction of a percent: the cloned policy is already near
  the teacher, and the noisy-reward metric improves marginally — the book's measured
  statement of when policy gradient pays off.
- Epoch timing (`epoch_timing.json`, one training epoch): own NumPy 1.748 s vs
  PyTorch 1.765 s (indistinguishable); Flux 0.956 s (compiled kernels on small dense
  products); own Julia 7.394 s, own C# 10.427 s (un-tuned dense kernels).
- Parallel mode (16-seed ensemble): checksums invariant across worker counts within
  each platform (`parallel_ac_{1,2,4,8}*.json`); `speedup_ac_*.csv` — the 8-worker
  Python/C# points are slower than sequential on the 2-core reference host
  (oversubscription; recorded as observed behavior).
