# sec10_1_identification — hybrid robot model by residual learning

Twin experiment: the ch8 continuous differential-drive robot plus a synthetic
unmodeled drift (current) field (A = 1.0) and a turn-rate gain error
(kappa = 0.10). A residual MLP 6-32-32-3 learns the per-step correction
truth - nominal on 20000 random rollouts (SplitMix64, SEED = 20260704,
300 epochs, torch / Flux / own f64 anchor).

Platforms: `python/residual_identification.py` (NumPy + torch),
`julia/residual_identification.jl` (own anchor + Flux),
`csharp/` (own MLP, ResidualIdentification), `engee/residual_identification.ngscript`
(line-identical to the Julia file).

Agreement: own f64 anchors match to ~2e-12 (zsum 869.74391435917);
production f32 nets (torch/Flux) agree with the anchor to ~4e-5 per component.

Modes: `full` (default) | `parallel W` (chunk-invariant data generation,
W in {1,2,4,8}, median of 3; the section-10.5 speedup study).

Key results: residual test coverage 0.857; hybrid one-step MAE 0.0235 vs
nominal 0.1646 (7x); open-loop drift at step 30: 1.56 (hybrid) vs 8.35 (nominal).
