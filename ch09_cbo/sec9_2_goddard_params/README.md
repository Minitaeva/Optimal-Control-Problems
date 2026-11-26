# Section 9.2 — CBO on a polynomial thrust parameterization of Goddard

Cross-platform ports of one verified evaluation: Python (NumPy, reference),
Julia (stdlib only), C# (net9.0, no NuGet).

## Problem

The chapter-2 Goddard benchmark (Bryson/COPS normalization) with the final time
frozen at the shooting value tf* = 0.19885626210374738 and the thrust program a
degree-7 polynomial T(τ) = Σ θk τ^k clipped to [0, 3.5], θ ∈ [−10, 10]^8.
Penalties: J(θ) = −h(tf) + 1e3·max(0, 0.6 − m(tf))² + 1e2·v(tf)² (apogee + fuel).
Plant: own fixed-step RK4, 800 steps over [0, tf*], drag exp argument clamped
at 700 (overflow guard). CBO recipe = section 9.1's, unchanged (NPAR = 50,
NITER = 400, dt = 0.05, σ0 = 2.5, sqrt-annealing), R = 16 runs.

## Reference values (frozen, quoted)

- ch2 three-arc shooting: h* = 1.0128369183192143, t1 = 0.0235097, t2 = 0.0726707;
- ch5 collocation (Ipopt, N = 30): h_tf = 1.012816770904.

## Results (frozen 14.11.2026)

Best final altitude h = 1.0126658894 (gap 1.71e-4 vs h*), run mean 1.0110321,
2/16 runs within 5e-4. The gap is the parameterization's (a degree-7 polynomial
cannot represent the bang–singular–coast program and the frozen tf leaves no
freedom to place the arcs); a config sweep (σ0, annealing rate, NPAR ≤ 100,
NITER ≤ 600) moved the best result by less than the gap.

## Run commands

```
cd python && python -I goddard_cbo.py            # reference; --parallel W
cd julia && julia goddard_cbo.jl
cd csharp && dotnet run -c Release
```

`results/`: `summary_{python,julia,csharp}.json`, and Python-only figure inputs
`thrust_evolution.csv`, `thrust_compare.csv`, `traj_best.csv`, `cbo_trace.csv`.

## Cross-platform agreement

Best run and success counts identical on all three platforms; Julia reproduces
the Python checksum bit-for-bit; C# per-run values drift ≤ 1.5e-4 relative in
the aggregate checksum (NumPy vectorized exp vs CRT scalar Math.Exp differ in
the last ulp for some drag arguments; chaotic trajectories amplify it).

The Engee notebook `engee/goddard_cbo.ngscript` embeds `julia/goddard_cbo.jl`
verbatim (PASS). RU mirror: `Репозиторий/ch09_cbo/sec9_2_goddard_params/`.
