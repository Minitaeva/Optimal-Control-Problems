# Section 9.1 — CBO on the Rastrigin and Ackley benchmarks

Cross-platform ports of one deterministic suite: Python (NumPy, reference), Julia
(stdlib only), C# (net9.0, no NuGet).

## Problem and protocol

CBO (consensus-based optimization) is graded against three own baselines — PSO
(Clerc–Kennedy constriction), simulated annealing, and 2-D multistart gradient
descent — on Rastrigin and Ackley, 2-D and 5-D. R = 32 runs per method per
problem per dimension; run r uses Halton initial particles at radical-inverse
offset r·NPAR and the run-indexed SplitMix noise stream (common random numbers,
identical on all platforms). Success = final best-so-far ≤ 0.5 (Rastrigin) /
≤ 1e-2 (Ackley). Constants (no per-problem tuning): NPAR = 50, NITER = 300,
dt = 0.05, λ = 1, σ0 = 2.5, β0 = 1; annealing β = β0(1+t), σ = σ0/√(1+t)
(exact forms — no libm pow).

## Run commands

```
cd python && python -I cbo_benchmarks.py            # reference; --parallel W; --bench --parallel W
cd julia && julia cbo_benchmarks.jl                 # bench: julia -t W cbo_benchmarks.jl bench W
cd csharp && dotnet run -c Release                  # bench: CboBenchmarks.exe bench W
```

All three write into the shared `results/`: `summary_{python,julia,csharp}.json`,
`convergence_curves.csv` + `snapshots_2d.csv` (Python, figure inputs),
`speedup_91_{python,julia,csharp}.csv`, `environment.json`.

## Cross-platform agreement

Python = C# bitwise on all 448 programs; Julia's PSO/SA/multistart results are
bit-identical, its CBO checksums differ ≤ 7e-7 relative (openlibm exp/cos inside
a chaotic particle system; the annealing powers are coded exactly to remove the
pow discrepancy). The 15.09 pt overfull once seen in the printed suite tables
was a broken `\\` row ending, not a data artifact.

## Speedup medians (bench workload = full suite, 448 programs; median of 3 reps)

| workers | Python | Julia | C# |
|---------|--------|-------|----|
| 1 | 47.72 s | 1.41 s | 0.93 s |
| 2 | 1.55× | 1.43× | 2.15× |
| 4 | 1.83× | 1.95× | 2.18× |
| 8 | 1.84× | 2.74× | 2.18× |

Machine: Pentium 6405U (2 physical / 4 logical), benches run one platform at a
time. Python's plateau includes per-worker interpreter startup; Julia's P=8
point exceeds 2× because the ensemble is memory-light enough for both hardware
threads to coexist on the two physical cores.

The Engee notebook `engee/cbo_benchmarks.ngscript` embeds
`julia/cbo_benchmarks.jl` verbatim. RU mirror: `Репозиторий/ch09_cbo/sec9_1_benchmarks/` — identical code,
comments translated.
