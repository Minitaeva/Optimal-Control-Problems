# Section 9.3 — Statistics of success (M = 100 runs, 5-D benchmarks)

Cross-platform ports: Python (NumPy, reference), Julia (stdlib only),
C# (net9.0, no NuGet).

## Protocol

CBO / PSO / SA on 5-D Rastrigin and Ackley, M = 100 independent runs per method
per problem (same constants and deterministic kit as section 9.1, unchanged).
Per-run final best-so-far cost → `stats_runs.csv` (box-plot data). Plus a CBO
budget study on 5-D Rastrigin: NITER ∈ {50, 100, 200, 400}, 100 fresh runs per
budget → `budget_study.csv`.

## Results (frozen 14.11.2026)

| problem | method | median | best | success |
|---------|--------|--------|------|---------|
| Rastrigin 5-D | CBO | 1.25 | 6.85e-2 | 31/100 |
| Rastrigin 5-D | PSO | 1.00 | 0 | 43/100 |
| Rastrigin 5-D | SA | 23.37 | 2.29 | 0/100 |
| Ackley 5-D | CBO | 7.99e-2 | 3.78e-2 | 0/100 |
| Ackley 5-D | PSO | 1.06e-10 | 0 | 100/100 |
| Ackley 5-D | SA | 19.56 | 9.39 | 0/100 |

Budget study (success/100): 0, 1, 18, 27 at NITER = 50/100/200/400; mean stalls
at ≈ 1.3 beyond 200 iterations (more budget converts near-misses, not failures).

## Run commands

```
cd python && python -I cbo_stats.py            # reference; --parallel W
cd julia && julia cbo_stats.jl
cd csharp && dotnet run -c Release
```

`results/`: `summary_{python,julia,csharp}.json` + the two CSVs (Python writes
the per-run table; C#/Julia verify checksums).

## Cross-platform agreement

Python = C# bitwise on every per-run value. Julia: PSO and SA bit-identical;
CBO checksums differ ≤ 1.3e-4 relative (openlibm exp/cos in the chaotic cloud),
budget-study checksums ≤ 3.2e-10 relative.

The Engee notebook `engee/cbo_stats.ngscript` embeds `julia/cbo_stats.jl`
verbatim (PASS). RU mirror: `Репозиторий/ch09_cbo/sec9_3_stats/`.
