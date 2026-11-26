# sec6_3_timing — what one MPC step costs (the real-time budget)

Section 6.3 of the book: merges the per-step solve-time records of Sections 6.1 and
6.2 into one budget table. Conventions: the timing wraps the SOLVE only (state
propagation, logging and I/O excluded); the first step of each record is a cold
solve (dynamic loading, first solve, interpreter/JIT warm-up) — kept in the CSV but
excluded from the statistics; medians, p95 and budget-violation rates are computed
per problem × platform against the sampling period T_s.

## Files

- `python/merge_budget.py` — reads all `step_times_*.csv` of Sections 6.1/6.2 and
  writes `results/step_times.csv` (long format, 20100 rows:
  `problem,platform,horizon,step,solve_time_s,status`) and `results/summary_timing.json`.
- `julia/budget_analysis.jl` — recomputes the same statistics
  (`results/summary_timing_julia.json`; values match).
- `engee/budget_analysis.ngscript` — notebook version of the Julia analysis.
- `csharp/` — no standalone program: the C# entries in the merged table come from
  the sec6_1/sec6_2 C# builds.

## Run

```
python python/merge_budget.py
julia julia/budget_analysis.jl
```

## Headline numbers (`results/summary_timing.json`, frozen run)

| problem | Python median | Julia median | C# median | violates T_s (Py/Jl/C#) |
|---|---|---|---|---|
| CSTR NMPC N=10 (T_s = 0.1 s) | 1.083 s | 0.196 s | 0.086 s | 100 % / 100 % / 29 % |
| CSTR myopic N=3 (T_s = 0.1 s) | 0.212 s | 0.036 s | 0.002 s | 76 % / 0 % / 1 % |
| Cart–pole QP N=20 (T_s = 0.01 s) | 0.0158 s | 0.139 ms | 0.298 ms | 83 % / 0.6 % / 1.8 % |

Cold first steps: 22.16 s (Python SLSQP) and 22.76 s (Julia JIT) for the CSTR N=10
record. The numbers are single-host (Pentium 6405U, 2 cores/4 threads, other
processes active) with identical solver tolerances across platforms; the
cross-platform ratios are the reproducible content, the absolute values are not.
