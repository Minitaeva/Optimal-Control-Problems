# sec2_4_numerics — fixed and adaptive integration behind the shooting residuals

Section 2.4 of the book: separates the integrator from the root solver and measures
both. Fixed-step RK4 convergence tables (oscillator + smooth Goddard arc), the
Dormand–Prince 5(4) adaptive pair with scaled error control, a bracketed Newton
shooting equation with a closed-form solution, the 64-target parallel shooting
ensemble (Python process pool), and the Engee block-model verification of the
oscillator plant.

## Platforms

- `python/numerics.py` — NumPy reference; optional `--quick` (ensemble 64 → 8,
  repetitions 3 → 1). Writes `results.json`, `convergence.csv`,
  `oscillator_steps.csv`, `goddard_bang_steps.csv`;
  `python/plot_results.py` builds the three PDFs from these CSVs.
- `python/bench_parallel.py` — parallel experiment benchmark; imports
  `numerics.py` and writes `results/speedup_24_python.csv`.
- `julia/numerics.jl` — stdlib only; writes `integration_results.csv`, `speedup.csv`.
- `julia/bench_parallel.jl` — same benchmark; includes `julia/numerics.jl` through
  the `BENCH_INCLUDE` guard and writes `results/speedup_24_julia.csv`.
- `csharp/Program.cs` + `Numerics.csproj` — .NET 9, top-level statements;
  writes `summary.json`, `rk45_steps.csv`; throws on failed convergence/tolerance
  checks; `bench` subcommand writes `results/speedup_24_csharp.csv`.
- `engee/` — notebook (`numerics_engee.ngscript` = `julia/numerics.jl` split into cells)
  plus three block models of the harmonic oscillator with gain −1:
  `sec2_4_oscillator.engee`, `sec2_4_connected.engee`, `sec2_4_gain_horizontal.engee`
  (the last two are layout variants of the same system).

## Run

```
python python/numerics.py [--quick]
python python/plot_results.py
julia --threads=8 julia/numerics.jl
cd csharp && dotnet run -c Release
```

The parallel experiment benchmark takes the worker counts on the command line
(any positive integers, several may be swept in one run; run workers = 1 first):

```
python python/bench_parallel.py 1 2 4 8
julia -t 8 julia/bench_parallel.jl 1 2 4 8
cd csharp && dotnet run -c Release -- bench 1 2 4 8
```

## Reference values (Section 2.4 of the book)

- RK4 oscillator error 1.2231e-4 (h = 0.2) → 7.3446e-6 (h = 0.1) → 4.4843e-7 (h = 0.05):
  clean fourth-order convergence; Goddard errors 4.5553e-9 → 2.8258e-10 → 1.7596e-11.
- Shooting test s = (q − cos 1)/sin 1: root −0.04789506313075, residual ≤ 5e-16,
  3 Newton iterations (all platforms).
- 64-target ensemble checksum −6.29771872826: identical across worker counts within
  each platform and across Python/Julia/C#; Python medians 3.53/3.73/2.19/6.44 s at
  P = 1/2/4/8 (speedups 1.00/0.95/1.61/0.55 — process startup included, contended host).
- Engee block model (Tsit5, step 0.1): max sampled difference vs cos t is 4.79e-9,
  x(10) = −0.8390715243 (plant-dynamics check, not an RK4/RK45 comparison).

## Results (`results/`, frozen run)

`results/environment.json` records the reference host. Each
`speedup_24_<platform>.csv` holds one row per worker count
(`workers,median_seconds,speedup,sample1,sample2,sample3`; median of three timed
repetitions; pool startup included, no per-count warmup — the frozen protocol of
the section). Run the platforms strictly in turn (python, then julia, then
csharp).

Checksum S = Σ root_i = −6.29771872826 (Python and C#, −6.29771872825963 at 15
digits in Julia) — reproduced exactly by every timed repetition.

Python medians, reproduced vs the frozen book numbers of Section 2.4.3 (frozen in
parentheses):

| P | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| median, s | 1.075 (3.53) | 1.182 (3.73) | 1.455 (2.19) | 2.307 (6.44) |
| speedup | 1.00 (1.00) | 0.91× (0.95) | 0.74× (1.61) | 0.47× (0.55) |

The frozen medians were taken on a contended host ("other computations were
active", as the book states); on a quiet host the sequential median drops to
1.08 s and the pool overhead picture sharpens — no scaling at any P on four
logical processors. The book's numbers are kept frozen; the qualitative lesson
(process startup and inter-process communication outweigh the parallel work at
~16 ms per member) reproduces in both runs.

Julia and C# rows (not frozen in the book; recorded here for the first time):
Julia 0.049 s at P = 1 with speedups 1.47×/1.57×/1.63× at P = 2/4/8; C#
0.089 s at P = 1 with 2.57×/2.94×/2.71× — the shared-memory idioms scale on
the same host where the Python pool does not.

Second host (24-core): copy the section folder aside, run the benches at the
extended worker grid (`1 2 4 8 12 16 20 24`; julia as `julia -t 24 ...`), and
refresh `environment.json` — the CSV rows upsert in place.
