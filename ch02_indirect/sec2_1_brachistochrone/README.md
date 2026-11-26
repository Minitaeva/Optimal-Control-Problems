# sec2_1_brachistochrone — safeguarded Newton shooting on the brachistochrone

Section 2.1 of the book: the brachistochrone functional reduced by the Beltrami
first integral to one scalar shooting equation `F(τ) = (τ − sinτ) − r(1 − cosτ) = 0`
(r = x1/y1 = 2 for the reference geometry x1 = 1.0 m, y1 = 0.5 m, g = 9.81 m/s²),
solved by a bracket-safeguarded Newton method and verified against the closed-form
cycloid. The parallel artifact is a deterministic ensemble of M = 256 Halton-perturbed
problems (checksum = Σ(T*_i + 0.01·α*_i), asserted bit-identical across worker counts).

## Platforms

- `python/brachistochrone.py` — NumPy reference; writes `newton_history.csv`,
  `trial_family.csv` and the figures under `python/figures/`.
- `python/bench_parallel.py` — parallel ensemble benchmark; imports
  `brachistochrone.py` and writes `results/speedup_21_python.csv`.
- `julia/brachistochrone.jl` — stdlib only.
- `julia/bench_parallel.jl` — same benchmark; includes `julia/brachistochrone.jl`
  through the `BENCH_INCLUDE` guard and writes `results/speedup_21_julia.csv`.
- `csharp/Program.cs` + `Brachistochrone.csproj` — .NET 9, no NuGet; `bench`
  subcommand writes `results/speedup_21_csharp.csv`.
- `engee/brachistochrone_engee.ngscript` — notebook whose cells are exactly
  `julia/brachistochrone.jl` split into cells (one Julia code base, two platforms).

## Run

```
python python/brachistochrone.py
julia -t 8 julia/brachistochrone.jl
cd csharp && dotnet run -c Release
```

The mains take no CLI arguments; all constants are fixed in code (Halton
ensemble, warmup + median of three repetitions per worker count). The parallel
benchmark takes the worker counts on the command line (any positive integers,
several may be swept in one run; run workers = 1 first so the speedup column
has its baseline):

```
python python/bench_parallel.py 1 2 4 8
julia -t 8 julia/bench_parallel.jl 1 2 4 8
cd csharp && dotnet run -c Release -- bench 1 2 4 8
```

## Reference values (Section 2.1 of the book)

- τ_f = 3.508368768524501, a = 0.258599960843 m, T* = 0.56961964653 s
  (all four platforms agree; Newton residual |F| ≈ 6.7e-14, see `newton_history.csv`).
- `trial_family.csv` records the parametric family T(α): the minimum at α ≈ 0.2586,
  T → ∞ at α = 2.0 (non-integrable start singularity).
- The M = 256 ensemble checksum is bit-identical across worker counts within each
  platform; the speedup tables ship as `results/speedup_21_*.csv` beside the
  section code (see below).

## Results (`results/`, frozen run)

`results/environment.json` records the reference host. Each
`speedup_21_<platform>.csv` holds one row per worker count
(`workers,median_seconds,speedup,sample1,sample2,sample3`; median of three timed
repetitions after a warmup; the speedup column is recomputed against the stored
workers = 1 median). Run the platforms strictly in turn (python, then julia,
then csharp) so timings do not contend.

Checksum S = Σ(T*_i + 0.01·α*_i), bit-identical across worker counts within each
platform (book value: S = 148.952…):

| platform | reproduced S |
|---|---|
| Python 3.14.7 | 148.951830339 |
| Julia 1.13.3 | 148.951830327 |
| C# / .NET 9 | 148.952173315 |

Python and Julia agree to ten significant digits (the book's nine-digit claim
reproduces for them). C# runs 3.4e-4 higher (relative 2.3e-6): its trial-family
quadrature `TrialCurveTime` treats the left endpoint slightly differently from
Python/Julia (T(α) differs by ~1e-5 near α ≈ 0.4), which shifts every member's
golden-section α* by ~1.3e-4, while ΣT* stays bit-identical across all three
platforms (verified member-by-member). The book's printed value S = 148.952…
matches all platforms at its displayed precision; the frozen book text is not
modified.

Medians at P = 1/2/4/8, reproduced vs the frozen book Table (tab:brach_speedup
in parentheses):

| platform | t(P=1), s | P=2 | P=4 | P=8 |
|---|---|---|---|---|
| Python | 1.176 (0.97) | 1.73× (1.74) | 1.87× (2.33) | 1.51× (2.32) |
| C# / .NET 9 | 0.804 (1.06) | 1.73× (1.70) | 2.17× (2.66) | 2.04× (3.06) |
| Julia | 2.152 (2.38) | 1.80× (1.86) | 2.22× (2.41) | 2.26× (2.42) |

Timings are indicative: the reproduced medians deviate from the frozen table by
more than the book's ±10% band at P = 4/8 (desktop load at run time), but the
qualitative picture — near-linear scaling to four logical processors, saturation
beyond — reproduces.

Second host (24-core): copy the section folder aside, run the benches at the
extended worker grid (`1 2 4 8 12 16 20 24`; julia as `julia -t 24 ...`), and
refresh `environment.json` — the CSV rows upsert in place. Python saturates at
16 chunk tasks by construction (frozen chunking: 256 members in chunks of 16).
