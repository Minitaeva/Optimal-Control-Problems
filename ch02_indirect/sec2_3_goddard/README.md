# sec2_3_goddard — Goddard rocket ascent by indirect shooting

Section 2.3 of the book: the normalized Goddard ascent (Bryson/COPS scaling,
m_T = 0.6, drag coefficient 310, ceiling scale 500) solved by single-shooting
on the state–costate BVP with the bang–singular–coast thrust structure and the
singular arc resolved analytically. The parallel artifact is a deterministic
Halton ensemble of perturbed ascent problems (checksum asserted bit-identical
across worker counts).

## Platforms

- `python/goddard.py` — NumPy reference; writes `summary.json`, `trajectory.csv`
  and (via `python/figures/make_figures.py`) the figures under `python/figures/`.
- `python/bench_parallel.py` — parallel ensemble benchmark; imports
  `goddard.py` and writes `results/speedup_23_python.csv`.
- `julia/goddard.jl` — stdlib only; writes `summary.json`, `trajectory.csv`.
- `julia/bench_parallel.jl` — same benchmark; includes `julia/goddard.jl` through
  the `BENCH_INCLUDE` guard and writes `results/speedup_23_julia.csv`.
- `csharp/Program.cs` + `goddard.csproj` — .NET 8, no NuGet; `bench` subcommand
  writes `results/speedup_23_csharp.csv`.
- `engee/goddard_engee.ngscript` — notebook = `julia/goddard.jl` split into cells;
  `engee/goddard_block.engee` — block-diagram model of the plant that replays the
  recorded optimal thrust program from `engee/u_opt.csv` (open-loop verification of
  the plant dynamics; it does not re-solve the shooting problem).

## Run

```
python python/goddard.py
python python/figures/make_figures.py
julia -t 8 julia/goddard.jl
cd csharp && dotnet run -c Release
```

The parallel benchmark takes the worker counts on the command line (any positive
integers, several may be swept in one run; run workers = 1 first):

```
python python/bench_parallel.py 1 2 4 8
julia -t 8 julia/bench_parallel.jl 1 2 4 8
cd csharp && dotnet run -c Release -- bench 1 2 4 8
```

## Reference values (Section 2.3 of the book; `summary.json` per platform)

| quantity | value |
|---|---|
| h* (apogee) | 1.0128369183192143 |
| t1 (bang → singular junction) | 0.023509684043 |
| t2 (singular → coast junction) | 0.072670743441 |
| t_f | 0.198856262104 |
| max ‖H‖ on the arc | ≤ 5.7e-11 |
| checksum | 83.7039109060 (12 digits; bit-identical across worker counts) |

The singular-arc multiplier σ stays at rounding level on the arc
(max |σ_sing| ≤ 1.9e-11) and at 0.05 / 0.19 on the bang and coast arcs —
the switching-structure certificate quoted in the book.

The same normalized problem solved by direct transcription with JuMP/Ipopt is the
official Engee learning example `rocket` (data identical: h0 = 1, m0 = 1, m_T = 0.6,
h_c = 500); it is usable as an independent cross-check.

## Results (`results/`, frozen run)

`results/environment.json` records the reference host. Each
`speedup_23_<platform>.csv` holds one row per worker count
(`workers,median_seconds,speedup,sample1,sample2,sample3`; median of three timed
repetitions after a warmup; the speedup column is recomputed against the stored
workers = 1 median). Run the platforms strictly in turn (python, then julia,
then csharp).

Checksum S = Σ(t_1,i + t_2,i + t_f,i + h_i(t_f)), bit-identical across worker
counts within each platform: Python 83.70391090604, Julia and C#
83.70391090592 — the book's printed value 83.70391090604 with the stated
cross-platform agreement better than 2e-10 absolute (|Δ| = 1.2e-10).

Medians at P = 1/2/4/8, reproduced vs the frozen book Table (tab:goddard_speedup
in parentheses):

| platform | t(P=1), s | P=2 | P=4 | P=8 |
|---|---|---|---|---|
| Python | 8.451 (8.85) | 1.00× (0.92) | 0.59× (0.58) | 0.33× (0.28) |
| C# / .NET 9 | 0.594 (0.62) | 1.93× (1.35) | 2.29× (2.15) | 2.10× (2.18) |
| Julia | 0.737 (0.83) | 1.83× (1.74) | 2.26× (2.72) | 2.02× (3.18) |

Timings are indicative (the book's caption allows ±30%); the reproduced run
shows the same qualitative picture — Python's inter-process communication
dominates at ~140 ms per member and scaling reverses at P = 8, while the
shared-memory platforms saturate by P = 4–8.

Second host (24-core): copy the section folder aside, run the benches at the
extended worker grid (`1 2 4 8 12 16 20 24`; julia as `julia -t 24 ...`), and
refresh `environment.json` — the CSV rows upsert in place.
