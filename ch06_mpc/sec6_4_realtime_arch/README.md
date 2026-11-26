# sec6_4_realtime_arch — the real-time loop architecture

Section 6.4 of the book: a fixed-period MPC loop on a desktop operating system.
The C# demonstration runs the Section 6.2 controller as a two-thread loop — a plant
thread integrating the nonlinear cart–pendulum at T_s = 0.01 s and publishing each
state to a single-slot mailbox ("latest value wins"), and a controller thread
consuming exactly one fresh sample per cycle against a measured deadline. A
fresh-sample handshake guarantees no state is processed twice and none is lost; a
wait timeout is recorded as a skipped cycle with the previous control held.
The controller samples half a period after the plant's publishing instants (phasing).

## Files

- `csharp/Program.cs` + `RtDemo.csproj` — the two-thread demo, 200 cycles;
  asserts that the recorded controls equal a single-threaded recomputation of the
  same QP at the same recorded samples (determinism check).
- `python/rt_loop_budget.py` — single-threaded 500-cycle loop with an artificial
  budget (imports sec6_2's `cartpole_mpc`); writes `rt_budget_python.json`.
- `julia/rt_loop_budget.jl` — the same 500-cycle loop in Julia.
- `engee/rt_loop_budget.ngscript` — notebook version of the Julia script.

## Run

```
cd csharp && dotnet run -c Release
python python/rt_loop_budget.py
julia julia/rt_loop_budget.jl
```

## Results (`results/`, frozen run)

- C# demo (`rt_summary.json`): 200 cycles, median latency 0.25 ms, max 1.7 ms,
  52 deadline overruns, 87 skipped cycles under the handshake — and
  `controls_identical = true` (0 mismatches on all 200 consumed cycles, to 1e-9):
  the control is a pure function of the sampled state even on a non-real-time
  scheduler with a garbage-collected runtime. Latency histogram:
  `latency_histogram.csv`.
- Python budget loop: median cycle 2.67 ms, p95 5.62 ms, 0 overruns in 500 cycles.
- Julia budget loop: median cycle 0.149 ms, 2 overruns in 500 cycles (rate 0.004).
