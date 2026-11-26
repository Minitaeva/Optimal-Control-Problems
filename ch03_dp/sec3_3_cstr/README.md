# Finite-horizon CSTR example

The illustrative dimensionless reactor is

    dc/dt = 1 - c - r,       dT/dt = 1 - T + 0.5 r + u,
    r = (3/7) c exp(3(1/1.15 - 1/T)),    u ∈ {-0.4, 0, 0.4}.

The constants are a dimensionless teaching example, not an identified plant. The uncontrolled equilibrium is (c,T)=(0.7,1.15). The admissible rectangle is [0.3,1.05] × [0.85,1.45]. The terminal goal is the closed box |c-0.7|≤0.035, |T-1.15|≤0.035. The controller chooses a constant action per Δt=0.05; terminal time is 6. The stage cost is Δt outside the goal; terminal cost is 50 outside the goal. Exiting the rectangle receives a finite numerical penalty of 10^6. Hence the dynamic-programming value is a regularized, finite-horizon objective and is not asserted to equal the continuous minimum time.

The Bellman transition uses forward Euler and bilinear interpolation on 61×61 nodes; the absorbing goal is represented on the grid. A fresh trajectory with five RK4 substeps per control interval tests the policy, recomputing the action from the interpolated next-time value and applying a constant control over each interval. The first goal entrance is tested at control times, so its reported time has a Δt resolution. Control ties take the first element of the listed action set.

Run `python python/cstr_dp.py --output results`, `julia --threads=1 julia/cstr_dp.jl results`, and `dotnet run --project csharp/CstrDp.csproj -c Release -- results`. Run `python python/verify.py` after all three. Native warm-solve timings are measured with `python python/benchmark_native.py`; Python's threaded double-buffer measurements use `python python/parallel_benchmark.py`. Results include worker setup/shutdown only in the Python benchmark; they are therefore compared by speedup within each platform, not as cross-language timings. Python's Windows process-pool creation failed with WinError 5 in this environment, so its benchmark uses threads operating on NumPy arrays instead.

Results are finite-grid comparisons, not a proof of a globally optimal continuous-time controller. The preliminary refinements change both the initial value and the goal-entry time; do not claim convergence to a continuous optimum on their basis.

The frozen parallel-timing artifacts `results/cstr_parallel_{python,julia,csharp}.csv` (worker grids 1/2/4/8) will appear in the book as a separate table, prepared on host 2.
