# Engee block models for the LQR extensions

The five `_final.engee` models implement the finite-horizon controller (`finite`), the infinite-horizon baseline (`finite_inf`), the receding-horizon fixed-gain case (`finite_rec`), the fixed-gain mass-switching case (`fixed`) and the scheduled-gain case (`scheduled`). Each `_half_final.engee` variant uses two RK4 substeps of 0.005 s per 0.01 s control period; the other models use one 0.01 s step. The control force is held constant during each period and limited to ±10 N. The bias inputs are zero. The scheduled model uses the exact, prescribed mass at 1, 2 and 0.5 kg; it does not estimate mass or demonstrate adaptation.

Before running a model in Engee, copy `finite_gains.csv` and the two existing files `../results/traj_fh_python.csv` and `../results/traj_sched_python.csv` into `/user/`. The gain table was generated using the existing Python finite-horizon Riccati routine; its first and last rows were checked against `../results/summary_python.json`. Run the following in the Engee command window:

```julia
using CSV, DataFrames
gains = CSV.read("/user/finite_gains.csv", DataFrame)
kv = [Float64[r.k1,r.k2,r.k3,r.k4] for r in eachrow(gains)]
kt = max.(0.0, gains.time .- 1e-8)
finite_gain_wa = WorkspaceArray("gain", DataFrame(time=kt, value=kv))
ki = [-0.947614559418249, -1.872192876057233,
      -28.469168455865823, -6.177259135814544]
finite_inf_wa = WorkspaceArray("inf", DataFrame(time=[0.0,8.0], value=[ki,ki]))
finite_rec_wa = WorkspaceArray("rec", DataFrame(time=[0.0,8.0], value=[kv[1],kv[1]]))
finite_zero_wa = WorkspaceArray("zero", DataFrame(time=[0.0,8.0], value=[0.0,0.0]))
schedule_mass_wa = WorkspaceArray("mass", DataFrame(
    time=[0.0,2.0-1e-8,4.0-1e-8,8.0], value=[1.0,2.0,0.5,0.5]))
```

The 10 ns shifts make held inputs available at the intended sample boundaries; the initial time remains zero. Run a model in the GUI or with `engee.run(engee.load("/user/extensions_finite_final.engee"))`. The state saved at time `k*0.01` is the state after that period, and corresponds to reference row `k+1` when the initial reference row is numbered zero. The run lasts 5 s for finite-horizon cases and 8 s for the mass-switching cases.

`extensions_final_checks.csv` records all ten Engee runs before the final visual arrangement. For `finite` and `fixed`, the maximum is over all four state components; the saved reference for `finite_inf`, `finite_rec`, and `scheduled` includes only the pole-angle trajectory, so those comparisons cover the angle alone. Time alignment was checked separately. The half-step comparison is against a reference computed with a 0.01 s RK4 step; it measures sensitivity to refinement, not absolute error against an exact solution. The finite-horizon and scheduled base models were re-run and rechecked after their final arrangement. The book illustrates the tracking and scheduled models; the finite-horizon discussion refers to the similar tracking diagram and explains the different controller and inputs.
