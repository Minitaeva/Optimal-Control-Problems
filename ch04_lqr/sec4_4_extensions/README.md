# sec4_4_extensions — LQR extensions for the cart-pendulum

Three extensions of the sec4_1 baseline, same plant and discrete design:
finite-horizon Riccati ("MPC-lite"), tracking LQR, gain scheduling over the payload mass.

## Parts

1. **Finite horizon.** Backward discrete Riccati recursion over N=500 steps (5 s), terminal
   cost `T_s·Q_f`, `Q_f = diag(10,1,100,1)`. Gain convention: `K[k]` is applied at time step
   k and uses `P[k+1]`. Three closed-loop runs from `x0 = [0,0,0.2,0]`, T=5 s:
   (a) constant infinite-horizon gain `K_inf`;
   (b) time-varying gain `K[k]` over exactly one horizon;
   (c) receding horizon — for the unconstrained LQR the recursion is state-independent, so
   re-solving every 10 steps collapses to the constant first gain `K[0]`; the code documents
   this collapse explicitly (it is the precise "MPC-lite" statement; constraints are what
   make receding-horizon control nontrivial, see ch. 5–6).
2. **Tracking.** Reference `x_r(t) = 0.5·sin(0.5t)`, feedforward `u_ff = M·ẍ_r`, feedback
   `u = −K_inf·(x − x_r)`; T = 20 s.
3. **Gain scheduling.** Family of linearizations for payload mass
   `M ∈ {0.5, 0.75, 1.0, 1.25, 1.5, 2.0}` kg; per-mass DARE; piecewise-linear interpolation
   of K in M. Scenario with stepwise mass changes `1.0 → 2.0 → 0.5` kg at t = 2, 4 s:
   fixed `K(M=1)` vs scheduled `K(M(t))`. Caveat: this schedules the controller on a known
   plant parameter — it is not adaptation to an unknown parameter.

## Run

    python -I python/extensions_cartpole.py                # all parts
    python -I python/extensions_cartpole.py --bench        # + speedup_44_python.csv (GIL-bound, see caveat)
    julia julia/extensions_cartpole.jl                     # all parts
    JULIA_NUM_THREADS=8 BENCH=1 julia julia/extensions_cartpole.jl   # + speedup_44_julia.csv
    cd csharp && dotnet run -c Release                     # all parts
    cd csharp && dotnet run -c Release -- bench            # + speedup_44_csharp.csv

Engee notebook: `engee/extensions_cartpole.ngscript` — code cells identical line-for-line
to `julia/extensions_cartpole.jl`.

## Engee block models

The tracking model and the finite-horizon and mass-scheduling variants are in `engee/`. See [BLOCK_MODELS.md](engee/BLOCK_MODELS.md) for input preparation, sample alignment, the ten extension checks, and the limits of the saved reference trajectories. The tracking model was also checked with two internal RK4 step sizes; its setup and results are recorded in the project’s `Engee Block Models.md`. The book uses one shared structural illustration for tracking and finite-horizon control, with the differences explained in the text.

## Reference values (Python / Julia / C# agree; trajectory max|Δ| ≤ 1e-8)

    K_inf_sum        = -37.466235027156
    fh_J_inf         = 3.850146278093    fh_J_tv = 3.835255734087
    fh_J_receding    = 3.850102235562    fh_P0_sum = 188.938668180396
    track_J          = 1.137701831964    track_max_phi = 0.019197786529
    sched_K_family_sum = -251.189524157304
    sched_J_fixed    = 4.040664496155    sched_J_scheduled = 3.885176382912
    sched_mc_J_sum   = 108.275025875318

Notes:
- `fh_J_tv < fh_J_inf`: over exactly one 5 s horizon the time-varying gain exploits the
  terminal shape; beyond the horizon the weak terminal cost `T_s·Q_f` would degrade the
  closed loop (weak end-game control), which is why (b) is run only over its horizon.
- C# explicitly symmetrizes P in the DARE iteration (`P ← (Pn + Pnᵀ)/2`); without it the
  rounding asymmetry is amplified by λ_unstable·λ_slow > 1 and destabilizes the value
  iteration. Python/Julia converge without explicit symmetrization; all platforms agree
  to ≤1e-8 on trajectories and 1e-12 on checksums.
- Speedup caveats: Python threads are GIL-bound (no speedup, recorded as computed);
  Julia/C# scale only partially on this 2-core/4-thread machine; the scheduled-gain MC
  and the 6 DARE solves are small tasks, so overheads dominate.
