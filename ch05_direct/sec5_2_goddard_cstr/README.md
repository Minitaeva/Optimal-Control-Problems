# sec5_2_goddard_cstr — state constraints in the NLP (Goddard + CSTR)

Chapter 5, Section 5.2. Both problems are solved as trapezoidal-collocation NLPs
with the state constraint inside the NLP, under a hybrid protocol. Production-size problems use library solvers (JuMP+Ipopt,
scipy SLSQP) with pairwise cross-checks; the chapter's own IPM engine
(L-BFGS Hessian) runs the CSTR NLP at the reduced size N=30 on all three
platforms.

Models are EXACTLY the chapter sources: Goddard = ch2 sec2_3 (Bryson/COPS
dimensionless), CSTR = ch3 sec3_3 dynamics.

## Models

**Goddard** `x = (h, v, m)`: `h' = v`, `v' = (T-D)/m - 1/h^2`, `m' = -T/0.5`,
`D = 310*v^2*exp(-500*(h-1))`, `0 <= T <= 3.5`, `h(0)=1, v(0)=0, m(0)=1`,
`m(tf)=0.6`, maximize `h(tf)`, free tf (boxed: `0.01 <= tf <= 5` — the sec5_1
lesson that a free tf must be bounded against the time-reversed trajectory).
NEW state constraint (with the 1e-3 conditioning scale):
`q(h,v) = 0.155*v^2*exp(-500*(h-1)) <= q_max`, where
**q_max = 3.5478830215722045e-4 = 0.95 * max_t q**, computed ONCE from
`Repository/ch02_indirect/sec2_3_goddard/python/trajectory.csv`
(max_t q = 3.73461370691811e-4) and hard-coded as a constant in all solvers.
Trapezoid N=400, free tf.

**CSTR** `x = (c, T)`: `c' = 1 - c - r`, `T' = 1 - T + 0.5r + u`,
`r = (3/7)c*exp(3*(1/1.15 - 1/T))`; maneuver `(c,T)(0) = (0.9,1.0) ->
(0.63,1.20)` as terminal equalities; `tf = 4` fixed; `u in [-0.4, 0.4]`;
state constraint `T <= 1.35` (ACTIVE on an arc); `J = 0.05 * int u^2 dt`.
Trapezoid N=120.

**Formulation history (verified with Ipopt).** The
original ch3-style pair `(0.9,1.0) -> (0.7,1.15)` with tf=6 is drift-trivial:
`(0.7,1.15)` is the stable uncontrolled equilibrium, the uncontrolled trajectory
arrives there in ~6 s, the optimum is `u ~ 0` (J = 4.9e-7) and `T <= 1.35` is
INACTIVE (nu ~ 1e-8). The interim request `(0.7,1.15) -> (0.78,1.30)` at tf=4
(and tf=6) is **LOCALLY_INFEASIBLE** (Ipopt): during any heat-up toward
T = 1.30, `c` falls at ~0.2/s while `c` is bounded below by the low-temperature
equilibrium, so the terminal pair is unreachable in the given horizon.
Moreover, from the start `(0.7,1.15)` the `T <= 1.35` ceiling can NEVER be
active: the c-equilibrium at T = 1.35 is c = 0.695 ≈ the start value, so c
cannot be burned DOWN within the ceiling. The adopted target `(0.63,1.20)`
keeps tf = 4, N = 120, the same bounds and objective, starts from the ch3 DP
start box, and requires a saturated heat-up (u hits the 0.4 bound) that RIDES
the T = 1.35 ceiling — the constraint is genuinely active on an arc.

## Files

- `julia/solve_ipopt.jl` — production Ipopt (Goddard N=400 constrained +
  unconstrained cross-check, CSTR N=120), multiplier CSVs, reduced mode via
  `julia solve_ipopt.jl <N>` (also saves reduced trajectories for the
  scipy cross-check). Source of `engee/solve_ipopt.ngscript`.
- `python/solve_scipy.py` — scipy SLSQP (analytic jacobians): CSTR at
  production N=120; Goddard at reduced N=80 (see limitation below).
- `python/goddard_cstr.py` — own engine + builders + analytic jacobians;
  own-engine demo: CSTR N=30.
- `julia/goddard_cstr.jl`, `csharp/Program.cs` (`CstrIpm.csproj`) — line-for-line
  own-engine ports, CSTR N=30.
- `julia/bench_speedup.jl`, `python/bench_speedup.py` — the parallel unit
  (32 perturbed Goddard NLPs, q_max scaled by `1 + 0.02*(Halton(i,2)-0.5)`,
  i=1..32), workers 1/2/4/8, median of 3, checksum asserted identical.
- `results/` — CSVs, summaries, `environment.json`.

## Run

```
cd julia && julia solve_ipopt.jl            # production (Goddard 400 + CSTR 120)
cd julia && julia solve_ipopt.jl 80         # reduced cross-check mode (N=80)
cd julia && julia goddard_cstr.jl           # own engine, CSTR N=30
cd julia && JULIA_NUM_THREADS=8 julia bench_speedup.jl
cd python && python -I goddard_cstr.py      # own engine, CSTR N=30
cd python && python -I solve_scipy.py
cd python && python -I bench_speedup.py --N 40
cd csharp && dotnet run -c Release          # own engine, CSTR N=30
```

## Results (this machine, 2-core; timings contended — other processes ran concurrently)

### Goddard, production N=400 (Ipopt)

| run | h(tf) | tf | iters |
|---|---|---|---|
| constrained `q <= q_max` | 1.012836214118 | 0.198978874484 | 30 |
| unconstrained cross-check | 1.012836531019 | 0.198852053297 | 26 |
| ch2 shooting reference | 1.0128369183192143 | 0.1988562621 | — |

- unconstrained Ipopt vs ch2 shooting: **3.9e-7** (target ~1e-6) — PASS.
- constrained < unconstrained: **yes** (drop 3.2e-7; the constrained flight is
  slightly longer, tf 0.198979 vs 0.198852).
- Active arc of `q <= q_max` (nu > 1% of peak): 33 nodes,
  t in [0.0219, 0.0378]; nu_max = 5.22e-3. The interior-point slack at the
  active arc is ~1.6e-7 (mu/lambda), i.e. the constraint is active but never
  violated. Multipliers CSV: `ipopt_goddard_qmult.csv`
  (`nu_q = -JuMP dual >= 0` — book sign convention `L = f + lam'gE - nu'(gI-s)`).

### CSTR, production N=120 (adopted maneuver (0.9,1.0) -> (0.63,1.20), tf=4)

| solver | J | viol | Tmax | nit/iters |
|---|---|---|---|---|
| Ipopt | 0.006396648188 | — | 1.349999 (ceiling) | 15 |
| scipy SLSQP | 0.006396576202 | 1.3e-11 | 1.35 | 56 |

- Ipopt vs scipy: |dJ| = 7.2e-8 <= 1e-5*(1+J) — **PASS**;
  relative dJ/J = 1.1e-5, marginally above a strict 1e-5 relative guideline
  (Ipopt tol=1e-9 was probed and makes the problem LOCALLY_INFEASIBLE — the
  1e-8 tolerance is the practical limit); trajectory max|delta| = 4.0e-4.
- **T <= 1.35 is ACTIVE**: 28 of 121 nodes (fraction 0.231) with nu_T > 1e-6,
  arc t in [2.67, 3.57] (the final saturated heat-up), nu_T_max = 3.79e-3,
  u saturates at 0.4 on the same transit. Multipliers CSV:
  `ipopt_cstr_Tmult.csv` (`nu_T = -JuMP dual >= 0`, same sign convention).

### Ipopt vs scipy, same-N cross-checks

| problem | J/h Ipopt | J/h scipy | |d| | tol 1e-5*(1+|J|) | traj max|delta| |
|---|---|---|---|---|---|
| CSTR N=120 | 0.006396648188 | 0.006396576202 | 7.2e-8 | PASS | 4.0e-4 |
| Goddard N=80 constrained | 1.012833600862 | 1.012831166787 | 2.4e-6 | PASS | 1.04e-2 |
| Goddard N=80 unconstrained | 1.012833845210 | 1.012833401269 | 4.4e-7 | PASS | — |

Documented limitation: **SLSQP cannot handle the Goddard NLP at production
N=400** — its dense O(n^3) subproblem made a free-tf N=400 run exceed 45 min
without converging (killed); even N=80 needs ~140 iterations / ~46 s. The
scipy Goddard cross-check therefore runs at N=80 against Ipopt at the SAME N.
At N=80 the thrust profiles of the two solvers differ (max |dT| = 2.1) while
h(tf) agrees to 2.4e-6 — a near-flat cost direction; the trajectory guideline
(1e-2) is marginally exceeded by the state max|delta| = 1.04e-2 and is recorded
as such.

### Own engine (unified settings: mu0=1e-3, kappa_eps=0.1, kappa_mu=0.2,
TFBA=0.995, tol=1e-8, max 800 iters, L-BFGS Hessian), CSTR N=30

| platform | J | viol | iviol | z_sum | ok | res_final (pinf/dinf/comp) | seconds |
|---|---|---|---|---|---|---|---|
| Python | 0.006817720375 | 1.1e-8 | 0 | 64.047405148451 | false | 1.1e-8 / 2.3e-4 / 1.0e-3 | 139-264 (contended) |
| Julia | 0.006817720375 | 1.1e-8 | 0 | 64.047405148452 | false | 1.1e-8 / 2.3e-4 / 1.0e-3 | 28 |
| C# | 0.006817720374 | 1.1e-8 | 0 | 64.047405134420 | false | 1.1e-8 / 2.3e-4 / 1.0e-3 | 10-25 (contended) |

- Cross-platform agreement: **J identical to 10-11 digits** (z_sum to 10) — the
  three ports follow the same operation order.
- The engine reaches primal feasibility (both equality violations and the
  inequality/T-ceiling violation at 0) but does NOT reach the KKT tolerance in
  800 iterations — the documented L-BFGS dual-convergence stagnation
  (dinf ~ 2e-4, comp ~ 1e-3). The feasible point is close to but not certified
  optimal: J_own = 0.00681772 vs Ipopt N=30 = 0.00637849 (|dJ|/J ~ 6.9%),
  above the 1e-3 relative target — reported as a real engine limitation on
  this problem (the KKT residual stalls while the barrier mu is already at
  1e-11), NOT as a success.
- Julia port note: an off-by-one in the u-block indexing (carried from the
  sec5_1 Julia trapezoid template, where the u vector starts one index early in
  1-based Julia) made the first port diverge; after fixing it, Julia matches
  Python/C# exactly. The same template bug is the likely cause of the "Julia
  diverges" note in the sec5_1 records (sec5_1 files were not touched).

### Parallel artifact: 32 perturbed Goddard NLPs (Ipopt ensemble)

Checksum = sum of h(tf) over the 32 problems, identical across worker counts
(asserted in-run). Note the two platforms solve the ensemble at different
reduced sizes (see below), so their checksums differ from each other by
discretization; within each platform the checksum is invariant.

`results/speedup_52_julia.csv` (N=120 per problem, JULIA_NUM_THREADS=8,
median of 3), checksum 32.410726853985:

| workers | median s | speedup |
|---|---|---|
| 1 | 8.240 | 1.000 |
| 2 | 5.551 | 1.485 |
| 4 | 4.224 | 1.951 |
| 8 | 3.898 | 2.114 |

`results/speedup_52_python.csv` (scipy SLSQP, N=40 per problem — SLSQP's
O(n^3) cost; threads per the ch3/ch4/sec5_1 Windows precedent, see the
bench_speedup.py docstring), checksum 32.410390635222:

| workers | median s | speedup |
|---|---|---|
| 1 | 174.17 | 1.000 |
| 2 | 179.89 | 0.968 |
| 4 | 179.77 | 0.969 |
| 8 | 181.16 | 0.961 |

Result: the scipy ensemble shows **no parallel speedup (0.96-0.97)** —
the run is GIL-bound (the Python callback evaluation dominates), consistent
with the sec5_1/ch4 precedent; the Julia ensemble (compiled JuMP/Ipopt solves)
scales to 2.11x on the 8-thread runtime over 2 physical cores.

Ensemble sizes: the parallel unit is the same 32-problem
ensemble, solved at reduced per-problem sizes (julia N=120, scipy N=40)
so the full 12-rep benchmark fits the 2-core machine.

## Caveats

- Timings are contended (other processes ran concurrently); correctness
  results are unaffected. See `results/environment.json`.
- SLSQP does not expose multipliers; multiplier CSVs come from the Ipopt path.
- The CSTR formulation history (drift-trivial -> infeasible request -> adopted
  active-ceiling maneuver) is documented above and in the module docstrings;
  the interim formulations were fully solved/probed and the evidence is in the
  history note.
- The own-engine CSTR result is primal-feasible and cross-platform identical,
  but not KKT-converged (dinf stagnation); J is within 6.6% of Ipopt, above the
  1e-3 relative target — reported as a real engine limitation on this problem.
