# sec5_1 — Cart-pole swing-up by direct collocation

Section 5.1 of the book: the classical swing-up maneuver, posed as a direct
collocation NLP and solved three ways — the book's own primal-dual interior-point
Newton engine (Chapter 5 centerpiece, `cartpole_swingup.{py,jl}` + `Program.cs`)
and two production library solvers with pairwise cross-checks
(`julia/solve_ipopt.jl`, JuMP+Ipopt; `python/solve_scipy.py`, SLSQP).

## Model

The plant is exactly the cart-pole of ch4 sec4_1 (same constants, same conventions):
`x = [x, dx, phi, dphi]`, `phi` measured from the UPRIGHT, pole = point mass
`m = 0.1` kg on a massless rod `l = 0.5` m, cart `M = 1.0` kg, `g = 9.81` m/s^2,
force `u` on the cart with `|u| <= 10` N; no rail limit, no damping.

## Problem: fixed tf = 4 s, minimum control energy

```
minimize  J = integral u^2 dt
x(0) = (0, 0, pi, 0)   (hanging, at rest)      x(tf) = (0, 0, 0, 0)   (upright, at rest)
```

The terminal state enters as 4 explicit equality constraints (not a soft penalty).

**Why tf is fixed.** The minimum-TIME formulation (free tf) was tried first and is
reported in the book: with slacked inequalities it is unbounded below
under time reversal, and the residual-map line search stalls. Minimum time is therefore estimated by
feasibility BISECTION on fixed tf (variant d): solve fixed-tf NLPs (trapezoid
N=60) for tf in [1, 10], 10 bisection steps (tol 0.01 s); the smallest feasible
tf is `tf* = 1.395508 s`.

## Variants (all solved by the same engine / same NLP machinery)

| variant | transcription | size |
|---|---|---|
| a | trapezoidal collocation | N = 120 (u at knots 0..N-1, piecewise-constant) |
| b | Hermite–Simpson (separated) | N = 60 |
| c | single shooting | one RK4 rollout, nsub = 240, piecewise-linear u on 24 nodes, jacobians by central FD (h = 1e-6) |
| d | feasibility bisection for tf* | trapezoid N = 60 |

Initial guess (fixed, labeled energy-pumping): bang-bang force ±10 N with period
0.8 s, simulated forward with RK4; states recorded at knots (defects small by
construction).

## Production results (library solvers, N = 120 / 60, tf = 4 s)

| variant | Ipopt (JuMP) | scipy (SLSQP) | agreement |
|---|---|---|---|
| trapezoid N=120 | J = 20.112893582172 (35 iterations) | J = 20.112893583302 | 1.1e-9 |
| Hermite–Simpson N=60 | J = 19.953284491047 (34 iterations) | J = 19.953284492197 | 1.2e-9 |

Ipopt vs scipy cross-check protocol: |J_Ipopt − J_scipy| ≤ 1e-5(1+|J|),
max violation ≤ 1e-6 — both satisfied. Bisection (Ipopt, trapezoid N=60):
**tf\* = 1.395508 s**.

Trajectories: `results/ipopt_{trapezoid,hermite_simpson}.csv`,
`results/scipy_{trapezoid,hermite_simpson}.csv`; summaries
`results/summary_ipopt.json`, `results/summary_scipy.json`.
Figure: `python/plot_swingup.py` → `figures/ch05/swingup_profiles.png`.

## Own-engine results (teaching IPM, reduced size N = 20, hybrid protocol)

Settings uniform across platforms: mu0 = 0.1, kappa_eps = 0.01, kappa_mu = 0.2,
TFBA = 0.995, tol = 1e-8, max 800 iterations; L-BFGS Hessian, KKT-residual line
search, feasibility restoration, own LDL^T.

| platform | J | iterations | viol | z_sum |
|---|---|---|---|---|
| Python | 24.904759412486 | 434 | 8.9e-16 | 37.378529402069 |
| C# | 24.904759412486 | 424 | 1.3e-15 | 37.378529402072* |

\* C# z_sum recomputed from the 12-significant-digit trajectory CSV
`results/traj_trapezoid_csharp.csv`; the engines agree to the printed precision.

Python and C# agree to **12 digits** at N = 20. The own-engine run covers the
trapezoid N=20 instance only: the shooting variant diverges with
finite-difference jacobians and the Hermite–Simpson variant is unstable — both
documented (production solves of all variants use Ipopt/scipy). At
production sizes the dual
residual converges too slowly with the limited-memory Hessian (dinf ≈ 0.999/iter
stagnation, documented study) — that is exactly why the production path uses
Ipopt/scipy, and the iteration comparison Ipopt (35 at N=120) vs the own
engine (434 at N=20) is part of the chapter's findings.

**Julia divergence (documented).** The Julia port diverges on this
problem (J = 192 at N=20 / J = 38.5 at N=30 in the recorded runs). The likely
cause is identified: an off-by-one in the u-column indexing of the trapezoid
builder (`split`/`f_grad`/`z0` read `z[4*nx1 : 4*nx1+N-1]` in Julia 1-based
indexing, while `gE_jac` writes the u columns at `4*nx1+k`, k = 1..N) — the
frozen section files are mirrored as-is, so the divergence stays documented
rather than patched in place.

## Multi-modality note (reproduced in the book)

At N = 20 different solvers/settings legitimately land on DIFFERENT local optima
of the swing-up NLP, all feasible:

- own engine, settings mu0 = 1e-3 / kappa_eps = 0.1: J = 25.0033 (feasible, iviol = 0);
- Ipopt at N = 20: J = 27.369321676517 (29 iterations, feasible);
- Ipopt reduced Hermite–Simpson at N = 20: J = 16.151597210934 (under-discretized).

The minimum-energy swing-up is multi-modal; the book reports this openly and
uses the N = 120 continuum value (J = 20.1129) as the reference.

## How to run

```bash
# Python (own engine + scipy cross-check)
python -I python/cartpole_swingup.py            # own engine, N=20/10 reduced
python -I python/solve_scipy.py                 # production SLSQP, N=120/60
python -I python/plot_swingup.py                # figure from the Ipopt solution

# Julia (own engine + Ipopt cross-check)
julia julia/cartpole_swingup.jl
julia julia/solve_ipopt.jl                      # production; 'julia solve_ipopt.jl 30' = reduced

# C# (own engine)
cd csharp && dotnet run -c Release
```

Engee notebooks: `engee/cartpole_swingup.ngscript` (own engine, identical code to
`julia/cartpole_swingup.jl`) and `engee/solve_ipopt.ngscript` (JuMP+Ipopt,
identical to `julia/solve_ipopt.jl`). Russian mirrors live in
`Репозиторий/ch05_direct/sec5_1_cartpole/` (comments/docstrings translated only;
code byte-identical after comment stripping).

> Timing note: all wall-clock numbers in `results/` were measured on a 2-core
> machine while other solver jobs were running concurrently; correctness checks
> (J, violations, checksums, cross-platform agreement) are contention-independent,
> but the seconds columns should be read as upper bounds.

## Engee block-model replay

`engee/ch05_swingup_layout.engee` applies the saved piecewise-constant force in
`results/ipopt_trapezoid.csv` to the nonlinear cart–pendulum plant. It checks
the response to a prescribed input; it neither solves the NLP nor closes a
feedback loop. In Engee 26.10.2-H3, Tsit5 runs with maximum steps 0.001 and
0.0005 s (relative tolerance 1e-10, absolute tolerance 1e-11) reached 4 s.
At the finer step the final state is approximately
(0.003262, 0.014679, -0.072083, -0.333726); the nonzero endpoint is the
continuous replay of a discretized collocation solution. The Engee state
trajectory agrees with independent continuous integration to 1.3e-7 per
component on the collocation grid. The book shows the block diagram in Chapter 5.
