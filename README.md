# Repository — Source code for the book «Optimal Control Problems»

[Русская версия](README.ru.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24556495.svg)](https://doi.org/10.5281/zenodo.24556495)
[![Release](https://img.shields.io/github/v/release/Minitaeva/Optimal-Control-Problems)](https://github.com/Minitaeva/Optimal-Control-Problems/releases/latest)
[![MIT License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

This directory collects all source code for Chapters 2–10. The book prints listings excerpted from these files; every listing cites its file by relative path.

**Bilingual code policy.** Every example is maintained in two structurally identical versions: English comments and string literals live here in `Repository/`; the Russian-comment mirror lives in `Репозиторий/` (same relative paths). The code itself must be structurally identical — only comments and user-visible string literals may differ between the two languages. The book's printed listings are excerpts of the English version.

## Layout

```
Repository/
  common/                  # shared numerical building blocks (reused across chapters)
    csharp/ python/ julia/ engee/
  ch02_indirect/           # chapter → section → platform
    sec2_1_brachistochrone/{csharp,python,julia,engee}/
    sec2_2_zermelo/{csharp,python,julia}/
    sec2_3_goddard/{csharp,python,julia}/
    sec2_4_numerics/{csharp,python,julia}/
  ch03_dp/                 # sec3_1_pendulum, sec3_2_diffrobot, sec3_3_cstr, sec3_4_scaling (all 4 platforms)
  ch04_lqr/                # sec4_1_cartpole, sec4_2_lqg, sec4_3_satellite, sec4_4_extensions (all 4)
  ch05_direct/             # sec5_1_cartpole, sec5_2_goddard_cstr, sec5_3_ip_newton, sec5_4_identification (all 4)
  ch06_mpc/                # sec6_1_cstr, sec6_2_cartpole, sec6_3_timing, sec6_4_realtime_arch (all 4)
  ch07_robust/             # sec7_1_scenarios, sec7_2_tube_mpc, sec7_3_merton_ramsey (all 4)
  ch08_adp_rl/             # sec8_1_fvi, sec8_2_actor_critic, sec8_3_transfer (all 4)
  ch09_cbo/                # sec9_1_benchmarks, sec9_2_goddard_params, sec9_3_stats (all 4)
  ch10_clc/                # sec10_1_identification, sec10_2_optimal_control, sec10_3_engee_verification, sec10_4_cstr (all 4 incl. csharp)
```

An `engee/` folder in a section holds either `.ngscript` scripts or a block-diagram description (scheme screenshot + setup script); Engee projects are referenced by their Community-catalog link plus a local restore script.

## Conventions

1. **One section = one model.** Model parameters live in a single shared module (`model_*.py` / `Model*.cs` / `model_*.jl`) so all platform implementations define exactly the same problem.
2. **Reference values.** Every run prints the final objective J (and dumps the trajectory CSV into `results/` inside the section); values are cross-checked between platforms (tolerance stated in the chapter).
3. **Determinism.** All random seeds are fixed constants in code; parallel reductions use explicit aggregation order.
4. **Parallelism.** Each section ships three mandatory artifacts: sequential version, parallel version, and a speedup measurement (thread counts 1/2/4/8) saved to `results/speedup_*.csv`. Tooling: C# `Parallel.For`/`Task`; Python `multiprocessing` (numpy threading where appropriate); Julia `Threads.@threads`/`ThreadsX`; Engee — multithreaded Julia, GPU for neural networks.
5. **Listings.** A printed listing is a slice of a repository file, never a retype: the file's header comment carries the section reference (`ch9 sec 9.1`-style), the book caption names the file, and Appendix D of the book maps every listing number to its file. Where a section's Julia file is itself printed, the Engee notebook's heading cell quotes the book listing number (`# Listing 9.2 — ...`; `# Листинг 9.2 — ...` in the Russian mirror).
6. **Dependencies.** C# — no external NuGet packages (own numerics classes in `common/csharp`); Python — NumPy/SciPy/matplotlib (+PyTorch in ch. 8, 10); Julia — packages per Appendix A; Engee — Community scripts / own scripts.
7. **Bilingual mirror.** `Репозиторий/` replicates this tree with Russian comments and localized string literals only; structural divergence between the mirrors is a defect. Sync both when editing either.

## Chapter ↔ section ↔ folder map

Appendix D of the book maps listing numbers to repository files.

## Section README map

<!-- README-TOC-START -->
One README per section, with frozen reference values, run commands and cross-platform checksums:

**Chapter 2 — Indirect Methods**

- [sec2_1_brachistochrone — safeguarded Newton shooting on the brachistochrone](ch02_indirect/sec2_1_brachistochrone/README.md)
- [sec2_2_zermelo — bang–bang Zermelo navigation with a singular cruise arc](ch02_indirect/sec2_2_zermelo/README.md)
- [sec2_3_goddard — Goddard rocket ascent by indirect shooting](ch02_indirect/sec2_3_goddard/README.md)
- [sec2_4_numerics — fixed and adaptive integration behind the shooting residuals](ch02_indirect/sec2_4_numerics/README.md)

**Chapter 3 — Dynamic Programming on Grids**

- [Finite-horizon pendulum dynamic programming](ch03_dp/sec3_1_pendulum/README.md)
- [Differential-drive robot on a finite graph](ch03_dp/sec3_2_diffrobot/README.md)
- [Finite-horizon CSTR example](ch03_dp/sec3_3_cstr/README.md)
- [Periodic Bellman sweep scaling](ch03_dp/sec3_4_scaling/README.md)

**Chapter 4 — Linear-Quadratic Regulation**

- [Section 4.1 — LQR stabilization of the cart–pendulum (discrete-time LQR, ZOH)](ch04_lqr/sec4_1_cartpole/README.md)
- [Section 4.2 — LQG: Kalman filter, EKF, stochastic closed loop](ch04_lqr/sec4_2_lqg/README.md)
- [Section 4.3 — Satellite: attitude LQR (main) + Clohessy–Wiltshire orbit stabilization (exercise)](ch04_lqr/sec4_3_satellite/README.md)
- [sec4_4_extensions — LQR extensions for the cart-pendulum](ch04_lqr/sec4_4_extensions/README.md)

**Chapter 5 — Direct Methods**

- [sec5_1 — Cart-pole swing-up by direct collocation](ch05_direct/sec5_1_cartpole/README.md)
- [sec5_2_goddard_cstr — state constraints in the NLP (Goddard + CSTR)](ch05_direct/sec5_2_goddard_cstr/README.md)
- [sec5_3 — The IP-Newton engine itself: validation, central path, sparsity](ch05_direct/sec5_3_ip_newton/README.md)
- [sec5_4_identification — pendulum parameter identification as an NLP (Gauss-Newton IPM)](ch05_direct/sec5_4_identification/README.md)

**Chapter 6 — Real-Time Optimal Control and MPC**

- [sec6_1_cstr — nonlinear MPC of the reactor](ch06_mpc/sec6_1_cstr/README.md)
- [sec6_2_cartpole — constrained linear MPC as a quadratic program](ch06_mpc/sec6_2_cartpole/README.md)
- [sec6_3_timing — what one MPC step costs (the real-time budget)](ch06_mpc/sec6_3_timing/README.md)
- [sec6_4_realtime_arch — the real-time loop architecture](ch06_mpc/sec6_4_realtime_arch/README.md)

**Chapter 7 — Robust and Stochastic Optimal Control**

- [sec7_1_scenarios — scenario optimization of the reactor](ch07_robust/sec7_1_scenarios/README.md)
- [sec7_2_tube_mpc — tube MPC: nominal loop plus error feedback](ch07_robust/sec7_2_tube_mpc/README.md)
- [sec7_3_merton_ramsey — Merton's portfolio and Ramsey's growth model](ch07_robust/sec7_3_merton_ramsey/README.md)

**Chapter 8 — Learning-Based Control: ADP and RL**

- [sec8_1_fvi — fitted value iteration for the pendulum](ch08_adp_rl/sec8_1_fvi/README.md)
- [sec8_2_actor_critic — imitation, then actor-critic fine-tuning](ch08_adp_rl/sec8_2_actor_critic/README.md)
- [sec8_3_transfer — policy transfer and a surrogate dynamics model](ch08_adp_rl/sec8_3_transfer/README.md)

**Chapter 9 — Consensus-Based Optimization**

- [Section 9.1 — CBO on the Rastrigin and Ackley benchmarks](ch09_cbo/sec9_1_benchmarks/README.md)
- [Section 9.2 — CBO on a polynomial thrust parameterization of Goddard](ch09_cbo/sec9_2_goddard_params/README.md)
- [Section 9.3 — Statistics of success (M = 100 runs, 5-D benchmarks)](ch09_cbo/sec9_3_stats/README.md)

**Chapter 10 — Combined Learning-and-Control**

- [sec10_1_identification — hybrid robot model by residual learning](ch10_clc/sec10_1_identification/README.md)
- [sec10_2_optimal_control — minimum-time planning on the hybrid model](ch10_clc/sec10_2_optimal_control/README.md)
- [sec10_3_engee_verification — Engee verification of the hybrid closed loop](ch10_clc/sec10_3_engee_verification/README.md)
- [sec10_4_cstr — the CLC pipeline for the CSTR](ch10_clc/sec10_4_cstr/README.md)
<!-- README-TOC-END -->
