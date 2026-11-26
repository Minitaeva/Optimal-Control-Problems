# Исходный код из книги «Optimal Control Problems: Theory, Computation, and Applications in Dynamic Systems. Modern Approaches, Parallel Computing, and Example Models in C#, Python, Julia, and Engee»

[English version](README.md)

[![DOI архива Zenodo для всех версий](https://img.shields.io/badge/DOI%20archive-10.5281%2Fzenodo.24556494-007ec6?style=flat-square)](https://doi.org/10.5281/zenodo.24556494)
[![Последний релиз](https://img.shields.io/github/v/release/Minitaeva/Optimal-Control-Problems?style=flat-square&color=6f42c1)](https://github.com/Minitaeva/Optimal-Control-Problems/releases/latest)
[![Лицензия MIT](https://img.shields.io/github/license/Minitaeva/Optimal-Control-Problems?style=flat-square&color=22863a)](LICENSE)

Здесь собран весь исходный код глав 2–10. В тексте книги даны листинги из этих файлов. В подписи к каждому листингу указан относительный путь к исходному файлу.

Код с русскими комментариями и русскоязычные README разделов находятся в отдельном [русском репозитории](https://github.com/Minitaeva/Optimal-Control-Problems-RU). Относительные пути совпадают в обоих репозиториях.

## Структура

```
./
  ch02_indirect/           # глава → раздел → платформа
    sec2_1_brachistochrone/{csharp,python,julia,engee}/
    sec2_2_zermelo/{csharp,python,julia}/
    sec2_3_goddard/{csharp,python,julia}/
    sec2_4_numerics/{csharp,python,julia}/
  ch03_dp/                 # sec3_1_pendulum, sec3_2_diffrobot, sec3_3_cstr, sec3_4_scaling (все 4 платформы)
  ch04_lqr/                # sec4_1_cartpole, sec4_2_lqg, sec4_3_satellite, sec4_4_extensions (все 4)
  ch05_direct/             # sec5_1_cartpole, sec5_2_goddard_cstr, sec5_3_ip_newton, sec5_4_identification (все 4)
  ch06_mpc/                # sec6_1_cstr, sec6_2_cartpole, sec6_3_timing, sec6_4_realtime_arch (все 4)
  ch07_robust/             # sec7_1_scenarios, sec7_2_tube_mpc, sec7_3_merton_ramsey (все 4)
  ch08_adp_rl/             # sec8_1_fvi, sec8_2_actor_critic, sec8_3_transfer (все 4)
  ch09_cbo/                # sec9_1_benchmarks, sec9_2_goddard_params, sec9_3_stats (все 4)
  ch10_clc/                # sec10_1_identification, sec10_2_optimal_control, sec10_3_engee_verification, sec10_4_cstr (все 4, включая C#)
```

Папка `engee/` может содержать скрипты `.ngscript`, файлы моделей `.engee` или описания блочных моделей со снимком схемы и скриптом настройки. Для примеров из Engee Community приводится ссылка на проект в каталоге и, где применимо, локальный скрипт восстановления.

## Конвенции

1. **Один раздел = одна модель.** Параметры модели — в общем модуле (`model_*.py` / `Model*.cs` / `model_*.jl`), чтобы реализации платформ трактовали задачу идентично.
2. **Эталонные значения.** Каждый расчёт выводит итоговое J (и траекторию в CSV в `results/` внутри раздела) — они сверяются между платформами (допуск указан в главе).
3. **Детерминизм.** Все seed фиксированы константами в коде; параллельные редукции — с явным порядком агрегации.
4. **Параллелизм.** В каждом разделе обязательны: последовательная версия, параллельная версия и замер speedup (число потоков 1/2/4/8) с сохранением результата в `results/speedup_*.csv`. Инструменты: C# — `Parallel.For`/`Task`; Python — `multiprocessing` (numpy-потоки — где уместно); Julia — `Threads.@threads`/`ThreadsX`; Engee — многопоточный Julia, GPU для нейросетей.
5. **Листинги.** Книжный листинг = срез файла репозитория, не перепечатка: заголовок файла несёт ссылку на раздел (в формате «гл. 9 сек. 9.1»), подпись листинга в книге называет файл, а приложение D книги сопоставляет номер каждого листинга его файлу. Если Julia-файл раздела сам печатается в книге, заголовочная ячейка Engee-ноутбука цитирует номер книжного листинга (`# Листинг 9.2 — …`; в английском дереве — `# Listing 9.2 — …`).
6. **Зависимости.** Примеры на C# используют собственные численные процедуры без внешних пакетов NuGet. В Python используются NumPy, SciPy и Matplotlib, а в главах 8 и 10 также PyTorch. Пакеты Julia перечислены в приложении A. Примеры Engee используют локальные скрипты и скрипты из Community.
7. **Двуязычное зеркало.** При изменении кода сохраняйте одинаковую структуру и поведение английской и русской версий.

## Карта «глава ↔ раздел ↔ папка»

В приложении D книги приведено соответствие номеров листингов файлам репозитория.

## Карта README секций

<!-- README-TOC-START -->
Оглавление README секций (файлы этого дерева, англ.):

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
