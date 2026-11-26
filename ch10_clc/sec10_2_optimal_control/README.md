# sec10_2_optimal_control — minimum-time planning on the hybrid model

Grid (20 x 14 x 4 headings) minimum-time planning on the hybrid one-step map
of sec10_1 (transitions from cell-center representatives; blocked landings
forbidden). Value iteration (ch3 Bellman sweeps) yields V and the greedy
policy for the hybrid planner (f_nom + RNN) and the nominal planner (f_nom
only). Model plans follow the table path; verification on the twin truth
plant: open-loop program execution and closed-loop grid feedback from START
and from 32 random free starts (ch8 stream protocol).

Platforms: `python/planning_hybrid.py` (torch residual),
`julia/planning_hybrid.jl` (Flux residual), `csharp/` (own MLP),
`engee/planning_hybrid.ngscript`.

Agreement: the V-tables `values_*.csv` are BIT-IDENTICAL across the three
platforms (max |diff| = 0.0); all ensemble counts and step sums match exactly.

Key results: 468/3360 transition entries differ; V(START) 31 (hybrid) vs 33
(nominal); V-field: hybrid better in 677 states, worse in 67, equal 292;
closed-loop on truth from START: hybrid reaches the goal in 29 steps, nominal
hits a wall at step 18; ensemble 32 starts: hybrid 11/32 vs nominal 6/32.
Open-loop programs fail for both planners (the lesson: in a drifting arena
the grid feedback, not the program, does the work).
