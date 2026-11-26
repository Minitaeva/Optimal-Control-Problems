# Differential-drive robot on a finite graph

The state is `(x, y, h)`, with `x=0..19`, `y=0..13`, and heading `h=0,1,2,3` for east, north, west, and south. The point robot starts at `(1,1,0)` and the goal is cell `(18,12)` at any heading. Obstacles are the unit cells `(9,y)` for `0<=y<=10`, except `y=7`, and `(14,y)` for `3<=y<=13`, except `y=10`.

One action costs one second and either moves one grid cell forward or rotates in place by 90 degrees. This corresponds to wheel commands with translational velocity 1 cell/s and angular velocity 0, or zero translation and angular velocity ±π/2 rad/s. Forward transitions outside the grid or into an obstacle are prohibited. The robot is a point: obstacle clearance and nonzero turning radii are not represented. The goal is absorbing. Synchronous Bellman iteration starts with zero at goal states and infinity (represented by 1,000,000) elsewhere; actions are considered in the fixed order forward, left, right.

A* uses the **same directed graph and costs**, with the Manhattan distance in cells as a consistent lower bound. Consequently the equality of costs is a discrete graph check, not a claim of continuous-space optimality. The Python calculation also reconstructs the policy and independently integrates each primitive with 100 substeps, checking each endpoint and obstacle cell.

Run `python python/robot_dp.py`, `dotnet run -c Release --project csharp/Robot.csproj`, and `julia --threads=8 julia/robot_dp.jl`. Timings use three runs and include creation of Python worker processes; the Julia 8-worker case requires at least eight Julia threads and is skipped otherwise. Compare the complete arrays, not just their sums; 1/2/4/8 worker arrays must coincide within each language. The environment is shared with other work, so times are measurements, not deterministic reference values. Plot with `python python/plot_robot.py` after running Python.

The Engee notebook `engee/robot_dp.ngscript` contains exactly the executable Julia source. It has not yet been run in Engee. No `.engee` block model is claimed for this section.
