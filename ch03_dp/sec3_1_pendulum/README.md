# Finite-horizon pendulum dynamic programming

The angle is measured from the upright. The equations are theta' = omega and
omega' = (u - 0.1 omega + 4.905 sin(theta))/0.25. The controls are -3, 0
and 3 N m, held constant for 0.05 s. The goal is |wrapped theta| <= 0.15 rad
and |omega| <= 0.5 rad/s, with zero continuation cost. The horizon is 10 s;
terminal states outside the goal and transitions outside |omega| <= 8 receive
the finite penalty 100.

The Euler transitions use a 101-by-81 periodic-angle grid and bilinear
interpolation. Equal candidate costs within 1e-12 use the first control.
The time-dependent, discrete feedback is reconstructed by nearest grid node.
The independent rollout integrates the continuous equations with RK4
and step 0.005 s, holding each policy decision for 0.05 s. Goal entry is
checked at control update times. The grid value is not the same quantity as
the realized rollout time because interpolation and numerical dynamics differ.

Run Python from the repository root:

    python Repository/ch03_dp/sec3_1_pendulum/python/value_iteration.py --output Repository/ch03_dp/sec3_1_pendulum/results --workers 1
    python Repository/ch03_dp/sec3_1_pendulum/python/plot_results.py --results Repository/ch03_dp/sec3_1_pendulum/results --figures figures/ch03

C#: dotnet run --project Repository/ch03_dp/sec3_1_pendulum/csharp/PendulumDp.csproj -c Release -- 1
Julia: julia --startup-file=no --threads=1 Repository/ch03_dp/sec3_1_pendulum/julia/value_iteration.jl
For the scalability experiment use worker/thread counts 1, 2, 4 and 8.
The notebook code cell is exactly the Julia script. rollout.csv records
RK4 states before each step; its torque is held piecewise constant, not
linearly interpolated. Add the final simulation point separately if needed.

The Engee block model `engee/pendulum.engee` replays the torque from
`engee/rollout.csv`; it is an open-loop verification of the plant dynamics,
not a second implementation of the feedback policy. Upload the CSV to
`/user/rollout.csv` and initialize the workspace before starting the model:

    using DelimitedFiles, DataFrames
    d = readdlm("/user/rollout.csv", ',', Float64; skipstart=1)
    pendulum_torque_wa = WorkspaceArray("pendulum_torque", DataFrame(time=d[:,1], value=d[:,4]))

With Tsit5, maximum step 0.001, relative tolerance 1e-9 and absolute
tolerance 1e-10, the saved output `results/engee_pendulum_output.csv` can be
compared to RK4 with `python python/compare_engee.py`. Engee output is linearly
interpolated at the reference sample times; angle errors are wrapped modulo
2π. The maximum observed errors on the saved samples are 2.96e-6 rad and
1.24e-5 rad/s. The Engee notebook was also executed and reproduced the local
Julia value and rollout.

The first convergence check, varying only the spatial grid, gives:
51x41: V(-pi,0)=1.4773049559, arrival 1.65 s;
101x81: 1.4089250302, 1.65 s;
151x121: 1.3822902726, 1.60 s;
201x161: 1.3764544065, 1.60 s.
These values do not establish convergence to the continuous optimum.

The saved summary.json and CSV files came from the 101x81 Python run.
The C# and Julia implementations independently reproduce the initial value,
the value and policy checksums, and the RK4 trajectory endpoint:
V(-pi,0)=1.408925030207, sum(V)=20485.9354129537,
sum(initial policy codes)=8089, arrival time=1.65 s,
(theta,omega)=(-0.027456649677,0.461430899493).

The included benchmarks are exploratory: Python and C# values are medians of
three runs; Julia values are individual runs after a warm-up solve. Different
language implementations have different overheads, so do not compare these
times as matched implementation benchmarks. Other work was active and no
dedicated isolation was established. Repeat them before drawing performance
conclusions. The Julia timing includes allocations and worker synchronization.
