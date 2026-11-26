# Plot notes for sec 4.3 (data in `results/`, no figures produced here)

Figures for the book (into `figures/ch04/`, PNG 200 dpi via matplotlib) can be built from
the trajectory CSVs as follows.

## Part A — attitude slew (`traj_attitude_*.csv`, columns `time,q0,q1,q2,q3,w1,w2,w3,u1,u2,u3`)
- Attitude error vs time: angle of the error quaternion
  `theta(t) = 2*acos(min(1, |q0(t)|))` — one curve; shows the 0.3 rad slew converging.
- Angular velocity components `w1,w2,w3` vs time — shows the accelerate/brake structure.
- Torque components `u1,u2,u3` vs time — visible initial saturation at ±2 N·m.
- Suggested single combined figure: `theta(t)` (left axis) and `|w|(t)` (right axis).

## Part A ensemble (printed `ens_J_sum`, plus `speedup_43_python.csv`)
- Speedup bar/line chart: `workers` vs `speedup` from the three `speedup_43_*.csv` files,
  one curve per platform, dashed line y = x as the ideal.

## Part B — CW orbit (`traj_cw_*.csv`, columns `time,x,y,z,dotx,doty,dotz,ax,ay,az`)
- Relative position components `x,y,z` vs time (metres) — decay of the initial 50 m offset.
- Relative velocity components vs time.
- Thrust `ax,ay,az` vs time (early transient, then ~0).
- 3D inertial figure: chief circle `r0*(cos(nt), sin(nt), 0)` with `n` from
  `sqrt(mu/r0^3)` and `t` the time column; deputy = chief + R_lvlh->inertial * z_rel with
  the LVLH->inertial planar rotation by orbit angle `n*t` about the cross-track axis:
  `X = (r0 + x)*cos(nt) - y*sin(nt)`, `Y = (r0 + x)*sin(nt) + y*cos(nt)`, `Z = z`.
