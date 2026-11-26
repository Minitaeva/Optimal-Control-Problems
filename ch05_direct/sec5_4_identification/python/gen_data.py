"""Generate the noisy pendulum measurement data for sec5_4 (FIXED protocol,
_work/ch05/SPEC.md section 4). The file is generated ONCE on this machine and
then READ by all three platforms (same protocol as the ch4 noise data).

Model (theta from the DOWNWARD rest position, no cart):
    theta'' = -G*sin(theta) - B*theta',   true G = 19.62 [1/s^2], B = 0.35 [1/s].
Data: theta(0) = 1.2 rad, theta'(0) = 0; RK4 with dt = 0.01 s over T = 8 s
(800 steps); every 10th sample kept -> 81 points at t = 0, 0.1, ..., 8.0 s.
Measurement noise drawn AT the kept samples with numpy default_rng(seed=20260704),
draw order fixed: one theta-noise array N(0, 0.005^2), then one dottheta-noise
array N(0, 0.02^2) (one array per call).
Output: results/data_theta.csv, header time,theta,dottheta, %.12e.
"""
import json
import os

import numpy as np

G_TRUE, B_TRUE = 19.62, 0.35
THETA0, OM0 = 1.2, 0.0
DT_DATA, T_END = 0.01, 8.0
SIG_TH, SIG_OM = 0.005, 0.02
SEED = 20260704


def rhs(theta, om):
    return om, -G_TRUE * np.sin(theta) - B_TRUE * om


def rk4_step(theta, om, h):
    k1t, k1o = rhs(theta, om)
    k2t, k2o = rhs(theta + 0.5 * h * k1t, om + 0.5 * h * k1o)
    k3t, k3o = rhs(theta + 0.5 * h * k2t, om + 0.5 * h * k2o)
    k4t, k4o = rhs(theta + h * k3t, om + h * k3o)
    theta = theta + h * (k1t + 2 * k2t + 2 * k3t + k4t) / 6.0
    om = om + h * (k1o + 2 * k2o + 2 * k3o + k4o) / 6.0
    return theta, om


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "..", "results")
    os.makedirs(outdir, exist_ok=True)

    n_steps = int(round(T_END / DT_DATA))  # 800
    theta, om = THETA0, OM0
    keep_t, keep_th, keep_om = [], [], []
    for k in range(n_steps + 1):
        if k % 10 == 0:  # every 10th sample kept: 81 points
            keep_t.append(k * DT_DATA)
            keep_th.append(theta)
            keep_om.append(om)
        if k < n_steps:
            theta, om = rk4_step(theta, om, DT_DATA)
    keep_th = np.array(keep_th)
    keep_om = np.array(keep_om)
    assert keep_th.size == 81

    rng = np.random.default_rng(SEED)
    th_meas = keep_th + rng.normal(0.0, SIG_TH, keep_th.size)   # theta-noise array
    om_meas = keep_om + rng.normal(0.0, SIG_OM, keep_om.size)   # dottheta-noise array

    arr = np.column_stack([np.array(keep_t), th_meas, om_meas])
    path = os.path.join(outdir, "data_theta.csv")
    np.savetxt(path, arr, delimiter=",", header="time,theta,dottheta",
               comments="", fmt="%.12e")
    chk = float(th_meas.sum() + om_meas.sum())
    print(f"data_theta.csv written: {arr.shape[0]} rows, "
          f"meas_checksum={chk:.12f}")
    with open(os.path.join(outdir, "data_gen_info.json"), "w") as f:
        json.dump({"seed": SEED, "G_true": G_TRUE, "B_true": B_TRUE,
                   "sigma_theta": SIG_TH, "sigma_dottheta": SIG_OM,
                   "rows": int(arr.shape[0]), "meas_checksum": chk}, f, indent=2)


if __name__ == "__main__":
    main()
