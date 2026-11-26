"""Generate the SHARED noise realizations for the LQG Monte-Carlo ensemble (SPEC 2.3).

All three platform programs (Python / Julia / C#) READ these CSV files; no platform
generates randomness at run time, which makes the ensemble bit-reproducible.

Draw order (EXACT convention, do not change):
    rng = numpy.random.default_rng(20260704)
    for run in 1..32:
        dist = rng.normal(0.0, 0.5, 1000)        # force disturbance d[k], N, one per step
        xn   = rng.normal(0.0, 0.01, 1000)       # measurement noise on x, m
        phin = rng.normal(0.0, 0.01, 1000)       # measurement noise on phi, rad
i.e. per run the disturbance array is drawn first, then the x-noise array, then the
phi-noise array. The generator must be run ONCE; re-running with the same seed and
the same numpy version reproduces byte-identical files.

Files (written to <output>/noise/):
    run{01..32}_dist.csv : header "d", 1000 rows, one value per row (%.17e)
    run{01..32}_meas.csv : header "x_noise,phi_noise", 1000 rows, two values per row
"""
import argparse
import os

import numpy as np

SEED = 20260704
SIG_D = 0.5      # N, force disturbance std
SIG_X = 0.01     # m, position measurement noise std
SIG_PHI = 0.01   # rad, angle measurement noise std
N_STEPS = 1000   # T = 10 s at dt = 0.01 s
M_RUNS = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="../results", help="results root; noise goes to <output>/noise")
    args = ap.parse_args()
    noise_dir = os.path.join(args.output, "noise")
    os.makedirs(noise_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)
    # Exact draw order per run: dist array, then x-noise array, then phi-noise array.
    for run in range(1, M_RUNS + 1):
        dist = rng.normal(0.0, SIG_D, N_STEPS)
        xn = rng.normal(0.0, SIG_X, N_STEPS)
        phin = rng.normal(0.0, SIG_PHI, N_STEPS)
        np.savetxt(os.path.join(noise_dir, f"run{run:02d}_dist.csv"), dist,
                   delimiter=",", header="d", comments="", fmt="%.17e")
        meas = np.column_stack([xn, phin])
        np.savetxt(os.path.join(noise_dir, f"run{run:02d}_meas.csv"), meas,
                   delimiter=",", header="x_noise,phi_noise", comments="", fmt="%.17e")
    print(f"generated {M_RUNS} dist + {M_RUNS} meas files in {noise_dir}")


if __name__ == "__main__":
    main()
