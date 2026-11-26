"""Figures for sec4_3: attitude slew and CW relative motion (incl. 3D orbit view)."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MU = 3.986004418e14
R0 = 7.0e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "..", "..", "..", "figures", "ch04"))
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)

    a = np.loadtxt(os.path.join(args.results, "traj_attitude_python.csv"), delimiter=",", skiprows=1)
    fig, ax = plt.subplots(3, 1, figsize=(6.0, 6.4), sharex=True)
    ang = np.degrees(2.0 * np.arccos(np.clip(np.abs(a[:, 1]), 0.0, 1.0)))
    ax[0].plot(a[:, 0], ang, "k")
    ax[0].set_ylabel(r"rotation angle, deg")
    ax[0].grid(alpha=0.3)
    ax[1].plot(a[:, 0], a[:, 5], label=r"$\omega_1$")
    ax[1].plot(a[:, 0], a[:, 6], label=r"$\omega_2$")
    ax[1].plot(a[:, 0], a[:, 7], label=r"$\omega_3$")
    ax[1].set_ylabel(r"$\omega$, rad/s")
    ax[1].legend(fontsize=8, loc="lower right")
    ax[1].grid(alpha=0.3)
    ax[2].plot(a[:, 0], a[:, 8], label=r"$u_1$")
    ax[2].plot(a[:, 0], a[:, 9], label=r"$u_2$")
    ax[2].plot(a[:, 0], a[:, 10], label=r"$u_3$")
    ax[2].set_ylabel(r"$u$, N$\cdot$m")
    ax[2].set_xlabel("t, s")
    ax[2].legend(fontsize=8, loc="lower right")
    ax[2].grid(alpha=0.3)
    fig.suptitle("Satellite rest-to-rest slew: LQR on the quaternion error state")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "satellite_attitude.png"), dpi=200)
    plt.close(fig)

    c = np.loadtxt(os.path.join(args.results, "traj_cw_python.csv"), delimiter=",", skiprows=1)
    n = np.sqrt(MU / R0**3)

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.plot(c[:, 2], c[:, 1], "k", lw=0.8)
    ax.plot(c[0, 2], c[0, 1], "o", ms=5, color="#d62728", label="start")
    ax.plot(c[-1, 2], c[-1, 1], "s", ms=4, color="#1f77b4", label="end")
    ax.set_xlabel("along-track y, m")
    ax.set_ylabel("radial x, m")
    ax.set_title("CW relative motion under LQR, two orbital periods")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.axis("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "satellite_cw.png"), dpi=200)
    plt.close(fig)

    nu = n * c[:, 0]
    rh = np.column_stack([np.cos(nu), np.sin(nu), 0 * nu])   # radial direction
    vh = np.column_stack([-np.sin(nu), np.cos(nu), 0 * nu])  # along-track direction
    chief = R0 * rh
    dep = (R0 + c[:, 1])[:, None] * rh + c[:, 2][:, None] * vh + c[:, 3][:, None] * np.array([0.0, 0.0, 1.0])
    fig = plt.figure(figsize=(6.4, 5.2))
    ax3 = fig.add_subplot(111, projection="3d")
    ax3.plot(chief[:, 0] / 1e6, chief[:, 1] / 1e6, chief[:, 2] / 1e6, "k", lw=2.0, label="chief")
    ax3.plot(dep[:, 0] / 1e6, dep[:, 1] / 1e6, dep[:, 2] / 1e6, color="#1f77b4", lw=1.0,
             ls="--", label="deputy")
    ax3.set_xlim(-8, 8); ax3.set_ylim(-8, 8); ax3.set_zlim(-8, 8)
    ax3.set_box_aspect((1, 1, 1))
    ax3.set_xlabel("X, Mm")
    ax3.set_ylabel("Y, Mm")
    ax3.set_zlabel("Z, Mm")
    ax3.legend(fontsize=8, loc="upper left")
    ax3.set_title("Inertial orbits over two periods")
    fig.savefig(os.path.join(args.figures, "satellite_cw_3d.png"), dpi=200)
    plt.close(fig)
    print("figures written to", args.figures)


if __name__ == "__main__":
    main()
