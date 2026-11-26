"""Figures for sec4_4: finite-horizon gains, tracking, gain scheduling."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default=os.path.join(here, "..", "..", "..", "..", "figures", "ch04"))
    ap.add_argument("--results", default=os.path.join(here, "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)

    # Finite horizon: gain profile + phi comparison of the three modes
    fh = np.loadtxt(os.path.join(args.results, "traj_fh_python.csv"), delimiter=",", skiprows=1)
    t = fh[:, 0]
    # reconstruct K[k] profile from the section's DARE (fast, deterministic)
    import sys
    sys.path.insert(0, os.path.join(here))
    from extensions_cartpole import TS, NFH, QF, Q, R, M0, linear_ab, discretize, finite_horizon, dare
    A0, B0 = linear_ab(M0)
    Ad, Bd, Qd, Rd = discretize(A0, B0, Q, R, TS)
    _, Kinf = dare(Ad, Bd, Qd, Rd)
    _, K = finite_horizon(Ad, Bd, Qd, Rd, TS * QF, NFH)
    Kk = np.array([K[min(k, NFH - 1)].ravel() for k in range(NFH)])

    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
    labels = [r"$K_1$", r"$K_2$", r"$K_3$", r"$K_4$"]
    for j in range(4):
        ax[0].plot(t[:NFH], Kk[:, j], lw=0.9, label=labels[j])
        ax[0].axhline(float(Kinf[0, j]), color=f"C{j}", ls=":", lw=0.8)
    ax[0].set_xlabel("t, s")
    ax[0].set_ylabel("gain components")
    ax[0].legend(fontsize=8, ncol=2)
    ax[0].set_title("finite-horizon gains $K[k]$ (dots: $K_\\infty$)")
    ax[0].grid(alpha=0.3)
    ax[1].plot(t, np.degrees(fh[:, 3]), "k", label="time-varying")
    ax[1].plot(t, np.degrees(fh[:, 5]), "--", color="#d62728", label="receding ($K[0]$ const)")
    ax[1].plot(t, np.degrees(fh[:, 6]), ":", color="#1f77b4", label="infinite horizon")
    ax[1].set_xlabel("t, s")
    ax[1].set_ylabel(r"$\varphi$, deg")
    ax[1].legend(fontsize=8)
    ax[1].set_title("closed-loop pole angle")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "extensions_fh.png"), dpi=200)
    plt.close(fig)

    # Tracking
    tr = np.loadtxt(os.path.join(args.results, "traj_track_python.csv"), delimiter=",", skiprows=1)
    fig, ax = plt.subplots(2, 1, figsize=(6.0, 4.4), sharex=True)
    ax[0].plot(tr[:, 0], tr[:, 1], "k", label=r"$x(t)$")
    ax[0].plot(tr[:, 0], 0.5 * np.sin(0.5 * tr[:, 0]), "C1--", label=r"$x_r(t)$")
    ax[0].set_ylabel("cart position, m")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(tr[:, 0], np.degrees(tr[:, 3]), "k")
    ax[1].set_ylabel(r"$\varphi$, deg")
    ax[1].set_xlabel("t, s")
    ax[1].grid(alpha=0.3)
    fig.suptitle("tracking LQR: cart follows $x_r=0.5\\sin(0.5t)$")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "extensions_track.png"), dpi=200)
    plt.close(fig)

    # Gain scheduling: K(M) family + scenario comparison
    g = np.loadtxt(os.path.join(args.results, "sched_gains_python.csv"), delimiter=",", skiprows=1)
    sc = np.loadtxt(os.path.join(args.results, "traj_sched_python.csv"), delimiter=",", skiprows=1)
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 3.2))
    for j, lab in enumerate([r"$K_1$", r"$K_2$", r"$K_3$", r"$K_4$"]):
        ax[0].plot(g[:, 0], g[:, j + 1], "o-", lw=0.9, ms=3, label=lab)
    ax[0].set_xlabel("payload mass M, kg")
    ax[0].set_ylabel("scheduled gain")
    ax[0].legend(fontsize=8)
    ax[0].set_title("DARE gains over the mass family")
    ax[0].grid(alpha=0.3)
    ax[1].plot(sc[:, 0], np.degrees(sc[:, 3]), "k", label=r"fixed $K(M=1)$")
    ax[1].plot(sc[:, 0], np.degrees(sc[:, 5]), "--", color="#1f77b4", label="scheduled $K(M(t))$")
    ax[1].set_xlabel("t, s")
    ax[1].set_ylabel(r"$\varphi$, deg")
    ax[1].legend(fontsize=8)
    ax[1].set_title("mass steps 1.0→2.0→0.5 kg at t=2, 4 s")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "extensions_sched.png"), dpi=200)
    plt.close(fig)
    print("figures written to", args.figures)


if __name__ == "__main__":
    main()
