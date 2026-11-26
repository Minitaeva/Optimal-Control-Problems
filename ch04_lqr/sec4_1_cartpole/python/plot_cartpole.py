"""Figures for sec4_1: closed-loop LQR responses and the Q/R weight family."""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cartpole_lqr as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "..", "..", "..", "figures", "ch04"))
    ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                      "..", "results"))
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)

    d = np.loadtxt(os.path.join(args.results, "traj_python.csv"), delimiter=",", skiprows=1)
    t, phi, u = d[:, 0], d[:, 3], d[:, 5]

    fig, ax = plt.subplots(2, 1, figsize=(6.0, 4.6), sharex=True)
    ax[0].plot(t, np.degrees(phi), label=r"$\varphi(t)$, deg")
    ax[0].plot(t, d[:, 2], label=r"$\dot\varphi(t)$, rad/s")
    ax[0].plot(t, d[:, 1], label=r"$x(t)$, m")
    ax[0].set_ylabel("state")
    ax[0].legend(loc="upper right", fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(t, u, "k")
    ax[1].axhline(C.USAT, color="r", ls="--", lw=0.8)
    ax[1].axhline(-C.USAT, color="r", ls="--", lw=0.8)
    ax[1].set_ylabel(r"$u(t)$, N")
    ax[1].set_xlabel("t, s")
    ax[1].grid(alpha=0.3)
    fig.suptitle("Cart-pendulum: discrete LQR, $Q=\\mathrm{diag}(1,0.1,10,0.1)$, $R=1$")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "cartpole_states.png"), dpi=200)
    plt.close(fig)

    # Q/R family: closed-loop phi(t) for three representative pairs
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for (q, r), (col, lsty) in zip([(0.1, 1.0), (1.0, 1.0), (10.0, 0.1)],
                                   [("#1f77b4", "-"), ("k", "-"), ("#d62728", "--")]):
        Ad, Bd, Qd, Rd = C.discretize(*C.linear_ab(), q * C.Q, np.array([[r]]), C.DT_RIC)
        _, K, _ = C.dare(Ad, Bd, Qd, Rd)
        ts, xs, us, J = C.rollout(K, C.X0)
        ax.plot(ts, np.degrees(xs[:, 2]), linestyle=lsty, color=col, lw=1.4,
                label=f"q={q:g}, r={r:g}")
    ax.set_xlabel("t, s")
    ax.set_ylabel(r"$\varphi$, deg")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "cartpole_qr_family.png"), dpi=200)
    plt.close(fig)
    print("figures written to", args.figures)


if __name__ == "__main__":
    main()
