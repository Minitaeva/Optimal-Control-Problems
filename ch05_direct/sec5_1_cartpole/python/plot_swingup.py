"""Figure: minimum-energy swing-up profiles (production Ipopt trapezoid solution)."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--figures", default=os.path.join(HERE, "..", "..", "..", "..", "figures", "ch05"))
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    d = np.loadtxt(os.path.join(args.results, "ipopt_trapezoid.csv"), delimiter=",", skiprows=1)
    fig, ax = plt.subplots(2, 1, figsize=(6.2, 4.8), sharex=True)
    ax[0].plot(d[:, 0], np.degrees(d[:, 3]), "k", label=r"$\varphi(t)$, deg")
    ax[0].plot(d[:, 0], np.degrees(d[:, 2] + np.pi), "--", color="#d62728",
               label=r"$\varphi+180^{\circ}$ unwrapped")
    ax[0].plot(d[:, 0], d[:, 0], ":", color="#7f7f7f", lw=0.8)
    ax[0].set_ylabel("pole angle, deg")
    ax[0].legend(fontsize=8, loc="upper left")
    ax[0].grid(alpha=0.3)
    ax[1].plot(d[:, 0], d[:, 1], color="#1f77b4", label="cart x(t)")
    ax[1].plot(d[:, 0], d[:, 5], "k", label="u(t)")
    ax[1].axhline(10, color="r", ls="--", lw=0.8)
    ax[1].axhline(-10, color="r", ls="--", lw=0.8)
    ax[1].set_xlabel("t, s")
    ax[1].set_ylabel("position / force")
    ax[1].legend(fontsize=8, loc="upper left")
    ax[1].grid(alpha=0.3)
    fig.suptitle("Minimum-energy swing-up, tf = 4 s (trapezoidal, Ipopt)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.figures, "swingup_profiles.png"), dpi=200)
    plt.close(fig)
    print("written", args.figures)


if __name__ == "__main__":
    main()
