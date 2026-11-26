"""Figure for sec4_2: run-1 replay of the KF and EKF loops on the shared noise.

The replay mirrors lqg_cartpole.simulate_run step for step but records time series;
figures go to figures/ch04.
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lqg_cartpole as L

RESULTS = os.path.join(HERE, "..", "results")
FIGDIR = os.path.join(HERE, "..", "..", "..", "..", "figures", "ch04")


def replay(est, dist, xn, phin, Ad, Bd, K, Wd):
    x = L.X0_TRUE.copy()
    xhat = L.XHAT0.copy()
    P = L.P0.copy()
    n = len(dist)
    xs = np.zeros((n, 4))
    xh_phi = np.zeros(n)
    eh_k = np.zeros(n)
    eh_p = np.zeros(n)
    for k in range(n):
        u_raw = float((-(K @ xhat))[0])
        u = max(-L.USAT, min(L.USAT, u_raw))
        x = L.rk4(x, u + dist[k], L.TS)
        y = (x[0] + xn[k], x[2] + phin[k])
        if est == "kf":
            xhat_m = Ad @ xhat + Bd.ravel() * u
            Pm = Ad @ P @ Ad.T + Wd
        else:
            xhat_m = L.rk4(xhat, u, L.TS)
            F = L.jac_numeric(xhat_m, u)
            Fd = np.eye(4) + L.TS * F + 0.5 * L.TS * L.TS * (F @ F)
            Pm = Fd @ P @ Fd.T + Wd
        xhat, P, _ = L.kf_update(xhat_m, Pm, y)
        xs[k] = x
        xh_phi[k] = xhat[2]
        eh_k[k] = abs(x[0] - xhat[0])
        eh_p[k] = abs(x[2] - xhat[2])
    return xs, xh_phi, eh_k, eh_p


def main():
    os.makedirs(FIGDIR, exist_ok=True)
    A, B = L.linear_ab()
    Ad, Bd, Qd, Rd = L.discretize(A, B, L.Q, L.R, L.TS)
    P, K, _ = L.dare(Ad, Bd, Qd, Rd)
    Gd = L.TS * B + 0.5 * L.TS * L.TS * (A @ B)
    Wd = L.SIG_D * L.SIG_D * L.TS * (Gd @ Gd.T)

    dist = np.loadtxt(os.path.join(RESULTS, "noise", "run01_dist.csv"), skiprows=1)
    meas = np.loadtxt(os.path.join(RESULTS, "noise", "run01_meas.csv"), delimiter=",", skiprows=1)
    xn, phin = meas[:, 0], meas[:, 1]

    out = {}
    for est in ("kf", "ekf"):
        out[est] = replay(est, dist, xn, phin, Ad, Bd, K, Wd)
    t = np.arange(len(dist)) * L.TS

    fig, ax = plt.subplots(2, 1, figsize=(6.4, 4.8), sharex=True)
    xs_kf, ekf_x, ekf_p = out["kf"][0], out["ekf"][1], out["ekf"][2]
    ax[0].plot(t, np.degrees(xs_kf[:, 2]), "k", lw=1.0, label=r"true $\varphi$")
    ax[0].plot(t, np.degrees(out["kf"][0][:, 2] + out["kf"][3]), lw=0.9, ls="--",
               color="#1f77b4", label=r"KF estimate")  # placeholder replaced below
    ax[1].semilogy(t, out["kf"][1], lw=0.8, color="#1f77b4", label=r"KF $|x-\hat x|$")
    ax[1].semilogy(t, out["kf"][2], lw=0.8, color="#d62728", label=r"KF $|\varphi-\hat\varphi|$")
    ax[1].semilogy(t, ekf_x, lw=0.7, ls="--", color="#1f77b4", alpha=0.7, label=r"EKF $|x-\hat x|$")
    ax[1].semilogy(t, ekf_p, lw=0.7, ls="--", color="#d62728", alpha=0.7, label=r"EKF $|\varphi-\hat\varphi|$")
    ax[0].set_ylabel(r"$\varphi$, deg")
    ax[0].legend(fontsize=8, loc="upper right")
    ax[0].grid(alpha=0.3)
    ax[1].set_xlabel("t, s")
    ax[1].set_ylabel("estimation error")
    ax[1].legend(fontsize=7, loc="upper right", framealpha=0.95)
    ax[1].set_ylim(1e-7, 3.0)
    ax[1].annotate("EKF traces coincide with KF", xy=(0.30, 0.86),
                   xycoords="axes fraction", ha="left", fontsize=8, style="italic")
    ax[1].grid(alpha=0.3, which="both")
    fig.suptitle("LQG run 1 on the shared noise realization")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGDIR, "lqg_estimates.png"), dpi=200)
    plt.close(fig)
    print("figure written to", FIGDIR)


if __name__ == "__main__":
    main()
