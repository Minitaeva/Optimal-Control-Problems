# -*- coding: utf-8 -*-
"""Figures for section 2.3 (Goddard ascent) -- style mirrors section 2.2.

Reads ../summary.json for the measured Pool speedups and re-solves the main
problem via the sibling goddard.py module (deterministic, ~seconds) for the
dense trajectory with sigma(t) and sigma_dot(t).  Produces, at 150 dpi:
    goddard_states.{pdf,png}     -- 2x2 panel h(t), v(t), m(t), T(t), t1/t2 marked
    goddard_switching.{pdf,png}  -- sigma(t), sigma_dot(t); tangential touch at t1,
                                    forced jump of sigma_dot at t2
    goddard_speedup.{pdf,png}    -- measured speedup vs P with ideal line
Run after `python goddard.py` (needs ../summary.json).
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # sibling goddard.py

import goddard as G   # noqa: E402


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(os.path.join(os.path.dirname(HERE), "summary.json")) as f:
        summary = json.load(f)
    t1, t2 = summary["t1"], summary["t2"]

    # ---- dense trace of the converged solution ----
    z, _, _, ok = G.newton(G.Z0)
    assert ok, "main solve did not converge"
    rows = G.dense_trace(z, G.SPU_TRACE)
    tt = [r[0] for r in rows]
    hh = [r[1] for r in rows]
    vv = [r[2] for r in rows]
    mm = [r[3] for r in rows]
    TT = [r[4] for r in rows]
    sg = [r[5] for r in rows]
    sd = [r[6] for r in rows]

    # ---- fig 1: states, 2x2 ----
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(8, 6))
    for ax, y, lab in ((ax1, hh, r"$h(t)$"),
                       (ax2, vv, r"$v(t)$"),
                       (ax3, mm, r"$m(t)$"),
                       (ax4, TT, r"$T(t)$")):
        ax.plot(tt, y, "b-", lw=1.2)
        ax.axvline(t1, color="r", ls="--", lw=1)
        ax.axvline(t2, color="r", ls="--", lw=1)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    ax1.set_title("Goddard ascent: bang-singular-coast structure")
    ax3.set_xlabel("t")
    ax4.set_xlabel("t")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"goddard_states.{ext}"), dpi=150)
    plt.close(fig)

    # ---- fig 2: switching function ----
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
    ax1.plot(tt, sg, "g-", lw=1.2)
    ax1.axvline(t1, color="r", ls="--", lw=1)
    ax1.axvline(t2, color="r", ls="--", lw=1)
    ax1.axhline(0.0, color="k", lw=0.5)
    ax1.annotate("tangential touch\n$\\sigma=\\dot{\\sigma}=0$", xy=(t1, 0.0),
                 xytext=(t1 + 0.03, -0.1), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))
    ax1.set_ylabel(r"$\sigma(t)$")
    ax1.set_title("switching function: tangential entry, forced exit at fuel exhaustion")
    ax1.grid(alpha=0.3)
    ax2.plot(tt, sd, "m-", lw=1.2)
    ax2.axvline(t1, color="r", ls="--", lw=1)
    ax2.axvline(t2, color="r", ls="--", lw=1)
    ax2.annotate("forced jump of $\\dot{\\sigma}$ at $t_2$\n(control leaves the singular surface)",
                 xy=(t2, sd[int(len(sd) * t2 / max(tt))]), xytext=(t2 + 0.03, 0.0),
                 fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.8))
    ax2.set_ylabel(r"$\dot{\sigma}(t)$")
    ax2.set_xlabel("t")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"goddard_switching.{ext}"), dpi=150)
    plt.close(fig)

    # ---- fig 3: speedup ----
    speed = summary["speedup"]
    Ps = sorted(int(p) for p in speed)
    ts = [speed[str(p)] for p in Ps]
    sp = [ts[0] / t for t in ts]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(Ps, sp, "o-", lw=1.5, color="darkorange", label="measured")
    ax.plot(Ps, Ps, "k--", lw=1, label="ideal")
    for P, s in zip(Ps, sp):
        ax.annotate(f"{s:.2f}x", (P, s), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
    if any(sp[i + 1] < sp[i] for i in range(len(sp) - 1)):
        ax.annotate("IPC inversion: overhead-bound kernel,\nmore workers hurt on this machine",
                    xy=(0.3, 0.25), xycoords="axes fraction", fontsize=8)
    ax.set_xlabel("P (Pool workers)")
    ax.set_ylabel("speedup vs P=1")
    ax.set_title("ensemble solve: measured speedup (Python)")
    ax.set_xticks(Ps)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(HERE, f"goddard_speedup.{ext}"), dpi=150)
    plt.close(fig)

    print("figures written to", HERE)


if __name__ == "__main__":
    main()
