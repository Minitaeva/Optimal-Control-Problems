"""Brachistochrone: indirect method / cycloid shooting (Chapter 2, Section 2.1).

Cross-platform reference problem (Python edition).

Math (identical on all platforms, see SPEC):
  * Safeguarded Newton solve of F(tau) = (tau - sin tau) - r (1 - cos tau) = 0,
    r = x1/y1, bracket [pi, 2pi - 0.1], tau0 = pi, bisection fallback.
  * Cycloid x(tau) = a (tau - sin tau), y(tau) = a (1 - cos tau),
    a = y1/(1 - cos tau_f), minimal time T* = tau_f sqrt(a/g).
  * Independent Simpson verification quadrature along the cycloid (N = 401
    points on tau in [0, tau_f]; the raw ds/v quotient has a removable 0/0 at
    tau = 0, guarded by its limit sqrt(a/g)).
  * Straight-chord analytic time T_line.
  * One-parameter trial family y = y1 (x/x1)^alpha, time by Simpson with
    400 panels after the substitution x = x1 sin^2(phi), phi in [0, pi/2].
    The integrand is only FINITE at phi = 0 for alpha = 1; for every other
    alpha it carries an integrable singularity (phi^(alpha-1) for alpha < 1,
    phi^(1-alpha) for alpha > 1).  Following the same removable-singularity
    teaching point as for the cycloid, the exact leading profile is
    SUBTRACTED and integrated in closed form:
        alpha < 1:  p(phi) = 2 alpha sqrt(y1/(2g)) sin^(a-1) cos,  int = 2 sqrt(y1/(2g))
        alpha >= 1: p(phi) = (2 x1/sqrt(2 g y1)) sin^(1-a) cos,    int = K/(2 - a)
    The remainder g = f - p is smooth and satisfies g(0) = 0 (its true limit),
    so composite Simpson over the full 400 panels is applied to g.  For
    alpha >= 2 the descent time is infinite (non-integrable start singularity).
  * Deterministic Halton (radical inverse, bases 2 and 3) ensemble of
    M = 256 perturbed problems; checksum independent of the thread count.

Determinism: no RNG at all; every member is a pure scalar computation, so
the checksum is bit-identical for any number of processes P.

Run:  python brachistochrone.py
"""

import csv
import math
import os
import statistics
import time
from multiprocessing import Pool

import numpy as np

# ---------------------------------------------------------------------------
# Problem constants (SPEC): A = (0,0), B = (x1,y1), y positive downward.
# ---------------------------------------------------------------------------
X1 = 1.0
Y1 = 0.5
G = 9.81
R = X1 / Y1

# Newton safeguards (SPEC)
TAU0 = math.pi
BRACKET_LO = math.pi
BRACKET_HI = 2.0 * math.pi - 0.1
NEWTON_FTOL = 1e-13
NEWTON_DTOL = 1e-14
NEWTON_MAXITER = 100

# Simpson grid for the trial family (SPEC: 400 panels on phi in [0, pi/2])
NPANELS = 400
NPTS = NPANELS + 1
PHI = np.linspace(0.0, math.pi / 2.0, NPTS)
H_PHI = PHI[1] - PHI[0]
SIN_PHI = np.sin(PHI)
COS_PHI = np.cos(PHI)
SIN2_PHI = SIN_PHI * SIN_PHI

# Golden-section search (SPEC)
ALPHA_LO = 0.3
ALPHA_HI = 3.0
GOLDEN_TOL = 1e-10
GOLDEN_MAXITER = 200

# Ensemble (SPEC)
ENSEMBLE_M = 256


# ---------------------------------------------------------------------------
# Section 1: indirect method -> cycloid shooting with a safeguarded Newton.
# ---------------------------------------------------------------------------
def F(tau, r):
    """Reduced boundary-value function F(tau) = (tau - sin tau) - r (1 - cos tau)."""
    return (tau - math.sin(tau)) - r * (1.0 - math.cos(tau))


def dF(tau, r):
    """F'(tau) = (1 - cos tau) - r sin tau."""
    return (1.0 - math.cos(tau)) - r * math.sin(tau)


def solve_tau(r):
    """Safeguarded Newton: find tau_f in (BRACKET_LO, BRACKET_HI) with F(tau)=0.

    Newton step; if the iterate leaves the bracket, fall back to a bisection
    step.  Stops when |F| < 1e-13 or |delta tau| < 1e-14 (max 100 iterations).
    Returns (tau_f, history) with history = [(k, tau_k, F(tau_k)), ...].
    """
    flo = F(BRACKET_LO, r)
    fhi = F(BRACKET_HI, r)
    assert flo < 0.0, "F(lo) must be negative"
    assert fhi > 0.0, "F(hi) must be positive"
    lo = BRACKET_LO
    hi = BRACKET_HI
    tau = TAU0
    history = [(0, tau, F(tau, r))]
    for k in range(1, NEWTON_MAXITER + 1):
        tau_new = tau - F(tau, r) / dF(tau, r)
        if not (lo < tau_new < hi):
            tau_new = 0.5 * (lo + hi)  # bisection fallback (Newton left bracket)
        f_new = F(tau_new, r)
        if f_new < 0.0:
            lo = tau_new
        else:
            hi = tau_new
        history.append((k, tau_new, f_new))
        if abs(f_new) < NEWTON_FTOL or abs(tau_new - tau) < NEWTON_DTOL:
            tau = tau_new
            break
        tau = tau_new
    assert abs(F(tau, r)) < 1e-12, "Newton did not converge"
    return tau, history


def cycloid(tau, a):
    """Cycloid parametrisation x(tau) = a (tau - sin tau), y(tau) = a (1 - cos tau)."""
    x = a * (tau - math.sin(tau))
    y = a * (1.0 - math.cos(tau))
    return x, y


def min_time(tau_f, a):
    """Minimal descent time T* = tau_f sqrt(a/g)."""
    return tau_f * math.sqrt(a / G)


def time_along_cycloid_simpson(tau_f, a, npts=401):
    """Independent verification quadrature: Simpson on tau in [0, tau_f] of the
    RAW quotient ds/v = sqrt(x'^2 + y'^2) / sqrt(2 g y).

    The integrand is analytically constant (equal to sqrt(a/g)); at tau = 0
    it is a removable 0/0, guarded here by evaluating the limit at the left
    endpoint (deliberate numerical-experiment teaching point).
    """
    tau = np.linspace(0.0, tau_f, npts)
    h = tau[1] - tau[0]
    xp = a * (1.0 - np.cos(tau))
    yp = a * np.sin(tau)
    y = a * (1.0 - np.cos(tau))
    with np.errstate(divide="ignore", invalid="ignore"):
        integrand = np.sqrt(xp * xp + yp * yp) / np.sqrt(2.0 * G * y)
    integrand[0] = math.sqrt(a / G)  # limit of the removable 0/0 at tau = 0
    return (h / 3.0) * (
        integrand[0]
        + integrand[-1]
        + 4.0 * np.sum(integrand[1:-1:2])
        + 2.0 * np.sum(integrand[2:-1:2])
    )


# ---------------------------------------------------------------------------
# Section 2: benchmarks - straight chord and the trial-curve family.
# ---------------------------------------------------------------------------
def t_line(x1=X1, y1=Y1):
    """Analytic descent time along the straight chord y = (y1/x1) x."""
    k = y1 / x1
    return math.sqrt(2.0 * x1 * (1.0 + k * k) / (G * k))


def trial_family_time(alpha, x1=X1, y1=Y1):
    """Descent time of the trial curve y = y1 (x/x1)^alpha.

    Simpson with 400 panels after x = x1 sin^2(phi).  See module docstring:
    the exact singular profile at phi = 0 is integrated in closed form and the
    smooth remainder (which vanishes at phi = 0) is integrated by composite
    Simpson over all 400 panels.  Returns +inf for alpha >= 2 (infinite time).
    """
    if alpha >= 2.0:
        return math.inf
    c = alpha * y1 / x1
    kk = 2.0 * x1 / math.sqrt(2.0 * G * y1)
    with np.errstate(divide="ignore", invalid="ignore"):
        # one power + one division instead of three powers (hot loop):
        # f = kk cos(phi) sqrt(sin^(2-2a) + c^2 sin^(2a-2))
        q = np.power(SIN_PHI, 2.0 * (alpha - 1.0))
        sq = np.sqrt(q)
        f = kk * COS_PHI * np.sqrt(1.0 / q + c * c * q)
        if alpha < 1.0:
            p = kk * c * sq * COS_PHI
            p_int = kk * c / alpha            # exact: 2 sqrt(y1/(2g))
            g0 = 0.0
        else:
            p = kk * COS_PHI / sq
            p_int = kk / (2.0 - alpha)        # exact
            g0 = kk * (math.sqrt(1.0 + c * c) - 1.0) if alpha == 1.0 else 0.0
        g = f - p
    g[0] = g0  # true limit of the remainder at phi = 0
    simpson = (H_PHI / 3.0) * (
        g[0] + g[NPANELS] + 4.0 * np.sum(g[1:NPANELS:2]) + 2.0 * np.sum(g[2:NPANELS:2])
    )
    return p_int + simpson


def golden_minimize(fun):
    """Golden-section minimization of fun(alpha) on [ALPHA_LO, ALPHA_HI].

    tol 1e-10 on the bracket width, max 200 iterations.
    Returns (alpha*, fun(alpha*)).
    """
    lo = ALPHA_LO
    hi = ALPHA_HI
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc = fun(c)
    fd = fun(d)
    for _ in range(GOLDEN_MAXITER):
        if abs(hi - lo) < GOLDEN_TOL:
            break
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - gr * (hi - lo)
            fc = fun(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + gr * (hi - lo)
            fd = fun(d)
    a_mid = 0.5 * (lo + hi)
    return a_mid, fun(a_mid)


# ---------------------------------------------------------------------------
# Section 3: deterministic Halton ensemble (no RNG anywhere).
# ---------------------------------------------------------------------------
def radical_inverse(i, base):
    """Radical inverse (Halton sequence element) implemented manually."""
    r = 0.0
    f = 1.0
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


def solve_member(i):
    """One perturbed ensemble member: full safeguarded Newton solve AND full
    golden-section alpha* optimisation.  Pure scalar function of the index i.
    Returns (T*_i, alpha*_i)."""
    u = radical_inverse(i, 2)
    v = radical_inverse(i, 3)
    x1_i = X1 * (1.0 + 0.1 * (u - 0.2))
    y1_i = Y1 * (1.0 + 0.1 * (v - 0.2))
    r_i = x1_i / y1_i
    tau_i, _ = solve_tau(r_i)
    a_i = y1_i / (1.0 - math.cos(tau_i))
    t_star_i = tau_i * math.sqrt(a_i / G)
    alpha_i, _ = golden_minimize(lambda al: trial_family_time(al, x1_i, y1_i))
    return t_star_i, alpha_i


def ensemble_chunk(args):
    """Pool worker: solve members with 1-based indices [start, end)."""
    start, end = args
    return [solve_member(i) for i in range(start, end)]


def make_chunks(m, chunk_size=16):
    return [(s, min(s + chunk_size, m + 1)) for s in range(1, m + 1, chunk_size)]


def run_ensemble(pool, chunks):
    """Run the full ensemble on the given pool; returns the ordered member list."""
    parts = pool.map(ensemble_chunk, chunks)
    return [pair for part in parts for pair in part]


def ensemble_checksum(members):
    """checksum = sum_i (T*_i + 0.01 alpha*_i), summed in fixed member order."""
    total = 0.0
    for t_star_i, alpha_i in members:
        total += t_star_i + 0.01 * alpha_i
    return total


# ---------------------------------------------------------------------------
# Section 7: publication figures (matplotlib only in this part).
# ---------------------------------------------------------------------------
def make_figures(outdir, history, alpha_grid, t_grid, alpha_star, t_alpha_star,
                 t_star, t_line_v, ps, speedups, tau_f, a_cyc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 10,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "legend.framealpha": 0.9,
        }
    )
    size = (7.0, 4.2)

    # -- fig 1: trial family + chord + cycloid --------------------------------
    fig, ax = plt.subplots(figsize=size)
    x = np.linspace(0.0, X1, 400)
    for al in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        ax.plot(x, Y1 * np.power(x / X1, al), color="0.75", lw=1.0,
                label=r"$y=y_1(x/x_1)^{\alpha}$" if al == 0.4 else None)
    ax.plot(x, Y1 * np.power(x / X1, alpha_star), color="tab:blue", lw=1.6,
            label=rf"$\alpha=\alpha^*={alpha_star:.4f}$")
    ax.plot(x, Y1 * (x / X1), "k--", lw=1.4, label="chord")
    tau_c = np.linspace(0.0, tau_f, 400)
    ax.plot(a_cyc * (tau_c - np.sin(tau_c)), a_cyc * (1.0 - np.cos(tau_c)),
            color="tab:red", lw=2.0, label="cycloid (optimal)")
    ax.set_xlabel(r"$x$ [m]")
    ax.set_ylabel(r"$y$ [m] (downward)")
    ax.set_xlim(0.0, X1)
    ax.set_ylim(bottom=0.0)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "brachistochrone_trials.png"), dpi=300)
    fig.savefig(os.path.join(outdir, "brachistochrone_trials.pdf"))
    plt.close(fig)

    # -- fig 2: Newton convergence (semilog |F(tau_k)|) ------------------------
    fig, ax = plt.subplots(figsize=size)
    ks = [row[0] for row in history]
    fs = [abs(row[2]) for row in history]
    ax.semilogy(ks, fs, "o-", color="tab:blue", lw=1.4, ms=5)
    ax.set_xlabel(r"Newton iteration $k$")
    ax.set_ylabel(r"$\left|F(\tau_k)\right|$")
    ax.set_xticks(range(0, max(ks) + 1))
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "brachistochrone_newton.png"), dpi=300)
    fig.savefig(os.path.join(outdir, "brachistochrone_newton.pdf"))
    plt.close(fig)

    # -- fig 3: T(alpha) with alpha* minimum, T* and T_line -------------------
    fig, ax = plt.subplots(figsize=size)
    ax.plot(alpha_grid, t_grid, color="tab:blue", lw=1.6,
            label=r"$T(\alpha)$ trial family")
    ax.plot([alpha_star], [t_alpha_star], "o", color="tab:red", ms=6,
            label=rf"$\alpha^*={alpha_star:.4f}$, $T(\alpha^*)={t_alpha_star:.4f}$ s")
    ax.axhline(t_star, color="tab:green", ls="-", lw=1.4,
               label=rf"$T^*$ cycloid (optimal) $= {t_star:.4f}$ s")
    ax.axhline(t_line_v, color="k", ls="--", lw=1.2,
               label=rf"$T_{{line}}$ chord $= {t_line_v:.4f}$ s")
    ax.set_xlabel(r"$\alpha$")
    ax.set_ylabel(r"$T(\alpha)$ [s]")
    ax.set_ylim(0.55, 0.80)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "brachistochrone_time.png"), dpi=300)
    fig.savefig(os.path.join(outdir, "brachistochrone_time.pdf"))
    plt.close(fig)

    # -- fig 4: measured speedup vs P with ideal linear reference -------------
    fig, ax = plt.subplots(figsize=size)
    ax.plot(ps, speedups, "s-", color="tab:blue", lw=1.6, ms=6,
            label="measured speedup")
    ax.plot(ps, ps, "k--", lw=1.2, label="ideal linear speedup")
    ax.set_xlabel(r"$P$ (worker processes)")
    ax.set_ylabel(r"speedup  $t(1)/t(P)$")
    ax.set_xticks(ps)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "brachistochrone_speedup.png"), dpi=300)
    fig.savefig(os.path.join(outdir, "brachistochrone_speedup.pdf"))
    plt.close(fig)


def trial_family_time_vec(alphas, x1=X1, y1=Y1):
    """Vectorized trial-family time over a grid of alphas (for the figure)."""
    a = np.asarray(alphas, dtype=float)[:, None]          # (m, 1)
    c = a * y1 / x1
    kk = 2.0 * x1 / math.sqrt(2.0 * G * y1)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.power(SIN_PHI, 2.0 * (a - 1.0))
        sq = np.sqrt(q)
        f = kk * COS_PHI * np.sqrt(1.0 / q + c * c * q)
        p_small = kk * c * sq * COS_PHI
        p_int_small = kk * c / a
        p_large = kk * COS_PHI / sq
        p_int_large = kk / (2.0 - a)
        small2d = a < 1.0                     # (m, 1) broadcast against (m, 401)
        small1d = small2d.ravel()             # (m,) for the per-alpha scalars
        p = np.where(small2d, p_small, p_large)
        p_int = np.where(small1d, p_int_small.ravel(), p_int_large.ravel())
        g = f - p
    g[:, 0] = 0.0
    g[:, -1] = 0.0
    simpson = (H_PHI / 3.0) * (
        g[:, 0] + g[:, -1] + 4.0 * np.sum(g[:, 1:-1:2], axis=1)
        + 2.0 * np.sum(g[:, 2:-1:2], axis=1)
    )
    return p_int + simpson


# ---------------------------------------------------------------------------
# Main program: sections 1-4 (prints, CSVs) + figures.
# ---------------------------------------------------------------------------
def main():
    outdir = os.path.dirname(os.path.abspath(__file__))
    figdir = os.path.join(outdir, "figures")
    os.makedirs(figdir, exist_ok=True)

    # ---------------- section 1: base problem, safeguarded Newton ---------
    tau_f, history = solve_tau(R)
    a_cyc = Y1 / (1.0 - math.cos(tau_f))
    t_star = min_time(tau_f, a_cyc)
    res_f = F(tau_f, R)
    x_f, y_f = cycloid(tau_f, a_cyc)
    res_x = x_f - X1
    res_y = y_f - Y1
    t_quad = time_along_cycloid_simpson(tau_f, a_cyc)
    newton_iters = history[-1][0]

    # newton_history.csv (k, tau, F) for the convergence figure
    with open(os.path.join(outdir, "newton_history.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["k", "tau", "F"])
        for k, tau_k, f_k in history:
            w.writerow([k, repr(tau_k), repr(f_k)])

    # ---------------- section 2: chord + trial family ---------------------------
    t_line_v = t_line()
    alpha_star, t_alpha_star = golden_minimize(trial_family_time)

    # trial_family.csv on the grid alpha in {0.4, 0.5, ..., 2.0}
    grid_alphas = [round(0.4 + 0.1 * j, 10) for j in range(17)]
    with open(os.path.join(outdir, "trial_family.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["alpha", "T"])
        for al in grid_alphas:
            w.writerow([f"{al:.1f}", repr(float(trial_family_time(al)))])

    # ---------------- verification asserts ------------------------------------
    assert abs(res_f) < 1e-12
    assert abs(t_quad - t_star) < 1e-8
    assert t_alpha_star > t_star, "T(alpha*) must bound T* from above"

    # ---------------- section 3: parallel ensemble ----------------------------
    # One small warmup run first (not timed).
    for i in range(1, 33):
        solve_member(i)

    chunks = make_chunks(ENSEMBLE_M, chunk_size=16)
    ps = (1, 2, 4, 8)
    medians = {}
    checksums = {}
    members_ref = None
    for p in ps:
        with Pool(processes=p) as pool:
            pool.map(ensemble_chunk, chunks[:2])  # warm the workers (untimed)
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                members = run_ensemble(pool, chunks)
                t1 = time.perf_counter()
                times.append(t1 - t0)
            medians[p] = statistics.median(times)
        cks = ensemble_checksum(members)
        checksums[p] = cks
        if members_ref is None:
            members_ref = members
        assert len(members) == ENSEMBLE_M
    # Determinism: checksum must be bit-identical for every P.
    assert all(ck == checksums[ps[0]] for ck in checksums.values()), \
        "checksum must be bit-identical across all P"
    checksum = checksums[ps[0]]

    # ---------------- section 4: console output (exact SPEC labels) -----------
    print("=== Brachistochrone: indirect method / cycloid shooting (sec 2.1) ===")
    print("base problem: x1=1.0 y1=0.5 g=9.81")
    print(f"tau_f        = {tau_f:.15f}")
    print(f"a            = {a_cyc:.15g}")
    print(f"T_star       = {t_star:.15g}")
    print(f"|F(tau_f)|   = {abs(res_f):.3e}")
    print(f"x(tf)-x1     = {res_x:.3e}")
    print(f"y(tf)-y1     = {res_y:.3e}")
    print(f"T_quad       = {t_quad:.15g}   (independent Simpson verification)")
    print(f"T_line       = {t_line_v:.15g}")
    print(f"T_line/T_star= {t_line_v / t_star:.10f}")
    print(f"alpha*       = {alpha_star:.10f}  T(alpha*) = {t_alpha_star:.15g}  (above T_star)")
    print(f"newton_iters = {newton_iters}")
    print(f"ensemble: M=256 checksum = {checksum:.11e}  (must be identical for all P)")
    t1 = medians[1]
    for p in ps:
        print(f"P={p}  t={medians[p]:.3f}s  speedup={t1 / medians[p]:.2f}x")

    # ---------------- section 7: figures ------------------------------------
    alpha_curve = np.linspace(0.3, 1.2, 240)
    t_curve = trial_family_time_vec(alpha_curve)
    speedups = [t1 / medians[p] for p in ps]
    make_figures(
        figdir, history, alpha_curve, t_curve, alpha_star, t_alpha_star,
        t_star, t_line_v, list(ps), speedups, tau_f, a_cyc,
    )


if __name__ == "__main__":
    main()
