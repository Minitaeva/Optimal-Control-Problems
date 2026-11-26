"""Parallel ensemble benchmark for sec2_2 (book Section 2.2, Table
tab:zermelo_speedup).  The parallel unit is one full deterministic ensemble
of M = 64 Halton-perturbed Zermelo targets: member i perturbs the target
    x1_i = 100 (1 + 0.3 (u_i - 0.5)),  y1_i = 30 (1 + 0.6 (v_i - 0.5)),
u_i = Halton(i, 2), v_i = Halton(i, 3) (radical inversion), then runs the
full 5x5 PMP shooting solve with the deterministic seed ladder from the
analytic benchmark (frozen implementation owned by zermelo.py, imported
here; members without an analytic root are skipped and counted).  Checksum
    S = sum_i (T_i + 0.01 t_s,i + 0.001 theta*_i)
over the reachable members in fixed index order is bit-identical for every
worker count P (book value: S = 1288.55696516).

Protocol (frozen, as in zermelo.main): one sequential reference ensemble
serves as the checksum source and the warmup; then for each P one untimed
full warm pass followed by 3 timed ensemble passes; median = middle of the
3 samples.  Worker counts are given on the command line (any positive
integers, several may be swept in one run):

Run:  python bench_parallel.py <workers> [<workers> ...]

The row of each worker count in ../results/speedup_22_python.csv is
created/updated (header written on first creation); the speedup column is
recomputed against the stored workers = 1 median, so run workers = 1 first.
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zermelo as Z             # main guarded by __name__ == "__main__"; safe to import

CSV_NAME = "speedup_22_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


def write_speedup_row(path, w, med, s1, s2, s3):
    """Create/update the row of worker count w; the speedup column is
    recomputed for all rows against the stored workers = 1 median."""
    rows = {}
    if os.path.isfile(path):
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
        for l in lines[1:]:
            p = l.split(",")
            rows[int(p[0])] = (float(p[1]), float(p[3]), float(p[4]), float(p[5]))
    rows[w] = (med, s1, s2, s3)
    base = rows.get(1, (0.0, 0.0, 0.0, 0.0))[0]
    if w != 1 and base <= 0.0:
        raise SystemExit("no workers=1 baseline in %s; run `python bench_parallel.py 1` first" % path)
    with open(path, "w") as f:
        f.write("workers,median_seconds,speedup,sample1,sample2,sample3\n")
        for wv in sorted(rows):
            medv, a, b, c = rows[wv]
            sp = 1.0 if wv == 1 else base / medv
            f.write("%d,%.6f,%.6f,%.6f,%.6f,%.6f\n" % (wv, medv, sp, a, b, c))


def chunks_for(xy_ok, p):
    """P-way split of the reachable targets (frozen idiom: linspace bounds)."""
    bounds = np.linspace(0, len(xy_ok), p + 1).astype(int)
    return [xy_ok[bounds[i]:bounds[i + 1]].tolist() for i in range(p)]


def checksum_of(flat):
    """checksum = sum_i (T_i + 0.01 t_s,i + 0.001 theta*_i), fixed index order."""
    return sum(T + 0.01 * ts_i + 0.001 * th for (T, ts_i, th) in flat)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python bench_parallel.py <workers> [<workers> ...]")
    try:
        ps = [int(a) for a in sys.argv[1:]]
    except ValueError:
        raise SystemExit("worker counts must be integers: %r" % sys.argv[1:])
    if any(p < 1 for p in ps):
        raise SystemExit("worker counts must be >= 1 (got %r)" % ps)
    outdir = os.path.join(os.path.dirname(HERE), "results")
    os.makedirs(outdir, exist_ok=True)

    XY = Z.ensemble_targets(Z.M)
    an_all = Z.analytic_grid(XY)
    ok = [i for i, a in enumerate(an_all) if a is not None]
    skipped = Z.M - len(ok)
    XY_ok = XY[ok]
    if skipped:
        print("ensemble: %d member(s) unreachable (no analytic root), skipped" % skipped)

    # sequential reference ensemble: the checksum source and the warmup
    ref = checksum_of(Z.solve_chunk(XY_ok.tolist()))
    print("reference checksum S=%.12g" % ref)

    for w in ps:
        chunks = chunks_for(XY_ok, w)
        times = []
        with Pool(w) as pool:
            pool.map(Z.solve_chunk, chunks)          # warmup (not timed)
            for _ in range(3):
                t0 = time.perf_counter()
                out = pool.map(Z.solve_chunk, chunks)
                times.append(time.perf_counter() - t0)
        flat = [r for chunk in out for r in chunk]
        cks = checksum_of(flat)
        if cks != ref:
            raise SystemExit("checksum drift across reps/worker counts: %r vs %r" % (cks, ref))
        print("workers=%d checksum=%.12g seconds=%s"
              % (w, cks, " ".join("%.6f" % t for t in sorted(times))))
        times.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, times[1], times[0], times[1], times[2])
    print("wrote %s" % CSV_NAME)


if __name__ == "__main__":
    main()
