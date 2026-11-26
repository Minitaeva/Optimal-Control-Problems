"""Parallel ensemble benchmark for sec2_3 (book Section 2.3, Table
tab:goddard_speedup).  The parallel unit is one full deterministic ensemble
of M = 64 members: member i starts the frozen 6x6 shooting system at
    z0_i = z* + 1e-3 (halton(i,j) - 0.5),  j = 1..6,
with the Halton bases (2, 3, 5, 7, 11, 13); non-converged members retry
from the exact z* (deterministic fallback).  The frozen implementation is
owned by goddard.py and imported here (its main is guarded); the exact z*
is re-solved deterministically from the frozen start.  Checksum
    S = sum_i (t_1,i + t_2,i + t_f,i + h_i(t_f))
over the members in fixed index order is bit-identical for every worker
count P (book value: S = 83.70391090604).

Protocol (frozen, as in goddard.main): one sequential reference ensemble
serves as the checksum source and the warmup; then for each P one untimed
full warm pass followed by 3 timed ensemble passes; median = middle of the
3 samples.  Worker counts are given on the command line (any positive
integers, several may be swept in one run):

Run:  python bench_parallel.py <workers> [<workers> ...]

The row of each worker count in ../results/speedup_23_python.csv is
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
import goddard as G             # main guarded by __name__ == "__main__"; safe to import

CSV_NAME = "speedup_23_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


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


def chunks_for(zstar, seeds, p):
    """P-way split of the ensemble seeds (frozen idiom: linspace bounds)."""
    bounds = np.linspace(0, len(seeds), p + 1).astype(int)
    return [{"zstar": list(zstar), "seeds": seeds[bounds[i]:bounds[i + 1]]}
            for i in range(p)]


def checksum_of(flat):
    """checksum = sum_i (t1 + t2 + tf + h(tf)), fixed index order."""
    cks = 0.0
    for (a1, a2, a3, hh) in flat:
        cks += a1 + a2 + a3 + hh
    return cks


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

    # exact z* from the FROZEN start (deterministic, as in goddard.main)
    z, R, n, ok = G.newton(G.Z0)
    assert ok, "Newton did not converge from the frozen start"
    seeds = G.ensemble_seeds(z, G.M)

    # sequential reference ensemble: the checksum source and the warmup
    ref = checksum_of(G.solve_chunk({"zstar": list(z), "seeds": seeds}))
    print("reference checksum S=%.11f" % ref)

    for w in ps:
        chunks = chunks_for(z, seeds, w)
        times = []
        with Pool(w) as pool:
            pool.map(G.solve_chunk, chunks)          # warmup (not timed)
            for _ in range(3):
                t0 = time.perf_counter()
                out = pool.map(G.solve_chunk, chunks)
                times.append(time.perf_counter() - t0)
        cks = checksum_of([r for chunk in out for r in chunk])
        if cks != ref:
            raise SystemExit("checksum drift across reps/worker counts: %r vs %r" % (cks, ref))
        print("workers=%d checksum=%.11f seconds=%s"
              % (w, cks, " ".join("%.6f" % t for t in sorted(times))))
        times.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, times[1], times[0], times[1], times[2])
    print("wrote %s" % CSV_NAME)


if __name__ == "__main__":
    main()
