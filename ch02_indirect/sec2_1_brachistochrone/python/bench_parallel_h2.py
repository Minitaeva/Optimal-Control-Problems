"""Parallel ensemble benchmark for sec2_1 (book Section 2.1, Table
tab:brach_speedup).  The parallel unit is one full deterministic ensemble of
M = 256 Halton-perturbed brachistochrone problems: member i perturbs the
endpoints
    x1_i = x1 (1 + 0.1 (u_i - 0.2)),  y1_i = y1 (1 + 0.1 (v_i - 0.2)),
u_i = Halton(i, 2), v_i = Halton(i, 3) (radical inversion), then runs the
full safeguarded Newton shooting solve AND the full golden-section alpha*
optimization for that member.  The frozen implementation is owned by
brachistochrone.py and imported here (its main is guarded).  Checksum
    S = sum_i (T*_i + 0.01 alpha*_i)
is accumulated in fixed member order, so it is bit-identical for every
worker count P (book value: S = 148.952...).

Protocol (frozen, as in brachistochrone.main): one sequential reference
ensemble serves as the checksum source and the warmup; then for each P one
untimed worker-warming pass (pool.map over the first two chunks) followed
by 3 timed ensemble passes; median = middle of the 3 samples.  Worker
counts are given on the command line (any positive integers, several may
be swept in one run):

Run:  python bench_parallel.py <workers> [<workers> ...]

The row of each worker count in ../results/speedup_21_python.csv is
created/updated (header written on first creation); the speedup column is
recomputed against the stored workers = 1 median, so run workers = 1 first.
"""
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import brachistochrone as B      # main guarded by __name__ == "__main__"; safe to import

CSV_NAME = "speedup_21_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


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

    # sequential reference ensemble: the checksum source and the warmup
    ref = B.ensemble_checksum([B.solve_member(i) for i in range(1, B.ENSEMBLE_M + 1)])
    print("reference checksum S=%.11e" % ref)

    chunks = B.make_chunks(B.ENSEMBLE_M, chunk_size=16)   # 16 chunk tasks, frozen idiom
    for w in ps:
        times = []
        with Pool(processes=w) as pool:
            pool.map(B.ensemble_chunk, chunks[:2])        # warm the workers (untimed)
            for _ in range(3):
                t0 = time.perf_counter()
                members = B.run_ensemble(pool, chunks)
                times.append(time.perf_counter() - t0)
        cks = B.ensemble_checksum(members)
        if cks != ref:
            raise SystemExit("checksum drift across reps/worker counts: %r vs %r" % (cks, ref))
        print("workers=%d checksum=%.11e seconds=%s"
              % (w, cks, " ".join("%.6f" % t for t in sorted(times))))
        times.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, times[1], times[0], times[1], times[2])
    print("wrote %s" % CSV_NAME)


if __name__ == "__main__":
    main()
