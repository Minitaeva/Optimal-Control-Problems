"""Parallel experiment benchmark for sec2_4 (book Section 2.4.3, "Parallel
Shooting and Reproducibility").  The parallel unit is the frozen experiment
of the section: 64 independent shooting targets
    q_i = 0.3 + 0.005 i,  i = 0, ..., 63,
each solved by the bracketed safeguarded Newton on the RK4-integrated
oscillator residual (frozen implementation owned by numerics.py, imported
here).  Results are collected in index order and summed; the checksum
    S = sum_i root_i
must be reproduced EXACTLY by every timed repetition (tuple equality with
the sequential baseline, not a tolerance); the book value is approximately
-6.29771872826.

Protocol (frozen, as in numerics.main): the sequential baseline ensemble
serves as the checksum source and the warmup; then for each P three timed
repetitions with the pool startup INCLUDED in the measured wall time (no
per-P warmup -- process startup is part of the reported cost); median =
middle of the 3 samples.  Worker counts are given on the command line
(any positive integers, several may be swept in one run):

Run:  python bench_parallel.py <workers> [<workers> ...]

The row of each worker count in ../results/speedup_24_python.csv is
created/updated (header written on first creation); the speedup column is
recomputed against the stored workers = 1 median, so run workers = 1 first.
"""
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numerics as N            # main guarded by __name__ == "__main__"; safe to import

CSV_NAME = "speedup_24_python_h2.csv"   # host-2 copy (Core Ultra 9 275HX, 24 logical cores; grid 1..24)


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

    # sequential baseline ensemble: the checksum source and the warmup
    indices = list(range(64))
    baseline = [N.ensemble_item(i) for i in indices]
    ref = sum(x[0] for x in baseline)
    print("reference checksum sum_roots=%.12g" % ref)

    for w in ps:
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            if w == 1:
                result = [N.ensemble_item(i) for i in indices]
            else:
                with Pool(w) as pool:            # pool startup inside the timing
                    result = pool.map(N.ensemble_item, indices)
            durations.append(time.perf_counter() - start)
            if result != baseline:
                raise SystemExit("checksum drift across reps/worker counts")
        print("workers=%d checksum=%.12g seconds=%s"
              % (w, ref, " ".join("%.6f" % t for t in sorted(durations))))
        durations.sort()
        write_speedup_row(os.path.join(outdir, CSV_NAME),
                          w, durations[1], durations[0], durations[1], durations[2])
    print("wrote %s" % CSV_NAME)


if __name__ == "__main__":
    main()
