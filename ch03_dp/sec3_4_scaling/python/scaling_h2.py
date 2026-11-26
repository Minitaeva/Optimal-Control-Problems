"""Measured double-buffered Bellman sweeps on periodic Cartesian grids.

Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark."""
import csv
import platform
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def sweep(old, new, grid, stride, start, stop):
    ids = np.arange(start, stop, dtype=np.int64)
    coord = (ids // stride) % grid
    best = old[ids] + 0.01
    for delta in (-1, 1):
        shifted = ids + (np.where((coord + delta < 0) | (coord + delta >= grid),
                                  delta * (1 - grid), delta) * stride)
        best = np.minimum(best, old[shifted] + 0.01)
    new[start:stop] = best


def benchmark(dim, grid, workers, iterations=20):
    n = grid ** dim
    old = np.arange(n, dtype=np.float64) / n
    new = np.empty_like(old)
    chunks = [(n * i // workers, n * (i + 1) // workers) for i in range(workers)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for k in range(iterations):
            stride = grid ** (k % dim)
            futures = [pool.submit(sweep, old, new, grid, stride, a, b) for a, b in chunks]
            for future in futures:
                future.result()
            old, new = new, old
    return time.perf_counter() - start, old


def main():
    dest = Path(__file__).resolve().parents[1] / 'results'
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for dim in (2, 3, 4):
        baseline = None
        for workers in (1, 2, 4, 8, 12, 16, 20, 24):
            runs = [benchmark(dim, 24, workers) for _ in range(3)]
            elapsed = statistics.median(t for t, _ in runs)
            arrays = [a for _, a in runs]
            if baseline is None:
                baseline = arrays[0]
            assert all(np.array_equal(a, baseline) for a in arrays)
            rows.append((dim, 24, 24**dim, workers, elapsed, float(np.sum(arrays[0])), 16 * 24**dim))
    with (dest / 'scaling_python_h2.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(('dimension', 'nodes_per_axis', 'states', 'workers', 'median_seconds', 'checksum', 'two_array_bytes'))
        writer.writerows(rows)
    (dest / 'environment_h2.txt').write_text(f'{platform.platform()}\n{platform.processor()}\nPython {sys.version}\nNumPy {np.__version__}\n', encoding='utf-8')
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
