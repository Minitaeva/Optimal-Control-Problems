"""Cross-platform verification for sec4_2 (LQG): Python vs Julia vs C#.

Loads results/lqg_{python,julia,csharp}.csv (per-run metrics) and
results/summary{,_julia,_csharp}.json (checksums), prints the max per-column |delta|
between platforms and the relative checksum differences. PASS limits (SPEC 6):
per-run metric columns <= 1e-8, checksums <= 1e-9 relative.

Usage (from the section root): python -I python/verify.py [--results results]
"""
import argparse
import json
import os

import numpy as np

CHECKSUM_KEYS = ["rmse_x_sum_kf", "rmse_phi_sum_kf", "J_mean_kf",
                 "rmse_x_sum_ekf", "rmse_phi_sum_ekf", "J_mean_ekf",
                 "rmse_x_mean_kf", "rmse_x_std_kf", "rmse_phi_mean_kf", "rmse_phi_std_kf",
                 "rmse_x_mean_ekf", "rmse_x_std_ekf", "rmse_phi_mean_ekf", "rmse_phi_std_ekf"]
COMMON_JSON = {"python": "summary.json", "julia": "summary_julia.json", "csharp": "summary_csharp.json"}
CSV_COLUMNS = ["rmse_x_kf", "rmse_phi_kf", "J_kf", "rmse_x_ekf", "rmse_phi_ekf", "J_ekf"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    # --- per-run metric CSVs ---
    data = {}
    for plat, fname in (("python", "lqg_python.csv"), ("julia", "lqg_julia.csv"),
                        ("csharp", "lqg_csharp.csv")):
        path = os.path.join(args.results, fname)
        with open(path) as f:
            lines = [l.strip() for l in f if l.strip()]
        assert lines[0].split(",") == ["run"] + CSV_COLUMNS, f"bad header in {path}"
        data[plat] = np.array([[float(v) for v in l.split(",")[1:]] for l in lines[1:]])
        assert data[plat].shape == (32, 6), f"bad shape in {path}"

    print("Per-run metric max |delta| between platforms (limit 1e-8):")
    ok = True
    for a, b in (("python", "julia"), ("python", "csharp"), ("julia", "csharp")):
        diffs = np.abs(data[a] - data[b])
        worst = diffs.max(axis=0)
        for col, d in zip(CSV_COLUMNS, worst):
            flag = "PASS" if d <= 1e-8 else "FAIL"
            ok &= d <= 1e-8
            print(f"  {col:12s} {a:6s} vs {b:6s}: {d:.3e}  {flag}")
        print(f"  overall {a} vs {b}: max {worst.max():.3e}")

    # --- checksums from the summary JSON files ---
    summ = {}
    for plat, fname in COMMON_JSON.items():
        with open(os.path.join(args.results, fname)) as f:
            summ[plat] = json.load(f)
    print("\nChecksum relative differences (limit 1e-9):")
    for key in CHECKSUM_KEYS:
        vals = {p: summ[p][key] for p in summ}
        ref = max(abs(v) for v in vals.values())
        dmax = max(abs(v - w) for v in vals.values() for w in vals.values()) / max(ref, 1e-300)
        flag = "PASS" if dmax <= 1e-9 else "FAIL"
        ok &= dmax <= 1e-9
        print(f"  {key:18s} " + " ".join(f"{p}={vals[p]:.12f}" for p in summ) + f"  rel {dmax:.2e}  {flag}")

    # --- informational: KF vs EKF comparison ---
    for p in ("python",):
        mkf = summ[p]["rmse_x_mean_kf"], summ[p]["rmse_phi_mean_kf"]
        mek = summ[p]["rmse_x_mean_ekf"], summ[p]["rmse_phi_mean_ekf"]
        print(f"\nKF  mean rmse_x={mkf[0]:.6f} rmse_phi={mkf[1]:.6f}")
        print(f"EKF mean rmse_x={mek[0]:.6f} rmse_phi={mek[1]:.6f}")

    print("\nVERIFY: " + ("PASS" if ok else "FAIL"))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
