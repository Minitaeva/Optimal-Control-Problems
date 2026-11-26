# sec6_3 (SPEC ch6 3): merge the per-step solve-time records produced by the
# section programs into the long-format step_times.csv, and compute the
# real-time budget statistics (median/p95/max per problem and platform, and
# the fraction of steps whose SOLVE TIME exceeded the control period Ts).
# Timing conventions: the section scripts measure the SOLVE ONLY (state
# propagation, logging and I/O excluded); step 1 of each record is the cold
# first solve (JIT/interpreter warm-up) -- kept in the CSV, EXCLUDED from the
# statistics, and reported separately.
import os
import csv
import json
import platform as pltfrm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))    # Repository/ch06_mpc
OUT = os.path.join(os.path.dirname(HERE), "results")

# problem tag -> (section, control period Ts, horizon)
# horizon is written into the CSV per row by the section scripts' settings;
# here we recover it from the file name.
def parse_name(fn):
    stem = fn[len("step_times_"):-4]
    if stem.startswith("cstr_"):
        platform = stem.split("_")[-1]
        prob = "cstr_nmpc2" if "_2_" in stem else "cstr_nmpc"
        return prob, platform, 10 if prob == "cstr_nmpc" else 3, 0.1
    platform = stem.split("_")[-1]
    base = stem[:stem.rfind("_" + platform)]
    if base == "cartpole":
        return "cartpole_qp_N20_Ts0.01", platform, 20, 0.01
    if base == "cartpole_constr":
        return "cartpole_qp_constr", platform, 20, 0.01
    # settings-study names: cartpole_<N>_<Ts>_<term|noterm>
    parts = base.split("_")
    n = int(parts[1]); ts = float(parts[2])
    prob = f"cartpole_qp_N{n}_Ts{ts}" + ("_noterm" if parts[3] == "noterm" else "")
    return prob, platform, n, ts

def main():
    os.makedirs(OUT, exist_ok=True)
    rows = []
    summaries = {}
    for section in ("sec6_1_cstr", "sec6_2_cartpole"):
        rdir = os.path.join(ROOT, section, "results")
        if not os.path.isdir(rdir):
            continue
        for fn in sorted(os.listdir(rdir)):
            if not fn.startswith("step_times_") or not fn.endswith(".csv"):
                continue
            prob, plat, horizon, ts = parse_name(fn)
            times, stats = [], []
            with open(os.path.join(rdir, fn)) as f:
                rd = csv.reader(f)
                next(rd)
                for r in rd:
                    rows.append([prob, plat, horizon, r[0], r[1], r[2]])
                    times.append(float(r[1]))
                    stats.append(r[2])
            tail = times[1:]
            tail.sort()
            n = len(tail)
            med = tail[n // 2] if n % 2 else 0.5 * (tail[n // 2 - 1] + tail[n // 2])
            p95 = tail[min(n - 1, int(0.95 * n))]
            viol = sum(1 for t in tail if t > ts) / n
            summaries[f"{prob}|{plat}"] = {
                "steps": len(times), "median_s": med, "mean_s": sum(tail) / n,
                "p95_s": p95, "max_s": tail[-1], "step1_cold_s": times[0],
                "budget_violation_rate": viol, "Ts": ts,
                "status_counts": {s: stats.count(s) for s in sorted(set(stats))},
            }
    with open(os.path.join(OUT, "step_times.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["problem", "platform", "horizon", "step", "solve_time_s", "status"])
        w.writerows(rows)
    with open(os.path.join(OUT, "summary_timing.json"), "w") as f:
        json.dump({"host": pltfrm.processor(), "python": pltfrm.python_version(),
                   "note": "single host, timing = solve only, step 1 excluded from stats",
                   "problems": summaries}, f, indent=1)
    print(f"step_times.csv: {len(rows)} rows, {len(summaries)} problem-platform records")
    for k in sorted(summaries):
        s = summaries[k]
        print(f"  {k}: median {s['median_s']:.3e} p95 {s['p95_s']:.3e} max {s['max_s']:.3e} "
              f"viol(Ts) {s['budget_violation_rate']:.3f}")

if __name__ == "__main__":
    main()
