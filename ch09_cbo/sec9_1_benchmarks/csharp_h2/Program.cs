// Consensus-based optimization on the Rastrigin and Ackley benchmarks (ch9 sec 9.1)
// - C# port of python/cbo_benchmarks.py (no NuGet: own SplitMix64, Halton, Box-Muller).
//
// CBO is tested for globality against three deterministic baselines (PSO,
// simulated annealing, multistart gradient descent). All stochastic ingredients
// are deterministic streams shared with Python/Julia (common random numbers):
// SplitMix64 uniforms, Box-Muller pairs interleaved into components, Halton
// initial particles (run r starts at radical-inverse index r*NPAR), stream seeds
// CBO 1e9*run, PSO 2e9*run + 1e5*it, SA 3e9*run / 4e9*run + it.
//
// Modes: full (default, writes results/summary_csharp_h2.json) |
//        bench <workers> (warmup + 3 timed repetitions, prints "median s1 s2 s3").
// The bench workload is the full deterministic suite partitioned by run id;
// the checksum over the fixed run order must be invariant to the worker count.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

namespace CboBenchmarks
{
    class Program
    {
        const long SEED = 20260704;
        const int NPAR = 50, NITER = 300, R = 32, MSTART = 16;
        const double DT = 0.05, LAM = 1.0, SIG0 = 2.5, ALPHA = 0.5;
        const double BETA0 = 1.0, GAMMA = 1.0;
        const double FD_H = 1e-6, GD_STEP0 = 0.05, GD_DECAY = 0.999;
        const double W_PSO = 0.729844, C1 = 1.496180, C2 = 1.496180;
        const double T0_SA = 1.0, RHO_SA = 0.99;
        static readonly double SQDT = Math.Sqrt(DT);
        static readonly int[] BASES = { 2, 3, 5, 7, 11, 13, 17, 19 };
        static readonly double TOL_RASTRIGIN = 0.5, TOL_ACKLEY = 1e-2;

        // ---------------- deterministic kit ----------------
        // python: (seed * 2^32) mod 2^64 -- unsigned 64-bit wrap
        static ulong Base(long seed) => (ulong)seed * 0x100000000UL;

        static double Uniform(ulong state)
        {
            ulong s1 = state + 0x9E3779B97F4A7C15UL;
            ulong z = s1 ^ (s1 >> 30);
            z *= 0xBF58476D1CE4E5B9UL;
            z ^= z >> 27;
            z *= 0x94D049BB133111EBUL;
            z ^= z >> 31;
            double u = (double)(z >> 11) / 9007199254740992.0;
            return Math.Min(u, 1.0 - 1e-16);
        }

        static void BoxMuller(double u1, double u2, out double zc, out double zs)
        {
            double a = u1 < 1e-300 ? 1e-300 : u1;
            double r = Math.Sqrt(-2.0 * Math.Log(a));
            zc = r * Math.Cos(2.0 * Math.PI * u2);
            zs = r * Math.Sin(2.0 * Math.PI * u2);
        }

        static double Halton(int index, int bas)   // radical inverse of index+1
        {
            double f = 1.0, r = 0.0;
            long k = index + 1;
            while (k > 0)
            {
                f /= bas;
                r += f * (k % bas);
                k /= bas;
            }
            return r;
        }

        // ---------------- problems ----------------
        static double Rastrigin(double[] x)
        {
            double s = 0.0;
            for (int c = 0; c < x.Length; c++)
                s += x[c] * x[c] - 10.0 * Math.Cos(2.0 * Math.PI * x[c]);
            return 10.0 * x.Length + s;
        }

        static double Ackley(double[] x)
        {
            double q1 = 0.0, q2 = 0.0;
            int n = x.Length;
            for (int c = 0; c < n; c++)
            {
                q1 += x[c] * x[c];
                q2 += Math.Cos(2.0 * Math.PI * x[c]);
            }
            double s1 = Math.Sqrt(q1 / n);
            double s2 = q2 / n;
            return 20.0 - 20.0 * Math.Exp(-0.2 * s1) + Math.E - Math.Exp(s2);
        }

        static double J(string fname, double[] x) =>
            fname == "rastrigin" ? Rastrigin(x) : Ackley(x);

        static (double lo, double hi) Box(string fname) =>
            fname == "rastrigin" ? (-5.12, 5.12) : (-32.768, 32.768);

        // ---------------- methods ----------------
        static double CboRun(int run, string fname, int dim)
        {
            var (lo, hi) = Box(fname);
            int npair = (dim + 1) / 2;
            var X = new double[NPAR][];
            for (int i = 0; i < NPAR; i++)
            {
                X[i] = new double[dim];
                for (int c = 0; c < dim; c++)
                    X[i][c] = lo + (hi - lo) * Halton(run * NPAR + i, BASES[c]);
            }
            ulong nbase = Base(SEED + 1000000000L * run);
            double best = double.PositiveInfinity;
            var Jarr = new double[NPAR];
            var vg = new double[dim];
            var z = new double[dim];
            var Xn = new double[NPAR][];
            for (int i = 0; i < NPAR; i++) Xn[i] = new double[dim];
            for (int it = 0; it < NITER; it++)
            {
                for (int i = 0; i < NPAR; i++) Jarr[i] = J(fname, X[i]);
                double jm = Jarr[0];
                for (int i = 1; i < NPAR; i++) if (Jarr[i] < jm) jm = Jarr[i];
                if (jm < best) best = jm;
                double beta = BETA0 * (1.0 + it);          // GAMMA = 1: exact
                double sig = SIG0 / Math.Sqrt(1.0 + it);   // ALPHA = 1/2: IEEE-exact
                double zsig = sig * SQDT;
                double wSum = 0.0;
                for (int c = 0; c < dim; c++) vg[c] = 0.0;
                for (int i = 0; i < NPAR; i++)
                {
                    double wi = Math.Exp(-beta * (Jarr[i] - jm));
                    wSum += wi;
                    for (int c = 0; c < dim; c++) vg[c] += wi * X[i][c];
                }
                for (int c = 0; c < dim; c++) vg[c] /= wSum;
                for (int i = 0; i < NPAR; i++)
                {
                    // noise pairs: m = i*NITER*npair + it*npair + q
                    for (int q = 0; q < npair; q++)
                    {
                        int m = i * (NITER * npair) + it * npair + q;
                        BoxMuller(Uniform(nbase + (ulong)(2 * m + 1)),
                                  Uniform(nbase + (ulong)(2 * m + 2)),
                                  out double zc, out double zs);
                        z[2 * q] = zc;
                        if (2 * q + 1 < dim) z[2 * q + 1] = zs;
                    }
                    for (int c = 0; c < dim; c++)
                    {
                        double v = X[i][c] - LAM * DT * (X[i][c] - vg[c]) + zsig * z[c];
                        Xn[i][c] = v < lo ? lo : (v > hi ? hi : v);
                    }
                }
                for (int i = 0; i < NPAR; i++)
                    for (int c = 0; c < dim; c++) X[i][c] = Xn[i][c];
            }
            return best;
        }

        static double PsoRun(int run, string fname, int dim)
        {
            var (lo, hi) = Box(fname);
            var X = new double[NPAR][];
            var V = new double[NPAR][];
            var p = new double[NPAR][];
            var pJ = new double[NPAR];
            for (int i = 0; i < NPAR; i++)
            {
                X[i] = new double[dim]; V[i] = new double[dim]; p[i] = new double[dim];
                for (int c = 0; c < dim; c++)
                {
                    double h = lo + (hi - lo) * Halton(run * NPAR + i, BASES[c]);
                    X[i][c] = h; p[i][c] = h;
                }
                pJ[i] = J(fname, X[i]);
            }
            int gArg = 0;
            double gJ = pJ[0];
            for (int i = 1; i < NPAR; i++) if (pJ[i] < gJ) { gJ = pJ[i]; gArg = i; }
            double best = gJ;
            int npd = NPAR * dim;
            var gv = new double[dim];
            for (int it = 0; it < NITER; it++)
            {
                ulong b = Base(SEED + 2000000000L * run + 100000L * it);
                for (int c = 0; c < dim; c++) gv[c] = p[gArg][c];   // frozen g of this iteration
                for (int i = 0; i < NPAR; i++)
                    for (int c = 0; c < dim; c++)
                    {
                        int e = i * dim + c;
                        double r1 = Uniform(b + (ulong)(e + 1));
                        double r2 = Uniform(b + (ulong)(npd + e + 1));
                        V[i][c] = W_PSO * V[i][c] + C1 * r1 * (p[i][c] - X[i][c])
                                  + C2 * r2 * (gv[c] - X[i][c]);
                    }
                for (int i = 0; i < NPAR; i++)
                    for (int c = 0; c < dim; c++)
                    {
                        double v = X[i][c] + V[i][c];
                        X[i][c] = v < lo ? lo : (v > hi ? hi : v);
                    }
                for (int i = 0; i < NPAR; i++)
                {
                    double ji = J(fname, X[i]);
                    if (ji < pJ[i]) { pJ[i] = ji; for (int c = 0; c < dim; c++) p[i][c] = X[i][c]; }
                }
                int gNew = 0;
                double gJnew = pJ[0];
                for (int i = 1; i < NPAR; i++) if (pJ[i] < gJnew) { gJnew = pJ[i]; gNew = i; }
                if (gJnew < gJ) { gJ = gJnew; gArg = gNew; }
                if (gJ < best) best = gJ;
            }
            return best;
        }

        static double SaRun(int run, string fname, int dim)
        {
            var (lo, hi) = Box(fname);
            int npair = (dim + 1) / 2;
            var x = new double[dim];
            for (int c = 0; c < dim; c++) x[c] = lo + (hi - lo) * Halton(run, BASES[c]);
            double cur = Jv(fname, x);
            double best = cur, T = T0_SA;
            var z = new double[dim];
            var xp = new double[dim];
            ulong pb = Base(SEED + 3000000000L * run);
            for (int it = 0; it < NITER; it++)
            {
                for (int q = 0; q < npair; q++)
                {
                    BoxMuller(Uniform(pb + (ulong)(2 * (it * npair + q) + 1)),
                              Uniform(pb + (ulong)(2 * (it * npair + q) + 2)),
                              out double zc, out double zs);
                    z[2 * q] = zc;
                    if (2 * q + 1 < dim) z[2 * q + 1] = zs;
                }
                for (int c = 0; c < dim; c++)
                {
                    double v = x[c] + T * z[c];
                    xp[c] = v < lo ? lo : (v > hi ? hi : v);
                }
                double Jp = Jv(fname, xp);
                double d = Jp - cur;
                if (d <= 0.0)
                {
                    for (int c = 0; c < dim; c++) x[c] = xp[c];
                    cur = Jp;
                }
                else
                {
                    double acc = Uniform(Base(SEED + 4000000000L * run + it) + 1UL);
                    if (acc < Math.Exp(-d / T))
                    {
                        for (int c = 0; c < dim; c++) x[c] = xp[c];
                        cur = Jp;
                    }
                }
                if (cur < best) best = cur;
                T *= RHO_SA;
            }
            return best;
        }

        static double GradRun(string fname, int dim)
        {
            var (lo, hi) = Box(fname);
            double best = double.PositiveInfinity;
            var x = new double[dim];
            var g = new double[dim];
            var e = new double[dim];
            for (int s = 0; s < MSTART; s++)
            {
                for (int c = 0; c < dim; c++) x[c] = lo + (hi - lo) * Halton(s, BASES[c]);
                double step = GD_STEP0;
                for (int it = 0; it < NITER; it++)
                {
                    for (int c = 0; c < dim; c++)
                    {
                        for (int k = 0; k < dim; k++) e[k] = 0.0;
                        e[c] = FD_H;
                        var xp = new double[dim]; var xm = new double[dim];
                        for (int k = 0; k < dim; k++)
                        {
                            double vp = x[k] + e[k];
                            double vm = x[k] - e[k];
                            xp[k] = vp < lo ? lo : (vp > hi ? hi : vp);
                            xm[k] = vm < lo ? lo : (vm > hi ? hi : vm);
                        }
                        g[c] = (Jv(fname, xp) - Jv(fname, xm)) / (2.0 * FD_H);
                    }
                    for (int k = 0; k < dim; k++)
                    {
                        double v = x[k] - step * g[k];
                        x[k] = v < lo ? lo : (v > hi ? hi : v);
                    }
                    step *= GD_DECAY;
                }
                double vfin = Jv(fname, x);
                if (vfin < best) best = vfin;
            }
            return best;
        }

        // dispatch helpers (Jv to avoid the local-name clash in SaRun)
        static double Jv(string fname, double[] x) => J(fname, x);

        // ---------------- suite driver ----------------
        struct Task
        {
            public string Meth, Fname; public int Dim, Run;
        }

        static List<Task> BuildTasks()
        {
            var tasks = new List<Task>();
            foreach (var meth in new[] { "cbo", "pso", "sa", "grad" })
                foreach (var fname in new[] { "rastrigin", "ackley" })
                    foreach (var dim in new[] { 2, 5 })
                    {
                        if (meth == "grad" && dim != 2) continue;
                        for (int run = 0; run < R; run++)
                            tasks.Add(new Task { Meth = meth, Fname = fname, Dim = dim, Run = run });
                    }
            return tasks;
        }

        static double RunTask(Task t)
        {
            if (t.Meth == "grad") return GradRun(t.Fname, t.Dim);
            if (t.Meth == "cbo") return CboRun(t.Run, t.Fname, t.Dim);
            if (t.Meth == "pso") return PsoRun(t.Run, t.Fname, t.Dim);
            return SaRun(t.Run, t.Fname, t.Dim);
        }

        static double Bench(int workers)
        {
            var tasks = BuildTasks();
            var res = new double[tasks.Count];
            Action warm = () =>
            {
                if (workers <= 1)
                    for (int k = 0; k < tasks.Count; k++) res[k] = RunTask(tasks[k]);
                else
                    Parallel.For(0, tasks.Count, k => res[k] = RunTask(tasks[k]));
            };
            warm();                                   // warmup
            var samples = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var t0 = System.Diagnostics.Stopwatch.StartNew();
                warm();
                t0.Stop();
                samples[rep] = t0.Elapsed.TotalSeconds;
            }
            Array.Sort(samples);
            return samples[1];
        }

        static void PrintBench(int workers)
        {
            var tasks = BuildTasks();
            var res = new double[tasks.Count];
            Action warm = () =>
            {
                if (workers <= 1)
                    for (int k = 0; k < tasks.Count; k++) res[k] = RunTask(tasks[k]);
                else
                    Parallel.For(0, tasks.Count, k => res[k] = RunTask(tasks[k]));
            };
            warm();                                   // warmup
            var samples = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var t0 = System.Diagnostics.Stopwatch.StartNew();
                warm();
                t0.Stop();
                samples[rep] = t0.Elapsed.TotalSeconds;
            }
            Array.Sort(samples);
            Console.WriteLine(Num(samples[1]) + " " + Num(samples[0]) + " " +
                              Num(samples[1]) + " " + Num(samples[2]));
        }

        static string Num(double x) =>
            x.ToString("R", CultureInfo.InvariantCulture);

        static void Main(string[] args)
        {
            string mode = args.Length > 0 ? args[0] : "full";
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string res = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "results"));
            if (mode == "bench")
            {
                int workers = int.Parse(args[1]);
                PrintBench(workers);
                return;
            }
            var tasks = BuildTasks();
            var vals = new double[tasks.Count];
            for (int k = 0; k < tasks.Count; k++) vals[k] = RunTask(tasks[k]);
            // aggregate in the fixed task order
            var order = new List<string>();
            var agg = new Dictionary<string, List<double>>();
            for (int k = 0; k < tasks.Count; k++)
            {
                string key = tasks[k].Fname + "_" + tasks[k].Dim + "d/" + tasks[k].Meth;
                if (!agg.ContainsKey(key)) { agg[key] = new List<double>(); order.Add(key); }
                agg[key].Add(vals[k]);
            }
            var json = new System.Text.StringBuilder();
            json.Append("{\n \"seed\": " + SEED + ", \"npar\": " + NPAR +
                        ", \"niter\": " + NITER + ", \"dt\": " + Num(DT) +
                        ", \"lam\": " + Num(LAM) + ", \"sig0\": " + Num(SIG0) +
                        ", \"alpha\": " + Num(ALPHA) + ", \"beta0\": " + Num(BETA0) +
                        ", \"gamma\": " + Num(GAMMA) + ", \"R\": " + R + ",\n \"problems\": {\n");
            bool firstG = true;
            foreach (string group in new[] { "rastrigin_2d", "rastrigin_5d", "ackley_2d", "ackley_5d" })
            {
                var parts = group.Split('_');
                string fname = parts[0];
                double tol = fname == "rastrigin" ? TOL_RASTRIGIN : TOL_ACKLEY;
                bool any = false;
                foreach (var meth in new[] { "cbo", "pso", "sa", "grad" })
                    if (agg.ContainsKey(group + "/" + meth)) any = true;
                if (!any) continue;
                if (!firstG) json.Append(",\n");
                firstG = false;
                json.Append("  \"" + group + "\": {\n");
                bool firstM = true;
                foreach (var meth in new[] { "cbo", "pso", "sa", "grad" })
                {
                    if (!agg.ContainsKey(group + "/" + meth)) continue;
                    var vs = agg[group + "/" + meth];
                    double sum = 0.0, mn = double.PositiveInfinity, mx = double.NegativeInfinity;
                    int succ = 0;
                    foreach (double v in vs)      // fixed-order checksum
                    {
                        sum += v;
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                        if (v <= tol) succ++;
                    }
                    var sorted = new List<double>(vs); sorted.Sort();
                    if (!firstM) json.Append(",\n");
                    firstM = false;
                    json.Append("   \"" + meth + "\": {\"mean\": " + Num(sum / vs.Count) +
                                ", \"median\": " + Num(sorted[sorted.Count / 2]) +
                                ", \"best\": " + Num(mn) + ", \"worst\": " + Num(mx) +
                                ", \"success\": " + succ + ", \"checksum\": " + Num(sum) + "}");
                }
                json.Append("\n  }");
            }
            json.Append("\n }\n}\n");
            File.WriteAllText(Path.Combine(res, "summary_csharp_h2.json"), json.ToString());
            Console.WriteLine("summary_csharp_h2.json written");
        }
    }
}
