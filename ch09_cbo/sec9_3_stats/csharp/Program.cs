// Statistics of success for CBO / PSO / SA on the 5-D benchmarks (ch9 sec 9.3)
// - C# port of python/cbo_stats.py (no NuGet: own SplitMix64, Halton, Box-Muller).
//
// M = 100 runs per method per problem; per-run final best-so-far J, success
// rates at the sec9_1 tolerances, and a CBO budget study on 5-D Rastrigin
// (NITER in {50, 100, 200, 400}, M = 100 independent runs each). The
// deterministic kit and all constants are the sec9_1 ones, unchanged.
// Python = C# bitwise (same Windows libm); Julia within ~1e-9 relative.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

namespace CboStats
{
    class Program
    {
        const long SEED = 20260704;
        const int NPAR = 50, NITER = 300, M = 100, DIM = 5;
        const double DT = 0.05, LAM = 1.0, SIG0 = 2.5, ALPHA = 0.5;
        const double BETA0 = 1.0, GAMMA = 1.0;
        static readonly int[] BUDGETS = { 50, 100, 200, 400 };
        const double W_PSO = 0.729844, C1 = 1.496180, C2 = 1.496180;
        const double T0_SA = 1.0, RHO_SA = 0.99;
        static readonly double SQDT = Math.Sqrt(DT);
        static readonly int[] BASES = { 2, 3, 5, 7, 11, 13, 17, 19 };
        const double TOL_RASTRIGIN = 0.5, TOL_ACKLEY = 1e-2;

        // ---------------- deterministic kit (identical to sec9_1) ----------------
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

        static double Halton(int index, int bas)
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

        static double ClipBox(double v, double lo, double hi) =>
            v < lo ? lo : (v > hi ? hi : v);

        // ---------------- methods ----------------
        static double CboRun(int run, string fname, int niter)
        {
            var (lo, hi) = Box(fname);
            int npair = (DIM + 1) / 2;
            var X = new double[NPAR][];
            for (int i = 0; i < NPAR; i++)
            {
                X[i] = new double[DIM];
                for (int c = 0; c < DIM; c++)
                    X[i][c] = lo + (hi - lo) * Halton(run * NPAR + i, BASES[c]);
            }
            ulong nbase = Base(SEED + 1000000000L * run);
            double best = double.PositiveInfinity;
            var Jarr = new double[NPAR];
            var vg = new double[DIM];
            var z = new double[DIM];
            var Xn = new double[NPAR][];
            for (int i = 0; i < NPAR; i++) Xn[i] = new double[DIM];
            for (int it = 0; it < niter; it++)
            {
                for (int i = 0; i < NPAR; i++) Jarr[i] = J(fname, X[i]);
                double jm = Jarr[0];
                for (int i = 1; i < NPAR; i++) if (Jarr[i] < jm) jm = Jarr[i];
                if (jm < best) best = jm;
                double beta = BETA0 * (1.0 + it);          // GAMMA = 1: exact
                double sig = SIG0 / Math.Sqrt(1.0 + it);   // ALPHA = 1/2: IEEE-exact
                double zsig = sig * SQDT;
                double wSum = 0.0;
                for (int c = 0; c < DIM; c++) vg[c] = 0.0;
                for (int i = 0; i < NPAR; i++)
                {
                    double wi = Math.Exp(-beta * (Jarr[i] - jm));
                    wSum += wi;
                    for (int c = 0; c < DIM; c++) vg[c] += wi * X[i][c];
                }
                for (int c = 0; c < DIM; c++) vg[c] /= wSum;
                for (int i = 0; i < NPAR; i++)
                {
                    for (int q = 0; q < npair; q++)
                    {
                        int m = i * (niter * npair) + it * npair + q;
                        BoxMuller(Uniform(nbase + (ulong)(2 * m + 1)),
                                  Uniform(nbase + (ulong)(2 * m + 2)),
                                  out double zc, out double zs);
                        z[2 * q] = zc;
                        if (2 * q + 1 < DIM) z[2 * q + 1] = zs;
                    }
                    for (int c = 0; c < DIM; c++)
                        Xn[i][c] = ClipBox(X[i][c] - LAM * DT * (X[i][c] - vg[c])
                                           + zsig * z[c], lo, hi);
                }
                for (int i = 0; i < NPAR; i++)
                    for (int c = 0; c < DIM; c++) X[i][c] = Xn[i][c];
            }
            return best;
        }

        static double PsoRun(int run, string fname)
        {
            var (lo, hi) = Box(fname);
            var X = new double[NPAR][];
            var V = new double[NPAR][];
            var p = new double[NPAR][];
            var pJ = new double[NPAR];
            for (int i = 0; i < NPAR; i++)
            {
                X[i] = new double[DIM]; V[i] = new double[DIM]; p[i] = new double[DIM];
                for (int c = 0; c < DIM; c++)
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
            int npd = NPAR * DIM;
            var gv = new double[DIM];
            for (int it = 0; it < NITER; it++)
            {
                ulong b = Base(SEED + 2000000000L * run + 100000L * it);
                for (int c = 0; c < DIM; c++) gv[c] = p[gArg][c];
                for (int i = 0; i < NPAR; i++)
                    for (int c = 0; c < DIM; c++)
                    {
                        int e = i * DIM + c;
                        double r1 = Uniform(b + (ulong)(e + 1));
                        double r2 = Uniform(b + (ulong)(npd + e + 1));
                        V[i][c] = W_PSO * V[i][c] + C1 * r1 * (p[i][c] - X[i][c])
                                  + C2 * r2 * (gv[c] - X[i][c]);
                    }
                for (int i = 0; i < NPAR; i++)
                    for (int c = 0; c < DIM; c++)
                        X[i][c] = ClipBox(X[i][c] + V[i][c], lo, hi);
                for (int i = 0; i < NPAR; i++)
                {
                    double ji = J(fname, X[i]);
                    if (ji < pJ[i]) { pJ[i] = ji; for (int c = 0; c < DIM; c++) p[i][c] = X[i][c]; }
                }
                int gNew = 0;
                double gJnew = pJ[0];
                for (int i = 1; i < NPAR; i++) if (pJ[i] < gJnew) { gJnew = pJ[i]; gNew = i; }
                if (gJnew < gJ) { gJ = gJnew; gArg = gNew; }
                if (gJ < best) best = gJ;
            }
            return best;
        }

        static double SaRun(int run, string fname)
        {
            var (lo, hi) = Box(fname);
            int npair = (DIM + 1) / 2;
            var x = new double[DIM];
            for (int c = 0; c < DIM; c++) x[c] = lo + (hi - lo) * Halton(run, BASES[c]);
            double cur = J(fname, x);
            double best = cur, T = T0_SA;
            var z = new double[DIM];
            var xp = new double[DIM];
            ulong pb = Base(SEED + 3000000000L * run);
            for (int it = 0; it < NITER; it++)
            {
                for (int q = 0; q < npair; q++)
                {
                    BoxMuller(Uniform(pb + (ulong)(2 * (it * npair + q) + 1)),
                              Uniform(pb + (ulong)(2 * (it * npair + q) + 2)),
                              out double zc, out double zs);
                    z[2 * q] = zc;
                    if (2 * q + 1 < DIM) z[2 * q + 1] = zs;
                }
                for (int c = 0; c < DIM; c++)
                    xp[c] = ClipBox(x[c] + T * z[c], lo, hi);
                double Jp = J(fname, xp);
                double d = Jp - cur;
                if (d <= 0.0)
                {
                    for (int c = 0; c < DIM; c++) x[c] = xp[c];
                    cur = Jp;
                }
                else
                {
                    double acc = Uniform(Base(SEED + 4000000000L * run + it) + 1UL);
                    if (acc < Math.Exp(-d / T))
                    {
                        for (int c = 0; c < DIM; c++) x[c] = xp[c];
                        cur = Jp;
                    }
                }
                if (cur < best) best = cur;
                T *= RHO_SA;
            }
            return best;
        }

        static string Num(double x) => x.ToString("R", CultureInfo.InvariantCulture);

        static void Main()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string res = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "results"));
            var tasks = new List<(string meth, string fname, int run)>();
            foreach (var meth in new[] { "cbo", "pso", "sa" })
                foreach (var fname in new[] { "rastrigin", "ackley" })
                    for (int run = 0; run < M; run++)
                        tasks.Add((meth, fname, run));
            var vals = new double[tasks.Count];
            for (int k = 0; k < tasks.Count; k++)
            {
                var t = tasks[k];
                vals[k] = t.meth == "cbo" ? CboRun(t.run, t.fname, NITER)
                        : t.meth == "pso" ? PsoRun(t.run, t.fname)
                        : SaRun(t.run, t.fname);
            }
            var bvals = new double[BUDGETS.Length, M];
            for (int b = 0; b < BUDGETS.Length; b++)
                for (int run = 0; run < M; run++)
                    bvals[b, run] = CboRun(run, "rastrigin", BUDGETS[b]);

            var json = new System.Text.StringBuilder();
            json.Append("{\n \"seed\": " + SEED + ", \"M\": " + M + ", \"dim\": " + DIM +
                        ", \"npar\": " + NPAR + ", \"sig0\": " + Num(SIG0) +
                        ", \"alpha\": " + Num(ALPHA) + ",\n \"problems\": {\n");
            bool firstG = true;
            foreach (var fname in new[] { "rastrigin", "ackley" })
            {
                double tol = fname == "rastrigin" ? TOL_RASTRIGIN : TOL_ACKLEY;
                if (!firstG) json.Append(",\n");
                firstG = false;
                json.Append("  \"" + fname + "_5d\": {\n");
                bool firstM = true;
                foreach (var meth in new[] { "cbo", "pso", "sa" })
                {
                    double sum = 0.0, mn = double.PositiveInfinity, mx = double.NegativeInfinity;
                    int succ = 0;
                    var vs = new List<double>();
                    for (int k = 0; k < tasks.Count; k++)
                        if (tasks[k].meth == meth && tasks[k].fname == fname)
                            vs.Add(vals[k]);
                    vs.Sort();
                    foreach (double v in vs)       // fixed-order checksum
                    {
                        sum += v;
                        if (v < mn) mn = v;
                        if (v > mx) mx = v;
                        if (v <= tol) succ++;
                    }
                    if (!firstM) json.Append(",\n");
                    firstM = false;
                    json.Append("   \"" + meth + "\": {\"mean\": " + Num(sum / vs.Count) +
                                ", \"median\": " + Num(vs[vs.Count / 2]) +
                                ", \"best\": " + Num(mn) + ", \"worst\": " + Num(mx) +
                                ", \"success\": " + succ + ", \"checksum\": " + Num(sum) + "}");
                }
                json.Append("\n  }");
            }
            json.Append("\n },\n \"budget\": {\n");
            bool firstB = true;
            for (int b = 0; b < BUDGETS.Length; b++)
            {
                double sum = 0.0, mn = double.PositiveInfinity;
                int succ = 0;
                for (int run = 0; run < M; run++)
                {
                    double v = bvals[b, run];
                    sum += v;
                    if (v < mn) mn = v;
                    if (v <= TOL_RASTRIGIN) succ++;
                }
                if (!firstB) json.Append(",\n");
                firstB = false;
                json.Append("  \"" + BUDGETS[b] + "\": {\"mean\": " + Num(sum / M) +
                            ", \"best\": " + Num(mn) + ", \"success\": " + succ +
                            ", \"checksum\": " + Num(sum) + "}");
            }
            json.Append("\n }\n}\n");
            File.WriteAllText(Path.Combine(res, "summary_csharp.json"), json.ToString());
            Console.WriteLine("summary_csharp.json written");
        }
    }
}
