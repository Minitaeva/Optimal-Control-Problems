// CBO on a polynomial thrust parameterization of the Goddard ascent (ch9 sec 9.2)
// - C# port of python/goddard_cbo.py (no NuGet: own SplitMix64, Halton, Box-Muller).
//
// ch2 Goddard benchmark, final time FROZEN at the shooting value
// tf* = 0.19885626210374738, thrust program = degree-7 polynomial
// T(tau) = sum_k theta_k tau^k clipped to [0, 3.5]; apogee v(tf) = 0 and the
// fuel constraint m(tf) >= 0.6 enter as quadratic penalties:
//   J(theta) = -h(tf) + 1e3 max(0, 0.6 - m(tf))^2 + 1e2 v(tf)^2.
// Own fixed-step RK4 (800 steps), same rhs as ch2; the exp argument is clamped
// at 700 (overflow guard, identical on all platforms). CBO uses the sec9_1
// deterministic kit unchanged. Reference values quoted: ch2 shooting
// h* = 1.0128369183192143 (t1 = 0.0235097, t2 = 0.0726707); ch5 collocation
// h_tf = 1.012816770904. Python = C# bitwise; Julia ~1e-9 relative (openlibm).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

namespace GoddardCbo
{
    class Program
    {
        const long SEED = 20260704;
        const double TF = 0.19885626210374738;
        const int NSTEPS = 800;
        const double HDT = TF / NSTEPS;
        const double DC = 310.0, KK = 500.0, CC = 0.5, TMAX = 3.5, MF = 0.6;
        const int NDIM = 8, NPAR = 50, NITER = 400, R = 16;
        const double DT = 0.05, LAM = 1.0, BETA0 = 1.0, SIG0 = 2.5;
        const double THLO = -10.0, THHI = 10.0;
        const double MU_M = 1e3, MU_V = 1e2;
        const double HSTAR = 1.0128369183192143;
        static readonly double SQDT = Math.Sqrt(DT);
        static readonly int[] BASES = { 2, 3, 5, 7, 11, 13, 17, 19 };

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

        static double ClipBox(double v, double lo, double hi) =>
            v < lo ? lo : (v > hi ? hi : v);

        // ---------------- Goddard evaluation ----------------
        static double Thrust(double[] th, double tau)
        {
            double s = 0.0, p = 1.0;
            for (int k = 0; k < NDIM; k++)
            {
                s += th[k] * p;
                p *= tau;
            }
            return ClipBox(s, 0.0, TMAX);
        }

        // one CBO particle trajectory; state (h, v, m); returns (h, v, m) at tf
        static (double h, double v, double m) Integrate(double[] th)
        {
            double h = 1.0, v = 0.0, m = 1.0;
            for (int step = 0; step < NSTEPS; step++)
            {
                double t = step * HDT;
                double T1 = Thrust(th, t / TF);
                double T2 = Thrust(th, (t + HDT / 2.0) / TF);
                double T4 = Thrust(th, (t + HDT) / TF);

                void Rhs(double hh, double vv, double mm, double TT,
                         out double dh, out double dv, out double dm)
                {
                    double a = -KK * (hh - 1.0);
                    if (a > 700.0) a = 700.0;
                    double D = DC * vv * vv * Math.Exp(a);
                    double g = 1.0 / (hh * hh);
                    dh = vv;
                    dv = (TT - D) / mm - g;
                    dm = -TT / CC;
                }

                Rhs(h, v, m, T1, out double a1h, out double a1v, out double a1m);
                Rhs(h + HDT / 2.0 * a1h, v + HDT / 2.0 * a1v, m + HDT / 2.0 * a1m,
                    T2, out double b1h, out double b1v, out double b1m);
                Rhs(h + HDT / 2.0 * b1h, v + HDT / 2.0 * b1v, m + HDT / 2.0 * b1m,
                    T2, out double c1h, out double c1v, out double c1m);
                Rhs(h + HDT * c1h, v + HDT * c1v, m + HDT * c1m,
                    T4, out double d1h, out double d1v, out double d1m);
                h += HDT * (a1h + 2.0 * b1h + 2.0 * c1h + d1h) / 6.0;
                v += HDT * (a1v + 2.0 * b1v + 2.0 * c1v + d1v) / 6.0;
                m += HDT * (a1m + 2.0 * b1m + 2.0 * c1m + d1m) / 6.0;
            }
            return (h, v, m);
        }

        static double Objective(double[] th)
        {
            var (h, v, m) = Integrate(th);
            double pm = 0.6 - m;
            if (pm < 0.0) pm = 0.0;
            return -h + MU_M * pm * pm + MU_V * v * v;
        }

        // ---------------- CBO over theta ----------------
        static double CboRun(int run, out double[] thetaBest)
        {
            var X = new double[NPAR][];
            for (int i = 0; i < NPAR; i++)
            {
                X[i] = new double[NDIM];
                for (int c = 0; c < NDIM; c++)
                    X[i][c] = THLO + (THHI - THLO) * Halton(run * NPAR + i, BASES[c]);
            }
            ulong nbase = Base(SEED + 1000000000L * run);
            int npair = (NDIM + 1) / 2;
            double best = double.PositiveInfinity;
            thetaBest = new double[NDIM];
            var Jarr = new double[NPAR];
            var vg = new double[NDIM];
            var z = new double[NDIM];
            var Xn = new double[NPAR][];
            for (int i = 0; i < NPAR; i++) Xn[i] = new double[NDIM];
            for (int it = 0; it < NITER; it++)
            {
                for (int i = 0; i < NPAR; i++) Jarr[i] = Objective(X[i]);
                int iMin = 0;
                double jm = Jarr[0];
                for (int i = 1; i < NPAR; i++) if (Jarr[i] < jm) { jm = Jarr[i]; iMin = i; }
                if (jm < best)
                {
                    best = jm;
                    for (int c = 0; c < NDIM; c++) thetaBest[c] = X[iMin][c];
                }
                double beta = BETA0 * (1.0 + it);          // GAMMA = 1: exact
                double sig = SIG0 / Math.Sqrt(1.0 + it);   // ALPHA = 1/2: IEEE-exact
                double zsig = sig * SQDT;
                double wSum = 0.0;
                for (int c = 0; c < NDIM; c++) vg[c] = 0.0;
                for (int i = 0; i < NPAR; i++)
                {
                    double wi = Math.Exp(-beta * (Jarr[i] - jm));
                    wSum += wi;
                    for (int c = 0; c < NDIM; c++) vg[c] += wi * X[i][c];
                }
                for (int c = 0; c < NDIM; c++) vg[c] /= wSum;
                for (int i = 0; i < NPAR; i++)
                {
                    for (int q = 0; q < npair; q++)
                    {
                        int mm = i * (NITER * npair) + it * npair + q;
                        BoxMuller(Uniform(nbase + (ulong)(2 * mm + 1)),
                                  Uniform(nbase + (ulong)(2 * mm + 2)),
                                  out double zc, out double zs);
                        z[2 * q] = zc;
                        if (2 * q + 1 < NDIM) z[2 * q + 1] = zs;
                    }
                    for (int c = 0; c < NDIM; c++)
                        Xn[i][c] = ClipBox(X[i][c] - LAM * DT * (X[i][c] - vg[c])
                                           + zsig * z[c], THLO, THHI);
                }
                for (int i = 0; i < NPAR; i++)
                    for (int c = 0; c < NDIM; c++) X[i][c] = Xn[i][c];
            }
            return best;
        }

        static string Num(double x) => x.ToString("R", CultureInfo.InvariantCulture);

        static void Main()
        {
            string baseDir = AppDomain.CurrentDomain.BaseDirectory;
            string res = Path.GetFullPath(Path.Combine(baseDir, "..", "..", "..", "..", "results"));
            var resList = new (int run, double j)[R];
            for (int run = 0; run < R; run++)
                resList[run] = (run, CboRun(run, out _));
            double checksum = 0.0;
            double hBest = double.NegativeInfinity, hWorst = double.PositiveInfinity;
            double hSum = 0.0;
            int succ = 0;
            foreach (var (_, j) in resList)      // fixed-order checksum over run order
            {
                checksum += j;
                double h = -j;
                hSum += h;
                if (h > hBest) hBest = h;
                if (h < hWorst) hWorst = h;
                if (h >= HSTAR - 5e-4) succ++;
            }
            double jBestRun = resList[0].j;
            double hMean = hSum / R;
            var json = new System.Text.StringBuilder();
            json.Append("{\n \"seed\": " + SEED + ", \"ndim\": " + NDIM +
                        ", \"npar\": " + NPAR + ", \"niter\": " + NITER +
                        ", \"dt\": " + Num(DT) + ", \"lam\": " + Num(LAM) +
                        ", \"sig0\": " + Num(SIG0) + ", \"R\": " + R + ",\n" +
                        " \"tf\": " + Num(TF) + ", \"nsteps\": " + NSTEPS +
                        ", \"mu_m\": " + Num(MU_M) + ", \"mu_v\": " + Num(MU_V) + ",\n" +
                        " \"hstar_ch2\": " + Num(HSTAR) + ",\n" +
                        " \"h_final_mean\": " + Num(hMean) +
                        ", \"h_final_best\": " + Num(hBest) +
                        ", \"h_final_worst\": " + Num(hWorst) + ",\n" +
                        " \"success_5e-4\": " + succ +
                        ", \"checksum\": " + Num(checksum) + "\n}\n");
            File.WriteAllText(Path.Combine(res, "summary_csharp.json"), json.ToString());
            Console.WriteLine("summary_csharp.json written");
        }
    }
}
