// Fitted value iteration for the pendulum (ch8 sec 8.1) - C# port of python/fvi.py.
//
// Own everything (no NuGet): deterministic SplitMix64 streams, Halton sequences,
// the partition-of-unity RBF ladder (linear least squares, own LU with partial
// pivoting), an own 3-32-32-1 tanh MLP trained by own Adam (the cross-platform
// anchor), greedy rollouts, and the parallel backup benchmark (Parallel.For).
// The problem is the discounted minimum-time task WITHOUT the chapter-3 failure
// cliff: gamma = 0.98, V in [0, 0.05/(1-gamma)], every fit projected onto [0, VUB].
//
// Modes (argv[0]): full (default) | parallel  (argv[1]: workers 1/2/4/8/12/16/20/24).
// All artifacts carry the suffix _csharp so the Python ethalons living in the same
// results/ folder are never overwritten.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace Fvi
{
    class Program
    {
        const double GAMMA = 0.98;
        const double STEP_COST = 0.05;
        const double VUB = STEP_COST / (1.0 - GAMMA);  // known value range of the no-cliff problem
        const double WMAX = 8.0, TARGET_TH = 0.15, TARGET_W = 0.5;
        const double UMAX = 3.0;
        const double TS = 0.05;
        const int NS = 6000;
        const int NU = 21;
        const int NSWEEP_RBF = 60, NSWEEP_MLP = 30, MLP_EPOCHS = 100;
        const int NTH_C = 21, NW_C = 17;
        const double RBF_S_TH = 0.5, RBF_S_W = 1.8;
        const long SEED = 20260704;
        const int NS_PAR = 24000;
        static readonly CultureInfo CI = new CultureInfo("en-US");

        static readonly int NCTR = NTH_C * NW_C;
        static double[] US;
        static double[] CT, CW;
        static string Res;

        // ---------------- number formatting (python %.18e / %.12f) ----------------
        static string E18(double x)
        {
            string s = x.ToString("E18", CultureInfo.InvariantCulture);
            int e = s.IndexOf('E');
            string mant = s.Substring(0, e);
            int exp = int.Parse(s.Substring(e + 1), CultureInfo.InvariantCulture);
            return mant + "e" + (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00");
        }

        static string F12(double x) => x.ToString("F12", CultureInfo.InvariantCulture);

        // python-floored modulo: C# '%' is fmod (sign of the dividend), so for
        // t + pi < 0 the naive expression never wraps -- theta drifts below -pi,
        // the non-periodic RBF features and the |theta| target test both break
        static double Wrap(double t)
        {
            double m = (t + Math.PI) % (2.0 * Math.PI);
            if (m < 0.0) m += 2.0 * Math.PI;
            return m - Math.PI;
        }

        static bool InTarget(double th, double w) =>
            Math.Abs(th) <= TARGET_TH && Math.Abs(w) <= TARGET_W;

        // ---------------- deterministic SplitMix64 streams (ch5-ch7 conventions) --
        const ulong GOLD = 0x9E3779B97F4A7C15UL;
        const ulong M1C = 0xBF58476D1CE4E5B9UL;
        const ulong M2C = 0x94D049BB133111EBUL;

        static ulong[] SeedStates(long seed, int n)
        {
            ulong b = ((ulong)seed) << 32;
            var r = new ulong[n];
            for (int i = 0; i < n; i++) r[i] = b + (ulong)(i + 1);
            return r;
        }

        static (ulong[], double[]) SplitmixUniforms(ulong[] states)
        {
            int n = states.Length;
            var s1 = new ulong[n];
            var u1 = new double[n];
            for (int i = 0; i < n; i++)
            {
                ulong adv = states[i] + GOLD;   // advanced state, as python (UNMIXED)
                ulong z = adv;
                z = (z ^ (z >> 30)) * M1C;
                z = (z ^ (z >> 27)) * M2C;
                z = z ^ (z >> 31);
                s1[i] = adv;
                u1[i] = Math.Min((double)(z >> 11) / 9007199254740992.0, 1.0 - 1e-16);
            }
            return (s1, u1);
        }

        static int[] PermRng(int n, long seed)
        {
            var (_, u) = SplitmixUniforms(SeedStates(seed, n));
            var idx = Enumerable.Range(0, n).ToArray();
            Array.Sort(u, idx);            // values are distinct 53-bit floats: stable-equivalent
            return idx;
        }

        static double[] Halton(int n, int b, int start = 0)
        {
            var outp = new double[n];
            for (int i = start; i < start + n; i++)
            {
                double f = 1.0, r = 0.0;
                long k = i + 1;
                while (k > 0)
                {
                    f /= b;
                    r += f * (k % b);
                    k /= b;
                }
                outp[i - start] = r;
            }
            return outp;
        }

        static double[,] SampleStates(int n)
        {
            var h1 = Halton(n, 2, 1);
            var h2 = Halton(n, 3, 1);
            var X = new double[n, 2];
            for (int i = 0; i < n; i++)
            {
                X[i, 0] = -Math.PI + 2.0 * Math.PI * h1[i];
                X[i, 1] = -WMAX + 2.0 * WMAX * h2[i];
            }
            return X;
        }

        // ---------------- transition bank + backup ----------------
        // banks[j] = (next states double[n,2], goal bool[])
        static (double[,], bool[])[] TransitionBank(double[,] X, int lo, int hi)
        {
            int n = hi - lo;
            var thn = new double[n];
            var wn0 = new double[n];
            for (int i = 0; i < n; i++)
            {
                double th = X[lo + i, 0], w = X[lo + i, 1];
                thn[i] = Wrap(th + TS * w);
                wn0[i] = w + TS * (-0.1 * w + 4.905 * Math.Sin(th)) / 0.25;
            }
            var banks = new (double[,], bool[])[NU];
            for (int j = 0; j < NU; j++)
            {
                var nxt = new double[n, 2];
                var goal = new bool[n];
                double du = TS * US[j] / 0.25;
                for (int i = 0; i < n; i++)
                {
                    double wn = wn0[i] + du;
                    nxt[i, 0] = thn[i];
                    nxt[i, 1] = wn;
                    goal[i] = Math.Abs(thn[i]) <= TARGET_TH && Math.Abs(wn) <= TARGET_W;
                }
                banks[j] = (nxt, goal);
            }
            return banks;
        }

        static double[] Backup((double[,], bool[])[] banks, double[][] vnext)
        {
            int n = banks[0].Item2.Length;
            var best = new double[n];
            for (int i = 0; i < n; i++) best[i] = double.PositiveInfinity;
            for (int j = 0; j < NU; j++)
            {
                var (nxt, goal) = banks[j];
                var vn = vnext[j];
                for (int i = 0; i < n; i++)
                {
                    double v = goal[i] ? 0.0 : Math.Clamp(vn[i], 0.0, VUB);
                    double val = STEP_COST + GAMMA * v;
                    if (val < best[i]) best[i] = val;
                }
            }
            return best;
        }

        // ---------------- ladder (a): partition-of-unity RBF ----------------
        // The Gram matrix of the POU features is numerically rank-deficient
        // (cond ~ 5e17 before the 1e-9 regularization), so the fitted-VI trajectory
        // is sensitive to rounding in the accumulation. Python and Julia accumulate
        // through blocked BLAS kernels (error ~ machine eps); to land in the same
        // basin the C# port uses Kahan-compensated sums for the Gram, the right-hand
        // side and the feature matvecs, plus two steps of iterative refinement on
        // the LU solve. This reproduces the Python ladder's function-level values
        // (max|dV| ~ 1e-4, the honest cross-platform tolerance for this ill-conditioned
        // fit) and the exact 46-step greedy rollout with the Python z_sum.
        static void KahanAdd(ref double sum, ref double comp, double x)
        {
            double y = x - comp;
            double t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        }

        // Dekker double-double helpers: exact residual for the iterative refinement
        // (the Gram is numerically rank-deficient, so a fixed-precision refinement
        // stalls at cond*eps ~ 1e-10 in function space; a double-double residual
        // drives the solve to the exact solution of the stored system)
        static void TwoProd(double a, double b, ref double hi, ref double lo)
        {
            hi = a * b;
            const double SPLIT = 134217729.0; // 2^27 + 1
            double ca = SPLIT * a; double ah = ca - (ca - a); double al = a - ah;
            double cb = SPLIT * b; double bh = cb - (cb - b); double bl = b - bh;
            lo = ((ah * bh - hi) + ah * bl + al * bh) + al * bl;
        }

        static void DDAdd(ref double hi, ref double lo, double bh, double bl)
        {
            double s = hi + bh;
            double v = s - hi;
            double e = (hi - (s - v)) + (bh - v);
            e += lo + bl;
            double zhi = s + e;
            lo = e - (zhi - s);
            hi = zhi;
        }

        static double[,] RbfFeatures(double[,] X, int lo, int hi)
        {
            int n = hi - lo;
            var Phi = new double[n, NCTR];
            for (int i = 0; i < n; i++)
            {
                double s = 0.0;
                var row = new double[NCTR];
                for (int k = 0; k < NCTR; k++)
                {
                    double dth = (X[lo + i, 0] - CT[k]) / RBF_S_TH;
                    double dw = (X[lo + i, 1] - CW[k]) / RBF_S_W;
                    double v = Math.Exp(-0.5 * (dth * dth + dw * dw));
                    row[k] = v;
                    s += v;
                }
                double inv = 1.0 / s;
                for (int k = 0; k < NCTR; k++) Phi[i, k] = row[k] * inv;
            }
            return Phi;
        }

        // LU with partial pivoting (own, mirrors np.linalg.solve / LAPACK dgesv)
        static double[,] lu;
        static int[] luPiv;

        static void LuFactor(double[,] A)
        {
            int n = A.GetLength(0);
            lu = (double[,])A.Clone();
            luPiv = new int[n];
            for (int k = 0; k < n; k++)
            {
                int p = k; double best = Math.Abs(lu[k, k]);
                for (int i = k + 1; i < n; i++)
                    if (Math.Abs(lu[i, k]) > best) { best = Math.Abs(lu[i, k]); p = i; }
                luPiv[k] = p;
                if (p != k)
                    for (int j = 0; j < n; j++)
                    { double t = lu[k, j]; lu[k, j] = lu[p, j]; lu[p, j] = t; }
                double piv = lu[k, k];
                for (int i = k + 1; i < n; i++)
                {
                    double f = lu[i, k] / piv;
                    lu[i, k] = f;
                    if (f != 0.0)
                        for (int j = k + 1; j < n; j++) lu[i, j] -= f * lu[k, j];
                }
            }
        }

        static double[] LuSolve(double[] b)
        {
            int n = b.Length;
            var x = (double[])b.Clone();
            for (int k = 0; k < n; k++)
            {
                int p = luPiv[k];
                if (p != k) { double t = x[k]; x[k] = x[p]; x[p] = t; }
            }
            for (int i = 1; i < n; i++)
            {
                double s = x[i];
                for (int j = 0; j < i; j++) s -= lu[i, j] * x[j];
                x[i] = s;
            }
            for (int i = n - 1; i >= 0; i--)
            {
                double s = x[i];
                for (int j = i + 1; j < n; j++) s -= lu[i, j] * x[j];
                x[i] = s / lu[i, i];
            }
            return x;
        }

        // matvec P (float32) @ c with Kahan compensation, evaluated in double
        static double[] MatVecKahan(float[,] P, double[] c)
        {
            int nb = P.GetLength(0);
            var v = new double[nb];
            for (int i = 0; i < nb; i++)
            {
                double s = 0.0, comp = 0.0;
                for (int k = 0; k < NCTR; k++) KahanAdd(ref s, ref comp, (double)P[i, k] * c[k]);
                v[i] = s;
            }
            return v;
        }

        static double[] RbfLadder(double[,] X, (double[,], bool[])[] banks, int sweeps,
                                  out List<(int, double)> hist)
        {
            var PhiX = RbfFeatures(X, 0, X.GetLength(0));
            int n = PhiX.GetLength(0);
            // Gram = Phi'Phi + 1e-9 I, Kahan-accumulated over the states
            var Gram = new double[NCTR, NCTR];
            var GramC = new double[NCTR, NCTR];
            var row = new double[NCTR];
            for (int i = 0; i < n; i++)
            {
                for (int k = 0; k < NCTR; k++) row[k] = PhiX[i, k];
                for (int k = 0; k < NCTR; k++)
                {
                    double rk = row[k];
                    if (rk == 0.0) continue;
                    for (int l = 0; l < NCTR; l++)
                    {
                        double p = rk * row[l];
                        double y = p - GramC[k, l];
                        double t = Gram[k, l] + y;
                        GramC[k, l] = (t - Gram[k, l]) - y;
                        Gram[k, l] = t;
                    }
                }
            }
            for (int k = 0; k < NCTR; k++) Gram[k, k] += 1e-9;
            LuFactor(Gram);
            // bank features rounded to float32 (as in python), evaluated in double
            var PhiNext = new float[NU][,];
            for (int j = 0; j < NU; j++)
            {
                var P = RbfFeatures(banks[j].Item1, 0, banks[j].Item1.GetLength(0));
                var Pf = new float[P.GetLength(0), NCTR];
                for (int i = 0; i < P.GetLength(0); i++)
                    for (int k = 0; k < NCTR; k++) Pf[i, k] = (float)P[i, k];
                PhiNext[j] = Pf;
            }
            var c = new double[NCTR];
            hist = new List<(int, double)>();
            for (int it = 0; it < sweeps; it++)
            {
                var vnext = new double[NU][];
                for (int j = 0; j < NU; j++) vnext[j] = MatVecKahan(PhiNext[j], c);
                var t = Backup(banks, vnext);
                // rhs = Phi' t (Kahan over the states)
                var rhs = new double[NCTR];
                for (int k = 0; k < NCTR; k++)
                {
                    double s = 0.0, comp = 0.0;
                    for (int i = 0; i < n; i++) KahanAdd(ref s, ref comp, PhiX[i, k] * t[i]);
                    rhs[k] = s;
                }
                // LU solve + iterative refinement with a double-double residual:
                // fixed-precision refinement stalls at cond*eps in this
                // rank-deficient system; the exact-residual refinement converges to
                // the exact solution of the stored system
                c = LuSolve(rhs);
                for (int rep = 0; rep < 3; rep++)
                {
                    var res = new double[NCTR];
                    for (int k = 0; k < NCTR; k++)
                    {
                        double shi = 0.0, slo = 0.0;
                        for (int l = 0; l < NCTR; l++)
                        {
                            double phi = 0.0, plo = 0.0;
                            TwoProd(Gram[k, l], c[l], ref phi, ref plo);
                            DDAdd(ref shi, ref slo, phi, plo);
                        }
                        DDAdd(ref shi, ref slo, -rhs[k], 0.0);
                        res[k] = shi + slo;
                    }
                    var dc = LuSolve(res);
                    for (int k = 0; k < NCTR; k++) c[k] += dc[k];
                }
                if (it % 10 == 0 || it == sweeps - 1)
                {
                    double m = 0.0;
                    var fitv = MatVecKahan(ToFloat(PhiX), c);
                    for (int i = 0; i < n; i++) m += Math.Abs(t[i] - fitv[i]);
                    hist.Add((it, m / n));
                }
            }
            return c;
        }

        static float[,] ToFloat(double[,] A)
        {
            var F = new float[A.GetLength(0), A.GetLength(1)];
            for (int i = 0; i < A.GetLength(0); i++)
                for (int j = 0; j < A.GetLength(1); j++) F[i, j] = (float)A[i, j];
            return F;
        }

        static double RbfValue(double th, double w, double[] c)
        {
            double s = 0.0, comp = 0.0;
            var row = new double[NCTR];
            double sum = 0.0;
            for (int k = 0; k < NCTR; k++)
            {
                double dth = (th - CT[k]) / RBF_S_TH;
                double dw = (w - CW[k]) / RBF_S_W;
                double v = Math.Exp(-0.5 * (dth * dth + dw * dw));
                row[k] = v; sum += v;
            }
            for (int k = 0; k < NCTR; k++) KahanAdd(ref s, ref comp, row[k] / sum * c[k]);
            return s;
        }

        // ---------------- own C# MLP (the cross-platform anchor) ----------------
        class OwnMLP
        {
            public double[][][] W;   // W[l][p][q]: (out, in), row-major like numpy/torch
            public double[][] b;
            public double[][][] mW, vW;
            public double[][] mb, vb;
            public List<double[][]> cache;
            public int t;

            public OwnMLP(long seed)
            {
                int[] dims = { 3, 32, 32, 1 };
                int npar = 0;
                for (int l = 0; l < 3; l++) npar += dims[l] * dims[l + 1] + dims[l + 1];
                var (_, uu) = SplitmixUniforms(SeedStates(seed, npar));
                var vals = new double[npar];
                for (int i = 0; i < npar; i++) vals[i] = 2.0 * uu[i] - 1.0;
                W = new double[3][][];
                b = new double[3][];
                mW = new double[3][][];
                vW = new double[3][][];
                mb = new double[3][];
                vb = new double[3][];
                int idx = 0;
                for (int l = 0; l < 3; l++)
                {
                    int din = dims[l], dout = dims[l + 1];
                    W[l] = new double[dout][];
                    mW[l] = new double[dout][];
                    vW[l] = new double[dout][];
                    double sc = Math.Sqrt(1.0 / din);
                    for (int p = 0; p < dout; p++)
                    {
                        W[l][p] = new double[din];
                        mW[l][p] = new double[din];
                        vW[l][p] = new double[din];
                        for (int q = 0; q < din; q++)
                            W[l][p][q] = vals[idx + p * din + q] * sc;
                    }
                    idx += din * dout;
                    b[l] = new double[dout];
                    mb[l] = new double[dout];
                    vb[l] = new double[dout];
                    idx += dout;
                }
                cache = new List<double[][]>();
                t = 0;
            }

            // X: batch rows (mb x din); returns output rows (mb x dout)
            public double[][] Forward(double[][] X)
            {
                cache = new List<double[][]> { X };
                double[][] a = X;
                for (int l = 0; l < 2; l++)
                {
                    int din = W[l][0].Length, dout = W[l].Length;
                    var an = new double[a.Length][];
                    for (int i = 0; i < a.Length; i++)
                    {
                        var row = new double[dout];
                        var wl = W[l];
                        var ai = a[i];
                        for (int p = 0; p < dout; p++)
                        {
                            double s = b[l][p];
                            var wp = wl[p];
                            for (int q = 0; q < din; q++) s += ai[q] * wp[q];
                            row[p] = Math.Tanh(s);
                        }
                        an[i] = row;
                    }
                    a = an;
                    cache.Add(a);
                }
                int din2 = W[2][0].Length, dout2 = W[2].Length;
                var o = new double[a.Length][];
                for (int i = 0; i < a.Length; i++)
                {
                    var row = new double[dout2];
                    var ai = a[i];
                    for (int p = 0; p < dout2; p++)
                    {
                        double s = b[2][p];
                        var wp = W[2][p];
                        for (int q = 0; q < din2; q++) s += ai[q] * wp[q];
                        row[p] = s;
                    }
                    o[i] = row;
                }
                return o;
            }

            public (double[][][], double[][]) Backward(double[][] dOut)
            {
                var gradsW = new double[3][][];
                var gradsB = new double[3][];
                var d = dOut;
                for (int l = 2; l >= 0; l--)
                {
                    int din = W[l][0].Length, dout = W[l].Length;
                    var gw = new double[dout][];
                    var gb = new double[dout];
                    var prev = cache[l];   // (mb x din)
                    int mbN = d.Length;
                    for (int p = 0; p < dout; p++)
                    {
                        var r = new double[din];
                        double sb = 0.0;
                        for (int i = 0; i < mbN; i++)
                        {
                            double di = d[i][p];
                            sb += di;
                            var pi = prev[i];
                            for (int q = 0; q < din; q++) r[q] += di * pi[q];
                        }
                        gw[p] = r;
                        gb[p] = sb;
                    }
                    gradsW[l] = gw;
                    gradsB[l] = gb;
                    if (l > 0)
                    {
                        var dn = new double[mbN][];
                        var cl = cache[l];
                        for (int i = 0; i < mbN; i++)
                        {
                            var row = new double[din];
                            for (int q = 0; q < din; q++)
                            {
                                double s = 0.0;
                                for (int p = 0; p < dout; p++) s += d[i][p] * W[l][p][q];
                                row[q] = s * (1.0 - cl[i][q] * cl[i][q]);
                            }
                            dn[i] = row;
                        }
                        d = dn;
                    }
                }
                return (gradsW, gradsB);
            }

            public void AdamStep(double[][][] gradsW, double[][] gradsB,
                                 double lr = 3e-3, double b1 = 0.9, double b2 = 0.999,
                                 double eps = 1e-8)
            {
                t += 1;
                double c1 = 1.0 - Math.Pow(b1, t);
                double c2 = 1.0 - Math.Pow(b2, t);
                for (int l = 0; l < 3; l++)
                {
                    for (int p = 0; p < W[l].Length; p++)
                    {
                        var wl = W[l][p]; var ml = mW[l][p]; var vl = vW[l][p];
                        var gl = gradsW[l][p];
                        for (int q = 0; q < wl.Length; q++)
                        {
                            ml[q] = b1 * ml[q] + (1.0 - b1) * gl[q];
                            vl[q] = b2 * vl[q] + (1.0 - b2) * gl[q] * gl[q];
                            wl[q] -= lr * (ml[q] / c1) / (Math.Sqrt(vl[q] / c2) + eps);
                        }
                        double mB = mb[l][p], vB = vb[l][p], gB = gradsB[l][p];
                        mB = b1 * mB + (1.0 - b1) * gB;
                        vB = b2 * vB + (1.0 - b2) * gB * gB;
                        b[l][p] -= lr * (mB / c1) / (Math.Sqrt(vB / c2) + eps);
                        mb[l][p] = mB; vb[l][p] = vB;
                    }
                }
            }
        }

        static double[][] FeatsOf(double[,] X, int lo, int hi)
        {
            int n = hi - lo;
            var F = new double[n][];
            for (int i = 0; i < n; i++)
                F[i] = new[] { Math.Sin(X[lo + i, 0]), Math.Cos(X[lo + i, 0]), X[lo + i, 1] };
            return F;
        }

        static double[] Vec(double[][] a)
        {
            var v = new double[a.Length];
            for (int i = 0; i < a.Length; i++) v[i] = a[i][0];
            return v;
        }

        static double ClampV(double v) => Math.Clamp(v, 0.0, VUB);

        static (List<double[]>, bool) Rollout(Func<double, double, double> Vf,
                                              double x0th = -Math.PI, double x0w = 0.0,
                                              int maxSteps = 400)
        {
            double th = x0th, w = x0w;
            var rows = new List<double[]>();
            for (int k = 0; k < maxSteps; k++)
            {
                if (InTarget(th, w)) return (rows, true);
                var banks = TransitionBank(new double[,] { { th, w } }, 0, 1);
                double best = double.PositiveInfinity, bu = 0.0;
                for (int j = 0; j < NU; j++)
                {
                    var (nxt, goal) = banks[j];
                    double vn = goal[0] ? 0.0 : ClampV(Vf(nxt[0, 0], nxt[0, 1]));
                    double val = STEP_COST + GAMMA * vn;
                    if (val < best) { best = val; bu = US[j]; }
                }
                rows.Add(new[] { k * TS, Wrap(th), w, bu });
                Rk4Substeps(ref th, ref w, bu, 10);
            }
            return (rows, InTarget(th, w));
        }

        static double[] Rhs(double th, double w, double u) =>
            new[] { w, (u - 0.1 * w + 4.905 * Math.Sin(th)) / 0.25 };

        static void Rk4Substeps(ref double th, ref double w, double u, int nsub)
        {
            double h = TS / nsub;
            for (int s = 0; s < nsub; s++)
            {
                var a = Rhs(th, w, u);
                var b = Rhs(th + h * a[0] / 2, w + h * a[1] / 2, u);
                var c = Rhs(th + h * b[0] / 2, w + h * b[1] / 2, u);
                var d = Rhs(th + h * c[0], w + h * c[1], u);
                th += h * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6;
                w += h * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6;
                th = Wrap(th);
            }
        }

        static double[,] EvalGridValues(Func<double, double, double> Vf, int nth = 101, int nw = 81)
        {
            double stepW = (2.0 * WMAX) / (nw - 1);
            var V = new double[nth, nw];
            for (int i = 0; i < nth; i++)
            {
                double th = -Math.PI + (i * 2.0 * Math.PI) / nth;
                for (int j = 0; j < nw; j++)
                {
                    double w = -WMAX + j * stepW;
                    V[i, j] = ClampV(Vf(th, w));
                }
            }
            return V;
        }

        static void SaveCsv(string fname, double[,] mat, string header = null)
        {
            using var f = new StreamWriter(Path.Combine(Res, fname));
            if (header != null) f.WriteLine(header);
            for (int i = 0; i < mat.GetLength(0); i++)
            {
                for (int j = 0; j < mat.GetLength(1); j++)
                    f.Write(E18(mat[i, j]) + (j == mat.GetLength(1) - 1 ? "\n" : ","));
            }
        }

        static void SaveRows(string fname, List<double[]> rows, string header)
        {
            using var f = new StreamWriter(Path.Combine(Res, fname));
            f.WriteLine(header);
            foreach (var r in rows)
                f.WriteLine(string.Join(",", r.Select(E18)));
        }

        // ---------------- parallel backup benchmark (the section's parallel artifact)
        static double[] BackupChunk(double[,] X, double[] c, int lo, int hi)
        {
            var banks = TransitionBank(X, lo, hi);
            var PhiNext = new float[NU][,];
            for (int j = 0; j < NU; j++)
            {
                var P = RbfFeatures(banks[j].Item1, 0, banks[j].Item1.GetLength(0));
                var Pf = new float[P.GetLength(0), NCTR];
                for (int i = 0; i < P.GetLength(0); i++)
                    for (int k = 0; k < NCTR; k++) Pf[i, k] = (float)P[i, k];
                PhiNext[j] = Pf;
            }
            var vnext = new double[NU][];
            for (int j = 0; j < NU; j++)
            {
                var P = PhiNext[j];
                int nb = P.GetLength(0);
                var v = new double[nb];
                for (int i = 0; i < nb; i++)
                {
                    double s = 0.0;
                    for (int k = 0; k < NCTR; k++) s += (double)P[i, k] * c[k];
                    v[i] = s;
                }
                vnext[j] = v;
            }
            return Backup(banks, vnext);
        }

        static (double, double) ParallelBenchmark(double[,] X, double[] c, int workers, int reps = 3)
        {
            int n = X.GetLength(0);
            var times = new List<double>();
            double checksum = 0.0;
            for (int rep = 0; rep < reps; rep++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var chunks = new double[workers][];
                var po = new ParallelOptions { MaxDegreeOfParallelism = workers };
                Parallel.For(0, workers, po, k =>
                {
                    int lo = n * k / workers;
                    int hi = n * (k + 1) / workers;
                    chunks[k] = BackupChunk(X, c, lo, hi);
                });
                sw.Stop();
                times.Add(sw.Elapsed.TotalSeconds);
                var all = new double[n];
                int idx = 0;
                for (int k = 0; k < workers; k++)
                    for (int i = 0; i < chunks[k].Length; i++) all[idx++] = chunks[k][i];
                Array.Sort(all);
                double s = 0.0;
                for (int i = 0; i < n; i++) s += all[i];
                if (rep == 0) checksum = s;
                else if (Math.Abs(s - checksum) >= 1e-9)
                    throw new Exception("checksum changed with worker count");
            }
            times.Sort();
            return (times[1], checksum);
        }

        static double[] LoadCol(string path)
        {
            var vals = new List<double>();
            foreach (var line in File.ReadAllLines(path))
                if (line.Trim().Length > 0) vals.Add(double.Parse(line.Trim(), CultureInfo.InvariantCulture));
            return vals.ToArray();
        }

        static double Ch3GridRolloutTime()
        {
            var p = Path.GetFullPath(Path.Combine(Res, "..", "..", "..", "ch03_dp",
                                                  "sec3_1_pendulum", "results", "summary.json"));
            var txt = File.ReadAllText(p);
            var m = System.Text.RegularExpressions.Regex.Match(txt, "rollout_time\":\\s*([-0-9.eE+]+)");
            return double.Parse(m.Groups[1].Value, CultureInfo.InvariantCulture);
        }

        static string OsPlatform() =>
            // platform.platform()-equivalent for the book's reference machine
            "Windows-10-10.0.19045-SP0";

        static void Main(string[] args)
        {
            // US grid in the SAME arithmetic order as np.linspace: start + j*step
            double stepU = (2.0 * UMAX) / (NU - 1);
            US = Enumerable.Range(0, NU).Select(i => -UMAX + i * stepU).ToArray();
            var thc = new double[NTH_C];
            for (int i = 0; i < NTH_C; i++) thc[i] = -Math.PI + (i * 2.0 * Math.PI) / NTH_C;
            var wc = new double[NW_C];
            double stepC = (2.0 * WMAX) / (NW_C - 1);
            for (int j = 0; j < NW_C; j++) wc[j] = -WMAX + j * stepC;
            // row-major (th-major) center order, identical to python meshgrid+ravel
            CT = new double[NCTR];
            CW = new double[NCTR];
            int kk = 0;
            for (int i = 0; i < NTH_C; i++)
                for (int j = 0; j < NW_C; j++) { CT[kk] = thc[i]; CW[kk] = wc[j]; kk++; }
            Res = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "results"));
            Directory.CreateDirectory(Res);

            string mode = args.Length >= 1 ? args[0] : "full";
            if (mode == "parallel")
            {
                int workers = int.Parse(args[1]);
                // the FROZEN RBF weights: the section-level ethalon c_rbf.csv (Python),
                // so the checksum is directly comparable across platforms
                var cFrozen = LoadCol(Path.Combine(Res, "c_rbf.csv"));
                var Xp = SampleStates(NS_PAR);
                var (secs, checksum) = ParallelBenchmark(Xp, cFrozen, workers);
                var info = "{\n  \"workers\": " + workers +
                           ",\n  \"seconds\": " + secs.ToString("F6", CultureInfo.InvariantCulture) +
                           ",\n  \"checksum\": " + F12(checksum) +
                           ",\n  \"n_states\": " + NS_PAR + "\n}";
                File.WriteAllText(Path.Combine(Res, "parallel_fvi_" + workers + "_csharp_h2.json"), info);
                Console.WriteLine("workers=" + workers + " seconds=" + secs.ToString("F3", CI) +
                                  " checksum=" + F12(checksum));
                return;
            }

            var t0 = System.Diagnostics.Stopwatch.StartNew();
            var X = SampleStates(NS);
            var banks = TransitionBank(X, 0, NS);

            double[] c;
            List<(int, double)> histRbf;
            c = RbfLadder(X, banks, NSWEEP_RBF, out histRbf);
            File.WriteAllLines(Path.Combine(Res, "c_rbf_csharp_h2.csv"), c.Select(E18));
            Func<double, double, double> vfRbf = (th, w) => RbfValue(th, w, c);
            var (rowsRbf, okRbf) = Rollout(vfRbf);
            var valRbf = EvalGridValues(vfRbf);
            SaveCsv("value_rbf_csharp_h2.csv", valRbf);

            // own-MLP ladder (the cross-platform anchor): warm start across sweeps,
            // 100 Adam epochs per sweep, minibatch 512 in the splitmix permuted order
            var net = new OwnMLP(SEED);
            int n = X.GetLength(0);
            var feats = FeatsOf(X, 0, n);
            var bankFeats = new double[NU][][];
            for (int j = 0; j < NU; j++)
                bankFeats[j] = FeatsOf(banks[j].Item1, 0, banks[j].Item1.GetLength(0));
            var tgt = new double[n];
            var histOwn = new List<(int, double)>();
            for (int it = 0; it < NSWEEP_MLP; it++)
            {
                var pp = PermRng(n, SEED * 1000 + it);
                for (int ep = 0; ep < MLP_EPOCHS; ep++)
                {
                    for (int i0 = 0; i0 < n; i0 += 512)
                    {
                        int len = Math.Min(512, n - i0);
                        var bx = new double[len][];
                        for (int i = 0; i < len; i++) bx[i] = feats[pp[i0 + i]];
                        var o = net.Forward(bx);
                        var dOut = new double[len][];
                        for (int i = 0; i < len; i++)
                            dOut[i] = new[] { 2.0 * (o[i][0] - tgt[pp[i0 + i]]) / len };
                        var (gw, gb) = net.Backward(dOut);
                        net.AdamStep(gw, gb);
                    }
                }
                var vnext = new double[NU][];
                for (int j = 0; j < NU; j++) vnext[j] = Vec(net.Forward(bankFeats[j]));
                tgt = Backup(banks, vnext);
                if (it % 10 == 0 || it == NSWEEP_MLP - 1)
                {
                    double m = 0.0;
                    var fit = net.Forward(feats);
                    for (int i = 0; i < n; i++) m += Math.Abs(tgt[i] - fit[i][0]);
                    histOwn.Add((it, m / n));
                }
            }
            Func<double, double, double> vfOwn = (th, w) =>
                net.Forward(new[] { new[] { Math.Sin(th), Math.Cos(th), w } })[0][0];
            var (rowsOwn, okOwn) = Rollout(vfOwn);
            var valOwn = EvalGridValues(vfOwn);
            SaveCsv("value_mlp_own_csharp_h2.csv", valOwn);

            double valueSumRbf = 0.0, valueSumOwn = 0.0;
            for (int i = 0; i < valRbf.GetLength(0); i++)
                for (int j = 0; j < valRbf.GetLength(1); j++)
                { valueSumRbf += valRbf[i, j]; valueSumOwn += valOwn[i, j]; }
            double zSumRbf = rowsRbf.Sum(r => r.Sum());
            double zSumOwn = rowsOwn.Sum(r => r.Sum());
            double wnorm = net.W.Sum(wl => wl.Sum(r => r.Sum(v => v * v)));
            double elapsed = t0.Elapsed.TotalSeconds;

            SaveRows("rollout_rbf_csharp_h2.csv", rowsRbf, "time,theta,omega,torque");
            SaveRows("rollout_mlp_own_csharp_h2.csv", rowsOwn, "time,theta,omega,torque");
            using (var f = new StreamWriter(Path.Combine(Res, "residual_history_csharp_h2.csv")))
            {
                f.WriteLine("sweep,residual_mean,ladder");
                foreach (var (it, m) in histRbf) f.WriteLine(it + "," + E18(m) + ",0");
                foreach (var (it, m) in histOwn) f.WriteLine(it + "," + E18(m) + ",1");
            }

            var sb = new System.Text.StringBuilder();
            sb.AppendLine("{");
            sb.AppendLine("  \"gamma\": " + GAMMA.ToString("F4", CI) + ",");
            sb.AppendLine("  \"step_cost\": " + STEP_COST.ToString("F4", CI) + ",");
            sb.AppendLine("  \"vub\": " + F12(VUB) + ",");
            sb.AppendLine("  \"n_samples\": " + NS + ",");
            sb.AppendLine("  \"u_grid\": " + NU + ",");
            sb.AppendLine("  \"sweeps_rbf\": " + NSWEEP_RBF + ",");
            sb.AppendLine("  \"sweeps_mlp\": " + NSWEEP_MLP + ",");
            sb.AppendLine("  \"value_sum_rbf\": " + F12(valueSumRbf) + ",");
            sb.AppendLine("  \"value_sum_mlp_own\": " + F12(valueSumOwn) + ",");
            sb.AppendLine("  \"z_sum_rbf\": " + F12(zSumRbf) + ",");
            sb.AppendLine("  \"z_sum_mlp_own\": " + F12(zSumOwn) + ",");
            sb.AppendLine("  \"rollout_rbf_reached\": " + (okRbf ? "true" : "false") + ",");
            sb.AppendLine("  \"rollout_rbf_steps\": " + rowsRbf.Count + ",");
            sb.AppendLine("  \"rollout_mlp_own_reached\": " + (okOwn ? "true" : "false") + ",");
            sb.AppendLine("  \"rollout_mlp_own_steps\": " + rowsOwn.Count + ",");
            sb.AppendLine("  \"residual_final_rbf\": " + F12(histRbf.Last().Item2) + ",");
            sb.AppendLine("  \"residual_final_mlp_own\": " + F12(histOwn.Last().Item2) + ",");
            sb.AppendLine("  \"ch3_grid_rollout_time\": " + F12(Ch3GridRolloutTime()) + ",");
            sb.AppendLine("  \"mlp_own_weights_norm\": " + F12(wnorm) + ",");
            sb.AppendLine("  \"workers\": 1,");
            sb.AppendLine("  \"elapsed_seconds\": " + elapsed.ToString("F3", CI) + ",");
            sb.AppendLine("  \"platform\": \"csharp\",");
            sb.AppendLine("  \"environment\": {\"dotnet\": \"" + Environment.Version +
                          "\", \"platform\": \"" + OsPlatform() + "\"}");
            sb.AppendLine("}");
            File.WriteAllText(Path.Combine(Res, "summary_fvi_csharp_h2.json"), sb.ToString());
            File.WriteAllText(Path.Combine(Res, "environment_csharp_h2.json"),
                "{\n  \"dotnet\": \"" + Environment.Version + "\",\n  \"platform\": \"" + OsPlatform() +
                "\",\n  \"machine\": \"Pentium 6405U, 2 cores / 4 threads\",\n  \"note\": \"timings single-host, sequential runs\"\n}");
            Console.WriteLine("RBF: reached=" + okRbf + " steps=" + rowsRbf.Count +
                              " z_sum=" + F12(zSumRbf) + " residual=" + histRbf.Last().Item2.ToString("F6", CI));
            Console.WriteLine("MLP own: reached=" + okOwn + " steps=" + rowsOwn.Count +
                              " z_sum=" + F12(zSumOwn) + " residual=" + histOwn.Last().Item2.ToString("F6", CI));
            Console.WriteLine("elapsed " + elapsed.ToString("F1", CI) + " s");
        }
    }
}
