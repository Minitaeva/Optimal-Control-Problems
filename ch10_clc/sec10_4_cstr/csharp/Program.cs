// Combined learning-and-control, step 4: CSTR hybrid model by residual learning.
// C# port of the frozen python prototype _work/ch10/proto_cstr2.py - own
// everything (no NuGet).
//
// The chapter-6 CSTR (c, T) with the Arrhenius term r = 3/7 c exp(3(1/1.15-1/T))
// is perturbed into a TWIN-EXPERIMENT truth plant: an unmodeled kinetics
// multiplier r_true = r * m(c,T),  m(c,T) = 1 + 0.25 sin(pi c) sin(pi (T-1)/0.5)
// (nominal recovered at c in {0,1} or T = 1; bounded, smooth, |m-1| <= 0.25).
// The residual MLP (c,T,u) -> (dc,dT) learns the per-period correction
// truth_period_map - nominal_period_map; the hybrid map is one-shot:
// x+ = RK4_nom(x,u) + MLP(x,u) (residual applied at the period end). Own MLP
// 3-48-48-2 (regression, Adam), SplitMix64 init per the chapter-8 protocol;
// TS = 0.1 s, RK4 with 4 substeps; data c~U[0.15,1.05], T~U[0.95,1.45],
// u~U[-0.4,0.4], N_DATA = 20000, 90/10 split; samples kept when the TRUTH
// landing stays in c in (0.02,1.18), T in (0.8,1.75).
//
// OCP: tf = 10 s, NOC = 40 piecewise-constant controls, single shooting,
// J = dt * sum_k |x_k - XB|^2 + 0.05 * dt * sum_k u_k^2 (dt = TF/NOC = 0.25),
// box |u| <= 0.4 as m = 80 linear inequalities gI = [u+0.4 ; 0.4-u], no
// equality constraints (mE = 0). Solved by the chapter-5 own IP-Newton engine
// (primal-dual interior-point Newton with L-BFGS Hessian, KKT-residual line
// search, feasibility restoration, own LDL^T) - a line-for-line copy from
// sec5_3_ip_newton/csharp/Program.cs; gradients by central finite differences
// (h = 1e-6). TWO-START protocol (zeros / +USAT), the lower-J solution wins -
// the SLSQP-equivalent protocol of the prototype. Both open-loop programs
// (hybrid-OCP and nominal-OCP) are applied to the truth plant and compared:
// tracking cost and terminal error.
//
// Modes (argv[0]): full (default) | parallel (argv[1]: workers 1/2/4/8).
// All artifacts carry the suffix _csharp so the Python ethalons living in the
// same results/ folder are never overwritten.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace CstrResidual
{
    class Program
    {
        const double TS = 0.1;
        const int NSUB = 4;
        const double USAT = 0.4;
        static double[] XB = { 0.7, 1.15 };
        static double[] X0 = { 0.9, 1.0 };
        const double TF = 10.0;
        const int NOC = 40;                  // piecewise-constant controls on [0, TF]
        const double DT = TF / NOC;   // the OCP control period: 0.25 s
        const double PD = DT;
        const int N_DATA = 20000;
        const int N_DATA_PAR = 2000000;
        const int EPOCHS = 600;
        const int HID = 48;
        const long SEED = 20260704;
        const double B_KIN = 0.25;           // unmodeled kinetics multiplier amplitude
        const double H_FD = 1e-6;            // central-difference gradient step

        static string Res;

        // ---------------- plant ----------------
        // chapter-6 nominal CSTR rhs + the twin-experiment kinetics multiplier
        static double[] RhsCstr(double[] x, double u, bool truth)
        {
            double c = x[0], T = x[1];
            double r = 3.0 / 7.0 * c * Math.Exp(3.0 * (1.0 / 1.15 - 1.0 / T));
            if (truth) r *= 1.0 + B_KIN * Math.Sin(Math.PI * c) * Math.Sin(Math.PI * (T - 1.0) / 0.5);
            return new[] { 1.0 - c - r, 1.0 - T + 0.5 * r + u };
        }

        // one control period: RK4 with 4 substeps
        static double[] Rk4Cstr(double[] x, double u, double dt, bool truth)
        {
            var xn = (double[])x.Clone();
            double h = dt / NSUB;
            for (int s2 = 0; s2 < NSUB; s2++)
            {
                var k1 = RhsCstr(xn, u, truth);
                var x2 = new double[2]; for (int i = 0; i < 2; i++) x2[i] = xn[i] + 0.5 * h * k1[i];
                var k2 = RhsCstr(x2, u, truth);
                var x3 = new double[2]; for (int i = 0; i < 2; i++) x3[i] = xn[i] + 0.5 * h * k2[i];
                var k3 = RhsCstr(x3, u, truth);
                var x4 = new double[2]; for (int i = 0; i < 2; i++) x4[i] = xn[i] + h * k3[i];
                var k4 = RhsCstr(x4, u, truth);
                for (int i = 0; i < 2; i++) xn[i] += h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
            }
            return xn;
        }

        // ---------------- deterministic SplitMix64 streams (ch5-ch8 conventions) --
        const ulong GOLD = 0x9E3779B97F4A7C15UL;
        const ulong M1C = 0xBF58476D1CE4E5B9UL;
        const ulong M2C = 0x94D049BB133111EBUL;

        static ulong[] SeedStates(long seed, int n, int start = 0)
        {
            ulong b = ((ulong)seed) << 32;
            var r = new ulong[n];
            for (int i = 0; i < n; i++) r[i] = b + (ulong)(start + 1 + i);
            return r;
        }

        static (ulong[], double[]) SplitmixUniforms(ulong[] states)
        {
            int n = states.Length;
            var s1 = new ulong[n];
            var u1 = new double[n];
            for (int i = 0; i < n; i++)
            {
                ulong adv = states[i] + GOLD;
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
            Array.Sort(u, idx);
            return idx;
        }

        // random one-step experiments -> X = (c,T,u), Y = truth_period - nominal_period
        // (truth landing box c in (0.02,1.18), T in (0.8,1.75)); streams are per
        // GLOBAL index (start + i), so any chunking yields identical data
        static (double[][], double[][]) CollectData(int ntr, long seed = SEED, int start = 0)
        {
            ulong[] s = SeedStates(seed, ntr, start);
            var sa = (ulong[])s.Clone();
            var uu = new double[4][];
            for (int k = 0; k < 4; k++)
            {
                var (sn, uk) = SplitmixUniforms(sa);
                uu[k] = uk; sa = sn;
            }
            var X = new List<double[]>();
            var Y = new List<double[]>();
            for (int i = 0; i < ntr; i++)
            {
                double c = 0.15 + 0.90 * uu[0][i];
                double T = 0.95 + 0.50 * uu[1][i];
                double u = -USAT + 2.0 * USAT * uu[2][i];
                var x = new[] { c, T };
                var xt = Rk4Cstr(x, u, PD, true);
                if (!(xt[0] > 0.02 && xt[0] < 1.18 && xt[1] > 0.8 && xt[1] < 1.75)) continue;
                var xn2 = Rk4Cstr(x, u, PD, false);
                X.Add(new[] { c, T, u });
                Y.Add(new[] { xt[0] - xn2[0], xt[1] - xn2[1] });
            }
            return (X.ToArray(), Y.ToArray());
        }

        // ---------------- own C# MLP (the cross-platform anchor) ----------------
        class OwnMLP
        {
            public double[][][] W;   // W[l][p][q]: (out, in), row-major like numpy
            public double[][] b;
            public double[][][] mW, vW;
            public double[][] mb, vb;
            public List<double[][]> cache;
            public int t;

            public OwnMLP(int inp, int hid, int outd, long seed)
            {
                int[] dims = { inp, hid, hid, outd };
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
                    var prev = cache[l];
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
                                 double lr = 1e-3, double b1 = 0.9, double b2 = 0.999,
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

        static OwnMLP RegressTrain(double[][] X, double[][] Y, int epochs, long seed,
                                   double lr = 1e-3)
        {
            var net = new OwnMLP(X[0].Length, HID, Y[0].Length, seed);
            int n = X.Length;
            for (int ep = 0; ep < epochs; ep++)
            {
                var pp = PermRng(n, seed * 1000 + ep);
                for (int i0 = 0; i0 < n; i0 += 512)
                {
                    int len = Math.Min(512, n - i0);
                    var bx = new double[len][];
                    var by = new double[len][];
                    for (int i = 0; i < len; i++) { bx[i] = X[pp[i0 + i]]; by[i] = Y[pp[i0 + i]]; }
                    var outp = net.Forward(bx);
                    var dOut = new double[len][];
                    for (int i = 0; i < len; i++)
                    {
                        var row = new double[by[i].Length];
                        for (int c = 0; c < by[i].Length; c++)
                            row[c] = 2.0 * (outp[i][c] - by[i][c]) / len;
                        dOut[i] = row;
                    }
                    var (gw, gb) = net.Backward(dOut);
                    net.AdamStep(gw, gb, lr);
                }
            }
            return net;
        }

        // ---------------- IP-Newton engine: verbatim copy from ch5 sec5_3 ---------
        // (sec5_3_ip_newton/csharp/Program.cs; itself a line-for-line sec5_1 copy).
        // Constants TFBA = 0.995, MU0 = 0.1, TOL = 1e-8, MAX_IT = 800 - frozen.
        const double TFBA = 0.995, MU0 = 0.1, TOL = 1e-8;
        const int MAX_IT = 800;

        // ---------------- small dense linear algebra (own, no NuGet) ----------------
        static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
        static double Norm(double[] a) => Math.Sqrt(Dot(a, a));

        static double[,] MatMul(double[,] A, double[,] B)
        {
            int n = A.GetLength(0), k = A.GetLength(1), m = B.GetLength(1);
            var C = new double[n, m];
            for (int i = 0; i < n; i++)
                for (int t = 0; t < k; t++)
                {
                    double a = A[i, t];
                    if (a == 0) continue;
                    for (int j = 0; j < m; j++) C[i, j] += a * B[t, j];
                }
            return C;
        }
        static double[,] Trans(double[,] A)
        {
            int n = A.GetLength(0), m = A.GetLength(1);
            var T = new double[m, n];
            for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) T[j, i] = A[i, j];
            return T;
        }
        static double[] MatVec(double[,] A, double[] x)
        {
            int n = A.GetLength(0), m = A.GetLength(1);
            var r = new double[n];
            for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < m; j++) s += A[i, j] * x[j]; r[i] = s; }
            return r;
        }

        static double[] LbfgsHApply(List<double[]> S, List<double[]> Y, double gamma, double[] g)
        {
            int m = S.Count;
            var q = (double[])g.Clone();
            var al = new double[m];
            for (int i = m - 1; i >= 0; i--)
            {
                double d = Dot(S[i], Y[i]);
                if (Math.Abs(d) < 1e-300) continue;
                al[i] = Dot(S[i], q) / d;
                for (int j = 0; j < q.Length; j++) q[j] -= al[i] * Y[i][j];
            }
            var r = new double[g.Length];
            for (int j = 0; j < g.Length; j++) r[j] = gamma * q[j];
            for (int i = 0; i < m; i++)
            {
                double d = Dot(S[i], Y[i]);
                if (Math.Abs(d) < 1e-300) continue;
                double b = Dot(Y[i], r) / d;
                for (int j = 0; j < r.Length; j++) r[j] += (al[i] - b) * S[i][j];
            }
            return r;
        }

        static double[,] GaussJordanInverse(double[,] Min)
        {
            int n = Min.GetLength(0);
            var A = (double[,])Min.Clone();
            var iv = new double[n, n];
            for (int i = 0; i < n; i++) iv[i, i] = 1.0;
            for (int k = 0; k < n; k++)
            {
                int p = k;
                double best = Math.Abs(A[k, k]);
                for (int i = k + 1; i < n; i++) if (Math.Abs(A[i, k]) > best) { best = Math.Abs(A[i, k]); p = i; }
                if (best < 1e-300) throw new Exception("singular in gauss_jordan_inverse");
                if (p != k)
                    for (int j = 0; j < n; j++)
                    {
                        double t = A[k, j]; A[k, j] = A[p, j]; A[p, j] = t;
                        t = iv[k, j]; iv[k, j] = iv[p, j]; iv[p, j] = t;
                    }
                double piv = A[k, k];
                for (int j = 0; j < n; j++) { A[k, j] /= piv; iv[k, j] /= piv; }
                for (int i = 0; i < n; i++)
                {
                    if (i == k) continue;
                    double c = A[i, k];
                    if (c == 0) continue;
                    for (int j = 0; j < n; j++) { A[i, j] -= c * A[k, j]; iv[i, j] -= c * iv[k, j]; }
                }
            }
            return iv;
        }

        static double[] LdlSolve(double[,] Mm, double[] rhs, ref double delta)
        {
            int n = Mm.GetLength(0);
            double dlt = delta;
            for (int attempt = 0; attempt < 10; attempt++)
            {
                var A = (double[,])Mm.Clone();
                var d = new double[n];
                var L = new double[n, n];
                bool ok = true;
                for (int j = 0; j < n; j++)
                {
                    double dj = A[j, j];
                    if (!double.IsFinite(dj) || Math.Abs(dj) < 1e-300) { ok = false; break; }
                    d[j] = dj;
                    if (j + 1 < n)
                    {
                        for (int i = j + 1; i < n; i++) L[i, j] = A[i, j] / dj;
                        for (int i = j + 1; i < n; i++)
                        {
                            double lij = L[i, j];
                            for (int k2 = j + 1; k2 < n; k2++) A[i, k2] -= dj * lij * L[k2, j];
                        }
                    }
                }
                if (ok)
                {
                    var y = new double[n];
                    for (int i = 0; i < n; i++)
                    {
                        double s = rhs[i];
                        for (int j = 0; j < i; j++) s -= L[i, j] * y[j];
                        y[i] = s;
                    }
                    var x = new double[n];
                    for (int i = 0; i < n; i++) x[i] = y[i] / d[i];
                    for (int i = n - 1; i >= 0; i--)
                    {
                        double s = 0;
                        for (int j = i + 1; j < n; j++) s += L[j, i] * x[j];
                        x[i] -= s;
                    }
                    bool fin = true;
                    foreach (double v in x) if (!double.IsFinite(v)) { fin = false; break; }
                    if (fin) { delta = dlt; return x; }
                }
                dlt *= 100.0;
            }
            throw new Exception("ldl_solve failed");
        }

        // ---------------- IPM engine (verbatim from sec5_1) ----------------
        struct IpmInfo { public int Iters; public bool Ok; public double ZSum; }

        static double[] IpmSolve(int n, int mE, int mI,
            Func<double[], double> fVal, Func<double[], double[]> fGrad,
            Func<double[], double[]> gE, Func<double[], double[,]> gEJac,
            Func<double[], double[]> gI, Func<double[], double[,]> gIJac,
            double[] z0, out IpmInfo info, bool verbose = false,
            Func<double[], double[], double[], double[,]> gnH = null,
            double[] lamOut = null, double[] nuOut = null)
        {
            // sec5_3 addition vs the sec5_1 copy: lamOut/nuOut (optional) receive the
            // final multipliers, needed for the tiny-QP validation printout.
            var z = (double[])z0.Clone();
            var gI0 = gI(z);
            var s = new double[mI];
            for (int i = 0; i < mI; i++) s[i] = Math.Max(gI0[i], 0.1) + 0.1;
            var lam = new double[mE];
            var nu = new double[mI];
            for (int i = 0; i < mI; i++) nu[i] = 1.0;
            double mu = MU0, gamma = 1.0, delta = 1e-8;
            var S = new List<double[]>(); var Y = new List<double[]>();
            info = new IpmInfo { Iters = 0, Ok = false };
            for (int it = 1; it <= MAX_IT; it++)
            {
                var gEv = gE(z);
                var gIv = gI(z);
                var rs = new double[mI];
                for (int i = 0; i < mI; i++) rs[i] = gIv[i] - s[i];
                var grad = fGrad(z);
                var A = gEJac(z);
                var B = gIJac(z);
                var rd = new double[n];
                for (int i = 0; i < n; i++) rd[i] = grad[i];
                for (int i = 0; i < mE; i++) { double l = lam[i]; for (int j = 0; j < n; j++) rd[j] += A[i, j] * l; }
                for (int i = 0; i < mI; i++) { double v = nu[i]; for (int j = 0; j < n; j++) rd[j] -= B[i, j] * v; }
                var rc = new double[mI];
                for (int i = 0; i < mI; i++) rc[i] = s[i] * nu[i] - mu;
                double pinf = 0.0;
                if (mE > 0) foreach (double v in gEv) pinf = Math.Max(pinf, Math.Abs(v));
                if (mI > 0) foreach (double v in rs) pinf = Math.Max(pinf, Math.Abs(v));
                double dinf = 0.0;
                foreach (double v in rd) dinf = Math.Max(dinf, Math.Abs(v));
                double comp = 0.0;
                if (mI > 0) foreach (double v in rc) comp = Math.Max(comp, Math.Abs(v));
                double trueComp = 0.0;
                if (mI > 0) for (int i = 0; i < mI; i++) trueComp = Math.Max(trueComp, Math.Abs(s[i] * nu[i]));
                if (verbose) Console.WriteLine(FormattableString.Invariant($"  it={it,3} mu={mu:E2} pinf={pinf:E2} dinf={dinf:E2} comp={comp:E2}"));
                if (pinf <= TOL && dinf <= TOL && trueComp <= TOL) { info.Iters = it; info.Ok = true; break; }
                double barrierRes = Math.Max(Math.Max(pinf, dinf), comp);
                if (barrierRes <= 0.01 * mu) mu = Math.Max(0.2 * mu, 1e-11);
                double[,] W;
                if (gnH != null)
                {
                    W = gnH(z, lam, nu); // exact (Gauss-Newton) Hessian of the Lagrangian
                }
                else
                {
                    var H = new double[n, n];
                    var e = new double[n];
                    for (int i = 0; i < n; i++)
                    {
                        e[i] = 1.0;
                        var hi = LbfgsHApply(S, Y, gamma, e);
                        for (int j = 0; j < n; j++) H[j, i] = hi[j];
                        e[i] = 0.0;
                    }
                    W = GaussJordanInverse(H);
                    for (int i = 0; i < n; i++) W[i, i] += 1e-10;
                }
                var D = new double[mI];
                for (int i = 0; i < mI; i++) D[i] = nu[i] / s[i];
                var K = new double[n + mE, n + mE];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < n; j++) K[i, j] = W[i, j] + delta * (i == j ? 1.0 : 0.0);
                    for (int i2 = 0; i2 < mI; i2++)
                    {
                        double d = D[i2];
                        if (d == 0) continue;
                        for (int j = 0; j < n; j++) K[i, j] += B[i2, i] * d * B[i2, j];
                    }
                }
                for (int i = 0; i < mE; i++)
                    for (int j = 0; j < n; j++)
                    {
                        K[j, n + i] = A[i, j];
                        K[n + i, j] = A[i, j];
                        K[n + i, n + i] = -delta;
                    }
                var rhs = new double[n + mE];
                for (int j = 0; j < n; j++)
                {
                    double v = rd[j];
                    for (int i = 0; i < mI; i++) v += B[i, j] * (D[i] * rs[i] + rc[i] / s[i]);
                    rhs[j] = -v;
                }
                for (int i = 0; i < mE; i++) rhs[n + i] = -gEv[i];
                double dl2 = delta;
                var step = LdlSolve(K, rhs, ref dl2);
                delta = dl2;
                var dz = new double[n];
                for (int j = 0; j < n; j++) dz[j] = step[j];
                var dl = new double[mE];
                for (int i = 0; i < mE; i++) dl[i] = step[n + i];
                var dnu = new double[mI];
                var Bdz = MatVec(B, dz);
                for (int i = 0; i < mI; i++) dnu[i] = -(D[i] * (rs[i] + Bdz[i])) - rc[i] / s[i];
                var ds = new double[mI];
                for (int i = 0; i < mI; i++) ds[i] = -(rc[i] + s[i] * dnu[i]) / nu[i];
                double amax = 1.0;
                for (int i = 0; i < mI; i++)
                {
                    if (ds[i] < 0) amax = Math.Min(amax, TFBA * (-s[i] / ds[i]));
                    if (dnu[i] < 0) amax = Math.Min(amax, TFBA * (-nu[i] / dnu[i]));
                }
                double a = Math.Min(1.0, amax);

                Func<double[], double[], double[], double[], double> fNorm = (zz, ss, ll, nn) =>
                {
                    var rdd = fGrad(zz);
                    var Ae = gEJac(zz);
                    var Be = gIJac(zz);
                    for (int i = 0; i < mE; i++) { double l = ll[i]; for (int j = 0; j < n; j++) rdd[j] += Ae[i, j] * l; }
                    for (int i = 0; i < mI; i++) { double v = nn[i]; for (int j = 0; j < n; j++) rdd[j] -= Be[i, j] * v; }
                    double v2 = Dot(rdd, rdd);
                    if (mE > 0) { var gv = gE(zz); v2 += Dot(gv, gv); }
                    if (mI > 0)
                    {
                        var gi = gI(zz);
                        for (int i = 0; i < mI; i++) { double q = gi[i] - ss[i]; v2 += q * q; }
                        for (int i = 0; i < mI; i++) { double q = ss[i] * nn[i] - mu; v2 += q * q; }
                    }
                    return Math.Sqrt(v2);
                };
                double fCur = fNorm(z, s, lam, nu);
                for (int bt = 0; bt < 50; bt++)
                {
                    var zt = new double[n]; var st = new double[mI];
                    var lt = new double[mE]; var nt = new double[mI];
                    for (int j = 0; j < n; j++) zt[j] = z[j] + a * dz[j];
                    for (int i = 0; i < mI; i++) { st[i] = s[i] + a * ds[i]; nt[i] = Math.Max(nu[i] + a * dnu[i], 1e-10); }
                    for (int i = 0; i < mE; i++) lt[i] = lam[i] + a * dl[i];
                    if (fNorm(zt, st, lt, nt) <= (1.0 - 1e-4 * a) * fCur || a < 1e-10) break;
                    a *= 0.5;
                }
                if (a < 1e-6)
                {
                    // feasibility restoration: least-norm corrections on primal feasibility
                    for (int r2 = 0; r2 < 5; r2++)
                    {
                        var ge = gE(z);
                        double mx = 0; foreach (double v in ge) mx = Math.Max(mx, Math.Abs(v));
                        if (mE == 0 || mx < 1e-10) break;
                        var Ae = gEJac(z);
                        var Hm = MatMul(Ae, Trans(Ae));
                        for (int i = 0; i < mE; i++) Hm[i, i] += 1e-6;
                        var yv2 = LdlSolve(Hm, ge, ref delta);
                        var corr = MatVec(Trans(Ae), yv2);
                        for (int j = 0; j < n; j++) z[j] -= corr[j];
                        var gnew = gI(z);
                        for (int i = 0; i < mI; i++) s[i] = Math.Max(gnew[i], 1e-2);
                    }
                    S.Clear(); Y.Clear(); gamma = 1.0;
                    continue;
                }
                var zNew = new double[n]; var sNew = new double[mI];
                var lamNew = new double[mE]; var nuNew = new double[mI];
                for (int j = 0; j < n; j++) zNew[j] = z[j] + a * dz[j];
                for (int i = 0; i < mI; i++) { sNew[i] = s[i] + a * ds[i]; nuNew[i] = Math.Max(nu[i] + a * dnu[i], 1e-10); }
                for (int i = 0; i < mE; i++) lamNew[i] = lam[i] + a * dl[i];
                var rdNew = fGrad(zNew);
                var Ae2 = gEJac(zNew); var Be2 = gIJac(zNew);
                for (int i = 0; i < mE; i++) { double l = lamNew[i]; for (int j = 0; j < n; j++) rdNew[j] += Ae2[i, j] * l; }
                for (int i = 0; i < mI; i++) { double v = nuNew[i]; for (int j = 0; j < n; j++) rdNew[j] -= Be2[i, j] * v; }
                var yv = new double[n]; var sv = new double[n];
                for (int j = 0; j < n; j++) { yv[j] = rdNew[j] - rd[j]; sv[j] = zNew[j] - z[j]; }
                if (Dot(sv, yv) > 1e-10 * Norm(sv) * Norm(yv))
                {
                    S.Add(sv); Y.Add(yv);
                    gamma = Dot(sv, yv) / Math.Max(Dot(yv, yv), 1e-300);
                    if (!(1e-10 < gamma && gamma < 1e10)) { S.Clear(); Y.Clear(); gamma = 1.0; }
                    if (S.Count > 20) { S.RemoveAt(0); Y.RemoveAt(0); }
                }
                z = zNew; s = sNew; lam = lamNew; nu = nuNew;
            }
            double zs = 0; foreach (double v in z) zs += v;
            info.ZSum = zs;
            if (lamOut != null) for (int i = 0; i < mE; i++) lamOut[i] = lam[i];
            if (nuOut != null) for (int i = 0; i < mI; i++) nuOut[i] = nu[i];
            return z;
        }

        // ---------------- OCP: single shooting over NOC piecewise-constant controls
        // hybrid period map: x+ = RK4_nom(x,u) + MLP(x,u) (residual at the period end)
        static double[] StepHyb(OwnMLP net, double[] x, double u)
        {
            var xn = Rk4Cstr(x, u, PD, false);
            var z = net.Forward(new[] { new[] { x[0], x[1], u } })[0];
            return new[] { xn[0] + z[0], xn[1] + z[1] };
        }

        // rollout on the planning model: xs[0..NOC], one period map step per control
        static double[][] Rollout(OwnMLP net, bool hybrid, double[] x0, double[] us)
        {
            var xs = new double[NOC + 1][];
            var x = (double[])x0.Clone();
            xs[0] = (double[])x.Clone();
            for (int k = 0; k < NOC; k++)
            {
                x = hybrid ? StepHyb(net, x, us[k]) : Rk4Cstr(x, us[k], PD, false);
                xs[k + 1] = (double[])x.Clone();
            }
            return xs;
        }

        // J = dt * sum_{k=0..NOC-1} |x_k - XB|^2 + 0.05 * dt * sum u_k^2 (dt = TF/NOC)
        static double Cost(double[][] xs, double[] us)
        {
            double q = 0.0;
            for (int k = 0; k < NOC; k++)
            {
                double d0 = xs[k][0] - XB[0], d1 = xs[k][1] - XB[1];
                q += d0 * d0 + d1 * d1 + 0.05 * us[k] * us[k];
            }
            return DT * q;
        }

        // exact Gauss-Newton Hessian of J via forward sensitivities (the ch5 gnH
        // contract; the box constraints are linear and add nothing to the
        // Lagrangian Hessian). S_k = d x_k / d u is propagated through the
        // FD-linearized period map; W = 2*DT*sum_k S_k^T S_k + 0.1*DT*I.
        static double[,] GnHessian(OwnMLP net, bool hybrid, double[] us)
        {
            const double H = 1e-7;
            var W = new double[NOC, NOC];
            var S = new double[2, NOC];
            var x = (double[])X0.Clone();
            for (int k = 0; k < NOC; k++)
            {
                for (int j1 = 0; j1 < NOC; j1++)
                    for (int j2 = 0; j2 < NOC; j2++)
                        W[j1, j2] += 2.0 * DT * (S[0, j1] * S[0, j2] + S[1, j1] * S[1, j2]);
                double u = us[k];
                var A = new double[2, 2];
                var b = new double[2];
                for (int c = 0; c < 2; c++)
                {
                    var xp = (double[])x.Clone(); xp[c] += H;
                    var xm = (double[])x.Clone(); xm[c] -= H;
                    var sp = hybrid ? StepHyb(net, xp, u) : Rk4Cstr(xp, u, PD, false);
                    var sm = hybrid ? StepHyb(net, xm, u) : Rk4Cstr(xm, u, PD, false);
                    A[0, c] = (sp[0] - sm[0]) / (2.0 * H);
                    A[1, c] = (sp[1] - sm[1]) / (2.0 * H);
                }
                var bp = hybrid ? StepHyb(net, x, u + H) : Rk4Cstr(x, u + H, PD, false);
                var bm = hybrid ? StepHyb(net, x, u - H) : Rk4Cstr(x, u - H, PD, false);
                b[0] = (bp[0] - bm[0]) / (2.0 * H);
                b[1] = (bp[1] - bm[1]) / (2.0 * H);
                var Sn = new double[2, NOC];
                for (int r = 0; r < 2; r++)
                {
                    for (int j = 0; j < NOC; j++)
                        Sn[r, j] = A[r, 0] * S[0, j] + A[r, 1] * S[1, j];
                    Sn[r, k] += b[r];
                }
                S = Sn;
                x = hybrid ? StepHyb(net, x, u) : Rk4Cstr(x, u, PD, false);
            }
            for (int j = 0; j < NOC; j++) W[j, j] += 0.1 * DT;
            return W;
        }

        sealed class OcpOut
        {
            public double[] Us; public double J;
            public double[] J0; public double[] Jf;
            public int[] Iters; public bool[] Ok;
        }

        // two-start IP-Newton solve (zeros / +USAT), the lower-J solution wins -
        // the SLSQP-equivalent protocol of the prototype
        static OcpOut SolveOcp(string tag, OwnMLP net, bool hybrid)
        {
            Func<double[], double> cost = us => Cost(Rollout(net, hybrid, X0, us), us);
            int n = NOC, mI = 2 * NOC;
            var res = new OcpOut { J0 = new double[2], Jf = new double[2], Iters = new int[2], Ok = new bool[2] };
            double bestJ = double.PositiveInfinity;
            double[] bestUs = null;
            for (int st = 0; st < 2; st++)
            {
                var z0 = new double[n];
                if (st == 1) for (int k = 0; k < n; k++) z0[k] = USAT;
                res.J0[st] = cost(z0);
                var us = IpmSolve(n, 0, mI, cost,
                    z =>
                    {
                        // central finite differences (fGrad)
                        var g = new double[n];
                        for (int j = 0; j < n; j++)
                        {
                            var zp = (double[])z.Clone(); zp[j] += H_FD;
                            var zm = (double[])z.Clone(); zm[j] -= H_FD;
                            g[j] = (cost(zp) - cost(zm)) / (2.0 * H_FD);
                        }
                        return g;
                    },
                    z => new double[0],
                    z => new double[0, n],
                    z =>
                    {
                        // gI = [u+0.4 ; 0.4-u] (mI = 80 linear inequalities)
                        var v = new double[mI];
                        for (int k = 0; k < NOC; k++) { v[k] = z[k] + USAT; v[NOC + k] = USAT - z[k]; }
                        return v;
                    },
                    z =>
                    {
                        var Jm = new double[mI, n];
                        for (int k = 0; k < NOC; k++) { Jm[k, k] = 1.0; Jm[NOC + k, k] = -1.0; }
                        return Jm;
                    },
                    z0, out var info, false,
                (z, lam, nu) => GnHessian(net, hybrid, z));
                res.Jf[st] = cost(us);
                res.Iters[st] = info.Iters;
                res.Ok[st] = info.Ok;
                Console.WriteLine(FormattableString.Invariant($"  [{tag}] start J={res.J0[st]:F4} -> J={res.Jf[st]:F6} iters={info.Iters} ok={info.Ok}"));
                if (res.Jf[st] < bestJ) { bestJ = res.Jf[st]; bestUs = us; }
            }
            res.Us = bestUs;
            res.J = bestJ;
            return res;
        }

        // truth plant over the same grid (one RK4 period per control)
        static double[][] RollTruth(double[] us)
        {
            var xs = new double[NOC + 1][];
            var x = (double[])X0.Clone();
            xs[0] = (double[])x.Clone();
            for (int k = 0; k < NOC; k++)
            {
                x = Rk4Cstr(x, us[k], PD, true);
                xs[k + 1] = (double[])x.Clone();
            }
            return xs;
        }

        // trajectory CSV: 41 rows "time,c,T,u", u = the control applied on
        // [t, t+dt) of that row's period (u = 0 on the terminal row) - matches
        // the python prototype output format
        static void WriteTraj(string path, double[][] xs, double[] us)
        {
            using (var f = new StreamWriter(path))
            {
                f.WriteLine("time,c,T,u");
                for (int k = 0; k <= NOC; k++)
                {
                    double uk = k < NOC ? us[k] : 0.0;
                    f.WriteLine(string.Join(",", new[] {
                        (k * DT).ToString("E17", CultureInfo.InvariantCulture),
                        xs[k][0].ToString("E17", CultureInfo.InvariantCulture),
                        xs[k][1].ToString("E17", CultureInfo.InvariantCulture),
                        uk.ToString("E17", CultureInfo.InvariantCulture) }));
                }
            }
        }

        static (double[][], double[][]) DataChunk((int lo, int hi) span)
        {
            return CollectData(span.hi - span.lo, SEED, span.lo);
        }

        static void Main(string[] args)
        {
            Res = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "results"));
            Directory.CreateDirectory(Res);
            string mode = args.Length >= 1 ? args[0] : "full";

            if (mode == "parallel")
            {
                int workers = args.Length >= 2 ? int.Parse(args[1]) : 1;
                if (workers < 1) workers = 1;
                var spans = new (int lo, int hi)[workers];
                for (int k = 0; k < workers; k++)
                    spans[k] = (N_DATA_PAR * k / workers, N_DATA_PAR * (k + 1) / workers);
                double checksum = 0.0;
                var times = new List<double>();
                for (int rep = 0; rep < 3; rep++)
                {
                    var t0 = System.Diagnostics.Stopwatch.StartNew();
                    var chunks = new double[workers][][];
                    Parallel.For(0, workers, k => { chunks[k] = DataChunk(spans[k]).Item1; });
                    times.Add(t0.Elapsed.TotalSeconds);
                    var allpx = new List<double>();
                    for (int k = 0; k < workers; k++)
                        foreach (var row in chunks[k]) allpx.Add(row[0]);
                    allpx.Sort();
                    double s = allpx.Sum();
                    if (rep == 0) checksum = s;
                    if (Math.Abs(s - checksum) >= 1e-9)
                        throw new Exception("checksum changed with worker count");
                }
                times.Sort();
                double med = times[1];
                File.WriteAllText(Path.Combine(Res, $"parallel_data_{workers}_csharp.json"),
                    "{\n  \"workers\": " + workers + ",\n  \"seconds\": " +
                    med.ToString("F6", CultureInfo.InvariantCulture) + ",\n  \"checksum\": " +
                    checksum.ToString("F12", CultureInfo.InvariantCulture) + ",\n  \"n_data\": " +
                    N_DATA_PAR + "\n}\n");
                Console.WriteLine($"workers={workers} seconds={med:F3} checksum={checksum:F12}");
                return;
            }

            var sw = System.Diagnostics.Stopwatch.StartNew();
            var (X, Y) = CollectData(N_DATA);
            int cut = (int)(0.9 * X.Length);
            var Xtr = X.Take(cut).ToArray();
            var Ytr = Y.Take(cut).ToArray();
            var Xte = X.Skip(cut).ToArray();
            var Yte = Y.Skip(cut).ToArray();
            using (var f = new StreamWriter(Path.Combine(Res, "residual_train_csharp.csv")))
            {
                f.WriteLine("c,T,u,dc,dT");
                for (int i = 0; i < Xtr.Length; i++)
                    f.WriteLine(string.Join(",", Xtr[i].Concat(Ytr[i])
                        .Select(z => z.ToString("E17", CultureInfo.InvariantCulture))));
            }
            using (var f = new StreamWriter(Path.Combine(Res, "residual_test_csharp.csv")))
            {
                f.WriteLine("c,T,u,dres_c,dres_t");
                for (int i = 0; i < Xte.Length; i++)
                    f.WriteLine(string.Join(",", Xte[i].Concat(Yte[i])
                        .Select(z => z.ToString("E17", CultureInfo.InvariantCulture))));
            }

            var net = RegressTrain(Xtr, Ytr, EPOCHS, SEED);
            var pred = net.Forward(Xte);
            double maeNom = 0.0, maeRes = 0.0, zsum = 0.0;
            for (int i = 0; i < Yte.Length; i++)
                for (int c2 = 0; c2 < 2; c2++)
                {
                    maeNom += Math.Abs(Yte[i][c2]);
                    maeRes += Math.Abs(pred[i][c2] - Yte[i][c2]);
                    zsum += Math.Abs(pred[i][c2]);
                }
            maeNom /= 2.0 * Yte.Length;
            maeRes /= 2.0 * Yte.Length;
            double coverage = 1.0 - maeRes / maeNom;
            double elapsedIdent = sw.Elapsed.TotalSeconds;

            // learned vs true residual field on a 33 x 33 lattice (dT component, u = 0)
            var pts = new List<double[]>();
            for (int ic = 0; ic < 33; ic++)
                for (int iT = 0; iT < 33; iT++)
                    pts.Add(new[] { 0.2 + 0.8 * ic / 32.0, 0.95 + 0.5 * iT / 32.0, 0.0 });
            var lrn = net.Forward(pts.ToArray());
            using (var f = new StreamWriter(Path.Combine(Res, "field_residual_csharp.csv")))
            {
                f.WriteLine("c,T,true_dT,learned_dT");
                for (int i = 0; i < pts.Count; i++)
                {
                    var xt = Rk4Cstr(new[] { pts[i][0], pts[i][1] }, 0.0, PD, true);
                    var xn2 = Rk4Cstr(new[] { pts[i][0], pts[i][1] }, 0.0, PD, false);
                    f.WriteLine(string.Join(",", new[] {
                        pts[i][0].ToString("E12", CultureInfo.InvariantCulture),
                        pts[i][1].ToString("E12", CultureInfo.InvariantCulture),
                        (xt[1] - xn2[1]).ToString("E12", CultureInfo.InvariantCulture),
                        lrn[i][1].ToString("E12", CultureInfo.InvariantCulture) }));
                }
            }

            // OCP by the own IP-Newton engine: hybrid and nominal planners, two starts
            Console.WriteLine("OCP: single shooting, NOC=40, engine = ch5 IP-Newton, two starts");
            var ocpH = SolveOcp("hybrid", net, true);
            var ocpN = SolveOcp("nominal", net, false);

            // apply both open-loop programs to the TRUTH plant over the same grid
            var xsH = RollTruth(ocpH.Us);
            var xsN = RollTruth(ocpN.Us);
            double jTruthH = Cost(xsH, ocpH.Us);
            double jTruthN = Cost(xsN, ocpN.Us);
            double[] termH = { xsH[NOC][0] - XB[0], xsH[NOC][1] - XB[1] };
            double[] termN = { xsN[NOC][0] - XB[0], xsN[NOC][1] - XB[1] };
            WriteTraj(Path.Combine(Res, "traj_ocp_hybrid_csharp.csv"), xsH, ocpH.Us);
            WriteTraj(Path.Combine(Res, "traj_ocp_nominal_csharp.csv"), xsN, ocpN.Us);

            double elapsed = sw.Elapsed.TotalSeconds;
            File.WriteAllText(Path.Combine(Res, "summary_ident_csharp.json"),
                "{\n" +
                "  \"n_data\": " + X.Length + ",\n" +
                "  \"n_train\": " + cut + ",\n" +
                "  \"epochs\": " + EPOCHS + ",\n" +
                "  \"HID\": " + HID + ",\n" +
                "  \"mae_nominal\": " + maeNom.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"mae_residual\": " + maeRes.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"coverage\": " + coverage.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"zsum_own_pred\": " + zsum.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"elapsed_seconds\": " + elapsedIdent.ToString("F3", CultureInfo.InvariantCulture) + ",\n" +
                "  \"platform\": \"csharp\"\n" +
                "}\n");
            File.WriteAllText(Path.Combine(Res, "summary_ocp_csharp.json"),
                "{\n" +
                "  \"J_model_hybrid\": " + ocpH.J.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"J_model_nominal\": " + ocpN.J.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"J_truth_hybrid\": " + jTruthH.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"J_truth_nominal\": " + jTruthN.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"term_err_hybrid\": [" + termH[0].ToString("E17", CultureInfo.InvariantCulture) + ", " +
                    termH[1].ToString("E17", CultureInfo.InvariantCulture) + "],\n" +
                "  \"term_err_nominal\": [" + termN[0].ToString("E17", CultureInfo.InvariantCulture) + ", " +
                    termN[1].ToString("E17", CultureInfo.InvariantCulture) + "],\n" +
                "  \"iters_hybrid\": [" + ocpH.Iters[0] + ", " + ocpH.Iters[1] + "],\n" +
                "  \"iters_nominal\": [" + ocpN.Iters[0] + ", " + ocpN.Iters[1] + "],\n" +
                "  \"ok_hybrid\": [" + (ocpH.Ok[0] ? "true" : "false") + ", " + (ocpH.Ok[1] ? "true" : "false") + "],\n" +
                "  \"ok_nominal\": [" + (ocpN.Ok[0] ? "true" : "false") + ", " + (ocpN.Ok[1] ? "true" : "false") + "],\n" +
                "  \"elapsed_seconds\": " + elapsed.ToString("F3", CultureInfo.InvariantCulture) + ",\n" +
                "  \"platform\": \"csharp\"\n" +
                "}\n");
            Console.WriteLine($"residual: nominal MAE={maeNom:F5}, hybrid MAE={maeRes:F5} (coverage {coverage:F3})");
            Console.WriteLine(FormattableString.Invariant($"OCP model J: hybrid={ocpH.J:F6}, nominal={ocpN.J:F6}"));
            Console.WriteLine(FormattableString.Invariant($"OCP truth J: hybrid={jTruthH:F5}, nominal={jTruthN:F5}"));
            Console.WriteLine(FormattableString.Invariant($"terminal err: hybrid=({termH[0]:+0.0000;-0.0000},{termH[1]:+0.0000;-0.0000}), nominal=({termN[0]:+0.0000;-0.0000},{termN[1]:+0.0000;-0.0000})"));
            Console.WriteLine($"elapsed {elapsed:F1} s");
        }
    }
}
