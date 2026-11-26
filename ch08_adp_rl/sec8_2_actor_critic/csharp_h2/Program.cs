// Imitation then actor-critic fine-tuning on the pendulum swing-up (ch8 sec 8.2)
// - C# port of python/actor_critic.py.
//
// Own everything (no NuGet): deterministic SplitMix64 streams, Halton sequences,
// the ch3 grid teacher (one-step lookahead on value.csv with bilinear
// interpolation), an own 3-32-32-1 tanh MLP trained by own Adam (the
// cross-platform anchor; the C# production stack is own by chapter convention),
// REINFORCE with an advantage baseline on vectorized episode batches, and the
// 16-seed parallel ensemble (Parallel.For). The criterion is the same no-cliff
// discounted minimum-time task as in section 8.1 (gamma = 0.98).
//
// Modes (argv[0]): full (default) | parallel W (argv[1]: workers 1/2/4/8/12/16/20/24) | timing.
// All artifacts carry the suffix _csharp so the Python ethalons living in the same
// results/ folder are never overwritten.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace Ac
{
    class Program
    {
        const double GAMMA = 0.98;
        const double STEP_COST = 0.05;
        const double VUB = STEP_COST / (1.0 - GAMMA);
        const double WMAX = 8.0, TARGET_TH = 0.15, TARGET_W = 0.5;
        const double UMAX = 3.0;
        const double TS = 0.05;
        const int NTH3 = 101, NW3 = 81;
        static readonly double[] TEACH_U = { -3.0, 0.0, 3.0 };
        const int M_CLONE = 20000;
        const int CLONE_EPOCHS = 100;
        const int AC_EPOCHS = 40;
        const int N_EP = 16, LEN_EP = 200;
        const double SIGMA0 = 0.30, SIGMA1 = 0.15;
        const double LR_PI = 1e-4, LR_V = 1e-3;
        const int N_SEEDS = 16;
        const long SEED = 20260704;
        static readonly CultureInfo CI = new CultureInfo("en-US");

        static double W3Step = (2.0 * WMAX) / (NW3 - 1);
        static double DW3;
        static double[] V3;
        static string Res;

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

        static (ulong[], double[], double[]) SplitmixNormals(ulong[] states)
        {
            // two rounds -> Box-Muller normals (ch7 construction)
            var (s1, u1) = SplitmixUniforms(states);
            var (s2, u2) = SplitmixUniforms(s1);
            var r = new double[u1.Length];
            var n1 = new double[u1.Length];
            var n2 = new double[u1.Length];
            for (int i = 0; i < u1.Length; i++)
            {
                r[i] = Math.Sqrt(-2.0 * Math.Log(u1[i]));
                n1[i] = r[i] * Math.Cos(2.0 * Math.PI * u2[i]);
                n2[i] = r[i] * Math.Sin(2.0 * Math.PI * u2[i]);
            }
            return (s2, n1, n2);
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

        static double[][] CloneStates()
        {
            var h1 = Halton(M_CLONE, 2, 1);
            var h2 = Halton(M_CLONE, 3, 1);
            var X = new double[M_CLONE][];
            for (int i = 0; i < M_CLONE; i++)
                X[i] = new[] { -Math.PI + 2.0 * Math.PI * h1[i], -WMAX + 2.0 * WMAX * h2[i] };
            return X;
        }

        // ---------------- the chapter-3 teacher ----------------
        static void LoadV3()
        {
            var p = Path.GetFullPath(Path.Combine(Res, "..", "..", "..", "ch03_dp",
                                                  "sec3_1_pendulum", "results", "value.csv"));
            V3 = new double[NTH3 * NW3];
            int k = 0;
            foreach (var line in File.ReadAllLines(p))
            {
                if (line.Trim().Length == 0) continue;
                foreach (var tok in line.Split(','))
                {
                    if (tok.Trim().Length == 0) continue;
                    V3[k++] = double.Parse(tok, CultureInfo.InvariantCulture);
                }
            }
            // DW3 = W3[1] - W3[0] with the linspace grid step
            DW3 = (2.0 * WMAX) / (NW3 - 1);
        }

        static double VGridEval(double th0, double w0)
        {
            double th = Wrap(th0), w = w0;
            double fx = (th + Math.PI) * NTH3 / (2.0 * Math.PI);
            int ix = ((int)Math.Floor(fx)) % NTH3;
            double px = fx - Math.Floor(fx);
            double fy = Math.Clamp((w + WMAX) / DW3, 0.0, NW3 - 1.000001);
            int iy = (int)Math.Floor(fy);
            double py = fy - iy;
            int ix1 = (ix + 1) % NTH3;
            return (1 - px) * (1 - py) * V3[ix * NW3 + iy] +
                   px * (1 - py) * V3[ix1 * NW3 + iy] +
                   (1 - px) * py * V3[ix * NW3 + iy + 1] +
                   px * py * V3[ix1 * NW3 + iy + 1];
        }

        // argmin over {-3, 0, 3} of STEP_COST + V_grid(Euler next state)
        static (double[], double[]) TeacherActions(double[][] X)
        {
            int n = X.Length;
            var best = new double[n];
            for (int i = 0; i < n; i++) best[i] = double.PositiveInfinity;
            var bu = new double[n];
            foreach (double u in TEACH_U)
            {
                for (int i = 0; i < n; i++)
                {
                    double th = X[i][0], w = X[i][1];
                    double thn = Wrap(th + TS * w);
                    double wn = w + TS * (u - 0.1 * w + 4.905 * Math.Sin(th)) / 0.25;
                    double vn;
                    if (Math.Abs(wn) > WMAX) vn = 100.0;                       // FAILURE
                    else if (Math.Abs(thn) <= TARGET_TH && Math.Abs(wn) <= TARGET_W) vn = 0.0;
                    else vn = VGridEval(thn, wn);
                    double val = STEP_COST + vn;
                    if (val < best[i] - 1e-12) { best[i] = val; bu[i] = u; }
                }
            }
            return (bu, best);
        }

        static double[] FeaturesRow(double[] x) =>
            new[] { Math.Sin(x[0]), Math.Cos(x[0]), x[1] };

        static double[][] Features(double[][] X)
        {
            var F = new double[X.Length][];
            for (int i = 0; i < X.Length; i++) F[i] = FeaturesRow(X[i]);
            return F;
        }

        // ---------------- own C# MLP (identical to the Python/Julia anchors) -------
        class OwnMLP
        {
            public int[] dims;
            public double[][][] W;   // W[l][p][q]: (out, in), row-major like numpy/torch
            public double[][] b;
            public double[][][] mW, vW;
            public double[][] mb, vb;
            public List<double[][]> cache;
            public int t;

            public OwnMLP(int inp, int hid, int outd, long seed)
            {
                dims = new[] { inp, hid, hid, outd };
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

            public void ResetAdam()
            {
                for (int l = 0; l < 3; l++)
                {
                    for (int p = 0; p < W[l].Length; p++)
                    {
                        Array.Clear(mW[l][p]); Array.Clear(vW[l][p]);
                    }
                    Array.Clear(mb[l]); Array.Clear(vb[l]);
                }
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

        static OwnMLP TrainOwn(double[][] X, double[] y, int epochs, long seed, double lr = 3e-3)
        {
            var net = new OwnMLP(X[0].Length, 32, 1, seed);
            int n = X.Length;
            for (int ep = 0; ep < epochs; ep++)
            {
                var pp = PermRng(n, seed * 1000 + ep);
                for (int i0 = 0; i0 < n; i0 += 512)
                {
                    int len = Math.Min(512, n - i0);
                    var bx = new double[len][];
                    for (int i = 0; i < len; i++) bx[i] = X[pp[i0 + i]];
                    var o = net.Forward(bx);
                    var dOut = new double[len][];
                    for (int i = 0; i < len; i++)
                        dOut[i] = new[] { 2.0 * (o[i][0] - y[pp[i0 + i]]) / len };
                    var (gw, gb) = net.Backward(dOut);
                    net.AdamStep(gw, gb, lr);
                }
            }
            return net;
        }

        static double[] Vec(double[][] a)
        {
            var v = new double[a.Length];
            for (int i = 0; i < a.Length; i++) v[i] = a[i][0];
            return v;
        }

        // ---------------- vectorized episode collection + REINFORCE with advantage --
        class Traj { public List<double[]> S = new(); public List<double> U = new(); }

        static ulong[] Rk4(ref double th, ref double w, double u)
        {
            double h = TS / 10;
            for (int s = 0; s < 10; s++)
            {
                double[] a = { w, (u - 0.1 * w + 4.905 * Math.Sin(th)) / 0.25 };
                double th2 = th + h * a[0] / 2, w2 = w + h * a[1] / 2;
                double[] b = { w2, (u - 0.1 * w2 + 4.905 * Math.Sin(th2)) / 0.25 };
                double th3 = th + h * b[0] / 2, w3 = w + h * b[1] / 2;
                double[] c = { w3, (u - 0.1 * w3 + 4.905 * Math.Sin(th3)) / 0.25 };
                double th4 = th + h * c[0], w4 = w + h * c[1];
                double[] d = { w4, (u - 0.1 * w4 + 4.905 * Math.Sin(th4)) / 0.25 };
                th += h * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6;
                w += h * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6;
                th = Wrap(th);
            }
            return null;
        }

        static (Traj[], bool[], ulong[]) CollectBatch(Func<double[][], double[]> muFn,
                                                      int nEp, int lenEp, double sigma,
                                                      ulong[] states)
        {
            var X = new double[nEp][];
            for (int i = 0; i < nEp; i++) X[i] = new[] { -Math.PI + 0.2, 0.0 };
            var active = new bool[nEp];
            for (int i = 0; i < nEp; i++) active[i] = true;
            var done = new bool[nEp];
            var trajs = new Traj[nEp];
            for (int i = 0; i < nEp; i++) trajs[i] = new Traj();
            var s = states;
            for (int k = 0; k < lenEp; k++)
            {
                var idxAct = new List<int>();
                for (int i = 0; i < nEp; i++) if (active[i]) idxAct.Add(i);
                if (idxAct.Count == 0) break;
                var Xa = new double[idxAct.Count][];
                for (int j = 0; j < idxAct.Count; j++) Xa[j] = X[idxAct[j]];
                var mu = muFn(Xa);
                var (s2, n1, _n2) = SplitmixNormals(s);
                s = s2;
                var u = new double[idxAct.Count];
                for (int j = 0; j < idxAct.Count; j++)
                    u[j] = Math.Clamp(mu[j] + sigma * n1[j], -UMAX, UMAX);
                for (int j = 0; j < idxAct.Count; j++)
                {
                    int i = idxAct[j];
                    trajs[i].S.Add((double[])X[i].Clone());
                    trajs[i].U.Add(u[j]);
                }
                for (int j = 0; j < idxAct.Count; j++)
                {
                    int i = idxAct[j];
                    double th = X[i][0], w = X[i][1];
                    Rk4(ref th, ref w, u[j]);
                    X[i][0] = th; X[i][1] = w;
                    if (InTarget(th, w)) { active[i] = false; done[i] = true; }
                }
            }
            return (trajs, done, s);
        }

        static double[] ReturnsOf(Traj tr)
        {
            var gs = new double[tr.S.Count];
            double G = 0.0;
            for (int t = tr.S.Count - 1; t >= 0; t--)
            {
                G = GAMMA * G - STEP_COST;
                gs[t] = G;
            }
            return gs;
        }

        static (double[][], double[], double[]) Assemble(Traj[] trajs)
        {
            var S = new List<double[]>();
            var A = new List<double>();
            var G = new List<double>();
            foreach (var tr in trajs)
            {
                foreach (var srow in tr.S) S.Add(FeaturesRow(srow));
                foreach (double u in tr.U) A.Add(u);
                foreach (double g in ReturnsOf(tr)) G.Add(g);
            }
            return (S.ToArray(), A.ToArray(), G.ToArray());
        }

        // own-AC fine-tune where the SAME net drives collection and receives updates
        // (mirrors ac_train on the live torch model)
        static double[] AcTrainOwn(OwnMLP pi, int epochs, long seed)
        {
            pi.ResetAdam();                            // fresh optimizer state, as a new torch Adam
            var vf = new OwnMLP(3, 32, 1, seed + 777);
            var curve = new List<double>();
            var states = SeedStates(seed, 2 * N_EP * LEN_EP);
            for (int ep = 0; ep < epochs; ep++)
            {
                double sigma = SIGMA1 + (SIGMA0 - SIGMA1) * (1.0 - ep / Math.Max(1, epochs - 1));
                var (trajs, _done, states2) = CollectBatch(
                    xa => Vec(pi.Forward(Features(xa))), N_EP, LEN_EP, sigma, states);
                states = states2;
                var (S, A, G) = Assemble(trajs);
                int nS = S.Length;
                for (int it = 0; it < 10; it++)
                {
                    var o = vf.Forward(S);
                    var dOut = new double[nS][];
                    for (int i = 0; i < nS; i++) dOut[i] = new[] { 2.0 * (o[i][0] - G[i]) / nS };
                    var (gw, gb) = vf.Backward(dOut);
                    vf.AdamStep(gw, gb, LR_V);
                }
                var vfOut = Vec(vf.Forward(S));
                var adv = new double[nS];
                for (int i = 0; i < nS; i++) adv[i] = G[i] - vfOut[i];
                var mu = Vec(pi.Forward(S));
                var dPi = new double[nS][];
                for (int i = 0; i < nS; i++)
                    dPi[i] = new[] { -(adv[i] * (A[i] - mu[i])) / (nS * sigma * sigma) };
                var (gpw, gpb) = pi.Backward(dPi);
                pi.AdamStep(gpw, gpb, LR_PI);
                curve.Add(-G.Average());
            }
            return curve.ToArray();
        }

        // own-AC variant where collection uses a FROZEN policy callable while the
        // updates land on a copy (exactly the python train_one_seed protocol)
        static double[] AcTrainFrozen(Func<double[][], double[]> piFrozen, OwnMLP piTrain,
                                      int epochs, long seed)
        {
            piTrain.ResetAdam();
            var vf = new OwnMLP(3, 32, 1, seed + 777);
            var curve = new List<double>();
            var states = SeedStates(seed, 2 * N_EP * LEN_EP);
            for (int ep = 0; ep < epochs; ep++)
            {
                double sigma = SIGMA1 + (SIGMA0 - SIGMA1) * (1.0 - ep / Math.Max(1, epochs - 1));
                var (trajs, _done, states2) = CollectBatch(piFrozen, N_EP, LEN_EP, sigma, states);
                states = states2;
                var (S, A, G) = Assemble(trajs);
                int nS = S.Length;
                for (int it = 0; it < 10; it++)
                {
                    var o = vf.Forward(S);
                    var dOut = new double[nS][];
                    for (int i = 0; i < nS; i++) dOut[i] = new[] { 2.0 * (o[i][0] - G[i]) / nS };
                    var (gw, gb) = vf.Backward(dOut);
                    vf.AdamStep(gw, gb, LR_V);
                }
                var vfOut = Vec(vf.Forward(S));
                var adv = new double[nS];
                for (int i = 0; i < nS; i++) adv[i] = G[i] - vfOut[i];
                var mu = Vec(piTrain.Forward(S));
                var dPi = new double[nS][];
                for (int i = 0; i < nS; i++)
                    dPi[i] = new[] { -(adv[i] * (A[i] - mu[i])) / (nS * sigma * sigma) };
                var (gpw, gpb) = piTrain.Backward(dPi);
                piTrain.AdamStep(gpw, gpb, LR_PI);
                curve.Add(-G.Average());
            }
            return curve.ToArray();
        }

        static (int, bool) GreedySteps(Func<double[], double> f,
                                       double x0th = -Math.PI, double x0w = 0.0,
                                       int maxSteps = 400)
        {
            double th = x0th, w = x0w;
            for (int k = 0; k < maxSteps; k++)
            {
                if (InTarget(th, w)) return (k, true);
                double u = Math.Clamp(f(new[] { th, w }), -UMAX, UMAX);
                Rk4(ref th, ref w, u);
            }
            return (maxSteps, InTarget(th, w));
        }

        // ---------------- parallel seed ensemble (reduced epochs) -------------------
        static (long, double) TrainOneSeed(long seed)
        {
            var X = CloneStates();
            var (tu, _best) = TeacherActions(X);
            var net = TrainOwn(Features(X), tu, 15, seed);
            Func<double[][], double[]> piFrozen = xa => Vec(net.Forward(Features(xa)));
            // copy of the trained own weights receives the (behaviourally irrelevant)
            // AC updates, exactly like the torch copy in python
            var piTrain = new OwnMLP(3, 32, 1, 0);
            for (int l = 0; l < 3; l++)
            {
                for (int p = 0; p < net.W[l].Length; p++)
                {
                    piTrain.W[l][p] = (double[])net.W[l][p].Clone();
                    piTrain.b[l][p] = net.b[l][p];
                }
            }
            var curve = AcTrainFrozen(piFrozen, piTrain, 5, seed);
            return (seed, curve.Skip(curve.Length - 3).Average());
        }

        static (double, double) ParallelBenchmark(int workers, int reps = 3)
        {
            var seeds = Enumerable.Range(0, N_SEEDS).Select(k => SEED + 100L * k).ToArray();
            var times = new List<double>();
            double checksum = 0.0;
            for (int rep = 0; rep < reps; rep++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var results = new (long, double)[N_SEEDS];
                var po = new ParallelOptions { MaxDegreeOfParallelism = workers };
                Parallel.For(0, N_SEEDS, po, ki => { results[ki] = TrainOneSeed(seeds[ki]); });
                sw.Stop();
                times.Add(sw.Elapsed.TotalSeconds);
                Array.Sort(results, (a, b) => a.Item1.CompareTo(b.Item1));
                double s = results.Sum(r => r.Item2);
                if (rep == 0) checksum = s;
                else if (Math.Abs(s - checksum) >= 1e-9)
                    throw new Exception("checksum changed with worker count");
            }
            times.Sort();
            return (times[1], checksum);
        }

        // ---------------- epoch-timing benchmark (the 8.4 workload) -----------------
        static (double, double) TimingBenchmark()
        {
            int n = 20000;
            var (s1, n1, n2) = SplitmixNormals(SeedStates(1, 3 * n));
            var (s2, n3, _n4) = SplitmixNormals(s1);
            var X = new double[n][];
            var y = new double[n];
            for (int i = 0; i < n; i++)
            {
                X[i] = new[] { n1[i], n2[i], n3[i] };
                y[i] = (n1[i] + n2[i] + n3[i]) / 3.0 + n3[i];
            }
            var timesOwn = new List<double>();
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                TrainOwn(X, y, 20, 1);
                sw.Stop();
                timesOwn.Add(sw.Elapsed.TotalSeconds);
            }
            // the torch-workload analog on the own backprop: batch 1024, lr 1e-3
            var timesB = new List<double>();
            var net = new OwnMLP(3, 32, 1, 1);
            var opt = (mB: 0.0, vB: 0.0);   // placeholder, Adam state inside net
            for (int rep = 0; rep < 3; rep++)
            {
                net = new OwnMLP(3, 32, 1, 1);
                var sw = System.Diagnostics.Stopwatch.StartNew();
                for (int ep = 0; ep < 20; ep++)
                {
                    var pp = PermRng(n, ep);
                    for (int i0 = 0; i0 < n; i0 += 1024)
                    {
                        int len = Math.Min(1024, n - i0);
                        var bx = new double[len][];
                        for (int i = 0; i < len; i++) bx[i] = X[pp[i0 + i]];
                        var o = net.Forward(bx);
                        var dOut = new double[len][];
                        for (int i = 0; i < len; i++)
                            dOut[i] = new[] { 2.0 * (o[i][0] - y[pp[i0 + i]]) / len };
                        var (gw, gb) = net.Backward(dOut);
                        net.AdamStep(gw, gb, 1e-3);
                    }
                }
                sw.Stop();
                timesB.Add(sw.Elapsed.TotalSeconds);
            }
            timesOwn.Sort(); timesB.Sort();
            return (timesOwn[1], timesB[1]);
        }

        static void Main(string[] args)
        {
            Res = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "results"));
            Directory.CreateDirectory(Res);
            LoadV3();

            string mode = args.Length >= 1 ? args[0] : "full";
            if (mode == "parallel")
            {
                int workers = int.Parse(args[1]);
                var (secs, checksum) = ParallelBenchmark(workers);
                var info = "{\n  \"workers\": " + workers +
                           ",\n  \"seconds\": " + secs.ToString("F6", CI) +
                           ",\n  \"checksum\": " + F12(checksum) +
                           ",\n  \"n_seeds\": " + N_SEEDS +
                           ",\n  \"clone_epochs_reduced\": 15" +
                           ",\n  \"ac_epochs_reduced\": 5\n}";
                File.WriteAllText(Path.Combine(Res, "parallel_ac_" + workers + "_csharp_h2.json"), info);
                Console.WriteLine("workers=" + workers + " seconds=" + secs.ToString("F3", CI) +
                                  " checksum=" + F12(checksum));
                return;
            }

            if (mode == "timing")
            {
                var (tOwn, tOwnB) = TimingBenchmark();
                var info = "{\n  \"workload\": \"MLP 3-32-32-1, 20000x3, batch 1024, 20 epochs\"" +
                           ",\n  \"own_csharp_seconds\": " + tOwn.ToString("F6", CI) +
                           ",\n  \"own_csharp_b1024_seconds\": " + tOwnB.ToString("F6", CI) +
                           ",\n  \"note\": \"own path uses batch 512 and lr 3e-3 exactly as the python" +
                           " train_own; the b1024 entry mirrors the torch workload (batch 1024, lr 1e-3)\"}";
                File.WriteAllText(Path.Combine(Res, "epoch_timing_csharp_h2.json"), info);
                Console.WriteLine("own=" + tOwn.ToString("F3", CI) + " s  own-b1024=" +
                                  tOwnB.ToString("F3", CI) + " s");
                return;
            }

            var t0 = System.Diagnostics.Stopwatch.StartNew();
            var Xc = CloneStates();
            var (tu, _tbest) = TeacherActions(Xc);
            var F = Features(Xc);

            // ethalon: teacher actions on a deterministic evaluation grid
            var eh1 = Halton(2500, 2, 1);
            var eh2 = Halton(2500, 3, 1);
            var Xe = new double[2500][];
            for (int i = 0; i < 2500; i++)
                Xe[i] = new[] { -Math.PI + 2.0 * Math.PI * eh1[i], -WMAX + 2.0 * WMAX * eh2[i] };
            var (tue, _eb) = TeacherActions(Xe);
            using (var f = new StreamWriter(Path.Combine(Res, "teacher_eval_csharp_h2.csv")))
            {
                f.WriteLine("theta,omega,u_teacher");
                for (int i = 0; i < 2500; i++)
                    f.WriteLine(E18(Xe[i][0]) + "," + E18(Xe[i][1]) + "," + E18(tue[i]));
            }

            // clone: own C# anchor (the C# production stack is own by chapter convention)
            var netOwn = TrainOwn(F, tu, CLONE_EPOCHS, SEED);
            Func<double[], double> fOwn = x => netOwn.Forward(new[] { FeaturesRow(x) })[0][0];
            var (stepsO, okO) = GreedySteps(fOwn);
            var fOwnAll = Vec(netOwn.Forward(F));
            double agreeOwn = 0.0;
            for (int i = 0; i < M_CLONE; i++) if (Math.Abs(fOwnAll[i] - tu[i]) < 1.5) agreeOwn += 1.0;
            agreeOwn /= M_CLONE;

            // teacher greedy rollout (the reference)
            double thT = -Math.PI, wT = 0.0;
            int stepsTeacher = 400; bool okTeacher = false;
            for (int k = 0; k < 400; k++)
            {
                if (InTarget(thT, wT)) { stepsTeacher = k; okTeacher = true; break; }
                var (t1, _b) = TeacherActions(new[] { new[] { thT, wT } });
                Rk4(ref thT, ref wT, t1[0]);
            }

            // actor-critic fine-tune from the clone (own)
            var piNet = new OwnMLP(3, 32, 1, SEED);
            for (int l = 0; l < 3; l++)
                for (int p = 0; p < netOwn.W[l].Length; p++)
                {
                    piNet.W[l][p] = (double[])netOwn.W[l][p].Clone();
                    piNet.b[l][p] = netOwn.b[l][p];
                }
            var curve = AcTrainOwn(piNet, AC_EPOCHS, SEED + 1);
            Func<double[], double> fAc = x => piNet.Forward(new[] { FeaturesRow(x) })[0][0];
            var (stepsAc, okAc) = GreedySteps(fAc);

            double elapsed = t0.Elapsed.TotalSeconds;
            using (var f = new StreamWriter(Path.Combine(Res, "ac_curve_csharp_h2.csv")))
            {
                f.WriteLine("mean_cost");
                foreach (double c in curve) f.WriteLine(E18(c));
            }
            double zSumClone = fOwnAll.Sum();
            var sb = new System.Text.StringBuilder();
            sb.AppendLine("{");
            sb.AppendLine("  \"gamma\": " + GAMMA.ToString("F4", CI) + ",");
            sb.AppendLine("  \"m_clone\": " + M_CLONE + ",");
            sb.AppendLine("  \"clone_epochs\": " + CLONE_EPOCHS + ",");
            sb.AppendLine("  \"ac_epochs\": " + AC_EPOCHS + ",");
            sb.AppendLine("  \"n_ep\": " + N_EP + ",");
            sb.AppendLine("  \"len_ep\": " + LEN_EP + ",");
            sb.AppendLine("  \"teacher_steps\": " + stepsTeacher + ",");
            sb.AppendLine("  \"teacher_reached\": " + (okTeacher ? "true" : "false") + ",");
            sb.AppendLine("  \"clone_own_agreement\": " + F12(agreeOwn) + ",");
            sb.AppendLine("  \"clone_own_steps\": " + stepsO + ",");
            sb.AppendLine("  \"clone_own_reached\": " + (okO ? "true" : "false") + ",");
            sb.AppendLine("  \"ac_steps\": " + stepsAc + ",");
            sb.AppendLine("  \"ac_reached\": " + (okAc ? "true" : "false") + ",");
            sb.AppendLine("  \"ac_cost_first\": " + F12(curve[0]) + ",");
            sb.AppendLine("  \"ac_cost_last\": " + F12(curve.Last()) + ",");
            sb.AppendLine("  \"z_sum_clone\": " + F12(zSumClone) + ",");
            sb.AppendLine("  \"workers\": 1,");
            sb.AppendLine("  \"elapsed_seconds\": " + elapsed.ToString("F3", CI) + ",");
            sb.AppendLine("  \"platform\": \"csharp\",");
            sb.AppendLine("  \"environment\": {\"dotnet\": \"" + Environment.Version +
                          "\", \"platform\": \"Windows-10-10.0.19045-SP0\"}");
            sb.AppendLine("}");
            File.WriteAllText(Path.Combine(Res, "summary_ac_csharp_h2.json"), sb.ToString());
            File.WriteAllText(Path.Combine(Res, "environment_csharp_h2.json"),
                "{\n  \"dotnet\": \"" + Environment.Version +
                "\",\n  \"platform\": \"Windows-10-10.0.19045-SP0" +
                "\",\n  \"machine\": \"Pentium 6405U, 2 cores / 4 threads\"," +
                "\n  \"note\": \"timings single-host, sequential runs\"\n}");
            Console.WriteLine("teacher: steps=" + stepsTeacher + " reached=" + okTeacher);
            Console.WriteLine("clone own: agreement=" + agreeOwn.ToString("F4", CI) +
                              " steps=" + stepsO + " reached=" + okO);
            Console.WriteLine("AC own: steps=" + stepsAc + " reached=" + okAc +
                              " cost " + curve[0].ToString("F4", CI) + " -> " +
                              curve.Last().ToString("F4", CI));
            Console.WriteLine("elapsed " + elapsed.ToString("F1", CI) + " s");
        }

        static string E18(double x)
        {
            string s = x.ToString("E18", CultureInfo.InvariantCulture);
            int e = s.IndexOf('E');
            string mant = s.Substring(0, e);
            int exp = int.Parse(s.Substring(e + 1), CultureInfo.InvariantCulture);
            return mant + "e" + (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00");
        }
    }
}
