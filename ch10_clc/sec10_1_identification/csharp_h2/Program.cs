// Combined learning-and-control, step 1: hybrid robot model by residual learning.
// C# port of python/residual_identification.py - own everything (no NuGet).
//
// The chapter-8 continuous differential-drive robot (unicycle kinematics, three
// zero-order-held commands, tau = 0.5 s, RK4 with 5 substeps, chapter-3 arena)
// is perturbed into a TWIN-EXPERIMENT truth plant: an unknown-to-the-model drift
// (current) field and a turn-rate (odometry) gain error,
//     px' = v cos h + a1,  a1 =  A sin(2 pi px/W) cos(2 pi py/H)
//     py' = v sin h + a2,  a2 = -A cos(2 pi px/W) sin(2 pi py/H)
//     h'  = w (1 + kappa),   A = 1.0, kappa = 0.10.
// The residual network RNN(px,py,sin h,cos h,v,w) -> (dpx,dpy,dh) learns the
// per-step correction truth_step - nominal_step; hybrid map x+ = f_nom + RNN.
// Own MLP 6-32-32-3 (regression, Adam), SplitMix64 init per the chapter-8
// protocol; the heading is wrapped ONCE at the end of each step (floored
// modulo, as in the python dyn_batch).
//
// Modes (argv[0]): full (default) | parallel (argv[1]: workers 1/2/4/8/12/16/20/24).
// All artifacts carry the suffix _csharp so the Python ethalons living in the
// same results/ folder are never overwritten.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace ResidualIdentification
{
    class Program
    {
        const int W_ = 20, H_ = 14;
        const double TAU = 0.5;
        const double V_FWD = 2.0;
        const double OMEGA = Math.PI;
        const int N_DATA = 20000;
        const int N_DATA_PAR = 2000000;
        const int EPOCHS = 300;
        const long SEED = 20260704;
        const double A_DRIFT = 1.0;
        const double KAPPA = 0.10;
        const int NSUB = 5;

        static string Res;

        static double Wrap(double t)
        {
            double m = (t + Math.PI) % (2.0 * Math.PI);
            if (m < 0.0) m += 2.0 * Math.PI;
            return m - Math.PI;
        }

        static bool Blocked(int x, int y) =>
            (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10);

        // one ZOH step of the kinematics: RK4 with 5 substeps, heading wrapped
        // once at the end; truth = true plant (drift field + turn-rate error)
        static void Dyn(ref double px, ref double py, ref double h, double v, double w, bool truth)
        {
            double hh = TAU / NSUB;
            double th = h;
            for (int s = 0; s < NSUB; s++)
            {
                double a1 = 0.0, a2 = 0.0, kk = 0.0;
                if (truth)
                {
                    a1 = A_DRIFT * Math.Sin(2.0 * Math.PI * px / W_) * Math.Cos(2.0 * Math.PI * py / H_);
                    a2 = -A_DRIFT * Math.Cos(2.0 * Math.PI * px / W_) * Math.Sin(2.0 * Math.PI * py / H_);
                    kk = KAPPA;
                }
                double[] a = { v * Math.Cos(th) + a1, v * Math.Sin(th) + a2, w * (1.0 + kk) };
                double p2 = px + hh * a[0] / 2, y2 = py + hh * a[1] / 2, t2 = th + hh * a[2] / 2;
                if (truth)
                {
                    a1 = A_DRIFT * Math.Sin(2.0 * Math.PI * p2 / W_) * Math.Cos(2.0 * Math.PI * y2 / H_);
                    a2 = -A_DRIFT * Math.Cos(2.0 * Math.PI * p2 / W_) * Math.Sin(2.0 * Math.PI * y2 / H_);
                }
                double[] b = { v * Math.Cos(t2) + a1, v * Math.Sin(t2) + a2, w * (1.0 + kk) };
                double p3 = px + hh * b[0] / 2, y3 = py + hh * b[1] / 2, t3 = th + hh * b[2] / 2;
                if (truth)
                {
                    a1 = A_DRIFT * Math.Sin(2.0 * Math.PI * p3 / W_) * Math.Cos(2.0 * Math.PI * y3 / H_);
                    a2 = -A_DRIFT * Math.Cos(2.0 * Math.PI * p3 / W_) * Math.Sin(2.0 * Math.PI * y3 / H_);
                }
                double[] c = { v * Math.Cos(t3) + a1, v * Math.Sin(t3) + a2, w * (1.0 + kk) };
                double p4 = px + hh * c[0], y4 = py + hh * c[1], t4 = th + hh * c[2];
                if (truth)
                {
                    a1 = A_DRIFT * Math.Sin(2.0 * Math.PI * p4 / W_) * Math.Cos(2.0 * Math.PI * y4 / H_);
                    a2 = -A_DRIFT * Math.Cos(2.0 * Math.PI * p4 / W_) * Math.Sin(2.0 * Math.PI * y4 / H_);
                }
                double[] d = { v * Math.Cos(t4) + a1, v * Math.Sin(t4) + a2, w * (1.0 + kk) };
                px += hh * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6;
                py += hh * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6;
                th += hh * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6;
            }
            h = Wrap(th);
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

        // random rollouts -> X = (px,py,sinh,cosh,v,w), Y = truth_step - nominal_step;
        // streams are per GLOBAL index (start + i), so any chunking yields identical data
        static (double[][], double[][]) CollectData(int ntr, long seed = SEED, int start = 0)
        {
            ulong[] s = SeedStates(seed, ntr, start);
            var sa = (ulong[])s.Clone();
            var uu = new double[5][];
            for (int k = 0; k < 5; k++)
            {
                var (sn, uk) = SplitmixUniforms(sa);
                uu[k] = uk; sa = sn;
            }
            var X = new List<double[]>();
            var Y = new List<double[]>();
            for (int i = 0; i < ntr; i++)
            {
                double px = 0.5 + 19.0 * uu[0][i];
                double py = 0.5 + 13.0 * uu[1][i];
                double h = -OMEGA + 2.0 * OMEGA * uu[2][i];
                double v = 0.5 + 1.5 * uu[3][i];
                double w = -OMEGA + 2.0 * OMEGA * uu[4][i];
                if (Blocked((int)Math.Floor(px), (int)Math.Floor(py))) continue;
                double pt = px, yt = py, ht = h;
                Dyn(ref pt, ref yt, ref ht, v, w, true);
                if (Blocked((int)Math.Floor(pt), (int)Math.Floor(yt))) continue;
                double pn = px, yn = py, hn = h;
                Dyn(ref pn, ref yn, ref hn, v, w, false);
                X.Add(new[] { px, py, Math.Sin(h), Math.Cos(h), v, w });
                Y.Add(new[] { pt - pn, yt - yn, Wrap(ht - hn) });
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
            var net = new OwnMLP(X[0].Length, 32, Y[0].Length, seed);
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

        static (double[][], double[][]) DataChunk((int lo, int hi) span)
        {
            return CollectData(span.hi - span.lo, SEED, span.lo);
        }

        static void Main(string[] args)
        {
            Res = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "results"));
            Directory.CreateDirectory(Res);
            string mode = args.Length >= 1 ? args[0] : "full";

            if (mode == "ensemble")
            {
                // residual ensembles (section 10.5): E = 4 init seeds on the full
                // train split, then 4 chunk nets on disjoint quarters -- the
                // data-diversity check
                var (XeE, YeE) = CollectData(N_DATA);
                int cutE = (int)(0.9 * XeE.Length);
                var XtrE = XeE.Take(cutE).ToArray();
                var YtrE = YeE.Take(cutE).ToArray();
                var XteE = XeE.Skip(cutE).ToArray();
                var YteE = YeE.Skip(cutE).ToArray();
                double maeNomE = 0.0;
                foreach (var row in YteE) foreach (var z in row) maeNomE += Math.Abs(z);
                maeNomE /= 3.0 * YteE.Length;
                var covs = new List<double>();
                var zsums = new List<double>();
                var preds = new List<double[][]>();
                for (int i = 0; i < 4; i++)
                {
                    var netI = RegressTrain(XtrE, YtrE, EPOCHS, SEED + 1000 + i);
                    var pi = netI.Forward(XteE);
                    preds.Add(pi);
                    double mae = 0.0, zs = 0.0;
                    for (int r = 0; r < pi.Length; r++)
                        for (int c = 0; c < 3; c++) { mae += Math.Abs(pi[r][c] - YteE[r][c]); zs += Math.Abs(pi[r][c]); }
                    covs.Add(1.0 - mae / (3.0 * pi.Length) / maeNomE);
                    zsums.Add(zs);
                }
                double spread = 0.0;
                for (int i = 0; i < 4; i++)
                    for (int j = i + 1; j < 4; j++)
                        for (int r = 0; r < preds[i].Length; r++)
                            for (int c = 0; c < 3; c++)
                                spread = Math.Max(spread, Math.Abs(preds[i][r][c] - preds[j][r][c]));
                var chunkCov = new List<double>();
                for (int c = 0; c < 4; c++)
                {
                    int lo = cutE * c / 4, hi = cutE * (c + 1) / 4;
                    var netC = RegressTrain(XeE[lo..hi], YeE[lo..hi], EPOCHS, SEED + 2000 + c);
                    var pc = netC.Forward(XteE);
                    double mae = 0.0;
                    for (int r = 0; r < pc.Length; r++)
                        for (int cc = 0; cc < 3; cc++) mae += Math.Abs(pc[r][cc] - YteE[r][cc]);
                    chunkCov.Add(1.0 - mae / (3.0 * pc.Length) / maeNomE);
                }
                File.WriteAllText(Path.Combine(Res, "summary_ensemble_csharp_h2.json"),
                    "{\n  \"seeds\": [" + string.Join(", ", Enumerable.Range(0, 4)
                        .Select(i => (SEED + 1000 + i).ToString())) + "],\n" +
                    "  \"coverage_seeds\": [" + string.Join(", ", covs
                        .Select(z => z.ToString("F12", CultureInfo.InvariantCulture))) + "],\n" +
                    "  \"zsum_seeds\": [" + string.Join(", ", zsums
                        .Select(z => z.ToString("F12", CultureInfo.InvariantCulture))) + "],\n" +
                    "  \"spread_max\": " + spread.ToString("E3", CultureInfo.InvariantCulture) + ",\n" +
                    "  \"coverage_chunks\": [" + string.Join(", ", chunkCov
                        .Select(z => z.ToString("F12", CultureInfo.InvariantCulture))) + "],\n" +
                    "  \"mean_coverage_seeds\": " + covs.Average().ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                    "  \"mean_coverage_chunks\": " + chunkCov.Average().ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                    "  \"platform\": \"csharp\"\n}\n");
                Console.WriteLine("ensemble: coverage per seed [" + string.Join(", ", covs.Select(z => z.ToString("F4", CultureInfo.InvariantCulture))) + $"], spread_max {spread:E2}");
                Console.WriteLine("chunk nets: coverage [" + string.Join(", ", chunkCov.Select(z => z.ToString("F4", CultureInfo.InvariantCulture))) + "]");
                return;
            }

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
                File.WriteAllText(Path.Combine(Res, $"parallel_data_{workers}_csharp_h2.json"),
                    "{\n  \"workers\": " + workers + ",\n  \"seconds\": " +
                    med.ToString("F6", CultureInfo.InvariantCulture) + ",\n  \"samples\": [" +
                    string.Join(", ", times.Select(t => t.ToString("F6", CultureInfo.InvariantCulture))) +
                    "],\n  \"checksum\": " +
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
            using (var f = new StreamWriter(Path.Combine(Res, "residual_train_csharp_h2.csv")))
            {
                f.WriteLine("px,py,sinh,cosh,v,w,dpx,dpy,dh");
                for (int i = 0; i < Xtr.Length; i++)
                    f.WriteLine(string.Join(",", Xtr[i].Concat(Ytr[i])
                        .Select(z => z.ToString("E17", CultureInfo.InvariantCulture))));
            }

            var net = RegressTrain(Xtr, Ytr, EPOCHS, SEED);
            var pred = net.Forward(Xte);
            double maeNom = 0.0, maeRes = 0.0, zsum = 0.0;
            double maxAbs = 0.0;
            for (int i = 0; i < Yte.Length; i++)
                for (int c = 0; c < 3; c++)
                {
                    maeNom += Math.Abs(Yte[i][c]);
                    maeRes += Math.Abs(pred[i][c] - Yte[i][c]);
                    zsum += Math.Abs(pred[i][c]);
                    if (Math.Abs(pred[i][c]) > maxAbs) maxAbs = Math.Abs(pred[i][c]);
                }
            maeNom /= 3.0 * Yte.Length;
            maeRes /= 3.0 * Yte.Length;
            double coverage = 1.0 - maeRes / maeNom;

            // open-loop drift under the chapter-8 random command stream (SEED + 9)
            var sd = SeedStates(SEED + 9, 180);
            var (sd1, u1) = SplitmixUniforms(sd);
            var (sd2, u2) = SplitmixUniforms(sd1);
            double xt1 = 1.5, xt2 = 1.5, xt3 = 0.0;
            double xn1 = 1.5, xn2 = 1.5, xn3 = 0.0;
            double xh1 = 1.5, xh2 = 1.5, xh3 = 0.0;
            var driftN = new List<double>();
            var driftH = new List<double>();
            for (int k = 0; k < 60; k++)
            {
                double vk = 0.5 + 1.5 * u1[k];
                double wk = -OMEGA + 2.0 * OMEGA * u2[k];
                Dyn(ref xt1, ref xt2, ref xt3, vk, wk, true);
                Dyn(ref xn1, ref xn2, ref xn3, vk, wk, false);
                var zh = net.Forward(new[] { new[] { xh1, xh2, Math.Sin(xh3), Math.Cos(xh3), vk, wk } })[0];
                double hz = xh3;
                Dyn(ref xh1, ref xh2, ref hz, vk, wk, false);
                xh1 += zh[0]; xh2 += zh[1]; xh3 = Wrap(hz + zh[2]);
                driftN.Add(Math.Abs(xt1 - xn1) + Math.Abs(xt2 - xn2) + Math.Abs(xt3 - xn3));
                driftH.Add(Math.Abs(xt1 - xh1) + Math.Abs(xt2 - xh2) + Math.Abs(xt3 - xh3));
            }
            using (var f = new StreamWriter(Path.Combine(Res, "drift_csharp_h2.csv")))
            {
                f.WriteLine("step,drift_nominal,drift_hybrid");
                for (int k = 0; k < 60; k++)
                    f.WriteLine($"{k + 1},{driftN[k].ToString("E17", CultureInfo.InvariantCulture)},{driftH[k].ToString("E17", CultureInfo.InvariantCulture)}");
            }

            // learned vs true residual field on a 41 x 29 lattice (heading 0, v = V_FWD, w = 0)
            var Zf = new List<double[]>();
            var Rt = new List<double[]>();
            for (int ix = 0; ix < 41; ix++)
                for (int iy = 0; iy < 29; iy++)
                {
                    double gxx = 0.5 + 19.0 * ix / 40.0;
                    double gyy = 0.5 + 13.0 * iy / 28.0;
                    Zf.Add(new[] { gxx, gyy, 0.0, 1.0, V_FWD, 0.0 });
                    Rt.Add(new[] {
                        A_DRIFT * Math.Sin(2.0 * Math.PI * gxx / W_) * Math.Cos(2.0 * Math.PI * gyy / H_) * TAU,
                        -A_DRIFT * Math.Cos(2.0 * Math.PI * gxx / W_) * Math.Sin(2.0 * Math.PI * gyy / H_) * TAU });
                }
            var Rl = net.Forward(Zf.ToArray());
            using (var f = new StreamWriter(Path.Combine(Res, "field_residual_csharp_h2.csv")))
            {
                f.WriteLine("px,py,true_a1,true_a2,learned_dpx,learned_dpy");
                for (int i = 0; i < Zf.Count; i++)
                    f.WriteLine(string.Join(",", new[] {
                        Zf[i][0].ToString("E12", CultureInfo.InvariantCulture),
                        Zf[i][1].ToString("E12", CultureInfo.InvariantCulture),
                        Rt[i][0].ToString("E12", CultureInfo.InvariantCulture),
                        Rt[i][1].ToString("E12", CultureInfo.InvariantCulture),
                        Rl[i][0].ToString("E12", CultureInfo.InvariantCulture),
                        Rl[i][1].ToString("E12", CultureInfo.InvariantCulture) }));
            }

            double elapsed = sw.Elapsed.TotalSeconds;
            File.WriteAllText(Path.Combine(Res, "summary_csharp_h2.json"),
                "{\n" +
                "  \"n_data\": " + X.Length + ",\n" +
                "  \"n_train\": " + cut + ",\n" +
                "  \"epochs\": " + EPOCHS + ",\n" +
                "  \"A_drift\": " + A_DRIFT.ToString("F4", CultureInfo.InvariantCulture) + ",\n" +
                "  \"kappa\": " + KAPPA.ToString("F4", CultureInfo.InvariantCulture) + ",\n" +
                "  \"mae_nominal\": " + maeNom.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"mae_residual\": " + maeRes.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"mae_residual_own\": " + maeRes.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"coverage\": " + coverage.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"drift_10_30_60_nominal\": [" + driftN[9].ToString("F12", CultureInfo.InvariantCulture) + ", " +
                    driftN[29].ToString("F12", CultureInfo.InvariantCulture) + ", " +
                    driftN[59].ToString("F12", CultureInfo.InvariantCulture) + "],\n" +
                "  \"drift_10_30_60_hybrid\": [" + driftH[9].ToString("F12", CultureInfo.InvariantCulture) + ", " +
                    driftH[29].ToString("F12", CultureInfo.InvariantCulture) + ", " +
                    driftH[59].ToString("F12", CultureInfo.InvariantCulture) + "],\n" +
                "  \"zsum_own_pred\": " + zsum.ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"elapsed_seconds\": " + elapsed.ToString("F3", CultureInfo.InvariantCulture) + ",\n" +
                "  \"platform\": \"csharp\"\n" +
                "}\n");
            Console.WriteLine($"residual: nominal MAE={maeNom:F5}, hybrid MAE={maeRes:F5} (coverage {coverage:F3})");
            Console.WriteLine($"drift@10/30/60: nominal {driftN[9]:F2}/{driftN[29]:F2}/{driftN[59]:F2} hybrid {driftH[9]:F2}/{driftH[29]:F2}/{driftH[59]:F2}");
            Console.WriteLine($"elapsed {elapsed:F1} s");
        }
    }
}
