// Continuous differential-drive robot in the chapter-3 arena (ch8 sec 8.3) - C#
// port of python/transfer.py.
//
// Own everything (no NuGet): deterministic SplitMix64 streams, the chapter-3
// grid value (robot_python.json) with the honest continuous teacher (one-step
// lookahead on the true plant, scored by the grid value), an own MLP surrogate
// of the transition (6-32-32-3, regression, Adam), behavior cloning as 3-class
// classification (softmax + cross-entropy) with three DAgger rounds, and
// model-based planning (argmin over the three commands of the ch3 grid value at
// the surrogate-predicted next cell). Kinematics: px' = v cos h, py' = v sin h,
// h' = omega; zero-order-held commands over tau = 0.5 s, RK4 (5 substeps); the
// heading is wrapped ONCE at the end of each step, exactly as in the python
// dyn_batch (floored modulo -- see the Wrap note in sec8_1).
//
// Modes (argv[0]): full (default) | parallel  (argv[1]: workers 1/2/4/8/12/16/20/24).
// All artifacts carry the suffix _csharp so the Python ethalons living in the
// same results/ folder are never overwritten.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading.Tasks;

namespace Transfer
{
    class Program
    {
        const int W_ = 20, H_ = 14, HEADINGS = 4;
        static readonly double[] START = { 1.5, 1.5, 0.0 };
        static readonly int[] GOAL_CELL = { 18, 12 };
        const double TAU = 0.5;
        const double V_FWD = 2.0, V_TURN = 0.5;
        const double OMEGA = Math.PI;
        static readonly double[][] CMDS = { new[] { V_FWD, 0.0 }, new[] { V_TURN, OMEGA }, new[] { V_TURN, -OMEGA } };
        const int N_DATA = 20000;
        const int N_DATA_PAR = 2000000;
        const int N_CLONE = 20000;
        const int EPOCHS = 300;
        const int DAGGER_ROUNDS = 3;
        const long SEED = 20260704;
        static readonly CultureInfo CI = new CultureInfo("en-US");

        static double[] VGRID;
        static string Res;

        static string F12(double x) => x.ToString("F12", CultureInfo.InvariantCulture);

        // python-floored modulo (C# '%' is fmod and keeps the dividend's sign)
        static double Wrap(double t)
        {
            double m = (t + Math.PI) % (2.0 * Math.PI);
            if (m < 0.0) m += 2.0 * Math.PI;
            return m - Math.PI;
        }

        static bool Blocked(int x, int y) =>
            (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10);

        static bool ReachedGoal(double px, double py) =>
            (int)Math.Floor(px) == GOAL_CELL[0] && (int)Math.Floor(py) == GOAL_CELL[1];

        static bool Collision(double px, double py)
        {
            int x = (int)Math.Floor(px), y = (int)Math.Floor(py);
            return !(0 <= x && x < W_ && 0 <= y && y < H_) || Blocked(x, y);
        }

        // one ZOH step of the true kinematics: RK4 with 5 substeps, heading
        // wrapped once at the end (identical to python dyn_batch)
        static void Dyn(ref double px, ref double py, ref double h, double v, double w)
        {
            double hh = TAU / 5.0;
            double th = h;
            for (int s = 0; s < 5; s++)
            {
                double[] a = { v * Math.Cos(th), v * Math.Sin(th), w };
                double t2 = th + hh * a[2] / 2, p2 = px + hh * a[0] / 2, y2 = py + hh * a[1] / 2;
                double[] b = { v * Math.Cos(t2), v * Math.Sin(t2), w };
                double t3 = th + hh * b[2] / 2, p3 = px + hh * b[0] / 2, y3 = py + hh * b[1] / 2;
                double[] c = { v * Math.Cos(t3), v * Math.Sin(t3), w };
                double t4 = th + hh * c[2], p4 = px + hh * c[0], y4 = py + hh * c[1];
                double[] d = { v * Math.Cos(t4), v * Math.Sin(t4), w };
                px += hh * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6;
                py += hh * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6;
                th += hh * (a[2] + 2 * b[2] + 2 * c[2] + d[2]) / 6;
            }
            h = Wrap(th);
        }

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

        // random rollouts -> (px, py, sinh, cosh, v, w) -> (dpx, dpy, dh);
        // streams are per GLOBAL index (start + i), so any chunking yields
        // identical data (the python collect_data contract)
        static (double[][], double[][]) CollectData(int ntr, long seed, int start)
        {
            // python: s = base + arange(start+1, start+ntr+1) -- per GLOBAL index,
            // so any chunking yields identical data (the parallel contract)
            ulong baseU = ((ulong)seed) << 32;
            ulong[] s = new ulong[ntr];
            for (int i = 0; i < ntr; i++) s[i] = baseU + (ulong)(start + 1 + i);
            // python chains s,u1 = unif(s); s,u2 = unif(s); ... -- each call advances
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
                int cx = (int)Math.Floor(px), cy = (int)Math.Floor(py);
                if (Blocked(cx, cy)) continue;
                double p2 = px, y2 = py, h2 = h;
                Dyn(ref p2, ref y2, ref h2, v, w);
                int cxn = (int)Math.Floor(p2), cyn = (int)Math.Floor(y2);
                if (Blocked(cxn, cyn)) continue;   // python: keep = ~blocked_vec (walls only)
                X.Add(new[] { px, py, Math.Sin(h), Math.Cos(h), v, w });
                Y.Add(new[] { p2 - px, y2 - py, Wrap(h2 - h) });
            }
            return (X.ToArray(), Y.ToArray());
        }

        // ---------------- the chapter-3 value and the honest teacher ----------------
        static void LoadGridValue()
        {
            var p = Path.GetFullPath(Path.Combine(Res, "..", "..", "..", "ch03_dp",
                                                  "sec3_2_diffrobot", "results", "robot_python.json"));
            var txt = File.ReadAllText(p);
            var m = Regex.Match(txt, "\"values\"\\s*:\\s*\\[([^\\]]*)\\]");
            VGRID = m.Groups[1].Value.Split(',')
                .Select(t => double.Parse(t.Trim(), CultureInfo.InvariantCulture))
                .ToArray();
        }

        // one-step lookahead on the CONTINUOUS plant, scored by the ch3 grid value
        static double[] Teacher(double px, double py, double h)
        {
            double best = 1e18; int bi = 0;
            for (int i = 0; i < CMDS.Length; i++)
            {
                double xn1 = px, xn2 = py, xn3 = h;
                Dyn(ref xn1, ref xn2, ref xn3, CMDS[i][0], CMDS[i][1]);
                int cx = (int)Math.Floor(xn1), cy = (int)Math.Floor(xn2);
                if (Blocked(cx, cy) || !(0 <= cx && cx < W_ && 0 <= cy && cy < H_)) continue;
                int ch = ((int)Math.Round(Wrap(xn3) / (Math.PI / 2.0)) % 4 + 4) % 4;
                double val = VGRID[(cy * W_ + cx) * HEADINGS + ch];
                if (val < best) { best = val; bi = i; }
            }
            return CMDS[bi];
        }

        static double[][] FreeStates(int n, long seed)
        {
            ulong[] s = SeedStates(seed, n);
            var uu = new double[3][];
            var sa = s;
            for (int k = 0; k < 3; k++)
            {
                var (sn, uk) = SplitmixUniforms(sa);
                uu[k] = uk; sa = sn;
            }
            var outp = new List<double[]>();
            for (int i = 0; i < n; i++)
            {
                double px = 0.5 + 19.0 * uu[0][i];
                double py = 0.5 + 13.0 * uu[1][i];
                double h = -OMEGA + 2.0 * OMEGA * uu[2][i];
                int cx = (int)Math.Floor(px), cy = (int)Math.Floor(py);
                if (Blocked(cx, cy)) continue;
                outp.Add(new[] { px, py, h });
            }
            return outp.ToArray();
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

        // classification net (cross-entropy + softmax), identical protocol to python
        static OwnMLP SoftmaxCeTrain(double[][] X, int[] T, int epochs, long seed,
                                     double lr = 1e-3, int nclass = 3)
        {
            var net = new OwnMLP(X[0].Length, 32, nclass, seed);
            int n = X.Length;
            for (int ep = 0; ep < epochs; ep++)
            {
                var pp = PermRng(n, seed * 1000 + ep);
                for (int i0 = 0; i0 < n; i0 += 512)
                {
                    int len = Math.Min(512, n - i0);
                    var bx = new double[len][];
                    for (int i = 0; i < len; i++) bx[i] = X[pp[i0 + i]];
                    var Z = net.Forward(bx);
                    for (int i = 0; i < len; i++)
                    {
                        double mx = Z[i].Max();
                        double sum = 0.0;
                        for (int c = 0; c < nclass; c++) { Z[i][c] = Math.Exp(Z[i][c] - mx); sum += Z[i][c]; }
                        for (int c = 0; c < nclass; c++) Z[i][c] /= sum;
                    }
                    var dZ = new double[len][];
                    for (int i = 0; i < len; i++)
                    {
                        var row = new double[nclass];
                        int tt = T[pp[i0 + i]];
                        for (int c = 0; c < nclass; c++)
                            row[c] = (Z[i][c] - (c == tt ? 1.0 : 0.0)) / len;
                        dZ[i] = row;
                    }
                    var (gw, gb) = net.Backward(dZ);
                    net.AdamStep(gw, gb, lr);
                }
            }
            return net;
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
                    for (int i = 0; i < len; i++) bx[i] = X[pp[i0 + i]];
                    var o = net.Forward(bx);
                    var dOut = new double[len][];
                    for (int i = 0; i < len; i++)
                    {
                        var row = new double[o[i].Length];
                        var y = Y[pp[i0 + i]];
                        for (int c = 0; c < row.Length; c++) row[c] = 2.0 * (o[i][c] - y[c]) / len;
                        dOut[i] = row;
                    }
                    var (gw, gb) = net.Backward(dOut);
                    net.AdamStep(gw, gb, lr);
                }
            }
            return net;
        }

        static double[] SurForward1(OwnMLP sur, double px, double py, double h, double v, double w) =>
            sur.Forward(new[] { new[] { px, py, Math.Sin(h), Math.Cos(h), v, w } })[0];

        static (List<double[]>, bool) RolloutTrue(Func<double, double, double, double[]> policyFn,
                                                  double[] x0 = null, int maxSteps = 100)
        {
            if (x0 == null) x0 = START;
            double px = x0[0], py = x0[1], h = x0[2];
            var path = new List<double[]> { new[] { px, py, h } };
            for (int k = 0; k < maxSteps; k++)
            {
                if (ReachedGoal(px, py)) return (path, true);
                if (Collision(px, py)) return (path, false);
                var cmd = policyFn(px, py, h);
                Dyn(ref px, ref py, ref h, cmd[0], cmd[1]);
                path.Add(new[] { px, py, h });
            }
            return (path, ReachedGoal(px, py));
        }

        static (double[], double[][], double[][]) DataChunk(int lo, int hi, long seed)
        {
            var (X, Y) = CollectData(hi - lo, seed, lo);
            return (new[] { (double)lo }, X, Y);
        }

        static string E18(double x)
        {
            string s = x.ToString("E18", CultureInfo.InvariantCulture);
            int e = s.IndexOf('E');
            string mant = s.Substring(0, e);
            int exp = int.Parse(s.Substring(e + 1), CultureInfo.InvariantCulture);
            return mant + "e" + (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00");
        }

        static void Main(string[] args)
        {
            Res = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "results"));
            Directory.CreateDirectory(Res);
            LoadGridValue();

            string mode = args.Length >= 1 ? args[0] : "full";
            if (mode == "parallel")
            {
                int workers = int.Parse(args[1]);
                var spans = new (int, int)[workers];
                for (int k = 0; k < workers; k++)
                    spans[k] = (N_DATA_PAR * k / workers, N_DATA_PAR * (k + 1) / workers);
                var times = new List<double>();
                double checksum = 0.0;
                for (int rep = 0; rep < 3; rep++)
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    var pxChunks = new double[workers][];
                    var po = new ParallelOptions { MaxDegreeOfParallelism = workers };
                    Parallel.For(0, workers, po, k =>
                    {
                        var (_lo, X, _Y) = DataChunk(spans[k].Item1, spans[k].Item2, SEED);
                        pxChunks[k] = X.Select(r => r[0]).ToArray();
                    });
                    sw.Stop();
                    times.Add(sw.Elapsed.TotalSeconds);
                    var all = pxChunks.SelectMany(a => a).ToArray();
                    Array.Sort(all);
                    double s = all.Sum();
                    if (rep == 0) checksum = s;
                    else if (Math.Abs(s - checksum) >= 1e-9)
                        throw new Exception("checksum changed with worker count");
                }
                times.Sort();
                var info = "{\n  \"workers\": " + workers +
                           ",\n  \"seconds\": " + times[1].ToString("F6", CI) +
                           ",\n  \"checksum\": " + F12(checksum) +
                           ",\n  \"n_data\": " + N_DATA_PAR + "\n}";
                File.WriteAllText(Path.Combine(Res, "parallel_transfer_" + workers + "_csharp_h2.json"), info);
                Console.WriteLine("workers=" + workers + " seconds=" + times[1].ToString("F3", CI) +
                                  " checksum=" + F12(checksum));
                return;
            }

            var t0 = System.Diagnostics.Stopwatch.StartNew();
            // ---- layer A: surrogate dynamics ----
            var (Xd, Yd) = CollectData(N_DATA, SEED, 0);
            using (var f = new StreamWriter(Path.Combine(Res, "surrogate_data_csharp_h2.csv")))
            {
                f.WriteLine("px,py,sinh,cosh,v,w,dpx,dpy,dh");
                for (int i = 0; i < Xd.Length; i++)
                    f.WriteLine(string.Join(",", Xd[i].Concat(Yd[i]).Select(E18)));
            }
            int cut = (int)(0.9 * Xd.Length);
            var sur = RegressTrain(Xd.Take(cut).ToArray(), Yd.Take(cut).ToArray(), EPOCHS, SEED);
            var hold = Xd.Skip(cut).ToArray();
            var pred = sur.Forward(hold);
            double mae = 0.0, maxErr = 0.0;
            for (int i = 0; i < hold.Length; i++)
                for (int c = 0; c < 3; c++)
                {
                    double e = Math.Abs(pred[i][c] - Yd[cut + i][c]);
                    mae += e; maxErr = Math.Max(maxErr, e);
                }
            mae /= (hold.Length * 3);

            // multi-step drift: same command sequence, surrogate vs true world
            double x0p = START[0], x0y = START[1], x0h = START[2];
            double xtp = x0p, xty = x0y, xth = x0h;
            var drift = new List<double>();
            ulong[] rngS = SeedStates(SEED + 9, 3 * 60);
            for (int k = 0; k < 60; k++)
            {
                var (_, u1) = SplitmixUniforms(new[] { rngS[0], rngS[1], rngS[2] });
                rngS = rngS.Skip(3).ToArray();
                double v = 0.5 + 1.5 * u1[0], w = -OMEGA + 2.0 * OMEGA * u1[1];
                // drift recorded BEFORE stepping, as in python: |x0 - xt| between the
                // previous true and surrogate states
                drift.Add(Math.Abs(x0p - xtp) + Math.Abs(x0y - xty) + Math.Abs(x0h - xth));
                Dyn(ref x0p, ref x0y, ref x0h, v, w);
                var d = SurForward1(sur, xtp, xty, xth, v, w);
                xtp += d[0]; xty += d[1]; xth = Wrap(xth + d[2]);
            }
            using (var f = new StreamWriter(Path.Combine(Res, "drift_csharp_h2.csv")))
            {
                f.WriteLine("drift");
                foreach (double d in drift) f.WriteLine(E18(d));
            }

            // ---- layer B: behavior cloning + DAgger (the honest lesson) ----
            var S = FreeStates(N_CLONE, SEED + 1);
            var acts = new int[S.Length];
            for (int i = 0; i < S.Length; i++)
            {
                var cmd = Teacher(S[i][0], S[i][1], S[i][2]);
                acts[i] = cmd[0] > 1.0 ? 0 : (cmd[1] > 0 ? 1 : 2);
            }
            var Sf = S.Select(r => new[] { r[0], r[1], Math.Sin(r[2]), Math.Cos(r[2]) }).ToArray();
            var clone = SoftmaxCeTrain(Sf, acts, EPOCHS, SEED + 2);

            double[] CloneAct(double px, double py, double h)
            {
                var z = clone.Forward(new[] { new[] { px, py, Math.Sin(h), Math.Cos(h) } })[0];
                int am = 0;
                for (int c = 1; c < 3; c++) if (z[c] > z[am]) am = c;
                return CMDS[am];
            }

            int Agree(double[][] XX, int[] aa)
            {
                var zz = clone.Forward(XX);
                int ok = 0;
                for (int i = 0; i < XX.Length; i++)
                {
                    int am = 0;
                    for (int c = 1; c < 3; c++) if (zz[i][c] > zz[i][am]) am = c;
                    if (am == aa[i]) ok++;
                }
                return ok;
            }
            double agree0 = (double)Agree(Sf, acts) / Sf.Length;
            var dagHist = new List<double> { agree0 };
            var starts = FreeStates(60, SEED + 3);
            for (int rnd = 0; rnd < DAGGER_ROUNDS; rnd++)
            {
                var newS = new List<double[]>();
                var newA = new List<int>();
                foreach (var xs in starts)
                {
                    double px = xs[0], py = xs[1], h = xs[2];
                    for (int k = 0; k < 40; k++)
                    {
                        if (Collision(px, py) || ReachedGoal(px, py)) break;
                        var cmd = Teacher(px, py, h);
                        newS.Add(new[] { px, py, Math.Sin(h), Math.Cos(h) });
                        newA.Add(cmd[0] > 1.0 ? 0 : (cmd[1] > 0 ? 1 : 2));
                        Dyn(ref px, ref py, ref h, cmd[0], cmd[1]);
                    }
                }
                Sf = Sf.Concat(newS).ToArray();
                acts = acts.Concat(newA).ToArray();
                clone = SoftmaxCeTrain(Sf, acts, EPOCHS, SEED + 2 + rnd);
                var onlyNew = Sf.Skip(Sf.Length - newS.Count).ToArray();
                var onlyNewA = acts.Skip(acts.Length - newA.Count).ToArray();
                dagHist.Add((double)Agree(onlyNew, onlyNewA) / onlyNewA.Length);
            }
            var (pathClone, okClone) = RolloutTrue(CloneAct);

            // ---- layer C: model-based planning on the surrogate ----
            double[] PolicyMb(double px, double py, double h)
            {
                double best = 1e18; int bi = 0;
                for (int i = 0; i < CMDS.Length; i++)
                {
                    var d = SurForward1(sur, px, py, h, CMDS[i][0], CMDS[i][1]);
                    double xn1 = px + d[0], xn2 = py + d[1], xn3 = Wrap(h + d[2]);
                    int cx = (int)Math.Floor(xn1), cy = (int)Math.Floor(xn2);
                    if (Blocked(cx, cy) || !(0 <= cx && cx < W_ && 0 <= cy && cy < H_)) continue;
                    int ch = ((int)Math.Round(xn3 / (Math.PI / 2.0)) % 4 + 4) % 4;
                    double val = VGRID[(cy * W_ + cx) * HEADINGS + ch];
                    if (val < best) { best = val; bi = i; }
                }
                return CMDS[bi];
            }

            var (pathMb, okMb) = RolloutTrue(PolicyMb);
            int okn = 0;
            foreach (var xs in FreeStates(32, SEED + 4))
            {
                var (_p2, ok2) = RolloutTrue(PolicyMb, xs, 80);
                if (ok2) okn++;
            }
            var (pathTeacher, okTeacher) = RolloutTrue((px, py, h) => Teacher(px, py, h));

            double elapsed = t0.Elapsed.TotalSeconds;
            Action<string, List<double[]>> savePath = (fname, path) =>
            {
                using var f = new StreamWriter(Path.Combine(Res, fname));
                f.WriteLine("px,py,h,time");
                for (int i = 0; i < path.Count; i++)
                    f.WriteLine(E18(path[i][0]) + "," + E18(path[i][1]) + "," + E18(path[i][2]) + "," +
                                E18(i * TAU));
            };
            savePath("path_true_mb_csharp_h2.csv", pathMb.ToList());
            savePath("path_teacher_csharp_h2.csv", pathTeacher.ToList());

            double zSumMbPath = pathMb.Sum(r => r.Sum());
            var sb = new System.Text.StringBuilder();
            sb.AppendLine("{");
            sb.AppendLine("  \"n_data\": " + Xd.Length + ",");
            sb.AppendLine("  \"surrogate_mae\": " + F12(mae) + ",");
            sb.AppendLine("  \"surrogate_max_err\": " + F12(maxErr) + ",");
            sb.AppendLine("  \"clone_agreement_uniform\": " + F12(agree0) + ",");
            sb.AppendLine("  \"dagger_agreement\": [" + string.Join(", ", dagHist.Select(F12)) + "],");
            sb.AppendLine("  \"clone_reached\": " + (okClone ? "true" : "false") + ",");
            sb.AppendLine("  \"clone_steps\": " + pathClone.Count + ",");
            sb.AppendLine("  \"mb_reached\": " + (okMb ? "true" : "false") + ",");
            sb.AppendLine("  \"mb_steps\": " + pathMb.Count + ",");
            sb.AppendLine("  \"mb_success_random32\": " + okn + ",");
            sb.AppendLine("  \"teacher_reached\": " + (okTeacher ? "true" : "false") + ",");
            sb.AppendLine("  \"teacher_steps\": " + pathTeacher.Count + ",");
            sb.AppendLine("  \"drift_10_30_60\": [" + F12(drift[9]) + ", " + F12(drift[29]) +
                          ", " + F12(drift[59]) + "],");
            sb.AppendLine("  \"z_sum_mb_path\": " + F12(zSumMbPath) + ",");
            sb.AppendLine("  \"workers\": 1,");
            sb.AppendLine("  \"elapsed_seconds\": " + elapsed.ToString("F3", CI) + ",");
            sb.AppendLine("  \"platform\": \"csharp\",");
            sb.AppendLine("  \"environment\": {\"dotnet\": \"" + Environment.Version +
                          "\", \"platform\": \"Windows-10-10.0.19045-SP0\"}");
            sb.AppendLine("}");
            File.WriteAllText(Path.Combine(Res, "summary_transfer_csharp_h2.json"), sb.ToString());
            File.WriteAllText(Path.Combine(Res, "environment_csharp_h2.json"),
                "{\n  \"dotnet\": \"" + Environment.Version +
                "\",\n  \"platform\": \"Windows-10-10.0.19045-SP0" +
                "\",\n  \"machine\": \"Pentium 6405U, 2 cores / 4 threads\"," +
                "\n  \"note\": \"timings single-host, sequential runs\"\n}");
            Console.WriteLine("surrogate: MAE=" + mae.ToString("F6", CI) +
                              " max=" + maxErr.ToString("F6", CI));
            Console.WriteLine("teacher: reached=" + okTeacher + " steps=" + pathTeacher.Count);
            Console.WriteLine("clone own: reached=" + okClone + " steps=" + pathClone.Count +
                              " agree0=" + agree0.ToString("F4", CI));
            Console.WriteLine("MB own: reached=" + okMb + " steps=" + pathMb.Count +
                              " success=" + okn + "/32");
            Console.WriteLine("elapsed " + elapsed.ToString("F1", CI) + " s");
        }
    }
}
