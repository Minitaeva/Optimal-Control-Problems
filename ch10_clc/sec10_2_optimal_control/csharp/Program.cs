// Combined learning-and-control, step 2: minimum-time planning on the hybrid
// model. C# port of python/planning_hybrid.py - own everything (no NuGet).
//
// The hybrid one-step map of section 10.1 (nominal kinematics + learned residual
// network) defines a MINIMUM-TIME planning problem on the chapter-3 lattice
// (20 x 14 cells, 4 headings, three commands). Transitions are computed from the
// cell-center representatives; landings inside blocked cells or outside the
// arena are forbidden. Value iteration (the chapter-3 Bellman sweep) yields V
// and the greedy policy. Two planners are compared: hybrid (transitions from
// f_nom + RNN) and nominal (f_nom only). Model plans follow the table path
// (snap-to-snap); verification on the twin truth plant runs the recorded
// program open-loop and the grid policy closed-loop, from START and from an
// ensemble of 32 random free starts (ch8 stream protocol).
//
// The trained residual is identical to section 10.1 (same data, seed, own-MLP
// recipe); this section is self-contained so that any platform can run it alone.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Threading.Tasks;

namespace PlanningHybrid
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
        const int EPOCHS = 300;
        const long SEED = 20260704;
        const int N_STARTS = 32;
        const double A_DRIFT = 1.0;
        const double KAPPA = 0.10;
        const int NSUB = 5;
        const double INF = 1e6;
        const int MAX_STEPS = 120;
        const int N = W_ * H_ * HEADINGS;

        static string Res;

        static double Wrap(double t)
        {
            double m = (t + Math.PI) % (2.0 * Math.PI);
            if (m < 0.0) m += 2.0 * Math.PI;
            return m - Math.PI;
        }

        static bool Blocked(int x, int y) =>
            (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10);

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
            public double[][][] W;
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

        // ---------------- grid machinery ----------------
        static int GIdx(int x, int y, int h) => (y * W_ + x) * HEADINGS + h;   // 0-based

        static (int, int, int) SnapState(double px, double py, double h)
        {
            int ch = ((int)Math.Round(Wrap(h) / (Math.PI / 2.0)) % 4 + 4) % 4;
            return ((int)Math.Floor(px), (int)Math.Floor(py), ch);
        }

        static double ResidualOf(OwnMLP net, bool hybrid, double px, double py, double h,
                                 double v, double w, int c)
        {
            if (!hybrid) return 0.0;
            return net.Forward(new[] { new[] { px, py, Math.Sin(h), Math.Cos(h), v, w } })[0][c];
        }

        static int[][] BuildTable(OwnMLP net, bool hybrid)
        {
            var tab = new int[N][];
            for (int cy = 0; cy < H_; cy++)
                for (int cx = 0; cx < W_; cx++)
                {
                    for (int ch = 0; ch < HEADINGS; ch++)
                    {
                        int I = GIdx(cx, cy, ch);
                        tab[I] = new[] { -1, -1, -1 };
                        if ((cx == GOAL_CELL[0] && cy == GOAL_CELL[1]) || Blocked(cx, cy)) continue;
                        for (int ci = 0; ci < 3; ci++)
                        {
                            double v = CMDS[ci][0], w = CMDS[ci][1];
                            double px = cx + 0.5, py = cy + 0.5, h = ch * Math.PI / 2.0;
                            double d0 = ResidualOf(net, hybrid, px, py, h, v, w, 0);
                            double d1 = ResidualOf(net, hybrid, px, py, h, v, w, 1);
                            double d2 = ResidualOf(net, hybrid, px, py, h, v, w, 2);
                            Dyn(ref px, ref py, ref h, v, w, false);
                            px += d0; py += d1; h = Wrap(h + d2);
                            var (ncx, ncy, nch) = SnapState(px, py, h);
                            if (0 <= ncx && ncx < W_ && 0 <= ncy && ncy < H_ && !Blocked(ncx, ncy))
                                tab[I][ci] = GIdx(ncx, ncy, nch);
                        }
                    }
                }
            return tab;
        }

        static (double[], int) ValueIteration(int[][] tab)
        {
            var V = new double[N];
            for (int i = 0; i < N; i++) V[i] = INF;
            for (int ch = 0; ch < HEADINGS; ch++) V[GIdx(GOAL_CELL[0], GOAL_CELL[1], ch)] = 0.0;
            int sweep = 0;
            for (sweep = 1; sweep <= N; sweep++)
            {
                var Vn = (double[])V.Clone();
                for (int I = 0; I < N; I++)
                {
                    int cell = I / HEADINGS;
                    int cx = cell % W_, cy = cell / W_;
                    if ((cx == GOAL_CELL[0] && cy == GOAL_CELL[1]) || Blocked(cx, cy)) continue;
                    double best = INF;
                    for (int ci = 0; ci < 3; ci++)
                    {
                        int q = tab[I][ci];
                        if (q >= 0 && V[q] < best) best = V[q];
                    }
                    Vn[I] = Math.Min(INF, 1 + best);
                }
                bool eq = true;
                for (int i = 0; i < N && eq; i++) eq = Vn[i] == V[i];
                if (eq) return (Vn, sweep);
                V = Vn;
            }
            throw new Exception("Bellman iteration did not converge");
        }

        static int[] PolicyCmd(double[] V, int[][] tab)
        {
            var pol = new int[N];
            for (int I = 0; I < N; I++)
            {
                pol[I] = -1;
                if (V[I] >= INF) continue;
                double best = INF; int bi = -1;
                for (int ci = 0; ci < 3; ci++)
                {
                    int q = tab[I][ci];
                    if (q >= 0 && V[q] < best) { best = V[q]; bi = ci; }
                }
                pol[I] = bi;
            }
            return pol;
        }

        static (List<int>, bool) PlanCommands(int[] pol, int[][] tab, double[] x0)
        {
            int cx = (int)Math.Floor(x0[0]), cy = (int)Math.Floor(x0[1]);
            int ch = ((int)Math.Round(Wrap(x0[2]) / (Math.PI / 2.0)) % 4 + 4) % 4;
            var cmds = new List<int>();
            for (int k = 0; k < MAX_STEPS; k++)
            {
                if (cx == GOAL_CELL[0] && cy == GOAL_CELL[1]) return (cmds, true);
                int ci = -1;
                if (0 <= cx && cx < W_ && 0 <= cy && cy < H_ && !Blocked(cx, cy))
                    ci = pol[GIdx(cx, cy, ch)];
                if (ci < 0) return (cmds, false);
                cmds.Add(ci);
                int q = tab[GIdx(cx, cy, ch)][ci];
                int cell = q / HEADINGS;
                cx = cell % W_; cy = cell / W_; ch = q % HEADINGS;
            }
            return (cmds, false);
        }

        static (double[], bool, int) ExecuteOpenLoop(List<int> cmds, double[] x0)
        {
            double px = x0[0], py = x0[1], h = x0[2];
            for (int k = 0; k < cmds.Count; k++)
            {
                Dyn(ref px, ref py, ref h, CMDS[cmds[k]][0], CMDS[cmds[k]][1], true);
                int cx = (int)Math.Floor(px), cy = (int)Math.Floor(py);
                if (!(0 <= cx && cx < W_ && 0 <= cy && cy < H_) || Blocked(cx, cy))
                    return (new[] { px, py, h }, false, k + 1);
            }
            var (gcx, gcy, _) = SnapState(px, py, h);
            return (new[] { px, py, h }, gcx == GOAL_CELL[0] && gcy == GOAL_CELL[1], cmds.Count);
        }

        static (double[], bool, int) ExecuteClosed(int[] pol, double[] x0, List<double[]> record = null)
        {
            double px = x0[0], py = x0[1], h = x0[2];
            record?.Add(new[] { px, py, h });
            for (int k = 0; k < MAX_STEPS; k++)
            {
                var (cx, cy, chh) = SnapState(px, py, h);
                if (cx == GOAL_CELL[0] && cy == GOAL_CELL[1]) return (new[] { px, py, h }, true, k);
                if (!(0 <= cx && cx < W_ && 0 <= cy && cy < H_) || Blocked(cx, cy))
                    return (new[] { px, py, h }, false, k);
                int ci = pol[GIdx(cx, cy, chh)];
                if (ci < 0) return (new[] { px, py, h }, false, k);
                Dyn(ref px, ref py, ref h, CMDS[ci][0], CMDS[ci][1], true);
                record?.Add(new[] { px, py, h });
            }
            var (gcx, gcy, _) = SnapState(px, py, h);
            return (new[] { px, py, h }, gcx == GOAL_CELL[0] && gcy == GOAL_CELL[1], MAX_STEPS);
        }

        static void SavePath(string name, List<double[]> rows)
        {
            using (var f = new StreamWriter(Path.Combine(Res, name)))
            {
                f.WriteLine("px,py,h");
                foreach (var r in rows)
                    f.WriteLine(string.Join(",", r.Select(z => z.ToString("E17", CultureInfo.InvariantCulture))));
            }
        }

        static void Main(string[] args)
        {
            Res = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "results"));
            Directory.CreateDirectory(Res);
            var sw = System.Diagnostics.Stopwatch.StartNew();

            var (X, Y) = CollectData(N_DATA);
            int cut = (int)(0.9 * X.Length);
            var net = RegressTrain(X.Take(cut).ToArray(), Y.Take(cut).ToArray(), EPOCHS, SEED);

            var tabH = BuildTable(net, true);
            var tabN = BuildTable(net, false);
            int tabDiff = 0;
            for (int i = 0; i < N; i++)
                for (int c = 0; c < 3; c++) tabDiff += tabH[i][c] != tabN[i][c] ? 1 : 0;

            var (Vh, swH) = ValueIteration(tabH);
            var (Vn, swN) = ValueIteration(tabN);
            var polH = PolicyCmd(Vh, tabH);
            var polN = PolicyCmd(Vn, tabN);

            using (var f = new StreamWriter(Path.Combine(Res, "values_csharp.csv")))
            {
                f.WriteLine("state,V_hybrid,V_nominal");
                for (int i = 0; i < N; i++)
                    f.WriteLine($"{i},{Vh[i].ToString("F1", CultureInfo.InvariantCulture)},{Vn[i].ToString("F1", CultureInfo.InvariantCulture)}");
            }

            int b = 0, wge = 0, eq = 0;
            for (int I = 0; I < N; I++)
            {
                if (Vh[I] < INF && Vn[I] < INF)
                {
                    if (Vh[I] < Vn[I]) b++;
                    else if (Vh[I] > Vn[I]) wge++;
                    else eq++;
                }
            }

            var (cmdsH, okmH) = PlanCommands(polH, tabH, START);
            var (cmdsN, okmN) = PlanCommands(polN, tabN, START);
            var (_, okH, kH) = ExecuteOpenLoop(cmdsH, START);
            var (_, okN, kN) = ExecuteOpenLoop(cmdsN, START);
            var pathH = new List<double[]>();
            var (shc, okhc, khc) = ExecuteClosed(polH, START, pathH);
            var pathN = new List<double[]>();
            var (snc, oknc, knc) = ExecuteClosed(polN, START, pathN);
            var modelPath = new List<double[]> { new[] { 1.5, 1.5, 0.0 } };
            {
                int cx = 1, cy = 1, ch = 0;
                foreach (var ci in cmdsH)
                {
                    int q = tabH[GIdx(cx, cy, ch)][ci];
                    int cell = q / HEADINGS;
                    cx = cell % W_; cy = cell / W_; ch = q % HEADINGS;
                    modelPath.Add(new[] { cx + 0.5, cy + 0.5, ch * Math.PI / 2.0 });
                }
            }
            SavePath("path_hybrid_closed_csharp.csv", pathH);
            SavePath("path_nominal_closed_csharp.csv", pathN);
            SavePath("path_hybrid_model_csharp.csv", modelPath);

            // ---- ensemble of random free starts (three sequential streams, ch8 protocol) ----
            var st = SeedStates(SEED + 4, 3 * N_STARTS);
            var (st1, ua) = SplitmixUniforms(st);
            var (st2, ub) = SplitmixUniforms(st1);
            var (st3, uc) = SplitmixUniforms(st2);
            int olH = 0, olN = 0, clH = 0, clN = 0, nused = 0;
            int stepsH = 0, stepsN = 0;
            double dgoalH = 0.0, dgoalN = 0.0;
            var ensRows = new List<string>();
            for (int i = 0; i < N_STARTS; i++)
            {
                double[] s0 = { 0.5 + 19.0 * ua[i], 0.5 + 13.0 * ub[i], -OMEGA + 2.0 * OMEGA * uc[i] };
                int cx0 = (int)Math.Floor(s0[0]), cy0 = (int)Math.Floor(s0[1]);
                if (Blocked(cx0, cy0) || (cx0 == GOAL_CELL[0] && cy0 == GOAL_CELL[1])) continue;
                nused++;
                var (cn_, okm1) = PlanCommands(polN, tabN, s0);
                var (ch_, okm2) = PlanCommands(polH, tabH, s0);
                var (_, o1, _k1) = ExecuteOpenLoop(cn_, s0);
                var (_, o2, _k2) = ExecuteOpenLoop(ch_, s0);
                var (s3, o3, k3) = ExecuteClosed(polN, s0);
                var (s4, o4, k4) = ExecuteClosed(polH, s0);
                double d3 = Math.Sqrt((s3[0] - (GOAL_CELL[0] + 0.5)) * (s3[0] - (GOAL_CELL[0] + 0.5)) + (s3[1] - (GOAL_CELL[1] + 0.5)) * (s3[1] - (GOAL_CELL[1] + 0.5)));
                double d4 = Math.Sqrt((s4[0] - (GOAL_CELL[0] + 0.5)) * (s4[0] - (GOAL_CELL[0] + 0.5)) + (s4[1] - (GOAL_CELL[1] + 0.5)) * (s4[1] - (GOAL_CELL[1] + 0.5)));
                olN += o1 ? 1 : 0; olH += o2 ? 1 : 0; clN += o3 ? 1 : 0; clH += o4 ? 1 : 0;
                stepsN += o3 ? k3 : 0;
                stepsH += o4 ? k4 : 0;
                dgoalN += d3; dgoalH += d4;
                ensRows.Add(string.Join(",", new[] {
                    i.ToString(), s0[0].ToString("E17", CultureInfo.InvariantCulture),
                    s0[1].ToString("E17", CultureInfo.InvariantCulture),
                    s0[2].ToString("E17", CultureInfo.InvariantCulture),
                    cn_.Count.ToString(), okm1 ? "1" : "0",
                    ch_.Count.ToString(), okm2 ? "1" : "0",
                    o1 ? "1" : "0", o2 ? "1" : "0",
                    o3 ? "1" : "0", k3.ToString(), o4 ? "1" : "0", k4.ToString() }));
            }
            using (var f = new StreamWriter(Path.Combine(Res, "ensemble_csharp.csv")))
            {
                f.WriteLine("start,px,py,h,len_nom,okm_nom,len_hyb,okm_hyb," +
                            "ol_ok_nom,ol_ok_hyb,cl_ok_nom,cl_steps_nom,cl_ok_hyb,cl_steps_hyb");
                foreach (var r in ensRows) f.WriteLine(r);
            }

            double elapsed = sw.Elapsed.TotalSeconds;
            File.WriteAllText(Path.Combine(Res, "summary_csharp.json"),
                "{\n" +
                "  \"A_drift\": " + A_DRIFT.ToString("F4", CultureInfo.InvariantCulture) + ",\n" +
                "  \"kappa\": " + KAPPA.ToString("F4", CultureInfo.InvariantCulture) + ",\n" +
                "  \"tab_diff\": " + tabDiff + ",\n" +
                "  \"tab_total\": " + (N * 3) + ",\n" +
                "  \"sweeps_hybrid\": " + swH + ",\n" +
                "  \"sweeps_nominal\": " + swN + ",\n" +
                "  \"V_start_hybrid\": " + Vh[GIdx(1, 1, 0)].ToString("F1", CultureInfo.InvariantCulture) + ",\n" +
                "  \"V_start_nominal\": " + Vn[GIdx(1, 1, 0)].ToString("F1", CultureInfo.InvariantCulture) + ",\n" +
                "  \"V_better_hybrid\": " + b + ",\n" +
                "  \"V_better_nominal\": " + wge + ",\n" +
                "  \"V_equal\": " + eq + ",\n" +
                "  \"len_plan_hybrid\": " + cmdsH.Count + ",\n" +
                "  \"len_plan_nominal\": " + cmdsN.Count + ",\n" +
                "  \"ol_ok_hybrid\": " + (okH ? 1 : 0) + ",\n" +
                "  \"ol_ok_nominal\": " + (okN ? 1 : 0) + ",\n" +
                "  \"cl_ok_hybrid\": " + (okhc ? 1 : 0) + ",\n" +
                "  \"cl_steps_hybrid\": " + khc + ",\n" +
                "  \"cl_ok_nominal\": " + (oknc ? 1 : 0) + ",\n" +
                "  \"cl_steps_nominal\": " + knc + ",\n" +
                "  \"ens_open_hybrid\": " + olH + ",\n" +
                "  \"ens_open_nominal\": " + olN + ",\n" +
                "  \"ens_closed_hybrid\": " + clH + ",\n" +
                "  \"ens_closed_nominal\": " + clN + ",\n" +
                "  \"ens_steps_hybrid\": " + stepsH + ",\n" +
                "  \"ens_steps_nominal\": " + stepsN + ",\n" +
                "  \"ens_dgoal_hybrid\": " + (dgoalH / Math.Max(1, nused)).ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"ens_dgoal_nominal\": " + (dgoalN / Math.Max(1, nused)).ToString("F12", CultureInfo.InvariantCulture) + ",\n" +
                "  \"elapsed_seconds\": " + elapsed.ToString("F3", CultureInfo.InvariantCulture) + ",\n" +
                "  \"platform\": \"csharp\"\n" +
                "}\n");
            Console.WriteLine($"tab_diff {tabDiff}/{N * 3}; V(START) hybrid {Vh[GIdx(1, 1, 0)]:F0} vs nominal {Vn[GIdx(1, 1, 0)]:F0}; V-field {b}/<{wge}/={eq}");
            Console.WriteLine($"START closed-loop on truth: hybrid ok={okhc} ({khc} steps), nominal ok={oknc} ({knc} steps)");
            Console.WriteLine($"ensemble {nused}: open-loop {olH} vs {olN}; closed-loop {clH} vs {clN}; steps {stepsH} vs {stepsN}");
            Console.WriteLine($"elapsed {elapsed:F1} s");
        }
    }
}
