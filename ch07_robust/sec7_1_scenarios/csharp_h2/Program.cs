// Scenario optimization of the CSTR with uncertain kinetics (ch7 sec7.1).
// C# production path: the OWN SQP method (the ch6 machinery: damped-BFGS Hessian
// approximation, l1-merit line search, QP subproblems by the own Goldfarb-Idnani
// dual active-set method) solves the epigraph robust program
//     variables z = [u_0..u_19, t];  min t
//     s.t.  J_k(u) - t <= 0  (k = 0..K-1, K = 32 scenarios)
//           T_k(t_j) - 1.35 <= 0  (all scenarios, period ends)
// over the single-shooting RK4 rollouts of every scenario. Gradients and constraint
// Jacobians by central finite differences (FDH), as in ch6.
// Deterministic two-start protocol (ch6): the program is nonconvex, both starts are
// solved and the LOWER worst-case cost kept (the Python/Julia sections run the same
// protocol). Layer B (scenario MPC, K_s = 8) reuses the same epigraph SQP per step
// with the measured state as the rollout start (model rebuilt per step: n = N+1).
// Modes: args "layerA" (default) | "layerB" | "bench".
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Diagnostics;

class Program
{
    const double TS = 0.1;
    const int NSUB = 4;
    const int M = 20;             // control pieces of the open-loop program
    const int N = 10;             // MPC horizon (Layer B)
    const int K = 32;             // scenarios (Layer A)
    const int KS = 8;             // scenarios per MPC step (Layer B)
    const int MC = 512;           // validation draws
    const double USAT = 0.4;
    const double TMAX = 1.35;
    const double XBC = 0.7, XBT = 1.15;
    const double FDH = 1e-6;
    const double SIGMA = 10.0;   // l1-merit weight scaled to the epigraph
    const double SCALE_J = 50.0; // epigraph scaling: t_hat = SCALE_J * t

    static CultureInfo CI = CultureInfo.InvariantCulture;

    // ---------------- small dense linear algebra (own, no NuGet) ----------------
    static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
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
    static double[,] GaussJordanInv(double[,] Min)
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
            if (best < 1e-300) throw new Exception("singular");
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
    static double[] Row(double[,] A, int i)
    {
        var r = new double[A.GetLength(1)];
        for (int j = 0; j < r.Length; j++) r[j] = A[i, j];
        return r;
    }

    // ---------------- CSTR plant with parameterized kinetics ----------------
    static double[] Rhs(double[] x, double u, double k0, double dH)
    {
        double c = x[0], T = x[1];
        double r = k0 * c * Math.Exp(dH * (1.0 / 1.15 - 1.0 / T));
        return new double[] { 1.0 - c - r, 1.0 - T + 0.5 * r + u };
    }

    static void Rollout(double[] x0, double[] us, int np, double k0, double dH,
                        double[][] xstart, double[] Tend)
    {
        var x = new[] { x0[0], x0[1] };
        double h = TS / NSUB;
        for (int j = 0; j < np; j++)
        {
            xstart[j][0] = x[0]; xstart[j][1] = x[1];
            for (int s = 0; s < NSUB; s++)
            {
                var k1 = Rhs(x, us[j], k0, dH);
                var x2 = new[] { x[0] + 0.5 * h * k1[0], x[1] + 0.5 * h * k1[1] };
                var k2 = Rhs(x2, us[j], k0, dH);
                var x3 = new[] { x[0] + 0.5 * h * k2[0], x[1] + 0.5 * h * k2[1] };
                var k3 = Rhs(x3, us[j], k0, dH);
                var x4 = new[] { x[0] + h * k3[0], x[1] + h * k3[1] };
                var k4 = Rhs(x4, us[j], k0, dH);
                x = new[] { x[0] + h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                            x[1] + h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) };
            }
            Tend[j] = x[1];
        }
    }

    static double CostOf(double[] u, double[] x0, int np, double k0, double dH)
    {
        var xs = new double[np + 1][]; for (int i = 0; i <= np; i++) xs[i] = new double[2];
        var te = new double[np + 1];
        var xs0 = new double[np][]; for (int i = 0; i < np; i++) xs0[i] = new double[2];
        var te0 = new double[np];
        Rollout(x0, u, np, k0, dH, xs0, te0);
        double j = 0;
        for (int q = 0; q < np; q++)
            j += (xs0[q][0] - XBC) * (xs0[q][0] - XBC) + (xs0[q][1] - XBT) * (xs0[q][1] - XBT)
                 + 0.05 * u[q] * u[q];
        return TS * j;
    }

    static double[] Halton(int n, int start, int base_)
    {
        var out_ = new double[n];
        for (int i = 0; i < n; i++)
        {
            double f = 1.0, r = 0.0;
            int k = start + i + 1;
            while (k > 0) { f /= base_; r += f * (k % base_); k /= base_; }
            out_[i] = r;
        }
        return out_;
    }

    static double[][] Scenarios()
    {
        var h2 = Halton(K, 0, 2);
        var h3 = Halton(K, 0, 3);
        var S = new double[K][];
        for (int i = 0; i < K; i++)
            S[i] = new[] { 0.35 + 0.15 * h2[i], 2.8 + 0.4 * h3[i] };
        S[0][0] = 3.0 / 7.0; S[0][1] = 3.0;
        return S;
    }

    // ---------------- epigraph NLP definition ----------------
    sealed class EpiProb
    {
        public int Np;                 // horizon pieces (M or N)
        public int Ns;                 // scenarios
        public double[][] Scen;
        public double[] X0;
        public int Nvars => Np + 1;    // controls + epigraph t
        public double Cost(double[] z) => SCALE_J * z[Nvars - 1];
        public double[] Grad(double[] z)
        {
            var g = new double[Nvars];
            g[Nvars - 1] = 1.0;
            return g;
        }
        public void GI(double[] z, double[] gI)
        {
            int nv = Nvars;
            var u = new double[Np]; Array.Copy(z, u, Np);
            int row = 0;
            foreach (var s in Scen)
            {
                var xs0 = new double[Np][]; for (int i = 0; i < Np; i++) xs0[i] = new double[2];
                var te = new double[Np];
                Rollout(X0, u, Np, s[0], s[1], xs0, te);
                double j = 0;
                for (int q = 0; q < Np; q++)
                    j += (xs0[q][0] - XBC) * (xs0[q][0] - XBC) + (xs0[q][1] - XBT) * (xs0[q][1] - XBT)
                         + 0.05 * u[q] * u[q];
                gI[row++] = SCALE_J * (TS * j - z[nv - 1]);
                for (int q = 0; q < Np; q++)
                    gI[row++] = te[q] - TMAX;
            }
        }
        public void GIJac(double[] z, double[,] J)
        {
            int nv = Nvars;
            int row = 0;
            var up = new double[Np]; var um = new double[Np];
            for (int sc = 0; sc < Scen.Length; sc++)
            {
                // cost row: FD over u, exact for t
                for (int q = 0; q < Np; q++) { J[row, q] = 0.0; J[row + 1 + q, q] = 0.0; }
                for (int jj = 0; jj < Np; jj++)
                {
                    Array.Copy(z, up, Np); up[jj] += FDH;
                    Array.Copy(z, um, Np); um[jj] -= FDH;
                    var jp = CostOf(up, X0, Np, Scen[sc][0], Scen[sc][1]);
                    var jm = CostOf(um, X0, Np, Scen[sc][0], Scen[sc][1]);
                    J[row, jj] = TS * (jp - jm) / (2 * FDH);
                }
                J[row, nv - 1] = -1.0;
                row++;
                // ceiling rows: FD over u, zero for t
                var xs0p = new double[Np][]; for (int i = 0; i < Np; i++) xs0p[i] = new double[2];
                var tep = new double[Np];
                var xs0m = new double[Np][]; for (int i = 0; i < Np; i++) xs0m[i] = new double[2];
                var tem = new double[Np];
                for (int jj = 0; jj < Np; jj++)
                {
                    Array.Copy(z, up, Np); up[jj] += FDH;
                    Rollout(X0, up, Np, Scen[sc][0], Scen[sc][1], xs0p, tep);
                    Array.Copy(z, um, Np); um[jj] -= FDH;
                    Rollout(X0, um, Np, Scen[sc][0], Scen[sc][1], xs0m, tem);
                    for (int q = 0; q < Np; q++)
                        J[row + q, jj] = (tep[q] - tem[q]) / (2 * FDH);
                    Array.Copy(z, up, Np); up[jj] = z[jj];
                    Array.Copy(z, um, Np); um[jj] = z[jj];
                }
                var xs0 = new double[Np][]; for (int i = 0; i < Np; i++) xs0[i] = new double[2];
                var te = new double[Np];
                var uu = new double[Np]; Array.Copy(z, uu, Np);
                Rollout(X0, uu, Np, Scen[sc][0], Scen[sc][1], xs0, te);
                for (int q = 0; q < Np; q++)
                    J[row + q, nv - 1] = 0.0;
                row += Np;
            }
        }
        public double Merit(double[] z)
        {
            var g = new double[Scen.Length * (1 + Np)];
            GI(z, g);
            double pen = 0;
            foreach (double v in g) pen += Math.Max(0.0, v);
            return Cost(z) + SIGMA * pen;
        }
    }

    // ---------------- own Goldfarb-Idnani dual active-set QP (exact ch6 code) ----------------
    static double[] GiQp(double[,] H, double[] g, double[,] C, double[] d, out bool ok)
    {
        int n = g.Length, m = d.Length;
        var Hinv = GaussJordanInv(H);
        var x = new double[n];
        for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += Hinv[i, j] * g[j]; x[i] = -s; }
        var act = new List<int>();
        var mult = new List<double>();
        ok = false;
        for (int iter = 0; iter < 1000; iter++)
        {
            int p = -1; double vp = 1e-10;
            for (int i = 0; i < m; i++)
            {
                if (act.Contains(i)) continue;
                double v = Dot(Row(C, i), x) - d[i];
                if (v > vp) { vp = v; p = i; }
            }
            if (p < 0) { ok = true; return x; }
            var npr = Row(C, p);
            double uP = 0.0;
            bool advanced = false;
            while (!advanced)
            {
                var z = MatVec(Hinv, npr);
                double[] r = new double[0];
                if (act.Count > 0)
                {
                    var Aact = new double[act.Count, n];
                    for (int i = 0; i < act.Count; i++) for (int j = 0; j < n; j++) Aact[i, j] = C[act[i], j];
                    var Mm = MatMul(Aact, MatMul(Hinv, Trans(Aact)));
                    r = MatVec(GaussJordanInv(Mm), MatVec(Aact, MatVec(Hinv, npr)));
                    var Ar = new double[n];
                    for (int j = 0; j < n; j++) { double s = 0; for (int i = 0; i < act.Count; i++) s += Aact[i, j] * r[i]; Ar[j] = s; }
                    var HAr = MatVec(Hinv, Ar);
                    for (int j = 0; j < n; j++) z[j] -= HAr[j];
                }
                double zmax = 0; foreach (double v in z) zmax = Math.Max(zmax, Math.Abs(v));
                if (zmax < 1e-13)
                {
                    if (act.Count == 0) break;
                    double mmin = double.PositiveInfinity; int jmin = -1;
                    for (int j = 0; j < act.Count; j++) if (mult[j] < mmin) { mmin = mult[j]; jmin = j; }
                    if (mmin >= -1e-12) break;
                    double t = r[jmin] > 1e-16 ? mult[jmin] / r[jmin] : 0.0;
                    for (int j = 0; j < act.Count; j++) mult[j] -= t * r[j];
                    uP += t;
                    act.RemoveAt(jmin); mult.RemoveAt(jmin);
                    continue;
                }
                double nz = Dot(npr, z);
                if (nz <= 1e-14) break;
                double t2 = vp / nz;
                double t1 = double.PositiveInfinity; int jdrop = -1;
                for (int j = 0; j < act.Count; j++)
                    if (r[j] > 1e-16)
                    {
                        double tt = mult[j] / r[j];
                        if (tt < t1) { t1 = tt; jdrop = j; }
                    }
                double t3 = Math.Min(t1, t2);
                for (int j = 0; j < n; j++) x[j] -= t3 * z[j];
                for (int j = 0; j < act.Count; j++) mult[j] -= t3 * r[j];
                uP += t3;
                vp -= t3 * nz;
                if (t2 <= t1) { act.Add(p); mult.Add(uP); advanced = true; }
                else { act.RemoveAt(jdrop); mult.RemoveAt(jdrop); }
            }
        }
        return x;
    }

    // ---------------- SQP on the epigraph program (ch6 machinery) ----------------
    static double[] SqpSolve(EpiProb P, double[] z0, out int itersOut, out bool ok)
    {
        int n = P.Nvars;
        var z = (double[])z0.Clone();
        // box bounds on u only: enforce by projection in the line search
        var W = new double[n, n];
        for (int i = 0; i < n; i++) W[i, i] = 1.0;
        var grad = P.Grad(z);
        ok = false; itersOut = 0;
        int resets = 0;
        for (int it = 0; it < 150; it++)
        {
            var gI = new double[P.Scen.Length * (P.Np + 1)]; P.GI(z, gI);
            var B = new double[P.Scen.Length * (P.Np + 1), n]; P.GIJac(z, B);
            var dir = GiQp(W, grad, B, Scale(-1.0, gI), out var qpOk);
            double dmax = 0; foreach (double v in dir) dmax = Math.Max(dmax, Math.Abs(v));
            itersOut = it + 1;
            if (dmax < 1e-9) { ok = true; break; }
            double phi0 = P.Merit(z);
            double a = 1.0;
            bool accepted = false;
            var zNew = new double[n];
            for (int bt = 0; bt < 30; bt++)
            {
                for (int j = 0; j < n; j++) zNew[j] = z[j] + a * dir[j];
                for (int j = 0; j < P.Np; j++)
                    zNew[j] = Math.Min(USAT, Math.Max(-USAT, zNew[j]));  // box projection
                if (P.Merit(zNew) < phi0) { accepted = true; break; }
                a *= 0.5;
            }
            if (!accepted)
            {
                // line-search failure: reset the Hessian approximation and continue
                // (three resets max; a stalled direction is not a converged point)
                resets++;
                if (resets > 3) { ok = dmax < 1e-6; break; }
                for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) W[i, j] = (i == j ? 1.0 : 0.0);
                grad = P.Grad(z);
                continue;
            }
            z = (double[])zNew.Clone();
            var gradNew = P.Grad(z);
            // BFGS update (damped)
            var sk = new double[n]; var yk = new double[n];
            for (int j = 0; j < n; j++) { sk[j] = a * dir[j]; yk[j] = gradNew[j] - grad[j]; }
            double sy = Dot(sk, yk);
            double sNorm = Math.Sqrt(Dot(sk, sk)), yNorm = Math.Sqrt(Dot(yk, yk));
            if (sy > 1e-10 * sNorm * yNorm)
            {
                var Ws = MatVec(W, sk);
                double sWs = Dot(sk, Ws);
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n; j++)
                        W[i, j] += yk[i] * yk[j] / sy - Ws[i] * Ws[j] / sWs;
            }
            grad = gradNew;
        }
        return z;
    }
    static double[] Scale(double c, double[] v)
    {
        var r = new double[v.Length];
        for (int i = 0; i < v.Length; i++) r[i] = c * v[i];
        return r;
    }

    static (double[], double) EnsembleScore(double[] u, double[][] S, double[] x0)
    {
        double worst = 0, mean = 0, tmax = 0; int viol = 0;
        foreach (var s in S)
        {
            var xs0 = new double[M][]; for (int i = 0; i < M; i++) xs0[i] = new double[2];
            var te = new double[M];
            var xs = new double[M + 1][]; for (int i = 0; i <= M; i++) xs[i] = new double[2];
            var te2 = new double[M + 1];
            Rollout(x0, u, M, s[0], s[1], xs0, te);
            double j = 0;
            for (int q = 0; q < M; q++)
                j += TS * ((xs0[q][0] - XBC) * (xs0[q][0] - XBC) + (xs0[q][1] - XBT) * (xs0[q][1] - XBT)
                           + 0.05 * u[q] * u[q]);
            double tp = te[0];
            for (int q = 0; q < M; q++) tp = Math.Max(tp, te[q]);
            worst = Math.Max(worst, j); mean += j; tmax = Math.Max(tmax, tp);
            if (tp > TMAX + 1e-9) viol++;
        }
        return (new[] { worst, mean / S.Length, tmax, (double)viol }, mean / S.Length);
    }

    static void WriteSummary(string path, Action<StreamWriter> body)
    {
        using var f = new StreamWriter(path);
        body(f);
    }

    // ---------------- Layer A ----------------
    static void LayerA(string resdir)
    {
        Directory.CreateDirectory(resdir);
        var S = Scenarios();
        using (var f = new StreamWriter(Path.Combine(resdir, "scenarios_32_csharp_check_h2.csv")))
        {
            f.WriteLine("k0,dH");
            foreach (var s in S)
                f.WriteLine(string.Format(CI, "{0:.12e},{1:.12e}", s[0], s[1]));
        }
        var sw = Stopwatch.StartNew();
        var prob = new EpiProb { Np = M, Ns = K, Scen = S, X0 = new[] { 0.9, 1.0 } };
        // deterministic two-start protocol (ch6): nonconvex program
        double[] best = null; double bestWorst = double.PositiveInfinity;
        foreach (var startName in new[] { "zeros", "hot" })
        {
            var z0 = new double[M + 1];
            if (startName == "hot") for (int i = 0; i < M; i++) z0[i] = USAT;
            z0[M] = SCALE_J * 0.05;
            var z = SqpSolve(prob, z0, out var it, out var ok);
            var u = new double[M]; Array.Copy(z, u, M);
            var sc = EnsembleScore(u, S, prob.X0);
            Console.WriteLine(string.Format(CI, "robust start {0} -> J_worst {1:F6} iters {2} ok {3}", startName, sc.Item1[0], it, ok));
            if (sc.Item1[0] < bestWorst) { bestWorst = sc.Item1[0]; best = u; }
        }
        var ur = best;
        var (scores, _) = EnsembleScore(ur, S, prob.X0);
        Console.WriteLine(string.Format(CI, "robust: J_worst {0:F6} J_mean {1:F6} T_peak {2:F4} viol {3}", scores[0], scores[1], scores[2], (int)scores[3]));
        using (var f = new StreamWriter(Path.Combine(resdir, "u_robust_csharp_h2.csv")))
            foreach (var v in ur) f.WriteLine(string.Format(CI, "{0:.12e}", v));
        for (int k = 0; k < K; k++)
        {
            var xs0 = new double[M][]; for (int i = 0; i < M; i++) xs0[i] = new double[2];
            var te = new double[M];
            // full trajectory write (period ends)
            var x = new[] { 0.9, 1.0 }; double h = TS / NSUB;
            using (var f = new StreamWriter(Path.Combine(resdir, $"traj_robust_{k}_csharp.csv")))
            {
                f.WriteLine("time,c,T");
                f.WriteLine(string.Format(CI, "{0:.12e},{1:.12e},{2:.12e}", 0.0, x[0], x[1]));
                for (int j = 0; j < M; j++)
                {
                    for (int s2 = 0; s2 < NSUB; s2++)
                    {
                        var k1 = Rhs(x, ur[j], S[k][0], S[k][1]);
                        var x2 = new[] { x[0] + 0.5 * h * k1[0], x[1] + 0.5 * h * k1[1] };
                        var k2 = Rhs(x2, ur[j], S[k][0], S[k][1]);
                        var x3 = new[] { x[0] + 0.5 * h * k2[0], x[1] + 0.5 * h * k2[1] };
                        var k3 = Rhs(x3, ur[j], S[k][0], S[k][1]);
                        var x4 = new[] { x[0] + h * k3[0], x[1] + h * k3[1] };
                        var k4 = Rhs(x4, ur[j], S[k][0], S[k][1]);
                        x = new[] { x[0] + h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                                    x[1] + h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) };
                    }
                    f.WriteLine(string.Format(CI, "{0:.12e},{1:.12e},{2:.12e}", (j + 1) * TS, x[0], x[1]));
                }
            }
        }
        // MC-512 (same Halton block as Python/Julia: 1-based indices 33..544)
        var mc2 = Halton(MC + K, K, 2);
        var mc3 = Halton(MC + K, K, 3);
        var Smc = new double[MC][];
        for (int i = 0; i < MC; i++)
            Smc[i] = new[] { 0.35 + 0.15 * mc2[i], 2.8 + 0.4 * mc3[i] };
        var (mcs, _) = EnsembleScore(ur, Smc, prob.X0);
        Console.WriteLine(string.Format(CI, "MC-512: J_worst {0:F6} T_peak {1:F4} viol {2}", mcs[0], mcs[2], (int)mcs[3]));
        double zsum = 0; foreach (var v in ur) zsum += v;
        WriteSummary(Path.Combine(resdir, "summary_scenarios_csharp_h2.json"), f =>
        {
            f.WriteLine("{");
            f.WriteLine("  \"section\": \"sec7_1_scenarios layer A (robust open-loop design)\",");
            f.WriteLine("  \"platform\": \"csharp\",");
            f.WriteLine("  \"solver\": \"own SQP (BFGS + l1 merit + GI dual active set), two-start\",");
            f.WriteLine(string.Format(CI, "  \"M\": {0}, \"Ts\": {1}, \"K\": {2},", M, TS, K));
            f.WriteLine(string.Format(CI, "  \"J_worst\": {0:F12}, \"J_mean\": {1:F12}, \"T_peak\": {2:F12}, \"violations\": {3},",
                scores[0], scores[1], scores[2], (int)scores[3]));
            f.WriteLine(string.Format(CI, "  \"mc512\": {{\"J_worst\": {0:F12}, \"T_peak\": {1:F12}, \"violations\": {2}}},",
                mcs[0], mcs[2], (int)mcs[3]));
            f.WriteLine(string.Format(CI, "  \"checksum_robust\": \"{0:F12}\",", zsum));
            f.WriteLine(string.Format(CI, "  \"z_sum\": \"{0:F12}\",", zsum));
            f.WriteLine(string.Format(CI, "  \"wall_s\": {0:.1f}", sw.Elapsed.TotalSeconds));
            f.WriteLine("}");
        });
        Console.WriteLine("J=" + CostOf(ur, prob.X0, M, S[0][0], S[0][1]).ToString("F6", CI) +
                          " z_sum=" + zsum.ToString("F12", CI));
    }

    // ---------------- Layer B: scenario MPC closed loop ----------------
    static void LayerB(string resdir)
    {
        Directory.CreateDirectory(resdir);
        var S = Scenarios();
        var S8 = new double[KS][];
        for (int i = 0; i < KS; i++) S8[i] = S[i];
        var nominal = new[] { 3.0 / 7.0, 3.0 };
        var plants = new Dictionary<string, double[]>
        {
            ["nominal"] = nominal, ["hot"] = new[] { 0.50, 3.20 }, ["cold"] = new[] { 0.35, 2.80 }
        };
        var steps = 100;
        foreach (var kv in plants)
        {
            foreach (var ctrl in new[] { "nmpc", "smpc" })
            {
                var scen = ctrl == "nmpc" ? new[] { nominal } : S8;
                var prob = new EpiProb { Np = N, Ns = scen.Length, Scen = scen, X0 = new[] { 0.9, 1.0 } };
                var x = new[] { 0.9, 1.0 };
                var uW = new double[N];
                double J = 0, tpeak = 0, solveT = 0; int viol = 0;
                var xs = new double[steps + 1][]; for (int i = 0; i <= steps; i++) xs[i] = new double[2];
                var us = new double[steps];
                xs[0][0] = x[0]; xs[0][1] = x[1];
                for (int k = 0; k < steps; k++)
                {
                    prob.X0 = new[] { x[0], x[1] };
                    var t0 = Stopwatch.StartNew();
                    double[] best = null; double bestT = double.PositiveInfinity;
                    foreach (var z0 in new double[][] { Ones(prob.Nvars, 0.0), Ones(prob.Nvars, USAT) })
                    {
                        var zz = (double[])z0.Clone();
                        for (int i = 0; i < N; i++) zz[i] = uW[i];
                        var z = SqpSolve(prob, zz, out var it, out var ok);
                        if (z[N] < bestT) { bestT = z[N]; best = z; }
                    }
                    t0.Stop();
                    solveT += t0.Elapsed.TotalSeconds;
                    var u1 = best[0];
                    J += TS * ((x[0] - XBC) * (x[0] - XBC) + (x[1] - XBT) * (x[1] - XBT) + 0.05 * u1 * u1);
                    for (int i = 0; i < N - 1; i++) uW[i] = best[i + 1];
                    uW[N - 1] = best[N - 1];
                    // plant step (the evaluation plant)
                    double h = TS / NSUB;
                    for (int s2 = 0; s2 < NSUB; s2++)
                    {
                        var k1 = Rhs(x, u1, kv.Value[0], kv.Value[1]);
                        var x2 = new[] { x[0] + 0.5 * h * k1[0], x[1] + 0.5 * h * k1[1] };
                        var k2 = Rhs(x2, u1, kv.Value[0], kv.Value[1]);
                        var x3 = new[] { x[0] + 0.5 * h * k2[0], x[1] + 0.5 * h * k2[1] };
                        var k3 = Rhs(x3, u1, kv.Value[0], kv.Value[1]);
                        var x4 = new[] { x[0] + h * k3[0], x[1] + h * k3[1] };
                        var k4 = Rhs(x4, u1, kv.Value[0], kv.Value[1]);
                        x = new[] { x[0] + h / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
                                    x[1] + h / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) };
                    }
                    tpeak = Math.Max(tpeak, x[1]);
                    if (x[1] > TMAX + 1e-9) viol++;
                    xs[k + 1][0] = x[0]; xs[k + 1][1] = x[1];
                    us[k] = u1;
                }
                using (var f = new StreamWriter(Path.Combine(resdir, $"traj_smpc_{kv.Key}_{ctrl}.csv")))
                {
                    f.WriteLine("time,c,T,u");
                    for (int k = 0; k < steps; k++)
                        f.WriteLine(string.Format(CI, "{0:.12e},{1:.12e},{2:.12e},{3:.12e}",
                            k * TS, xs[k][0], xs[k][1], us[k]));
                }
                Console.WriteLine($"{kv.Key} {ctrl}: J={J:F5} Tmax={tpeak:F4} viol={viol} solveT={solveT:F0}s");
            }
        }
    }

    // ---------------- parallel bench (Layer A: 32 individual scenario NLPs) ----------------
    static double OneScenario(double[] scen)
    {
        var prob = new EpiProb { Np = M, Ns = 1, Scen = new[] { scen }, X0 = new[] { 0.9, 1.0 } };
        var z0 = new double[M + 1]; z0[M] = 0.05;
        var z = SqpSolve(prob, z0, out var it, out var ok);
        var u = new double[M]; Array.Copy(z, u, M);
        return CostOf(u, prob.X0, M, scen[0], scen[1]);
    }

    static void Bench(string resdir)
    {
        Directory.CreateDirectory(resdir);
        var S = Scenarios();
        var rows = new List<string> { "workers,median_s,checksum" };
        string reference = null;
        foreach (var workers in new[] { 1, 2, 4, 8, 12, 16, 20, 24 })
        {
            var times = new List<double>();
            string chk = null;
            for (int rep = 0; rep < 3; rep++)
            {
                var t0 = Stopwatch.StartNew();
                double sum;
                if (workers == 1)
                {
                    sum = 0;
                    for (int k = 0; k < K; k++) sum += OneScenario(S[k]);
                }
                else
                {
                    var tasks = new List<System.Threading.Tasks.Task<double>>();
                    for (int chunk = 0; chunk < workers; chunk++)
                    {
                        int from = chunk * K / workers, to = (chunk + 1) * K / workers;
                        tasks.Add(System.Threading.Tasks.Task.Run(() =>
                        {
                            double acc = 0;
                            for (int k = from; k < to; k++) acc += OneScenario(S[k]);
                            return acc;
                        }));
                    }
                    System.Threading.Tasks.Task.WaitAll(tasks.ToArray());
                    sum = 0; foreach (var t in tasks) sum += t.Result;
                }
                times.Add(t0.Elapsed.TotalSeconds);
                chk = string.Format(CI, "{0:F10}", sum);
            }
            if (reference == null) reference = chk;
            if (chk != reference) throw new Exception("checksum changed with worker count");
            times.Sort();
            rows.Add(string.Format(CI, "{0},{1:F3},{2}", workers, times[1], chk));
            Console.WriteLine(string.Format(CI, "  workers={0}: median {1:F2} s checksum {2}", workers, times[1], chk));
        }
        File.WriteAllLines(Path.Combine(resdir, "speedup_71_csharp_h2.csv"), rows);
    }

    static double[] Ones(int n, double v) { var a = new double[n]; for (int i = 0; i < n; i++) a[i] = v; return a; }

    static void Main(string[] args)
    {
        var here = Directory.GetParent(AppContext.BaseDirectory).Parent.Parent.Parent.FullName;
        string resdir = Path.GetFullPath(Path.Combine(here, "..", "results"));
        string mode = args.Length > 0 ? args[0] : "layerA";
        if (mode == "layerA") LayerA(resdir);
        else if (mode == "layerB") LayerB(resdir);
        else if (mode == "bench") Bench(resdir);
        else Console.WriteLine("unknown mode " + mode);
    }
}
