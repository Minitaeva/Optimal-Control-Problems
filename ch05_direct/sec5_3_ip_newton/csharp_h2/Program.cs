// Section 5.3: the IP-Newton engine itself — validation, sparsity, parallelism.
// The engine (primal-dual interior-point Newton with L-BFGS Hessian, KKT-residual
// line search, feasibility restoration, own LDL^T) is a line-for-line copy from
// sec5_1_cartpole/csharp/Program.cs (sections are self-contained). Demos here:
//   1. tiny QP with known analytic solution: min x0^2+x1^2 s.t. x0+x1=2, x0>=0.5,
//      solution x=(1,1), lambda=-2, nu=0 (convention L = f + lam'gE - nu'(gI-s)).
//   2. sparsity experiment: dense vs banded LDL^T on the condensed KKT of the
//      trapezoid transcription at N in {20,40,80,160}. The (1,1) block with the
//      engine's L-BFGS Hessian is DENSE (the two-loop operator has no banded
//      structure — L-BFGS densifies the KKT), while B^T D B is diagonal (simple
//      control bounds) and the defect Jacobian A is banded after the standard
//      interleaved reordering (x_k, u_k, lambda_k per segment). The banded
//      experiment therefore uses W = delta_w*I (diagonal Hessian approximation,
//      documented): dense-LDLT-with-dense-W vs banded-LDLT-with-diagonal-W is
//      exactly the production-solver argument for exact banded Hessians.
//   3. parallel assembly of the constraint Jacobian (rows = independent segments)
//      + parallel evaluation of defect residuals, workers 1/2/4/8/12/16/20/24
//      (Parallel.For); checksum = Frobenius norm of the assembled Jacobian
//      asserted identical across worker counts.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
// worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

class Program
{
    const double M = 1.0, MPOLE = 0.1, L = 0.5, G = 9.81, USAT = 10.0;
    static double[] X0 = { 0.0, 0.0, Math.PI, 0.0 };
    static double[] XF = { 0.0, 0.0, 0.0, 0.0 };
    static double TF = 4.0;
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

    // ---------------- plant ----------------
    static double[] Rhs(double[] x, double u)
    {
        double s = Math.Sin(x[2]), c = Math.Cos(x[2]);
        double den = M + MPOLE * s * s;
        double ddx = (u + MPOLE * L * x[3] * x[3] * s - MPOLE * G * s * c) / den;
        double ddphi = (-c * (u + MPOLE * L * x[3] * x[3] * s) + (M + MPOLE) * G * s) / (L * den);
        return new double[] { x[1], ddx, x[3], ddphi };
    }
    static void RhsJac(double[] x, double u, double[,] Jx, double[] Ju)
    {
        double s = Math.Sin(x[2]), c = Math.Cos(x[2]);
        double dphi = x[3];
        double den = M + MPOLE * s * s, dden = 2.0 * MPOLE * s * c;
        double A1 = u + MPOLE * L * dphi * dphi * s - MPOLE * G * s * c;
        double dA1phi = MPOLE * L * dphi * dphi * c - MPOLE * G * (c * c - s * s);
        double dA1dd = 2.0 * MPOLE * L * dphi * s;
        double A2 = -c * (u + MPOLE * L * dphi * dphi * s) + (M + MPOLE) * G * s;
        double dA2phi = s * (u + MPOLE * L * dphi * dphi * s) - c * (MPOLE * L * dphi * dphi * c) + (M + MPOLE) * G * c;
        double dA2dd = -c * 2.0 * MPOLE * L * dphi * s;
        Array.Clear(Jx, 0, Jx.Length); Array.Clear(Ju, 0, Ju.Length);
        Jx[0, 1] = 1.0;
        Jx[1, 2] = (dA1phi * den - A1 * dden) / (den * den);
        Jx[1, 3] = dA1dd / den;
        Ju[1] = 1.0 / den;
        Jx[2, 3] = 1.0;
        Jx[3, 2] = (dA2phi * den - A2 * dden) / (L * den * den);
        Jx[3, 3] = dA2dd / (L * den);
        Ju[3] = -c / (L * den);
    }
    static double[] Rk4(double[] x, double u, double dt, int nsub = 1)
    {
        double h = dt / nsub;
        for (int s2 = 0; s2 < nsub; s2++)
        {
            var k1 = Rhs(x, u);
            var x2 = new double[4]; for (int i = 0; i < 4; i++) x2[i] = x[i] + 0.5 * h * k1[i];
            var k2 = Rhs(x2, u);
            var x3 = new double[4]; for (int i = 0; i < 4; i++) x3[i] = x[i] + 0.5 * h * k2[i];
            var k3 = Rhs(x3, u);
            var x4 = new double[4]; for (int i = 0; i < 4; i++) x4[i] = x[i] + h * k3[i];
            var k4 = Rhs(x4, u);
            for (int i = 0; i < 4; i++) x[i] += h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
        }
        return x;
    }
    static void PumpingGuess(int N, double[,] xs, double[] us, int nper = 8)
    {
        for (int k = 0; k < N; k++)
        {
            double tmid = (k + 0.5) * TF / N;
            us[k] = USAT * (Math.Sin(2 * Math.PI * tmid / 0.8) > 0 ? 1.0 : -1.0);
        }
        var x = (double[])X0.Clone();
        double h = TF / N / nper;
        for (int k = 0; k < N; k++)
        {
            for (int i = 0; i < 4; i++) xs[k, i] = x[i];
            for (int r = 0; r < nper; r++) x = Rk4(x, us[k], h);
        }
        for (int i = 0; i < 4; i++) xs[N, i] = x[i];
    }

    // ---------------- transcription (trapezoid, fixed tf) ----------------
    sealed class Prob
    {
        public int n, mE, mI, N;
        public string Kind;
        public Func<double[], double> FVal;
        public Func<double[], double[]> FGrad;
        public Func<double[], double[]> GE;
        public Func<double[], double[,]> GEJac;
        public Func<double[], double[]> GI;
        public Func<double[], double[,]> GIJac;
        public Func<double[]> Z0;
    }

    static double[,] Eye(int n)
    {
        var E = new double[n, n];
        for (int i = 0; i < n; i++) E[i, i] = 1.0;
        return E;
    }

    static Prob BuildTrapezoid(int N)
    {
        int nx1 = N + 1, n = 4 * nx1 + N, mE = 4 * N + 8, mI = 2 * N;
        double dt = TF / N;
        var P = new Prob { n = n, mE = mE, mI = mI, N = N, Kind = "trapezoid" };
        P.FVal = z => { double q = 0; for (int k = 0; k < N; k++) q += z[4 * nx1 + k] * z[4 * nx1 + k]; return dt * q; };
        P.FGrad = z =>
        {
            var g = new double[n];
            for (int k = 0; k < N; k++) g[4 * nx1 + k] = 2.0 * dt * z[4 * nx1 + k];
            return g;
        };
        P.GE = z =>
        {
            var outv = new double[mE];
            var xk = new double[4]; var xk1 = new double[4];
            for (int k = 0; k < N; k++)
            {
                for (int i = 0; i < 4; i++) { xk[i] = z[4 * k + i]; xk1[i] = z[4 * (k + 1) + i]; }
                var fk = Rhs(xk, z[4 * nx1 + k]);
                var fk1 = Rhs(xk1, z[4 * nx1 + k]);
                for (int i = 0; i < 4; i++) outv[4 * k + i] = xk1[i] - xk[i] - 0.5 * dt * (fk[i] + fk1[i]);
            }
            for (int i = 0; i < 4; i++) { outv[4 * N + i] = z[i] - X0[i]; outv[4 * N + 4 + i] = z[4 * N + i] - XF[i]; }
            return outv;
        };
        P.GEJac = z =>
        {
            var J = new double[mE, n];
            var xk = new double[4]; var xk1 = new double[4];
            var Jxk = new double[4, 4]; var Jxk1 = new double[4, 4];
            var Juk = new double[4]; var Juk1 = new double[4];
            for (int k = 0; k < N; k++)
            {
                for (int i = 0; i < 4; i++) { xk[i] = z[4 * k + i]; xk1[i] = z[4 * (k + 1) + i]; }
                RhsJac(xk, z[4 * nx1 + k], Jxk, Juk);
                RhsJac(xk1, z[4 * nx1 + k], Jxk1, Juk1);
                int r = 4 * k;
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        J[r + i, 4 * k + j] = (i == j ? -1.0 : 0.0) - 0.5 * dt * Jxk[i, j];
                        J[r + i, 4 * (k + 1) + j] = (i == j ? 1.0 : 0.0) - 0.5 * dt * Jxk1[i, j];
                    }
                for (int i = 0; i < 4; i++) J[r + i, 4 * nx1 + k] = -0.5 * dt * (Juk[i] + Juk1[i]);
            }
            var I4 = Eye(4);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    J[4 * N + i, j] = I4[i, j];
                    J[4 * N + 4 + i, 4 * nx1 - 4 + j] = I4[i, j];
                }
            return J;
        };
        P.GI = z =>
        {
            var v = new double[mI];
            for (int k = 0; k < N; k++) { v[k] = USAT - z[4 * nx1 + k]; v[N + k] = z[4 * nx1 + k] + USAT; }
            return v;
        };
        P.GIJac = z =>
        {
            var J = new double[mI, n];
            for (int k = 0; k < N; k++) { J[k, 4 * nx1 + k] = -1.0; J[N + k, 4 * nx1 + k] = 1.0; }
            return J;
        };
        P.Z0 = () =>
        {
            var z = new double[n];
            var xs = new double[N + 1, 4]; var us = new double[N];
            PumpingGuess(N, xs, us);
            for (int k = 0; k <= N; k++) for (int i = 0; i < 4; i++) z[4 * k + i] = xs[k, i];
            for (int k = 0; k < N; k++) z[4 * nx1 + k] = us[k];
            return z;
        };
        return P;
    }

    // ---------------- demo 1: tiny QP with known analytic solution ----------------
    static (bool ok, double zSum) TinyQpDemo()
    {
        int n = 2, mE = 1, mI = 1;
        Func<double[], double> fVal = z => z[0] * z[0] + z[1] * z[1];
        Func<double[], double[]> fGrad = z => new[] { 2.0 * z[0], 2.0 * z[1] };
        Func<double[], double[]> gE = z => new[] { z[0] + z[1] - 2.0 };
        Func<double[], double[,]> gEJac = z => { var J = new double[1, 2]; J[0, 0] = 1.0; J[0, 1] = 1.0; return J; };
        Func<double[], double[]> gI = z => new[] { z[0] - 0.5 };
        Func<double[], double[,]> gIJac = z => { var J = new double[1, 2]; J[0, 0] = 1.0; J[0, 1] = 0.0; return J; };
        var lam = new double[mE]; var nu = new double[mI];
        var z = IpmSolve(n, mE, mI, fVal, fGrad, gE, gEJac, gI, gIJac, new double[2], out var info,
            false, null, lam, nu);
        double J = fVal(z);
        double err = Math.Max(Math.Abs(z[0] - 1.0), Math.Abs(z[1] - 1.0));
        bool ok = info.Ok && err < 1e-6;
        Console.WriteLine(FormattableString.Invariant($"tiny QP: J={J:F12} x=({z[0]:F12},{z[1]:F12}) lam={lam[0]:F12} nu={nu[0]:E12} iters={info.Iters} z_sum={info.ZSum:F12}"));
        Console.WriteLine(FormattableString.Invariant($"tiny QP check |x-(1,1)|={err:E2} (analytic x=(1,1), lam=-2, nu=0) -> {(ok ? "PASS" : "FAIL")}"));
        return (ok, info.ZSum);
    }

    // ---------------- demo 2: dense vs banded LDL^T on the condensed KKT ----------------
    static int HalfBandwidth(double[,] Mx)
    {
        int p = 0, rows = Mx.GetLength(0), cols = Mx.GetLength(1);
        for (int j = 0; j < cols; j++)
            for (int i = 0; i < rows; i++)
                if (Math.Abs(Mx[i, j]) > 1e-13) p = Math.Max(p, Math.Abs(i - j));
        return p;
    }

    static double[,] DenseLbfgsW(Prob P, double[] z, int mHist = 20)
    {
        // A genuine (dense) L-BFGS Hessian approximation W = H^{-1} with a full
        // m=20-pair history: deterministic dense probe directions s_i, curvature-
        // consistent y_i = A^T(A s_i) + s_i (s_i^T y_i > 0 by construction).
        int n = P.n;
        var A = P.GEJac(z);
        var S = new List<double[]>(); var Y = new List<double[]>();
        for (int i = 0; i < mHist; i++)
        {
            var s = new double[n];
            for (int j = 0; j < n; j++) s[j] = Math.Sin(Math.PI * (i + 1) * (j + 1) / (mHist + 1));
            double ns = Norm(s);
            for (int j = 0; j < n; j++) s[j] /= ns;
            var As = MatVec(A, s);
            var y = new double[n];
            for (int j = 0; j < n; j++)
            {
                double v = 0;
                for (int i2 = 0; i2 < A.GetLength(0); i2++) v += A[i2, j] * As[i2];
                y[j] = v + s[j];
            }
            S.Add(s); Y.Add(y);
        }
        double gamma = Dot(S[mHist - 1], Y[mHist - 1]) / Math.Max(Dot(Y[mHist - 1], Y[mHist - 1]), 1e-300);
        var H = new double[n, n];
        var e = new double[n];
        for (int i = 0; i < n; i++)
        {
            e[i] = 1.0;
            var hi = LbfgsHApply(S, Y, gamma, e);
            for (int j = 0; j < n; j++) H[j, i] = hi[j];
            e[i] = 0.0;
        }
        var W = GaussJordanInverse(H);
        for (int i = 0; i < n; i++) W[i, i] += 1e-10;
        return W;
    }

    static double[,] AssembleKkt(int n, int mE, double[,] W, double[,] A, double[,] BtDB, double delta)
    {
        // Condensed KKT of the engine: [[W + B^T D B + delta*I, A^T], [A, -delta*I]]
        var K = new double[n + mE, n + mE];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                K[i, j] = W[i, j] + BtDB[i, j] + (i == j ? delta : 0.0);
        for (int i = 0; i < mE; i++)
            for (int j = 0; j < n; j++)
            {
                K[j, n + i] = A[i, j];
                K[n + i, j] = A[i, j];
            }
        for (int i = 0; i < mE; i++) K[n + i, n + i] = -delta;
        return K;
    }

    static int[] BuildPerm(int N)
    {
        // Bandwidth-preserving interleaved ordering (new index -> old index):
        // cell k = [x_k, u_k, lambda_defect_k]; cell 0 also carries the x(0)
        // boundary multipliers, the final cell = [x_N, x(tf) boundary multipliers].
        int n = 5 * N + 4, mE = 4 * N + 8;
        var perm = new List<int>();
        for (int i = 0; i < 4; i++) perm.Add(i);                    // x_0
        perm.Add(4 * (N + 1));                                      // u_0
        for (int i = 0; i < 4; i++) perm.Add(n + i);                // lambda_defect_0
        for (int i = 0; i < 4; i++) perm.Add(n + 4 * N + i);        // lambda_boundary_x0
        for (int k = 1; k < N; k++)
        {
            for (int i = 0; i < 4; i++) perm.Add(4 * k + i);        // x_k
            perm.Add(4 * (N + 1) + k);                              // u_k
            for (int i = 0; i < 4; i++) perm.Add(n + 4 * k + i);    // lambda_defect_k
        }
        for (int i = 0; i < 4; i++) perm.Add(4 * N + i);            // x_N
        for (int i = 0; i < 4; i++) perm.Add(n + 4 * N + 4 + i);    // lambda_boundary_xN
        return perm.ToArray();
    }

    static double[] BandedLdlSolve(double[,] Bnd0, double[] rhs, ref double delta)
    {
        // Own banded LDL^T without pivoting (valid: the KKT is quasi-definite, so
        // the unpivoted factorization is stable under any symmetric permutation).
        // Bnd0[j, r] = A[j+r, j] (column band storage), r = 0..p; O(n p^2) work.
        int n = Bnd0.GetLength(0), p = Bnd0.GetLength(1) - 1;
        double dlt = delta;
        for (int attempt = 0; attempt < 10; attempt++)
        {
            var Bnd = (double[,])Bnd0.Clone();
            var d = new double[n];
            bool ok = true;
            for (int j = 0; j < n; j++)
            {
                double dj = Bnd[j, 0];
                if (!double.IsFinite(dj) || Math.Abs(dj) < 1e-300) { ok = false; break; }
                d[j] = dj;
                int imax = Math.Min(p, n - 1 - j);
                var tmp = new double[imax + 1];
                for (int il = 1; il <= imax; il++) tmp[il] = Bnd[j, il] / dj;
                for (int il = 1; il <= imax; il++)
                    for (int jl = 1; jl <= il; jl++)
                        Bnd[j + jl, il - jl] -= dj * tmp[il] * tmp[jl]; // entry A[j+il, j+jl]
                for (int il = 1; il <= imax; il++) Bnd[j, il] = tmp[il];
            }
            if (ok)
            {
                bool fin = true;
                foreach (double v in d) if (!double.IsFinite(v) || Math.Abs(v) < 1e-300) { fin = false; break; }
                if (fin)
                {
                    var y = new double[n];
                    for (int i = 0; i < n; i++)
                    {
                        double acc = rhs[i];
                        for (int k = Math.Max(0, i - p); k < i; k++) acc -= Bnd[k, i - k] * y[k];
                        y[i] = acc;
                    }
                    var x = new double[n];
                    for (int i = 0; i < n; i++) x[i] = y[i] / d[i];
                    for (int i = n - 1; i >= 0; i--)
                    {
                        double acc = x[i];
                        for (int k = i + 1; k <= Math.Min(n - 1, i + p); k++) acc -= Bnd[i, k - i] * x[k];
                        x[i] = acc;
                    }
                    foreach (double v in x) if (!double.IsFinite(v)) { fin = false; break; }
                    if (fin) { delta = dlt; return x; }
                }
            }
            dlt *= 100.0;
        }
        throw new Exception("banded_ldl_solve failed");
    }

    static double Median3(double[] ts) { Array.Sort(ts); return ts[1]; }

    static void SparsityExperiment(string results)
    {
        Console.WriteLine("sparsity experiment: dense vs banded LDL^T on the condensed KKT " +
            "(trapezoid transcription; dense side = L-BFGS dense W, banded side = " +
            "diagonal W = delta_w*I, documented)");
        double delta = 1e-8;
        var rows = new List<(int N, double td, double tb, double ratio)>();
        foreach (int N in new[] { 20, 40, 80, 160 })
        {
            var P = BuildTrapezoid(N);
            var z = P.Z0();
            var A = P.GEJac(z);
            var B = P.GIJac(z);
            int n = P.n, mE = P.mE, mI = P.mI;
            var BtDB = new double[n, n];
            for (int k = 0; k < mI; k++)
            {
                for (int i = 0; i < n; i++)
                {
                    double bik = B[k, i];
                    if (bik == 0) continue;
                    for (int j = 0; j < n; j++) BtDB[i, j] += bik * B[k, j]; // D = 1
                }
            }
            int pA = HalfBandwidth(A), pB = HalfBandwidth(BtDB);
            var Wd = DenseLbfgsW(P, z);
            var Kd = AssembleKkt(n, mE, Wd, A, BtDB, delta);
            var Ki = AssembleKkt(n, mE, Eye(n), A, BtDB, delta); // W = delta_w*I
            var xRef = new double[n + mE];
            for (int i = 0; i < n + mE; i++) xRef[i] = Math.Sin(0.7 * (i + 1));
            var rhsD = MatVec(Kd, xRef);
            var rhsI = MatVec(Ki, xRef);
            var perm = BuildPerm(N);
            var Kp = new double[n + mE, n + mE];
            for (int a = 0; a < n + mE; a++)
                for (int b = 0; b < n + mE; b++)
                    Kp[a, b] = Ki[perm[a], perm[b]];
            int pb = HalfBandwidth(Kp);
            var Bnd = new double[n + mE, pb + 1];
            for (int j = 0; j < n + mE; j++)
            {
                int imax = Math.Min(pb, n + mE - 1 - j);
                for (int il = 0; il <= imax; il++) Bnd[j, il] = Kp[j + il, j];
            }
            // correctness of the banded factorization (contention-independent)
            double dlt = delta;
            var xd = LdlSolve(Ki, rhsI, ref dlt);
            dlt = delta;
            var xb = BandedLdlSolve(Bnd, RhsPerm(rhsI, perm), ref dlt);
            var invp = new int[n + mE];
            for (int a = 0; a < n + mE; a++) invp[perm[a]] = a;
            double dmax = 0;
            for (int i = 0; i < n + mE; i++) dmax = Math.Max(dmax, Math.Abs(xd[i] - xb[invp[i]]));
            if (dmax >= 1e-6) throw new Exception($"banded LDL^T disagrees with dense LDL^T at N={N}");
            // timings: warmup + 3 reps, median
            dlt = delta; LdlSolve(Kd, rhsD, ref dlt);
            dlt = delta; BandedLdlSolve(Bnd, RhsPerm(rhsI, perm), ref dlt);
            dlt = delta; LdlSolve(Ki, rhsI, ref dlt);
            var tsD = new double[3]; var tsI = new double[3]; var tsB = new double[3];
            for (int r = 0; r < 3; r++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                dlt = delta; LdlSolve(Kd, rhsD, ref dlt);
                sw.Stop(); tsD[r] = sw.Elapsed.TotalSeconds;
            }
            for (int r = 0; r < 3; r++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                dlt = delta; LdlSolve(Ki, rhsI, ref dlt);
                sw.Stop(); tsI[r] = sw.Elapsed.TotalSeconds;
            }
            for (int r = 0; r < 3; r++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                dlt = delta; BandedLdlSolve(Bnd, RhsPerm(rhsI, perm), ref dlt);
                sw.Stop(); tsB[r] = sw.Elapsed.TotalSeconds;
            }
            double td = Median3(tsD), ti = Median3(tsI), tb = Median3(tsB);
            Console.WriteLine(FormattableString.Invariant(
                $"  N={N,3}: dim={n + mE,5} hbw(A)={pA,5} hbw(BtDB)={pB,2} hbw(KKT interleaved)={pb,2} | dense(L-BFGS W)={td:F4}s dense(diag W)={ti:F4}s banded(diag W)={tb:F6}s ratio={td / tb,9:F1} | banded-vs-dense max diff={dmax:E2}"));
            rows.Add((N, td, tb, td / tb));
        }
        string path = Path.Combine(results, "speedup_53_dense_vs_banded_csharp_h2.csv");
        using (var w = new StreamWriter(path))
        {
            w.WriteLine("N,seconds_dense,seconds_banded,ratio");
            foreach (var r in rows)
                w.WriteLine(FormattableString.Invariant($"{r.N},{r.td:F6},{r.tb:F6},{r.ratio:F3}"));
        }
        Console.WriteLine("written " + path);
    }

    static double[] RhsPerm(double[] rhsI, int[] perm)
    {
        var rp = new double[perm.Length];
        for (int a = 0; a < perm.Length; a++) rp[a] = rhsI[perm[a]];
        return rp;
    }

    // ---------------- demo 3: parallel assembly of the constraint Jacobian ----------------
    struct AsmResult { public double[,] Jf; public double[] Res; }

    static (int lo, int hi)[] SplitRanges(int Nseg, int w)
    {
        var edges = new int[w + 1];
        for (int i = 0; i <= w; i++) edges[i] = i * Nseg / w;
        var list = new List<(int, int)>();
        for (int i = 0; i < w; i++) if (edges[i] < edges[i + 1]) list.Add((edges[i], edges[i + 1]));
        return list.ToArray();
    }

    static AsmResult Assemble(Prob P, double[] z, int w)
    {
        // Timed unit: assembly of the trapezoid constraint Jacobian (defect rows are
        // independent per segment) + evaluation of the defect residuals; workers
        // 1/2/4/8/12/16/20/24 via Parallel.For (plain loop for w = 1).
        int N = P.N, nx1 = N + 1, n = P.n, mE = P.mE;
        double dt = TF / N;
        var Jf = new double[mE, n];
        var res = new double[mE];
        void Seg(int k)
        {
            // per-call scratch (no shared state: segments run in parallel)
            var xk = new double[4]; var xk1 = new double[4];
            var Jxk = new double[4, 4]; var Jxk1 = new double[4, 4];
            var Juk = new double[4]; var Juk1 = new double[4];
            for (int i = 0; i < 4; i++) { xk[i] = z[4 * k + i]; xk1[i] = z[4 * (k + 1) + i]; }
            double u = z[4 * nx1 + k];
            var fk = Rhs(xk, u);
            var fk1 = Rhs(xk1, u);
            for (int i = 0; i < 4; i++)
                res[4 * k + i] = xk1[i] - xk[i] - 0.5 * dt * (fk[i] + fk1[i]);
            RhsJac(xk, u, Jxk, Juk);
            RhsJac(xk1, u, Jxk1, Juk1);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    Jf[4 * k + i, 4 * k + j] = (i == j ? -1.0 : 0.0) - 0.5 * dt * Jxk[i, j];
                    Jf[4 * k + i, 4 * (k + 1) + j] = (i == j ? 1.0 : 0.0) - 0.5 * dt * Jxk1[i, j];
                }
            for (int i = 0; i < 4; i++) Jf[4 * k + i, 4 * nx1 + k] = -0.5 * dt * (Juk[i] + Juk1[i]);
        }
        if (w == 1)
        {
            for (int k = 0; k < N; k++) Seg(k);
        }
        else
        {
            var opt = new ParallelOptions { MaxDegreeOfParallelism = w };
            Parallel.For(0, N, opt, Seg);
        }
        var I4 = Eye(4);
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
            {
                Jf[4 * N + i, j] = I4[i, j];
                Jf[4 * N + 4 + i, 4 * nx1 - 4 + j] = I4[i, j];
            }
        for (int i = 0; i < 4; i++) { res[4 * N + i] = z[i] - X0[i]; res[4 * N + 4 + i] = z[4 * N + i] - XF[i]; }
        return new AsmResult { Jf = Jf, Res = res };
    }

    static double Frobenius(double[,] M)
    {
        double s = 0;
        foreach (double v in M) s += v * v;
        return Math.Sqrt(s);
    }

    static void ParallelExperiment(string results, int N = 160)
    {
        var P = BuildTrapezoid(N);
        var z = P.Z0();
        var r0 = Assemble(P, z, 1);
        var Jref = P.GEJac(z);
        for (int i = 0; i < P.mE; i++)
        {
            for (int j = 0; j < P.n; j++)
                if (r0.Jf[i, j] != Jref[i, j]) throw new Exception("parallel assembly != serial builder");
            if (r0.Res[i] != P.GE(z)[i]) throw new Exception("parallel residual != serial builder");
        }
        double chk = Frobenius(r0.Jf);
        Console.WriteLine(FormattableString.Invariant($"parallel assembly N={N}: Frobenius norm of the Jacobian = {chk:E12}"));
        double baseline = double.NaN;
        var rows = new List<(int w, double med, double sp, double s1, double s2, double s3)>();
        foreach (int w in new[] { 1, 2, 4, 8, 12, 16, 20, 24 })
        {
            Assemble(P, z, w); // warmup
            var ts = new double[3];
            for (int r = 0; r < 3; r++)
            {
                var sw = System.Diagnostics.Stopwatch.StartNew();
                var rr = Assemble(P, z, w);
                sw.Stop(); ts[r] = sw.Elapsed.TotalSeconds;
                if (Frobenius(rr.Jf) != chk) throw new Exception("checksum mismatch");
            }
            double med = Median3((double[])ts.Clone());
            if (w == 1) baseline = med;
            rows.Add((w, med, baseline / med, ts[0], ts[1], ts[2]));
            Console.WriteLine(FormattableString.Invariant($"  workers={w}: median={med:F6}s speedup={baseline / med:F3} samples=[{ts[0]:F6}, {ts[1]:F6}, {ts[2]:F6}]"));
        }
        string path = Path.Combine(results, "speedup_53_csharp_h2.csv");
        using (var wr = new StreamWriter(path))
        {
            wr.WriteLine("workers,median_seconds,speedup,sample1,sample2,sample3");
            foreach (var r in rows)
                wr.WriteLine(FormattableString.Invariant($"{r.w},{r.med:F6},{r.sp:F3},{r.s1:F6},{r.s2:F6},{r.s3:F6}"));
        }
        Console.WriteLine("written " + path);
    }

    // ---------------- driver ----------------
    static void Main(string[] args)
    {
        string here = Directory.GetParent(Directory.GetCurrentDirectory()).FullName;
        string results = Path.GetFullPath(Path.Combine(here, "results"));
        Directory.CreateDirectory(results);

        var (ok, zSum) = TinyQpDemo();
        SparsityExperiment(results);
        ParallelExperiment(results);
        Console.WriteLine(FormattableString.Invariant($"tiny QP: {(ok ? "PASS" : "FAIL")}; z_sum={zSum:F12}"));
    }
}
