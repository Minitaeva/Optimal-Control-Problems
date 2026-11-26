// Cart-pendulum swing-up by direct collocation, solved by the book's own
// primal-dual interior-point Newton engine (ch5). Line-for-line port of
// python/cartpole_swingup.cs (same operation order; agreement at solver tolerance).
// Plant identical to ch4 sec4_1; fixed tf = 4 s, min-energy swing-up;
// minimum time estimated by feasibility bisection (trapezoid N=60).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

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

    // ---------------- IPM engine ----------------
    struct IpmInfo { public int Iters; public bool Ok; public double ZSum; }

    static double[] IpmSolve(int n, int mE, int mI,
        Func<double[], double> fVal, Func<double[], double[]> fGrad,
        Func<double[], double[]> gE, Func<double[], double[,]> gEJac,
        Func<double[], double[]> gI, Func<double[], double[,]> gIJac,
        double[] z0, out IpmInfo info, bool verbose = false,
        Func<double[], double[], double[], double[,]> gnH = null)
    {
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

    // ---------------- transcriptions ----------------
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

    static Prob BuildHS(int N)
    {
        int nx1 = N + 1, n = 4 * (2 * N + 1) + (2 * N + 1), mE = 8 * N + 8, mI = 2 * (2 * N + 1);
        double dt = TF / N;
        var P = new Prob { n = n, mE = mE, mI = mI, N = N, Kind = "hs" };
        int xmOff = 4 * nx1, uOff = 8 * N + 4;
        P.FVal = z =>
        {
            double q = 0;
            for (int k = 0; k < N; k++)
                q += z[uOff + 2 * k] * z[uOff + 2 * k] + 4.0 * z[uOff + 2 * k + 1] * z[uOff + 2 * k + 1]
                     + z[uOff + 2 * k + 2] * z[uOff + 2 * k + 2];
            return dt / 6.0 * q;
        };
        P.FGrad = z =>
        {
            var g = new double[n];
            for (int k = 0; k < N; k++)
            {
                g[uOff + 2 * k] += dt / 6.0 * 2.0 * z[uOff + 2 * k];
                g[uOff + 2 * k + 1] += dt / 6.0 * 8.0 * z[uOff + 2 * k + 1];
                g[uOff + 2 * k + 2] += dt / 6.0 * 2.0 * z[uOff + 2 * k + 2];
            }
            return g;
        };
        Func<double[], int, double[]> stateAt = (z, k) =>
        {
            var v = new double[4];
            for (int i = 0; i < 4; i++) v[i] = z[4 * k + i];
            return v;
        };
        Func<double[], int, double[]> midAt = (z, k) =>
        {
            var v = new double[4];
            for (int i = 0; i < 4; i++) v[i] = z[xmOff + 4 * k + i];
            return v;
        };
        P.GE = z =>
        {
            var outv = new double[mE];
            for (int k = 0; k < N; k++)
            {
                var xk = stateAt(z, k); var xk1 = stateAt(z, k + 1); var xm = midAt(z, k);
                var fk = Rhs(xk, z[uOff + 2 * k]);
                var fm = Rhs(xm, z[uOff + 2 * k + 1]);
                var fk1 = Rhs(xk1, z[uOff + 2 * k + 2]);
                for (int i = 0; i < 4; i++)
                {
                    outv[4 * k + i] = xm[i] - 0.5 * (xk[i] + xk1[i]) - dt / 8.0 * (fk[i] - fk1[i]);
                    outv[4 * N + 4 * k + i] = xk1[i] - xk[i] - dt / 6.0 * (fk[i] + 4.0 * fm[i] + fk1[i]);
                }
            }
            for (int i = 0; i < 4; i++) { outv[8 * N + i] = z[i] - X0[i]; outv[8 * N + 4 + i] = z[4 * N + i] - XF[i]; }
            return outv;
        };
        P.GEJac = z =>
        {
            var J = new double[mE, n];
            var Jxk = new double[4, 4]; var Juk = new double[4];
            var Jxk1 = new double[4, 4]; var Juk1 = new double[4];
            var Jxm = new double[4, 4]; var Jum = new double[4];
            for (int k = 0; k < N; k++)
            {
                var xk = stateAt(z, k); var xk1 = stateAt(z, k + 1); var xm = midAt(z, k);
                RhsJac(xk, z[uOff + 2 * k], Jxk, Juk);
                RhsJac(xk1, z[uOff + 2 * k + 2], Jxk1, Juk1);
                RhsJac(xm, z[uOff + 2 * k + 1], Jxm, Jum);
                int r = 4 * k, r2 = 4 * N + 4 * k;
                for (int i = 0; i < 4; i++)
                {
                    for (int j = 0; j < 4; j++)
                    {
                        J[r + i, xmOff + 4 * k + j] = (i == j ? 1.0 : 0.0);
                        J[r + i, 4 * k + j] = (i == j ? -0.5 : 0.0) - dt / 8.0 * Jxk[i, j];
                        J[r + i, 4 * (k + 1) + j] = (i == j ? -0.5 : 0.0) + dt / 8.0 * Jxk1[i, j];
                        J[r2 + i, 4 * k + j] = (i == j ? -1.0 : 0.0) - dt / 6.0 * Jxk[i, j];
                        J[r2 + i, 4 * (k + 1) + j] = (i == j ? 1.0 : 0.0) - dt / 6.0 * Jxk1[i, j];
                        J[r2 + i, xmOff + 4 * k + j] = -dt * 4.0 / 6.0 * Jxm[i, j];
                    }
                    J[r + i, uOff + 2 * k] = -dt / 8.0 * Juk[i];
                    J[r + i, uOff + 2 * k + 2] = dt / 8.0 * Juk1[i];
                    J[r2 + i, uOff + 2 * k] = -dt / 6.0 * Juk[i];
                    J[r2 + i, uOff + 2 * k + 1] = -dt * 4.0 / 6.0 * Jum[i];
                    J[r2 + i, uOff + 2 * k + 2] = -dt / 6.0 * Juk1[i];
                }
            }
            var I4 = Eye(4);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    J[8 * N + i, j] = I4[i, j];
                    J[8 * N + 4 + i, 4 * nx1 - 4 + j] = I4[i, j];
                }
            return J;
        };
        P.GI = z =>
        {
            var v = new double[mI];
            for (int k = 0; k < 2 * N + 1; k++) { v[k] = USAT - z[uOff + k]; v[2 * N + 1 + k] = z[uOff + k] + USAT; }
            return v;
        };
        P.GIJac = z =>
        {
            var J = new double[mI, n];
            for (int k = 0; k < 2 * N + 1; k++) { J[k, uOff + k] = -1.0; J[2 * N + 1 + k, uOff + k] = 1.0; }
            return J;
        };
        P.Z0 = () =>
        {
            var z = new double[n];
            var xs = new double[N + 1, 4]; var usk = new double[N];
            PumpingGuess(N, xs, usk);
            for (int k = 0; k <= N; k++) for (int i = 0; i < 4; i++) z[4 * k + i] = xs[k, i];
            for (int k = 0; k < N; k++)
                for (int i = 0; i < 4; i++)
                    z[xmOff + 4 * k + i] = 0.5 * (xs[k, i] + xs[k + 1, i]);
            for (int k = 0; k < N; k++) { z[uOff + 2 * k] = usk[k]; z[uOff + 2 * k + 1] = usk[k]; }
            z[uOff + 2 * N] = usk[N - 1];
            return z;
        };
        return P;
    }

    static Prob BuildShooting(int nuNodes = 24, int nsub = 240)
    {
        int n = nuNodes, mE = 4, mI = 2 * nuNodes;
        var P = new Prob { n = n, mE = mE, mI = mI, N = nuNodes, Kind = "shooting" };
        Func<double[], double[]> ctrl = us =>
        {
            var uc = new double[nsub];
            for (int k = 0; k < nsub; k++)
            {
                double t = (k + 0.5) * TF / nsub;
                double kn = t / TF * (nuNodes - 1);
                int k0 = Math.Min(Math.Max((int)Math.Floor(kn), 0), nuNodes - 2);
                double w = kn - k0;
                uc[k] = us[k0] * (1 - w) + us[k0 + 1] * w;
            }
            return uc;
        };
        Func<double[], double[]> rollout = us =>
        {
            var x = (double[])X0.Clone();
            var uc = ctrl(us);
            double h = TF / nsub;
            for (int k = 0; k < nsub; k++) x = Rk4(x, uc[k], h);
            return x;
        };
        P.FVal = z => { var uc = ctrl(z); double q = 0; foreach (double v in uc) q += v * v; return TF / nsub * q; };
        P.FGrad = z =>
        {
            var g = new double[n];
            double h = 1e-6;
            for (int j = 0; j < n; j++)
            {
                var zp = (double[])z.Clone(); zp[j] += h;
                var zm = (double[])z.Clone(); zm[j] -= h;
                g[j] = (P.FVal(zp) - P.FVal(zm)) / (2 * h);
            }
            return g;
        };
        P.GE = z => { var xf = rollout(z); var r = new double[4]; for (int i = 0; i < 4; i++) r[i] = xf[i] - XF[i]; return r; };
        P.GEJac = z =>
        {
            var J = new double[mE, n];
            double h = 1e-6;
            for (int j = 0; j < n; j++)
            {
                var zp = (double[])z.Clone(); zp[j] += h;
                var zm = (double[])z.Clone(); zm[j] -= h;
                var xp = rollout(zp); var xm = rollout(zm);
                for (int i = 0; i < 4; i++) J[i, j] = (xp[i] - xm[i]) / (2 * h);
            }
            return J;
        };
        P.GI = z =>
        {
            var v = new double[mI];
            for (int k = 0; k < nuNodes; k++) { v[k] = USAT - z[k]; v[nuNodes + k] = z[k] + USAT; }
            return v;
        };
        P.GIJac = z =>
        {
            var J = new double[mI, n];
            for (int k = 0; k < nuNodes; k++) { J[k, k] = -1.0; J[nuNodes + k, k] = 1.0; }
            return J;
        };
        P.Z0 = () =>
        {
            var xs = new double[25, 4]; var us = new double[24];
            PumpingGuess(24, xs, us);
            return us;
        };
        return P;
    }

    static void SaveTraj(Prob P, double[] z, string path)
    {
        double dt = TF / P.N;
        using var w = new StreamWriter(path);
        w.WriteLine("time,x,dotx,phi,dotphi,u");
        if (P.Kind == "trapezoid")
        {
            int N = P.N, nx1 = N + 1;
            for (int k = 0; k < N; k++)
                w.WriteLine(FormattableString.Invariant($"{(k) * dt:E12},{z[4 * k]:E12},{z[4 * k + 1]:E12},{z[4 * k + 2]:E12},{z[4 * k + 3]:E12},{z[4 * nx1 + k]:E12}"));
            w.WriteLine(FormattableString.Invariant($"{TF:E12},{z[4 * N]:E12},{z[4 * N + 1]:E12},{z[4 * N + 2]:E12},{z[4 * N + 3]:E12},{z[4 * nx1 + N - 1]:E12}"));
        }
        else if (P.Kind == "hs")
        {
            int N = P.N, uOff = 8 * N + 4;
            for (int k = 0; k < N; k++)
                w.WriteLine(FormattableString.Invariant($"{(k) * dt:E12},{z[4 * k]:E12},{z[4 * k + 1]:E12},{z[4 * k + 2]:E12},{z[4 * k + 3]:E12},{z[uOff + 2 * k]:E12}"));
            w.WriteLine(FormattableString.Invariant($"{TF:E12},{z[4 * N]:E12},{z[4 * N + 1]:E12},{z[4 * N + 2]:E12},{z[4 * N + 3]:E12},{z[uOff + 2 * N]:E12}"));
        }
        else
        {
            int nsub = 240, nu = P.N;
            var us = z;
            var x = (double[])X0.Clone();
            double h = TF / nsub;
            w.WriteLine(FormattableString.Invariant($"{0.0:E12},{X0[0]:E12},{X0[1]:E12},{X0[2]:E12},{X0[3]:E12},{0.0:E12}"));
            for (int k = 0; k < nsub; k++)
            {
                double t = (k + 0.5) * TF / nsub;
                double kn = t / TF * (nu - 1);
                int k0 = Math.Min(Math.Max((int)Math.Floor(kn), 0), nu - 2);
                double wgt = kn - k0;
                double u = us[k0] * (1 - wgt) + us[k0 + 1] * wgt;
                x = Rk4(x, u, h);
                w.WriteLine(FormattableString.Invariant($"{(k + 1) * h:E12},{x[0]:E12},{x[1]:E12},{x[2]:E12},{x[3]:E12},{u:E12}"));
            }
        }
    }

    static double Halton(int i, int b)
    {
        double h = 0, f = 1;
        while (i > 0) { f /= b; h += f * (i % b); i /= b; }
        return h;
    }

    // Parallel speedup benchmark: 32 perturbed-IC rollouts under the recorded
    // optimal control profile; the parallel unit is one full ensemble.
    // Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
    // worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
    static void BenchEnsemble(int workers)
    {
        string here = Directory.GetParent(Directory.GetCurrentDirectory()).FullName;
        string results = Path.GetFullPath(Path.Combine(here, "results"));
        var ts = new List<double>(); var us = new List<double>();
        foreach (string line in File.ReadAllLines(Path.Combine(results, "ipopt_trapezoid.csv")))
        {
            var parts = line.Split(',');
            if (parts[0] == "time") continue;
            ts.Add(double.Parse(parts[0], CultureInfo.InvariantCulture));
            us.Add(double.Parse(parts[5], CultureInfo.InvariantCulture));
        }
        var phis = new double[32];
        for (int i = 1; i <= 32; i++) phis[i - 1] = Math.PI + 1e-3 * (Halton(i, 2) - 0.5);
        double checksumRef = 0;
        var rows = new List<(int, double, double[])>();
        int[] ws = { 1, 2, 4, 8, 12, 16, 20, 24 };
        foreach (int w in ws)
        {
            var times = new double[3];
            double csum = 0;
            for (int rep = 0; rep < 3; rep++)
            {
                var sums = new double[w];
                var sw = System.Diagnostics.Stopwatch.StartNew();
                Parallel.For(0, w, new ParallelOptions { MaxDegreeOfParallelism = w }, c =>
                {
                    double total = 0;
                    for (int i = c; i < 32; i += w)
                    {
                        double phi0 = phis[i];
                        double[] x = { 0.0, 0.0, phi0, 0.0 };
                        double dt = ts[1] - ts[0];
                        for (int k = 0; k < ts.Count - 1; k++) x = Rk4(x, us[k], dt);
                        total += x[2];
                    }
                    sums[c] = total;
                });
                sw.Stop();
                times[rep] = sw.Elapsed.TotalSeconds;
                csum = 0; foreach (double v in sums) csum += v;
                if (checksumRef == 0) checksumRef = csum;
                if (Math.Abs(csum - checksumRef) > 1e-9) throw new Exception("checksum drift");
            }
            Array.Sort(times);
            rows.Add((w, times[1], times));
            Console.WriteLine(FormattableString.Invariant($"workers={w} median_seconds={times[1]:F6} checksum={checksumRef:F12}"));
        }
        using (var w2 = new StreamWriter(Path.Combine(results, "speedup_41_csharp_h2.csv")))
        {
            w2.WriteLine("workers,median_seconds,speedup,sample1,sample2,sample3");
            for (int i = 0; i < rows.Count; i++)
                w2.WriteLine(FormattableString.Invariant($"{rows[i].Item1},{rows[i].Item2:F6},{rows[0].Item2 / rows[i].Item2:F6},{rows[i].Item3[0]:F6},{rows[i].Item3[1]:F6},{rows[i].Item3[2]:F6}"));
        }
    }

    static void Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "bench") { BenchEnsemble(8); return; }

        string here = Directory.GetParent(Directory.GetCurrentDirectory()).FullName;
        string results = Path.GetFullPath(Path.Combine(here, "results"));
        Directory.CreateDirectory(results);
        bool verbose = args.Length > 0 && args[0] == "verbose";

        // V1 check
        double[] xv = { 0.3, -0.2, 0.9, 1.1 };
        var Jxa = new double[4, 4]; var Jua = new double[4];
        RhsJac(xv, 2.0, Jxa, Jua);
        double h = 1e-6, v1 = 0;
        for (int j = 0; j < 4; j++)
        {
            var e = new double[4]; e[j] = h;
            var xp = new double[4]; var xm = new double[4];
            for (int i = 0; i < 4; i++) { xp[i] = xv[i] + e[i]; xm[i] = xv[i] - e[i]; }
            var kp = Rhs(xp, 2.0); var km = Rhs(xm, 2.0);
            for (int i = 0; i < 4; i++) v1 = Math.Max(v1, Math.Abs((kp[i] - km[i]) / (2 * h) - Jxa[i, j]));
        }
        {
            var kp = Rhs(xv, 2.0 + h); var km = Rhs(xv, 2.0 - h);
            for (int i = 0; i < 4; i++) v1 = Math.Max(v1, Math.Abs((kp[i] - km[i]) / (2 * h) - Jua[i]));
        }
        Console.WriteLine(FormattableString.Invariant($"V1_jacobian_max={v1:E3}"));

        var variants = new List<(string, Func<Prob>)>
        {
            ("trapezoid", () => BuildTrapezoid(20)),
            ("hermite_simpson", () => BuildHS(10)),
            ("shooting", () => BuildShooting(24, 120)),
        };
        foreach (var (name, build) in variants)
        {
            var P = build();
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var z = IpmSolve(P.n, P.mE, P.mI, P.FVal, P.FGrad, P.GE, P.GEJac, P.GI, P.GIJac, P.Z0(), out var info, verbose);
            sw.Stop();
            double viol = 0; var gv = P.GE(z);
            foreach (double v in gv) viol = Math.Max(viol, Math.Abs(v));
            double J = P.FVal(z);
            Console.WriteLine(FormattableString.Invariant($"{P.Kind}: J={J:F12} iters={info.Iters} ok={info.Ok} viol={viol:E2} z_sum={info.ZSum:F12} seconds={sw.Elapsed.TotalSeconds:F3}"));
            SaveTraj(P, z, Path.Combine(results, $"traj_{name}_csharp.csv"));
        }
        // bisection
        double lo = 1.0, hi = 10.0;
        for (int b = 0; b < 10; b++)
        {
            double mid = 0.5 * (lo + hi);
            double tfSave = TF; TF = mid;
            bool ok = false;
            try
            {
                var P = BuildTrapezoid(60);
                var z = IpmSolve(P.n, P.mE, P.mI, P.FVal, P.FGrad, P.GE, P.GEJac, P.GI, P.GIJac, P.Z0(), out var info, false);
                double viol = 0; var gv = P.GE(z);
                foreach (double v in gv) viol = Math.Max(viol, Math.Abs(v));
                ok = info.Ok && viol < 1e-6;
            }
            catch { ok = false; }
            finally { TF = tfSave; }
            if (ok) hi = mid; else lo = mid;
        }
        Console.WriteLine(FormattableString.Invariant($"tf_star_bisection={hi:F6}"));
    }

}
