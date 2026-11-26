// CSTR maneuver (0.9,1.0) -> (0.63,1.20) with the ACTIVE state constraint
// T <= 1.35, solved by the book's own
// primal-dual interior-point Newton engine (ch5). Line-for-line port of
// python/goddard_cstr.py (same operation order; agreement at solver tolerance).
// REDUCED-SIZE demo only (hybrid protocol, _work/ch05/SPEC.md 0): the CSTR NLP
// at N = 30; production sizes are solved by Ipopt / scipy.
// Engine settings (unified, SPEC 0): mu0=1e-3, kappa_eps=0.1, kappa_mu=0.2,
// TFBA=0.995, tol=1e-8, max 800 iterations, L-BFGS Hessian (gnH = null).
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;

class Program
{
    const double C0 = 0.9, T0S = 1.0, CF = 0.63, TFS = 1.20;
    const double TF_CSTR = 4.0, USAT = 0.4;
    const double TFBA = 0.995, MU0 = 1e-3, TOL = 1e-8;
    const double KAPPA_EPS = 0.1, KAPPA_MU = 0.2;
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
    struct IpmInfo { public int Iters; public bool Ok; public double ZSum; public double PinfF, DinfF, CompF; public double[] Nu; }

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
        double pinfF = 0, dinfF = 0, compF = 0;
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
            pinfF = pinf; dinfF = dinf; compF = trueComp;
            if (verbose) Console.WriteLine(FormattableString.Invariant($"  it={it,3} mu={mu:E2} pinf={pinf:E2} dinf={dinf:E2} comp={comp:E2}"));
            if (pinf <= TOL && dinf <= TOL && trueComp <= TOL) { info.Iters = it; info.Ok = true; break; }
            double barrierRes = Math.Max(Math.Max(pinf, dinf), comp);
            if (barrierRes <= KAPPA_EPS * mu) mu = Math.Max(KAPPA_MU * mu, 1e-11);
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
        info.PinfF = pinfF; info.DinfF = dinfF; info.CompF = compF;
        info.Nu = nu;
        double zs = 0; foreach (double v in z) zs += v;
        info.ZSum = zs;
        return z;
    }

    // ---------------- CSTR plant ----------------
    static double[] Rhs(double[] x, double u)
    {
        double c = x[0], T = x[1];
        double r = (3.0 / 7.0) * c * Math.Exp(3.0 * (1.0 / 1.15 - 1.0 / T));
        return new double[] { 1.0 - c - r, 1.0 - T + 0.5 * r + u };
    }
    static void RhsJac(double[] x, double u, double[,] Jx, double[] Ju)
    {
        double c = x[0], T = x[1];
        double E = Math.Exp(3.0 * (1.0 / 1.15 - 1.0 / T));
        double rc = 3.0 / 7.0 * E;
        double rT = 3.0 / 7.0 * c * E * 3.0 / (T * T);
        Jx[0, 0] = -1.0 - rc; Jx[0, 1] = -rT;
        Jx[1, 0] = 0.5 * rc; Jx[1, 1] = -1.0 + 0.5 * rT;
        Ju[0] = 0.0; Ju[1] = 1.0;
    }

    // ---------------- transcription ----------------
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

    static Prob BuildCstr(int N, double tmax)
    {
        int nx1 = N + 1, n = 2 * nx1 + N, mE = 2 * N + 4, mI = nx1 + 2 * N;
        double dt = TF_CSTR / N;
        int offU = 2 * nx1;
        var P = new Prob { n = n, mE = mE, mI = mI, N = N, Kind = "cstr" };
        P.FVal = z =>
        {
            double q = 0;
            for (int k = 0; k < N; k++) q += z[offU + k] * z[offU + k];
            return 0.05 * dt * q;
        };
        P.FGrad = z =>
        {
            var g = new double[n];
            for (int k = 0; k < N; k++) g[offU + k] = 0.1 * dt * z[offU + k];
            return g;
        };
        P.GE = z =>
        {
            var outv = new double[mE];
            var xk = new double[2]; var xk1 = new double[2];
            for (int k = 0; k < N; k++)
            {
                for (int i = 0; i < 2; i++) { xk[i] = z[2 * k + i]; xk1[i] = z[2 * (k + 1) + i]; }
                var fk = Rhs(xk, z[offU + k]);
                var fk1 = Rhs(xk1, z[offU + k]);
                for (int i = 0; i < 2; i++) outv[2 * k + i] = xk1[i] - xk[i] - 0.5 * dt * (fk[i] + fk1[i]);
            }
            outv[2 * N] = z[0] - C0; outv[2 * N + 1] = z[1] - T0S;
            outv[2 * N + 2] = z[2 * N] - CF; outv[2 * N + 3] = z[2 * N + 1] - TFS;
            return outv;
        };
        P.GEJac = z =>
        {
            var J = new double[mE, n];
            var xk = new double[2]; var xk1 = new double[2];
            var Jxk = new double[2, 2]; var Jxk1 = new double[2, 2];
            var Juk = new double[2]; var Juk1 = new double[2];
            for (int k = 0; k < N; k++)
            {
                for (int i = 0; i < 2; i++) { xk[i] = z[2 * k + i]; xk1[i] = z[2 * (k + 1) + i]; }
                RhsJac(xk, z[offU + k], Jxk, Juk);
                RhsJac(xk1, z[offU + k], Jxk1, Juk1);
                int r = 2 * k;
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < 2; j++)
                    {
                        J[r + i, 2 * k + j] = (i == j ? -1.0 : 0.0) - 0.5 * dt * Jxk[i, j];
                        J[r + i, 2 * (k + 1) + j] = (i == j ? 1.0 : 0.0) - 0.5 * dt * Jxk1[i, j];
                    }
                for (int i = 0; i < 2; i++) J[r + i, offU + k] = -0.5 * dt * (Juk[i] + Juk1[i]);
            }
            J[2 * N, 0] = 1.0; J[2 * N + 1, 1] = 1.0;
            J[2 * N + 2, 2 * N] = 1.0; J[2 * N + 3, 2 * N + 1] = 1.0;
            return J;
        };
        P.GI = z =>
        {
            var v = new double[mI];
            for (int k = 0; k < nx1; k++) v[k] = tmax - z[2 * k + 1];
            for (int k = 0; k < N; k++) { v[nx1 + k] = USAT - z[offU + k]; v[nx1 + N + k] = z[offU + k] + USAT; }
            return v;
        };
        P.GIJac = z =>
        {
            var J = new double[mI, n];
            for (int k = 0; k < nx1; k++) J[k, 2 * k + 1] = -1.0;
            for (int k = 0; k < N; k++) { J[nx1 + k, offU + k] = -1.0; J[nx1 + N + k, offU + k] = 1.0; }
            return J;
        };
        P.Z0 = () =>
        {
            // linear-interpolation guess for (c, T), u = 0 (documented initial guess)
            var z = new double[n];
            for (int k = 0; k < nx1; k++)
            {
                double w = (double)k / N;
                z[2 * k] = C0 + (CF - C0) * w;
                z[2 * k + 1] = T0S + (TFS - T0S) * w;
            }
            return z;
        };
        return P;
    }

    static double Halton(int i, int b)
    {
        double h = 0, f = 1;
        while (i > 0) { f /= b; h += f * (i % b); i /= b; }
        return h;
    }

    // Parallel speedup benchmark: 32 perturbed-ceiling CSTR NLPs (own engine, N=30).
    // The ceiling is TMAX_i = 1.35*(1+0.02*(Halton(i,2)-0.5)); the parallel unit is
    // one full 32-problem ensemble; checksum = sum of J over the ensemble, asserted
    // identical across worker counts. Single repetition per worker count (25 s/NLP).
    // Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
    // worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
    static void CstrEnsembleBench(int workers)
    {
        string secDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string results = Path.Combine(secDir, "results");
        Directory.CreateDirectory(results);
        double checksumRef = 0;
        var rows = new List<(int, double)>();
        int[] ws = { 1, 2, 4, 8, 12, 16, 20, 24 };
        foreach (int w in ws)
        {
            var sums = new double[w];
            var sw = System.Diagnostics.Stopwatch.StartNew();
            Parallel.For(0, w, new ParallelOptions { MaxDegreeOfParallelism = w }, c =>
            {
                double total = 0;
                for (int i = c + 1; i <= 32; i += w)
                {
                    double tmax = 1.35 * (1.0 + 0.02 * (Halton(i, 2) - 0.5));
                    var P = BuildCstr(30, tmax);
                    var z = IpmSolve(P.n, P.mE, P.mI, P.FVal, P.FGrad, P.GE, P.GEJac, P.GI, P.GIJac,
                                     P.Z0(), out var info, false);
                    total += P.FVal(z);
                }
                sums[c] = total;
            });
            sw.Stop();
            double csum = 0; foreach (double v in sums) csum += v;
            if (checksumRef == 0) checksumRef = csum;
            if (Math.Abs(csum - checksumRef) > 1e-9) throw new Exception("checksum drift");
            rows.Add((w, sw.Elapsed.TotalSeconds));
            Console.WriteLine(FormattableString.Invariant($"workers={w} seconds={sw.Elapsed.TotalSeconds:F3} checksum={checksumRef:F12}"));
        }
        using (var wr = new StreamWriter(Path.Combine(results, "speedup_52_csharp_h2.csv")))
        {
            wr.WriteLine("workers,seconds,checksum");
            foreach (var (w, sec) in rows)
                wr.WriteLine(FormattableString.Invariant($"{w},{sec:F3},{checksumRef:F12}"));
        }
    }

    static void Main(string[] args)
    {
        // results dir: bin/Release/net9.0 -> up 4 = section dir -> results
        string secDir = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", ".."));
        string results = Path.Combine(secDir, "results");
        Directory.CreateDirectory(results);
        if (args.Length > 0 && args[0] == "cstrbench")
        {
            CstrEnsembleBench(args.Length > 1 ? int.Parse(args[1], CultureInfo.InvariantCulture) : 8);
            return;
        }
        bool verbose = args.Length > 0 && args[0] == "verbose";
        var ci = CultureInfo.InvariantCulture;

        // V1: analytic Jacobian check against central finite differences
        double[] xv = { 0.85, 1.08 };
        var Jxa = new double[2, 2]; var Jua = new double[2];
        RhsJac(xv, 0.1, Jxa, Jua);
        double h = 1e-6, v1 = 0;
        for (int j = 0; j < 2; j++)
        {
            var e = new double[2]; e[j] = h;
            var xp = new double[2]; var xm = new double[2];
            for (int i = 0; i < 2; i++) { xp[i] = xv[i] + e[i]; xm[i] = xv[i] - e[i]; }
            var kp = Rhs(xp, 0.1); var km = Rhs(xm, 0.1);
            for (int i = 0; i < 2; i++) v1 = Math.Max(v1, Math.Abs((kp[i] - km[i]) / (2 * h) - Jxa[i, j]));
        }
        {
            var kp = Rhs(xv, 0.1 + h); var km = Rhs(xv, 0.1 - h);
            for (int i = 0; i < 2; i++) v1 = Math.Max(v1, Math.Abs((kp[i] - km[i]) / (2 * h) - Jua[i]));
        }
        Console.WriteLine(FormattableString.Invariant($"V1_jacobian_max={v1:E3}"));

        // own-engine reduced-size instance (hybrid protocol SPEC 0): CSTR N = 30
        var P = BuildCstr(30, 1.35);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var z = IpmSolve(P.n, P.mE, P.mI, P.FVal, P.FGrad, P.GE, P.GEJac, P.GI, P.GIJac, P.Z0(), out var info, verbose);
        sw.Stop();
        double viol = 0; var gv = P.GE(z);
        foreach (double v in gv) viol = Math.Max(viol, Math.Abs(v));
        double iviol = 0; var giv = P.GI(z);
        foreach (double v in giv) iviol = Math.Max(iviol, -v);
        double J = P.FVal(z);
        Console.WriteLine(FormattableString.Invariant(
            $"{P.Kind}: J={J:F12} iters={info.Iters} ok={info.Ok} viol={viol:E2} iviol={iviol:E2} z_sum={info.ZSum:F12} seconds={sw.Elapsed.TotalSeconds:F3} res_final(pin,dinf,comp)={info.PinfF:E2}/{info.DinfF:E2}/{info.CompF:E2}"));

        int N = P.N, nx1 = N + 1;
        double dt = TF_CSTR / N;
        double Tmax = 0;
        for (int k = 0; k < nx1; k++) Tmax = Math.Max(Tmax, z[2 * k + 1]);
        using (var w = new StreamWriter(Path.Combine(results, "traj_cstr_csharp_h2.csv")))
        {
            w.WriteLine("time,c,T,u");
            for (int k = 0; k < N; k++)
                w.WriteLine(FormattableString.Invariant(
                    $"{k * dt:E12},{z[2 * k]:E12},{z[2 * k + 1]:E12},{z[2 * nx1 + k]:E12}"));
            w.WriteLine(FormattableString.Invariant(
                $"{TF_CSTR:E12},{z[2 * N]:E12},{z[2 * N + 1]:E12},{z[2 * nx1 + N - 1]:E12}"));
        }
        using (var w = new StreamWriter(Path.Combine(results, "own_cstr_Tmult_csharp_h2.csv")))
        {
            w.WriteLine("time,nu_T");
            for (int k = 0; k < nx1; k++)
                w.WriteLine(FormattableString.Invariant($"{k * dt:E12},{info.Nu[k]:E12}"));
        }
        using (var w = new StreamWriter(Path.Combine(results, "summary_csharp_h2.txt")))
        {
            w.WriteLine(FormattableString.Invariant(
                $"N=30 J={J:F12} iters={info.Iters} ok={info.Ok} viol={viol:E2} iviol={iviol:E2} z_sum={info.ZSum:F12} T_max={Tmax:E12} seconds={sw.Elapsed.TotalSeconds:F3}"));
            w.WriteLine(FormattableString.Invariant(
                $"res_final pinf={info.PinfF:E2} dinf={info.DinfF:E2} comp={info.CompF:E2}"));
        }
    }
}
