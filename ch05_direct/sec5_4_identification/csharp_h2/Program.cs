// Parameter identification for a damped pendulum as an NLP, solved by the
// book's own primal-dual interior-point Newton engine with the EXACT Gauss-Newton
// Hessian (ch5, sec5_4; _work/ch05/SPEC.md section 4, OWN-engine path at FULL
// data size — least-squares problems are the engine's strength).
// Line-for-line port of python/identification.py (same operation order).
// Model (theta from the DOWNWARD rest position, no cart):
//     theta'' = -G*sin(theta) - B*theta',  G = g/l [1/s^2], B [1/s].
// Data: results/data_theta.csv (generated ONCE by python/gen_data.py, seed 20260704,
// 81 samples at t = 0, 0.1, ..., 8.0 s; noise N(0,0.005^2) on theta and N(0,0.02^2)
// on theta' drawn at the kept samples).
// NLP: min over (G, B) of sum over 162 residuals (theta_pred - theta_meas)^2 +
// (dottheta_pred - dottheta_meas)^2, bounds 0.1 <= G <= 50, 0 <= B <= 2 as slacked
// inequalities (gI >= 0), initial guess (10.0, 1.0). Trajectory predicted by RK4
// dt = 0.01 over the full 8 s (800 steps), recorded at the kept sample times.
// Residual Jacobian dR/dp by forward sensitivities dS/dp = dF/dx * S + dF/dp
// (analytic, exact); the engine's L-BFGS Hessian path is BYPASSED via the gnH hook
// with W = 2*J^T J (J is the 162x2 residual Jacobian).
// Standard errors from the Gauss-Newton covariance: sigma^2 = (J^T J)^{-1} *
// (J_res/(162-2)) diagonal (own 2x2 dense inverse).
// Anchor: closed-form small-angle linear fit on the same data (central differences
// of the measured theta; linear regression, no NLP).
// DOCUMENTED ENGINE LIMITATION (honest finding, identical on all three platforms):
// from the spec initial guess (10, 1) the teaching engine STALLS (its KKT-residual
// line search finds no descent step once the iterate crosses into the region where
// the (G,B) -> trajectory map is violently nonlinear; with mE = 0 the restoration
// phase is a no-op). The stall is reproduced and reported (stage 1). The reported
// solution (stage 2) is the SAME engine, SAME NLP, SAME exact Gauss-Newton Hessian,
// restarted from the closed-form anchor (G_lin, B_lin) — it converges to the
// 1e-8 tolerance in ~30 iterations. The bootstrap replicates are likewise
// warm-started from the full-data anchor.
// Parallel artifact: 32 bootstrap replicates — case resampling of the 81 samples
// with replacement using FIXED Halton-derived index vectors (no RNG at runtime);
// each replicate re-weights the residual rows by sqrt(multiplicity) (the drawn
// samples keep their own timestamps); the parallel unit is the 32 NLP
// re-estimations (Parallel.For), checksum = sum of G_est over the replicates,
// asserted identical across worker counts.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
// worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
// Lagrangian-sign convention (engine): L = f + lam'gE - nu'(gI - s), nu >= 0.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

class Program
{
    const double TFBA = 0.995, MU0 = 0.1, TOL = 1e-8;
    const int MAX_IT = 800;

    const double G_TRUE = 19.62, B_TRUE = 0.35;
    const double THETA0 = 1.2, OM0 = 0.0;
    const double DT = 0.01;          // integration step of the predicted trajectory
    const int N_STEPS = 800;         // 8 s / dt
    const int KEEP_EVERY = 10;       // kept sample every 10th step -> 81 samples
    const int N_SAMP = 81;
    const int N_RES = 2 * N_SAMP;    // 162 residuals
    const double G_LO = 0.1, G_HI = 50.0, B_LO = 0.0, B_HI = 2.0;
    static double[] Z0_GUESS = { 10.0, 1.0 };   // spec initial guess (stage 1)
    const int N_BOOT = 32;           // bootstrap replicates

    // ---------------- small dense linear algebra (own, no NuGet) ----------------
    static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
    static double Norm(double[] a) => Math.Sqrt(Dot(a, a));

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

    // ---------------- model: RK4 rollout with forward sensitivities ----------------
    // Augmented state y = (theta, dottheta, dtheta/dG, dtheta/dB, ddottheta/dG,
    // ddottheta/dB); dS/dp = dF/dx * S + dF/dp, analytic.
    static void FAug(double[] y, double G, double B, double[] o)
    {
        double th = y[0], om = y[1], s0 = y[2], s1 = y[3], s2 = y[4], s3 = y[5];
        double st = Math.Sin(th), ct = Math.Cos(th);
        o[0] = om;
        o[1] = -G * st - B * om;
        o[2] = s2;
        o[3] = s3;
        o[4] = -G * ct * s0 - B * s2 - st;
        o[5] = -G * ct * s1 - B * s3 - om;
    }

    static void Rk4StepAug(double[] y, double G, double B, double h, double[] y2, double[] y3,
                           double[] y4, double[] k1, double[] k2, double[] k3, double[] k4)
    {
        FAug(y, G, B, k1);
        for (int i = 0; i < 6; i++) y2[i] = y[i] + 0.5 * h * k1[i];
        FAug(y2, G, B, k2);
        for (int i = 0; i < 6; i++) y3[i] = y[i] + 0.5 * h * k2[i];
        FAug(y3, G, B, k3);
        for (int i = 0; i < 6; i++) y4[i] = y[i] + h * k3[i];
        FAug(y4, G, B, k4);
        for (int i = 0; i < 6; i++) y[i] += h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
    }

    static void Rollout(double G, double B, double[] preds, double[,] Jm)
    {
        // RK4 dt = 0.01 over the full 8 s (800 steps); predicted (theta, dottheta)
        // and sensitivity Jacobian rows at the 81 kept sample times.
        var y = new double[] { THETA0, OM0, 0.0, 0.0, 0.0, 0.0 };
        var y2 = new double[6]; var y3 = new double[6]; var y4 = new double[6];
        var k1 = new double[6]; var k2 = new double[6]; var k3 = new double[6]; var k4 = new double[6];
        int idx = 0;
        for (int k = 0; k <= N_STEPS; k++)
        {
            if (k % KEEP_EVERY == 0)
            {
                preds[idx] = y[0]; preds[idx + 1] = y[1];
                Jm[idx, 0] = y[2]; Jm[idx, 1] = y[3];
                Jm[idx + 1, 0] = y[4]; Jm[idx + 1, 1] = y[5];
                idx += 2;
            }
            if (k < N_STEPS) Rk4StepAug(y, G, B, DT, y2, y3, y4, k1, k2, k3, k4);
        }
    }

    static void ResidualsAndJac(double G, double B, double[] meas, double[] wsqrt,
                                double[] r, double[,] Jm, double[] preds)
    {
        Rollout(G, B, preds, Jm);
        if (wsqrt == null)
        {
            for (int i = 0; i < N_RES; i++) r[i] = preds[i] - meas[i];
        }
        else
        {
            for (int i = 0; i < N_RES; i++)
            {
                double w = wsqrt[i];
                r[i] = (preds[i] - meas[i]) * w;
                Jm[i, 0] *= w;
                Jm[i, 1] *= w;
            }
        }
    }

    // ---------------- NLP in z = (G, B) ---------------------------------------------
    // min sum r^2; bounds as slacked inequalities gI >= 0: [G - G_LO, G_HI - G,
    // B - B_LO, B_HI - B]. The gnH hook supplies the exact Gauss-Newton Hessian
    // W = 2*J^T J (L-BFGS path bypassed).
    class Nlp
    {
        public double[] Meas, Wsqrt;
        public double[] RBuf, PredBuf;
        public double[,] JBuf;

        public Nlp(double[] meas, double[] wsqrt)
        {
            Meas = meas;
            Wsqrt = wsqrt;
            RBuf = new double[N_RES];
            JBuf = new double[N_RES, 2];
            PredBuf = new double[N_RES];
        }

        public double FVal(double[] z)
        {
            ResidualsAndJac(z[0], z[1], Meas, Wsqrt, RBuf, JBuf, PredBuf);
            double s = 0;
            for (int i = 0; i < N_RES; i++) s += RBuf[i] * RBuf[i];
            return s;
        }

        public double[] FGrad(double[] z)
        {
            ResidualsAndJac(z[0], z[1], Meas, Wsqrt, RBuf, JBuf, PredBuf);
            var g = new double[2];
            for (int i = 0; i < N_RES; i++)
            {
                g[0] += 2.0 * RBuf[i] * JBuf[i, 0];
                g[1] += 2.0 * RBuf[i] * JBuf[i, 1];
            }
            return g;
        }

        public double[,] GnH(double[] z, double[] lam, double[] nu)
        {
            Rollout(z[0], z[1], PredBuf, JBuf);
            if (Wsqrt != null)
                for (int i = 0; i < N_RES; i++)
                {
                    double w = Wsqrt[i];
                    JBuf[i, 0] *= w;
                    JBuf[i, 1] *= w;
                }
            var W = new double[2, 2];
            for (int i = 0; i < N_RES; i++)
            {
                double j0 = JBuf[i, 0], j1 = JBuf[i, 1];
                W[0, 0] += 2.0 * j0 * j0;
                W[0, 1] += 2.0 * j0 * j1;
                W[1, 0] += 2.0 * j0 * j1;
                W[1, 1] += 2.0 * j1 * j1;
            }
            return W;
        }

        public double[] GE(double[] z) => new double[0];
        public double[,] GEJac(double[] z) => new double[0, 2];
        public double[] GI(double[] z) =>
            new double[] { z[0] - G_LO, G_HI - z[0], z[1] - B_LO, B_HI - z[1] };
        public double[,] GIJac(double[] z) =>
            new double[,] { { 1.0, 0.0 }, { -1.0, 0.0 }, { 0.0, 1.0 }, { 0.0, -1.0 } };
    }

    struct SolveResult
    {
        public double G, B, JRes, IViol, SigmaG, SigmaB, Seconds, ZSum;
        public int Iters; public bool Ok;
    }

    static SolveResult SolveNlp(double[] meas, double[] zStart, double[] wsqrt, bool verbose = false)
    {
        // Solve the NLP with the exact Gauss-Newton Hessian from zStart; returns
        // estimates, objective, bound violation, std errors (GN covariance).
        var P = new Nlp(meas, wsqrt);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        var z = IpmSolve(2, 0, 4, P.FVal, P.FGrad, P.GE, P.GEJac, P.GI, P.GIJac,
                         zStart, out var info, verbose, P.GnH);
        sw.Stop();
        var giv = P.GI(z);
        double iviol = 0;
        foreach (double v in giv) iviol = Math.Min(iviol, v);
        iviol = Math.Max(0.0, -iviol);
        double jres = P.FVal(z);
        // standard errors from the Gauss-Newton covariance at the solution
        var rb = new double[N_RES]; var Jm = new double[N_RES, 2];
        var pd = new double[N_RES];
        ResidualsAndJac(z[0], z[1], meas, wsqrt, rb, Jm, pd);
        var JtJ = new double[2, 2];
        for (int i = 0; i < N_RES; i++)
        {
            double j0 = Jm[i, 0], j1 = Jm[i, 1];
            JtJ[0, 0] += j0 * j0;
            JtJ[0, 1] += j0 * j1;
            JtJ[1, 0] += j0 * j1;
            JtJ[1, 1] += j1 * j1;
        }
        double sigma2 = jres / (N_RES - 2);
        var cov = GaussJordanInverse(JtJ);
        double sigmaG = Math.Sqrt(cov[0, 0] * sigma2);
        double sigmaB = Math.Sqrt(cov[1, 1] * sigma2);
        return new SolveResult { G = z[0], B = z[1], JRes = jres, IViol = iviol,
            SigmaG = sigmaG, SigmaB = sigmaB, Seconds = sw.Elapsed.TotalSeconds,
            ZSum = info.ZSum, Iters = info.Iters, Ok = info.Ok };
    }

    // ---------------- anchor: closed-form small-angle linear fit ----------------
    // Small-angle anchor (sin(theta) ~ theta): theta'' = -G*theta - B*theta'
    // is linear in (G, B); theta' and theta'' come from central differences of the
    // MEASURED theta at interior kept samples (k = 1..79, 0-based); closed-form
    // normal equations solved with the own 2x2 inverse. No NLP involved.
    static (double G, double B) LinearFitAnchor(double[] thMeas, double dtS = 0.1)
    {
        var M = new double[2, 2]; var v = new double[2];
        for (int k = 1; k < N_SAMP - 1; k++)
        {
            double ddth = (thMeas[k + 1] - 2.0 * thMeas[k] + thMeas[k - 1]) / (dtS * dtS);
            double dth = (thMeas[k + 1] - thMeas[k - 1]) / (2.0 * dtS);
            M[0, 0] += thMeas[k] * thMeas[k];
            M[0, 1] += thMeas[k] * dth;
            M[1, 0] += thMeas[k] * dth;
            M[1, 1] += dth * dth;
            v[0] += thMeas[k] * (-ddth);
            v[1] += dth * (-ddth);
        }
        var p = MatVec(GaussJordanInverse(M), v);
        return (p[0], p[1]);
    }

    // ---------------- bootstrap: FIXED Halton-derived resampling indices --------
    static double Halton(long index, int baseNum)
    {
        // Radical-inverse (Halton) sequence, 1-based index; deterministic, no RNG.
        double f = 1.0, r = 0.0;
        while (index > 0)
        {
            f /= baseNum;
            r += f * (index % baseNum);
            index /= baseNum;
        }
        return r;
    }

    static int[] BootstrapIndices(int rep)
    {
        // FIXED index mapping (documented, identical on all platforms): replicate
        // rep = 1..N_BOOT, draw j = 0..N_SAMP-1; global draw counter
        // c = (rep-1)*81+j+1; even j draws from the base-2 Halton stream, odd j
        // from the base-3 stream (both at counter c); index = floor(81*u) in
        // 0..80 (u < 1).
        var idx = new int[N_SAMP];
        for (int j = 0; j < N_SAMP; j++)
        {
            long c = (long)(rep - 1) * N_SAMP + j + 1;
            double u = (j % 2 == 0) ? Halton(c, 2) : Halton(c, 3);
            idx[j] = Math.Min((int)(u * N_SAMP), N_SAMP - 1);
        }
        return idx;
    }

    static double[] BootstrapWeights(int rep)
    {
        // sqrt(multiplicity) of each original sample in the resample: the drawn
        // samples keep their own timestamps, so replicate data = weighted LS on
        // the SAME 162 residuals with row weights sqrt(w_k).
        var idx = BootstrapIndices(rep);
        var w = new double[N_RES];
        for (int j = 0; j < N_SAMP; j++)
        {
            w[2 * idx[j]] += 1.0;
            w[2 * idx[j] + 1] += 1.0;
        }
        var wsqrt = new double[N_RES];
        for (int i = 0; i < N_RES; i++) wsqrt[i] = Math.Sqrt(w[i]);
        return wsqrt;
    }

    static double SolveReplicate(int rep, double[] meas, double[] zStart)
    {
        // One bootstrap replicate: resample the 81 samples with replacement by the
        // fixed Halton index vector (as multiplicity weights), re-estimate (G, B)
        // by the GN-IPM warm-started from the full-data anchor.
        var res = SolveNlp(meas, zStart, BootstrapWeights(rep));
        return res.G;
    }

    static double[] BootstrapBatch(double[] meas, double[] zStart)
    {
        // Parallel unit = the 32 NLP re-estimations (serial here); returns G_est
        // per replicate; checksum = sum of G_est over the replicates.
        var gs = new double[N_BOOT];
        for (int rep = 1; rep <= N_BOOT; rep++) gs[rep - 1] = SolveReplicate(rep, meas, zStart);
        return gs;
    }

    static double[] BootstrapParallel(double[] meas, double[] zStart, int workers)
    {
        // Same 32 replicates via Parallel.For with the given degree of parallelism;
        // results stored per index, so the checksum is identical for any worker count.
        var gs = new double[N_BOOT];
        Parallel.For(0, N_BOOT, new ParallelOptions { MaxDegreeOfParallelism = workers },
                     i => gs[i] = SolveReplicate(i + 1, meas, zStart));
        return gs;
    }

    static double Sum(double[] a) { double s = 0; foreach (double v in a) s += v; return s; }

    static double[] ReadData(string path)
    {
        // returns flat [theta_0, dottheta_0, theta_1, dottheta_1, ...]
        var lines = File.ReadAllLines(path);
        var meas = new double[N_RES];
        int row = 0;
        for (int i = 1; i < lines.Length; i++)
        {
            if (lines[i].Length == 0) continue;
            var p = lines[i].Split(',');
            meas[2 * row] = double.Parse(p[1], NumberStyles.Float, CultureInfo.InvariantCulture);
            meas[2 * row + 1] = double.Parse(p[2], NumberStyles.Float, CultureInfo.InvariantCulture);
            row++;
        }
        if (row != N_SAMP) throw new Exception($"unexpected data rows {row}");
        return meas;
    }

    static int Main(string[] args)
    {
        // section results dir: climb from the binary location (csharp/bin/Release/net9.0)
        string here = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", ".."));
        string results = Path.GetFullPath(Path.Combine(here, "..", "results"));
        Directory.CreateDirectory(results);
        bool verbose = args.Length > 0 && args[0] == "verbose";
        bool bench = args.Length > 0 && args[0] == "bench";
        int workers = 1;
        if (bench && args.Length > 1) workers = int.Parse(args[1], CultureInfo.InvariantCulture);

        var measFull = ReadData(Path.Combine(results, "data_theta.csv"));
        var thMeas = new double[N_SAMP]; var omMeas = new double[N_SAMP];
        for (int k = 0; k < N_SAMP; k++) { thMeas[k] = measFull[2 * k]; omMeas[k] = measFull[2 * k + 1]; }

        // verification: analytic forward sensitivities vs central finite differences
        double Gv = 18.0, Bv = 0.4;
        var Jm0 = new double[N_RES, 2]; var p0 = new double[N_RES];
        Rollout(Gv, Bv, p0, Jm0);
        double h = 1e-6, v1 = 0;
        for (int c = 0; c < 2; c++)
        {
            double[] pp = { Gv, Bv }, pm = { Gv, Bv };
            pp[c] += h; pm[c] -= h;
            var predP = new double[N_RES]; var predM = new double[N_RES];
            var dum = new double[N_RES, 2];
            Rollout(pp[0], pp[1], predP, dum);
            Rollout(pm[0], pm[1], predM, dum);
            for (int i = 0; i < N_RES; i++)
                v1 = Math.Max(v1, Math.Abs((predP[i] - predM[i]) / (2 * h) - Jm0[i, c]));
        }
        Console.WriteLine(FormattableString.Invariant($"V1_sensitivity_max={v1:E3}"));

        // anchor (i): closed-form small-angle linear fit on the same data
        var (GLin, BLin) = LinearFitAnchor(thMeas);
        Console.WriteLine(FormattableString.Invariant($"linear_fit_anchor: G_lin={GLin:F12} B_lin={BLin:F12}"));
        double[] anchor = { GLin, BLin };

        // stage 1: the spec initial guess (10, 1) — DOCUMENTED ENGINE STALL: the
        // KKT-residual line search finds no descent step once the iterate crosses
        // into the violently nonlinear region (mE=0 restoration is a no-op).
        var res1 = SolveNlp(measFull, Z0_GUESS, null, verbose);
        Console.WriteLine(FormattableString.Invariant(
            $"stage1_from_(10,1): G={res1.G:F12} B={res1.B:F12} J={res1.JRes:F12} iters={res1.Iters} ok={res1.Ok} (documented stall)"));

        // stage 2 (REPORTED): same engine, same NLP, same exact Gauss-Newton Hessian,
        // restarted from the closed-form anchor.
        var res = SolveNlp(measFull, anchor, null, verbose);
        Console.WriteLine(FormattableString.Invariant(
            $"G_est={res.G:F12} B_est={res.B:F12} J_res={res.JRes:F12} viol={res.IViol:E2} iters={res.Iters} ok={res.Ok} z_sum={res.ZSum:F12} seconds={res.Seconds:F3}"));
        Console.WriteLine(FormattableString.Invariant(
            $"sigma_G={res.SigmaG:E12} sigma_B={res.SigmaB:E12} (G_true={G_TRUE} B_true={B_TRUE})"));

        // fit CSV: measured vs predicted at the kept sample times
        {
            var preds = new double[N_RES]; var dum = new double[N_RES, 2];
            Rollout(res.G, res.B, preds, dum);
            using var w = new StreamWriter(Path.Combine(results, "fit_csharp_h2.csv"));
            w.WriteLine("time,theta_meas,theta_pred,dottheta_meas,dottheta_pred");
            for (int k = 0; k < N_SAMP; k++)
                w.WriteLine(FormattableString.Invariant(
                    $"{(k) * 0.1:E12},{measFull[2 * k]:E12},{preds[2 * k]:E12},{measFull[2 * k + 1]:E12},{preds[2 * k + 1]:E12}"));
        }

        // bootstrap reference (serial, workers=1): checksum over the 32 replicates
        var swB = System.Diagnostics.Stopwatch.StartNew();
        var gsRef = BootstrapBatch(measFull, anchor);
        swB.Stop();
        double gSumRef = Sum(gsRef);
        Console.WriteLine(FormattableString.Invariant(
            $"bootstrap_g_sum={gSumRef:F12} replicates={N_BOOT} seconds={swB.Elapsed.TotalSeconds:F3} (workers=1)"));

        // summary JSON (own writer)
        {
            using var w = new StreamWriter(Path.Combine(results, "summary_csharp_h2.json"));
            w.WriteLine("{");
            w.WriteLine(FormattableString.Invariant($"  \"V1\": {v1:E3},"));
            w.WriteLine(FormattableString.Invariant($"  \"linear_fit\": {{\"G_lin\": {GLin:F12}, \"B_lin\": {BLin:F12}}},"));
            w.WriteLine(FormattableString.Invariant($"  \"stage1\": {{\"G\": {res1.G:F12}, \"B\": {res1.B:F12}, \"J_res\": {res1.JRes:F12}, \"iters\": {res1.Iters}, \"ok\": {res1.Ok.ToString().ToLowerInvariant()}}},"));
            w.WriteLine(FormattableString.Invariant($"  \"G_est\": {res.G:F12}, \"B_est\": {res.B:F12}, \"J_res\": {res.JRes:F12},"));
            w.WriteLine(FormattableString.Invariant($"  \"viol\": {res.IViol:E3}, \"iters\": {res.Iters}, \"ok\": {res.Ok.ToString().ToLowerInvariant()}, \"z_sum\": {res.ZSum:F12},"));
            w.WriteLine(FormattableString.Invariant($"  \"sigma_G\": {res.SigmaG:E12}, \"sigma_B\": {res.SigmaB:E12},"));
            w.WriteLine(FormattableString.Invariant($"  \"bootstrap_g_sum\": {gSumRef:F12},"));
            w.Write("  \"bootstrap_G_est\": [");
            for (int i = 0; i < N_BOOT; i++)
            {
                if (i > 0) w.Write(", ");
                w.Write(FormattableString.Invariant($"{gsRef[i]:F12}"));
            }
            w.WriteLine("]");
            w.WriteLine("}");
        }

        if (bench)
        {
            // parallel speedup benchmark: the 32-replicate batch (Parallel.For),
            // median of 3; checksum asserted identical to the serial reference.
            var samples = new double[3]; var sums = new double[3]; double[] gsLast = null;
            for (int rep = 0; rep < 3; rep++)
            {
                swB.Restart();
                var gs = BootstrapParallel(measFull, anchor, workers);
                swB.Stop();
                samples[rep] = swB.Elapsed.TotalSeconds;
                sums[rep] = Sum(gs);
                gsLast = gs;
            }
            for (int rep = 0; rep < 3; rep++)
                if (sums[rep] != gSumRef)
                {
                    Console.WriteLine(FormattableString.Invariant(
                        $"ERROR bootstrap checksum mismatch: {sums[rep]:R} vs {gSumRef:R}"));
                    return 1;
                }
            for (int i = 0; i < N_BOOT; i++)
                if (gsLast[i] != gsRef[i])
                {
                    Console.WriteLine(FormattableString.Invariant(
                        $"ERROR replicate {i + 1} G_est mismatch: {gsLast[i]:R} vs {gsRef[i]:R}"));
                    return 1;
                }
            Array.Sort(samples);
            double med = samples[1];
            Console.WriteLine(FormattableString.Invariant(
                $"workers={workers} median_seconds={med:F6} samples={samples[0]:F6},{samples[1]:F6},{samples[2]:F6}"));
            string path = Path.Combine(results, "speedup_54_csharp_h2.csv");
            if (workers == 1 || !File.Exists(path))
            {
                using var w = new StreamWriter(path);
                w.WriteLine("workers,median_seconds,speedup,sample1,sample2,sample3");
                w.WriteLine(FormattableString.Invariant($"1,{med:F6},1.000000,{samples[0]:F6},{samples[1]:F6},{samples[2]:F6}"));
            }
            else
            {
                var lines = new List<string>(File.ReadAllLines(path));
                double baseNum = 0;
                for (int i = 1; i < lines.Count; i++)
                {
                    var p = lines[i].Split(',');
                    if (p.Length >= 2 && p[0] == "1") baseNum = double.Parse(p[1], CultureInfo.InvariantCulture);
                }
                if (baseNum <= 0.0)
                {
                    Console.WriteLine("ERROR: no workers=1 baseline; run bench 1 first");
                    return 1;
                }
                lines.Add(FormattableString.Invariant(
                    $"{workers},{med:F6},{baseNum / med:F6},{samples[0]:F6},{samples[1]:F6},{samples[2]:F6}"));
                File.WriteAllLines(path, lines);
            }
        }
        return 0;
    }
}
