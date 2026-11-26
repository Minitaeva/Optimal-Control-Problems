// LQG control of a cart-pendulum: Kalman filter, EKF, stochastic closed loop.
// Single source of truth: _work/ch04/SPEC.md sections 0, 1, 2 (mirrors python/lqg_cartpole.py).
//   x = [x, dx, phi, dphi], phi measured from the UPRIGHT (phi=0 upright);
//   force disturbance d(t) enters the cart like the control: u_total = u + d, u = -K*xhat;
//   measurements y = [x, phi] + v, noise realizations READ from the shared CSV files
//   results/noise/run{01..32}_{dist,meas}.csv (generated once by python/gen_noise.py,
//   seed 20260704) — no run-time randomness on any platform.
// LQR gain K: the sec4_1 design path — ZOH Taylor-2 discretization at Ts = 0.01 s
// (Ad = I + Ts*A + Ts^2/2*A^2, Bd = Ts*B + Ts^2/2*A*B, Qd = Ts*Q + Ts^2/2*(A'Q+QA),
// Rd = Ts*R) + discrete DARE by value iteration from P=0.
// KF  : predict xhat- = Ad*xhat + Bd*u_applied; P- = Ad*P*Ad' + Wd,
//       Wd = sig_d^2*Ts*(Gd Gd'), Gd = Ts*G + Ts^2/2*A*G, G = B; standard update,
//       C = [[1,0,0,0],[0,0,1,0]], R_kf = diag(sig_x^2, sig_phi^2).
// EKF : prediction through the nonlinear rhs by RK4 (ZOH control, dt = 0.01);
//       Jacobian by central differences (h = 1e-6) AT THE PREDICTED state;
//       Fd = I + Ts*F + Ts^2/2*F*F; P- = Fd*P*Fd' + Wd; update identical to the KF.
// The estimator is fed the APPLIED (post-saturation) control; d is unknown to it.
// Cost: the SELF-STANDING DISCRETE criterion J_d = sum_k Ts*(x'Qx + u'Ru) (rectangle
// sum); exact ZOH discretization of the continuous criterion would add an x-u cross
// term, negligible at Ts = 0.01 s.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
// grid 1..24). Protocol otherwise identical to the host-1 benchmark.
// Run from the section root (sec4_2_lqg/): dotnet run --project csharp_h2 [-- 4]
// Bench: dotnet run --project csharp_h2 -- bench [maxWorkers]  (workers 1,2,4,8,12,16,20,24;
// parallel unit = one full 32-run ensemble, median of 3 reps).
// NOTE: no NuGet — own 4x4 matrix code; no eigenvalue solver, so the V4 positivity
// check prints max|P-P'| (symmetry) and the covariance trace (>0 proxy for min_eig>0);
// eigenvalues of P are printed by the Python and Julia versions.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

class Program
{
    const double Mm = 1.0, Mpole = 0.1, Lel = 0.5, Grav = 9.81;
    const double Usat = 10.0;
    const double Ts = 0.01;
    const int Nsteps = 1000, Mruns = 32, Nric = 20000, Krmse = 100;
    const double Sd = 0.5, Sx = 0.01, Sphi = 0.01;
    static readonly int[] PSamples = { 100, 500, 1000 };   // V4 samples t = 1, 5, 10 s
    static readonly double[,] Qm = { { 1.0, 0.0, 0.0, 0.0 }, { 0.0, 0.1, 0.0, 0.0 }, { 0.0, 0.0, 10.0, 0.0 }, { 0.0, 0.0, 0.0, 0.1 } };
    const double Rr = 1.0;
    static readonly double[,] CC = { { 1.0, 0.0, 0.0, 0.0 }, { 0.0, 0.0, 1.0, 0.0 } };
    static readonly double[,] Rkf = { { Sx * Sx, 0.0 }, { 0.0, Sphi * Sphi } };
    static readonly double[] X0True = { 0.0, 0.0, 0.2, 0.0 };   // true initial state, every run

    // ---------- small matrix helpers (dense 2D arrays, no NuGet) ----------
    static double[,] Mul(double[,] A, double[,] B)
    {
        int n = A.GetLength(0), m = B.GetLength(1), p = A.GetLength(1);
        var C = new double[n, m];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < m; j++)
            {
                double s = 0.0;
                for (int k = 0; k < p; k++) s += A[i, k] * B[k, j];
                C[i, j] = s;
            }
        return C;
    }
    static double[] MulV(double[,] A, double[] x)
    {
        int n = A.GetLength(0), p = A.GetLength(1);
        var y = new double[n];
        for (int i = 0; i < n; i++)
        {
            double s = 0.0;
            for (int k = 0; k < p; k++) s += A[i, k] * x[k];
            y[i] = s;
        }
        return y;
    }
    static double[,] Transpose(double[,] A)
    {
        int n = A.GetLength(0), m = A.GetLength(1);
        var T = new double[m, n];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) T[j, i] = A[i, j];
        return T;
    }
    static double[,] Add(double[,] A, double[,] B)
    {
        int n = A.GetLength(0), m = A.GetLength(1);
        var C = new double[n, m];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) C[i, j] = A[i, j] + B[i, j];
        return C;
    }
    static double[,] Sub(double[,] A, double[,] B)
    {
        int n = A.GetLength(0), m = A.GetLength(1);
        var C = new double[n, m];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) C[i, j] = A[i, j] - B[i, j];
        return C;
    }
    static double[,] Identity(int n)
    {
        var I = new double[n, n];
        for (int i = 0; i < n; i++) I[i, i] = 1.0;
        return I;
    }
    static double Frobenius(double[,] A)
    {
        double s = 0.0;
        foreach (double v in A) s += v * v;
        return Math.Sqrt(s);
    }
    static double MaxAbsDiff(double[,] A, double[,] B)
    {
        double m = 0.0;
        for (int i = 0; i < A.GetLength(0); i++)
            for (int j = 0; j < A.GetLength(1); j++) m = Math.Max(m, Math.Abs(A[i, j] - B[i, j]));
        return m;
    }
    static double Trace(double[,] A)
    {
        double s = 0.0;
        for (int i = 0; i < A.GetLength(0); i++) s += A[i, i];
        return s;
    }

    // ---------- plant ----------
    static double[] Rhs(double[] x, double u)
    {
        // Nonlinear right-hand side f(x,u), u = TOTAL cart force (control + disturbance).
        double s = Math.Sin(x[2]), c = Math.Cos(x[2]);
        double den = Mm + Mpole * s * s;
        double ddx = (u + Mpole * Lel * x[3] * x[3] * s - Mpole * Grav * s * c) / den;
        double ddphi = (-c * (u + Mpole * Lel * x[3] * x[3] * s) + (Mm + Mpole) * Grav * s) / (Lel * den);
        return new[] { x[1], ddx, x[3], ddphi };
    }

    static double[] Rk4(double[] x, double u, double dt)
    {
        // One fixed-step RK4 step with ZOH control (u held constant over the step).
        double[] k1 = Rhs(x, u);
        double[] k2 = Rhs(AddV(x, ScaleV(k1, 0.5 * dt)), u);
        double[] k3 = Rhs(AddV(x, ScaleV(k2, 0.5 * dt)), u);
        double[] k4 = Rhs(AddV(x, ScaleV(k3, dt)), u);
        var y = new double[4];
        for (int i = 0; i < 4; i++) y[i] = x[i] + dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
        return y;
    }
    static double[] AddV(double[] a, double[] b) { var r = new double[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = a[i] + b[i]; return r; }
    static double[] ScaleV(double[] a, double s) { var r = new double[a.Length]; for (int i = 0; i < a.Length; i++) r[i] = a[i] * s; return r; }

    static double[,] JacNumeric(double[] x, double u, double h = 1e-6)
    {
        // Central-difference Jacobian of rhs at (x, u); used by the EKF (and check V1).
        var F = new double[4, 4];
        for (int j = 0; j < 4; j++)
        {
            var xp = (double[])x.Clone(); xp[j] += h;
            var xm = (double[])x.Clone(); xm[j] -= h;
            double[] fp = Rhs(xp, u), fm = Rhs(xm, u);
            for (int i = 0; i < 4; i++) F[i, j] = (fp[i] - fm[i]) / (2 * h);
        }
        return F;
    }

    // ---------- design path (identical to sec4_1) ----------
    static void LinearAB(out double[,] A, out double[] B)
    {
        A = new double[,] {
            { 0.0, 1.0, 0.0, 0.0 },
            { 0.0, 0.0, -Mpole * Grav / Mm, 0.0 },
            { 0.0, 0.0, 0.0, 1.0 },
            { 0.0, 0.0, (Mm + Mpole) * Grav / (Lel * Mm), 0.0 } };
        B = new[] { 0.0, 1.0 / Mm, 0.0, -1.0 / (Lel * Mm) };
    }

    static void Discretize(double[,] A, double[] B, out double[,] Ad, out double[] Bd, out double[,] Qd, out double Rd)
    {
        // ZOH discretization by the 2nd-order Taylor truncation (fixed design formulas).
        var A2 = Mul(A, A);
        Ad = new double[4, 4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                Ad[i, j] = (i == j ? 1.0 : 0.0) + Ts * A[i, j] + 0.5 * Ts * Ts * A2[i, j];
        var Ab = MulV(A, B);
        Bd = new double[4];
        for (int i = 0; i < 4; i++) Bd[i] = Ts * B[i] + 0.5 * Ts * Ts * Ab[i];
        var AtQ = Mul(Transpose(A), Qm);
        var QAt = Mul(Qm, A);
        Qd = new double[4, 4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                Qd[i, j] = Ts * Qm[i, j] + 0.5 * Ts * Ts * (AtQ[i, j] + QAt[i, j]);
        Rd = Ts * Rr;
    }

    static double[,] Dare(double[,] Ad, double[] Bd, double[,] Qd, double Rd, out double[] K, out int itersOut)
    {
        // Discrete DARE by value iteration from P=0. Converges monotonically to the
        // stabilizing solution provided (Ad,Bd) is stabilizable and (Ad, Qd^0.5)
        // detectable; callers verify the tolerance (iters < Nric), the DARE residual
        // (V2), and rho(Ad - Bd K) (V3, printed by the Python/Julia versions).
        var P = new double[4, 4];
        double[] kn = null;
        int iters = 0;
        for (int it = 0; it < Nric; it++)
        {
            iters++;
            // row vector Bd' P
            var btp = new double[4];
            for (int j = 0; j < 4; j++)
            {
                double s = 0.0;
                for (int i = 0; i < 4; i++) s += Bd[i] * P[i, j];
                btp[j] = s;
            }
            double S = Rd;
            for (int j = 0; j < 4; j++) S += btp[j] * Bd[j];
            kn = new double[4];
            for (int j = 0; j < 4; j++)
            {
                double s = 0.0;
                for (int k = 0; k < 4; k++) s += btp[k] * Ad[k, j];
                kn[j] = s / S;
            }
            // Pn = Qd + (Ad' P)(Ad - Bd K)
            var atp = Mul(Transpose(Ad), P);
            var adbdk = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    adbdk[i, j] = Ad[i, j] - Bd[i] * kn[j];
            var Pn = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                {
                    double s = Qd[i, j];
                    for (int k = 0; k < 4; k++) s += atp[i, k] * adbdk[k, j];
                    Pn[i, j] = s;
                }
            double err = Frobenius(Sub(Pn, P)) / Math.Max(Frobenius(P), 1e-300);
            P = Pn;
            if (err < 1e-12) break;
        }
        var btp2 = new double[4];
        for (int j = 0; j < 4; j++)
        {
            double s = 0.0;
            for (int i = 0; i < 4; i++) s += Bd[i] * P[i, j];
            btp2[j] = s;
        }
        double S2 = Rd;
        for (int j = 0; j < 4; j++) S2 += btp2[j] * Bd[j];
        K = new double[4];
        for (int j = 0; j < 4; j++)
        {
            double s = 0.0;
            for (int k = 0; k < 4; k++) s += btp2[k] * Ad[k, j];
            K[j] = s / S2;
        }
        itersOut = iters;
        return P;
    }

    // ---------- estimators ----------
    static void KfUpdate(double[] xhatm, double[,] Pm, double y1, double y2, out double[] xhat, out double[,] P, out double asym)
    {
        // Standard KF/EKF measurement update with the fixed C and R_kf.
        var S2 = Add(Mul(Mul(CC, Pm), Transpose(CC)), Rkf);
        double det = S2[0, 0] * S2[1, 1] - S2[0, 1] * S2[1, 0];
        var invS = new double[2, 2];               // analytic 2x2 inverse
        invS[0, 0] = S2[1, 1] / det; invS[0, 1] = -S2[0, 1] / det;
        invS[1, 0] = -S2[1, 0] / det; invS[1, 1] = S2[0, 0] / det;
        var Kg = Mul(Mul(Pm, Transpose(CC)), invS);
        var cx = MulV(CC, xhatm);
        var innov = new[] { y1 - cx[0], y2 - cx[1] };
        xhat = new double[4];
        for (int i = 0; i < 4; i++) xhat[i] = xhatm[i] + Kg[i, 0] * innov[0] + Kg[i, 1] * innov[1];
        P = Mul(Sub(Identity(4), Mul(Kg, CC)), Pm);
        asym = MaxAbsDiff(P, Transpose(P));
    }

    static double[][] SimulateRun(double[] dist, double[] xn, double[] phin, double[,] Ad, double[] Bd, double[] K, double[,] Wd)
    {
        // One Monte-Carlo run: true plant + KF loop + EKF loop on identical noise.
        var res = new double[2][];
        for (int est = 0; est < 2; est++)
        {
            double[] x = (double[])X0True.Clone();
            double[] xhat = new double[4];
            double[,] P = Identity(4);
            double J = 0.0, sx = 0.0, sph = 0.0, asymMax = 0.0, traceMin = double.PositiveInfinity;
            int nrm = 0;
            for (int k = 0; k < Nsteps; k++)
            {
                double uRaw = -(K[0] * xhat[0] + K[1] * xhat[1] + K[2] * xhat[2] + K[3] * xhat[3]);
                J += Ts * (Qxx(x) + Rr * uRaw * uRaw);
                double u = Math.Clamp(uRaw, -Usat, Usat);   // applied control (post-saturation)
                x = Rk4(x, u + dist[k], Ts);                // true plant with the disturbance
                double y1 = x[0] + xn[k], y2 = x[2] + phin[k];  // noisy measurement of x and phi
                double[] xhatm; double[,] Pm;
                if (est == 0)
                {
                    xhatm = MulV(Ad, xhat);
                    for (int i = 0; i < 4; i++) xhatm[i] += Bd[i] * u;
                    Pm = Add(Mul(Mul(Ad, P), Transpose(Ad)), Wd);
                }
                else
                {
                    xhatm = Rk4(xhat, u, Ts);               // nonlinear prediction, ZOH control
                    double[,] F = JacNumeric(xhatm, u);     // Jacobian AT THE PREDICTED state
                    var FF = Mul(F, F);
                    var Fd = new double[4, 4];
                    for (int i = 0; i < 4; i++)
                        for (int j = 0; j < 4; j++)
                            Fd[i, j] = (i == j ? 1.0 : 0.0) + Ts * F[i, j] + 0.5 * Ts * Ts * FF[i, j];
                    Pm = Add(Mul(Mul(Fd, P), Transpose(Fd)), Wd);
                }
                KfUpdate(xhatm, Pm, y1, y2, out xhat, out P, out double asym);
                asymMax = Math.Max(asymMax, asym);
                for (int s = 0; s < PSamples.Length; s++)
                    if (k + 1 == PSamples[s])
                    {
                        // no own eigen solver: trace > 0 is the positivity proxy (see header note)
                        traceMin = Math.Min(traceMin, Trace(P));
                    }
                if (k + 1 >= Krmse)                          // estimation error over t >= 1 s
                {
                    double ex = x[0] - xhat[0], eph = x[2] - xhat[2];
                    sx += ex * ex; sph += eph * eph; nrm++;
                }
            }
            res[est] = new[] { Math.Sqrt(sx / nrm), Math.Sqrt(sph / nrm), J, asymMax, traceMin, 0.0 };
        }
        return res;
    }
    static double Qxx(double[] x)
    {
        double s = 0.0;
        for (int i = 0; i < 4; i++)
        {
            double r = 0.0;
            for (int j = 0; j < 4; j++) r += Qm[i, j] * x[j];
            s += x[i] * r;
        }
        return s;
    }

    // ---------- ensemble, aggregation, output ----------
    static double[][][] RunEnsemble(double[][][] noise, double[,] Ad, double[] Bd, double[] K, double[,] Wd, int workers)
    {
        // The parallel unit: one full 32-run ensemble (deterministic for any worker count).
        var kf = new double[Mruns][];
        var ekf = new double[Mruns][];
        Parallel.For(0, Mruns, new ParallelOptions { MaxDegreeOfParallelism = workers }, r =>
        {
            var two = SimulateRun(noise[r][0], noise[r][1], noise[r][2], Ad, Bd, K, Wd);
            kf[r] = two[0];
            ekf[r] = two[1];
        });
        return new[] { kf, ekf };
    }

    static Dictionary<string, double> Aggregate(double[][] mets)
    {
        // Checksums/aggregates over the ensemble (sums and means in run order).
        var a = new Dictionary<string, double>();
        double sx = 0, sx2 = 0, sp = 0, sp2 = 0, sJ = 0, asym = 0, trMin = double.PositiveInfinity;
        for (int r = 0; r < Mruns; r++)
        {
            sx += mets[r][0]; sp += mets[r][1]; sJ += mets[r][2];
            sx2 += mets[r][0] * mets[r][0]; sp2 += mets[r][1] * mets[r][1];
            asym = Math.Max(asym, mets[r][3]);
            trMin = Math.Min(trMin, mets[r][4]);
        }
        double mx = sx / Mruns, mp = sp / Mruns;
        a["rmse_x_sum"] = sx;
        a["rmse_x_mean"] = mx;
        a["rmse_x_std"] = Math.Sqrt(sx2 / Mruns - mx * mx);
        a["rmse_phi_sum"] = sp;
        a["rmse_phi_mean"] = mp;
        a["rmse_phi_std"] = Math.Sqrt(sp2 / Mruns - mp * mp);
        a["J_mean"] = sJ / Mruns;
        a["asym_max"] = asym;
        a["trace_min"] = trMin;
        return a;
    }

    static string SciE(double v)
    {
        // Python-style %.3e: 2.546e-17 (lowercase, no leading zero in the exponent).
        string s = v.ToString("E3", CultureInfo.InvariantCulture).ToLowerInvariant();
        return s.Replace("e-0", "e-").Replace("e+0", "e+");
    }
    static string F12(double v) { return v.ToString("F12", CultureInfo.InvariantCulture); }
    static string Sci12(double v) { return v.ToString("E12", CultureInfo.InvariantCulture); }

    static void PrintChecksums(Dictionary<string, double> akf, Dictionary<string, double> aekf)
    {
        foreach (var tag in new[] { "kf", "ekf" })
        {
            var a = tag == "kf" ? akf : aekf;
            Console.WriteLine(FormattableString.Invariant($"rmse_x_sum_{tag}={F12(a["rmse_x_sum"])}"));
            Console.WriteLine(FormattableString.Invariant($"rmse_phi_sum_{tag}={F12(a["rmse_phi_sum"])}"));
            Console.WriteLine(FormattableString.Invariant($"J_mean_{tag}={F12(a["J_mean"])}"));
            Console.WriteLine(FormattableString.Invariant($"rmse_x_mean_{tag}={F12(a["rmse_x_mean"])}"));
            Console.WriteLine(FormattableString.Invariant($"rmse_x_std_{tag}={F12(a["rmse_x_std"])}"));
            Console.WriteLine(FormattableString.Invariant($"rmse_phi_mean_{tag}={F12(a["rmse_phi_mean"])}"));
            Console.WriteLine(FormattableString.Invariant($"rmse_phi_std_{tag}={F12(a["rmse_phi_std"])}"));
            Console.WriteLine(FormattableString.Invariant($"asym_max_{tag}={SciE(a["asym_max"])}"));
            Console.WriteLine(FormattableString.Invariant($"trace_min_{tag}={SciE(a["trace_min"])}"));
        }
    }

    static double[][][] LoadNoise(string dir)
    {
        // Shared noise realizations from the CSV files (generated once by gen_noise.py).
        var noise = new double[Mruns][][];
        for (int r = 0; r < Mruns; r++)
        {
            string tag = (r + 1).ToString("00", CultureInfo.InvariantCulture);
            var dlines = File.ReadAllLines(Path.Combine(dir, $"run{tag}_dist.csv"));
            var dist = new double[Nsteps];
            for (int k = 0; k < Nsteps; k++) dist[k] = double.Parse(dlines[k + 1], CultureInfo.InvariantCulture);
            var mlines = File.ReadAllLines(Path.Combine(dir, $"run{tag}_meas.csv"));
            var xn = new double[Nsteps]; var phin = new double[Nsteps];
            for (int k = 0; k < Nsteps; k++)
            {
                string[] parts = mlines[k + 1].Split(',');
                xn[k] = double.Parse(parts[0], CultureInfo.InvariantCulture);
                phin[k] = double.Parse(parts[1], CultureInfo.InvariantCulture);
            }
            noise[r] = new[] { dist, xn, phin };
        }
        return noise;
    }

    static void WriteCsv(string path, double[][] kf, double[][] ekf)
    {
        using var w = new StreamWriter(path);
        w.WriteLine("run,rmse_x_kf,rmse_phi_kf,J_kf,rmse_x_ekf,rmse_phi_ekf,J_ekf");
        for (int r = 0; r < Mruns; r++)
            w.WriteLine(FormattableString.Invariant(
                $"{r + 1},{Sci12(kf[r][0])},{Sci12(kf[r][1])},{Sci12(kf[r][2])},{Sci12(ekf[r][0])},{Sci12(ekf[r][1])},{Sci12(ekf[r][2])}"));
    }

    static void WriteSummary(string path, double[] K, double PSum, int iters, double v1, double v2,
                             Dictionary<string, double> akf, Dictionary<string, double> aekf,
                             double[][] kf, double[][] ekf)
    {
        using var w = new StreamWriter(path);
        w.WriteLine("{");
        w.WriteLine(FormattableString.Invariant($"  \"checks\": {{\"V1\": {SciE(v1)}, \"V2\": {SciE(v2)}, \"riccati_iters\": {iters}}},"));
        w.WriteLine(FormattableString.Invariant($"  \"K_baseline\": [{Sci12(K[0])}, {Sci12(K[1])}, {Sci12(K[2])}, {Sci12(K[3])}],"));
        w.WriteLine(FormattableString.Invariant($"  \"K_sum\": {F12(K[0] + K[1] + K[2] + K[3])},"));
        w.WriteLine(FormattableString.Invariant($"  \"P_sum\": {F12(PSum)},"));
        var sb = new System.Text.StringBuilder();
        foreach (var tag in new[] { "kf", "ekf" })
        {
            var a = tag == "kf" ? akf : aekf;
            sb.Append(FormattableString.Invariant($"  \"rmse_x_sum_{tag}\": {F12(a["rmse_x_sum"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"rmse_x_mean_{tag}\": {F12(a["rmse_x_mean"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"rmse_x_std_{tag}\": {F12(a["rmse_x_std"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"rmse_phi_sum_{tag}\": {F12(a["rmse_phi_sum"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"rmse_phi_mean_{tag}\": {F12(a["rmse_phi_mean"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"rmse_phi_std_{tag}\": {F12(a["rmse_phi_std"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"J_mean_{tag}\": {F12(a["J_mean"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"asym_max_{tag}\": {SciE(a["asym_max"])},\n"));
            sb.Append(FormattableString.Invariant($"  \"trace_min_{tag}\": {SciE(a["trace_min"])},\n"));
        }
        w.Write(sb.ToString());
        w.WriteLine("  \"per_run\": [");
        for (int r = 0; r < Mruns; r++)
            w.WriteLine(FormattableString.Invariant(
                $"    {{\"run\": {r + 1}, \"rmse_x_kf\": {Sci12(kf[r][0])}, \"rmse_phi_kf\": {Sci12(kf[r][1])}, \"J_kf\": {Sci12(kf[r][2])}, \"rmse_x_ekf\": {Sci12(ekf[r][0])}, \"rmse_phi_ekf\": {Sci12(ekf[r][1])}, \"J_ekf\": {Sci12(ekf[r][2])}}}{(r < Mruns - 1 ? "," : "")}"));
        w.WriteLine("  ]");
        w.WriteLine("}");
    }

    static void Main(string[] args)
    {
        bool bench = args.Length > 0 && args[0] == "bench";
        int workers = 1;
        if (!bench && args.Length > 0) int.TryParse(args[0], out workers);
        int maxWorkers = bench && args.Length > 1 ? int.Parse(args[1]) : 24;

        // Design path identical to sec4_1: analytic linearization -> Taylor-2 ZOH -> DARE.
        LinearAB(out double[,] A, out double[] B);
        double v1 = MaxAbsDiff(A, JacNumeric(new double[4], 0.0));
        Discretize(A, B, out double[,] Ad, out double[] Bd, out double[,] Qd, out double Rd);
        double[,] P = Dare(Ad, Bd, Qd, Rd, out double[] K, out int iters);
        // V2 residual: ||Qd + Ad'P Ad - P - Ad'P Bd K||_F
        var atp = Mul(Transpose(Ad), P);
        var bdk = new double[4, 4];                  // outer product Bd * K
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                bdk[i, j] = Bd[i] * K[j];
        var v2m = Sub(Sub(Add(Qd, Mul(atp, Ad)), P), Mul(atp, bdk)); // Qd + Ad'PAd - P - Ad'PBdK
        double v2 = Frobenius(v2m);
        double kSum = K[0] + K[1] + K[2] + K[3];
        double pSum = 0.0;
        foreach (double v in P) pSum += v;
        Console.WriteLine(FormattableString.Invariant($"V1_linearization_max={SciE(v1)}"));
        Console.WriteLine(FormattableString.Invariant($"V2_riccati_residual={SciE(v2)}"));
        Console.WriteLine(FormattableString.Invariant($"riccati_iters={iters}"));
        Console.WriteLine(FormattableString.Invariant($"dare_tol_reached={(iters < Nric ? "true" : "false")}"));
        Console.WriteLine(FormattableString.Invariant($"K_sum={F12(kSum)} P_sum={F12(pSum)}"));

        // Disturbance input matrix G enters exactly like the control (G = B here).
        var ab = MulV(A, B);
        var Gd = new double[4];
        for (int i = 0; i < 4; i++) Gd[i] = Ts * B[i] + 0.5 * Ts * Ts * ab[i];
        var Wd = new double[4, 4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                Wd[i, j] = Sd * Sd * Ts * Gd[i] * Gd[j];

        double[][][] noise = LoadNoise(Path.Combine("results", "noise"));
        var res = RunEnsemble(noise, Ad, Bd, K, Wd, workers);
        var akf = Aggregate(res[0]);
        var aekf = Aggregate(res[1]);
        PrintChecksums(akf, aekf);
        Directory.CreateDirectory("results");
        WriteCsv(Path.Combine("results", "lqg_csharp_h2.csv"), res[0], res[1]);
        WriteSummary(Path.Combine("results", "summary_csharp_h2.json"), K, pSum, iters, v1, v2, akf, aekf, res[0], res[1]);

        if (bench)
        {
            Bench(noise, Ad, Bd, K, Wd, maxWorkers);
        }
    }

    static void Bench(double[][][] noise, double[,] Ad, double[] Bd, double[] K, double[,] Wd, int maxWorkers)
    {
        // Speedup benchmark: the parallel unit is one full 32-run ensemble;
        // workers in {1,2,4,8,12,16,20,24}, median of 3 reps, aggregate checksums asserted identical.
        var refRes = RunEnsemble(noise, Ad, Bd, K, Wd, 1);
        var refAgg = Aggregate(refRes[0]);
        var refEkf = Aggregate(refRes[1]);
        var rows = new List<(int w, double med, double[] s)>();
        foreach (int w in new[] { 1, 2, 4, 8, 12, 16, 20, 24 })
        {
            if (w > maxWorkers) continue;
            var samples = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                var res = RunEnsemble(noise, Ad, Bd, K, Wd, w);
                sw.Stop();
                samples[rep] = sw.Elapsed.TotalSeconds;
                var a1 = Aggregate(res[0]);
                var a2 = Aggregate(res[1]);
                if (a1["rmse_x_sum"] != refAgg["rmse_x_sum"] || a2["rmse_x_sum"] != refEkf["rmse_x_sum"] ||
                    a1["J_mean"] != refAgg["J_mean"] || a2["J_mean"] != refEkf["J_mean"])
                    throw new Exception($"checksum mismatch at workers={w}");
            }
            Array.Sort(samples);
            rows.Add((w, samples[1], samples));
            Console.WriteLine(FormattableString.Invariant($"bench workers={w} median_seconds={samples[1]:F6}"));
        }
        double med1 = rows[0].med;
        using var file = new StreamWriter(Path.Combine("results", "speedup_42_csharp_h2.csv"));
        file.WriteLine("workers,median_seconds,speedup,sample1,sample2,sample3");
        foreach (var (w, med, s) in rows)
            file.WriteLine(FormattableString.Invariant($"{w},{med:F6},{med1 / med:F6},{s[0]:F6},{s[1]:F6},{s[2]:F6}"));
    }
}
