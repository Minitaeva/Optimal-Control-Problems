// LQR extensions for the cart-pendulum: finite-horizon Riccati ("MPC-lite"),
// tracking LQR, and gain scheduling over the payload mass.
// Model and conventions: _work/ch04/SPEC.md sections 0, 1 and 4 (same plant as sec4_1).
// The discrete criterion J_d = sum (x' Qd x + u' Rd u) is a self-standing formulation;
// the exact ZOH discretization of the continuous criterion would add a state-control
// cross term, negligible at T_s = 0.01 and neglected here.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
// grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Linq;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

class Program
{
    const double M0 = 1.0, MPOLE = 0.1, L = 0.5, G = 9.81;
    const double USAT = 10.0, TS = 0.01;
    const int N_RIC = 20000, NFH = 500;
    const double T_SIM = 8.0;
    static readonly double[] MS = { 0.5, 0.75, 1.0, 1.25, 1.5, 2.0 };
    static readonly string ResultsDir =
        Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "results"));

    static double[] Q = { 1.0, 0.1, 10.0, 0.1 };          // diagonal
    static double[] QF = { 10.0, 1.0, 100.0, 1.0 };       // diagonal terminal

    static double[] MatVec(double[,] A, double[] x)
    {
        int n = x.Length; double[] r = new double[n];
        for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += A[i, j] * x[j]; r[i] = s; }
        return r;
    }
    static double[,] MatMul(double[,] A, double[,] B)
    {
        int n = A.GetLength(0), m = B.GetLength(1), k = A.GetLength(1);
        double[,] C = new double[n, m];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) { double s = 0; for (int t = 0; t < k; t++) s += A[i, t] * B[t, j]; C[i, j] = s; }
        return C;
    }
    static double[,] Trans(double[,] A)
    {
        int n = A.GetLength(0), m = A.GetLength(1); double[,] T = new double[m, n];
        for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) T[j, i] = A[i, j];
        return T;
    }

    static (double[,] A, double[] B) LinearAb(double m)
    {
        double[,] A = { { 0, 1, 0, 0 }, { 0, 0, -MPOLE * G / m, 0 }, { 0, 0, 0, 1 }, { 0, 0, (m + MPOLE) * G / (L * m), 0 } };
        double[] B = { 0, 1.0 / m, 0, -1.0 / (L * m) };
        return (A, B);
    }

    static (double[,] Ad, double[] Bd, double[,] Qd, double Rd) Discretize(double[,] A, double[] B, double ts)
    {
        double[,] A2 = MatMul(A, A);
        double[,] Ad = new double[4, 4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++)
                Ad[i, j] = (i == j ? 1.0 : 0.0) + ts * A[i, j] + 0.5 * ts * ts * A2[i, j];
        double[] AB = MatVec(A, B);
        double[] Bd = new double[4];
        for (int i = 0; i < 4; i++) Bd[i] = ts * B[i] + 0.5 * ts * ts * AB[i];
        // Qd = ts*Q + ts^2/2*(A'Q + Q A) as a FULL matrix (Q diagonal, A is not)
        double[,] Qd = new double[4, 4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
            {
                double s = A[j, i] * Q[j] + Q[i] * A[i, j]; // (A'Q + Q A)[i,j], Q diagonal
                Qd[i, j] = ts * (i == j ? Q[i] : 0.0) + 0.5 * ts * ts * s;
            }
        return (Ad, Bd, Qd, ts);
    }

    // Discrete DARE by value iteration from P = 0 (single input, R scalar).
    // Converges monotonically to the stabilizing solution provided (Ad,Bd) is
    // stabilizable and (Ad, Qd^0.5) detectable; every parameter set is verified.
    static (double[,] P, double[] K, int iters) Dare(double[,] Ad, double[] Bd, double[,] Qd, double Rd)
    {
        double[,] P = new double[4, 4];
        int it = N_RIC;
        for (int k = 0; k < N_RIC; k++)
        {
            it = k + 1;
            double[] PB = MatVec(P, Bd);
            double S = Rd;
            for (int i = 0; i < 4; i++) S += Bd[i] * PB[i];
            double[,] PAd = MatMul(P, Ad);
            double[] K = new double[4];
            for (int i = 0; i < 4; i++) { double s = 0; for (int j = 0; j < 4; j++) s += Bd[j] * PAd[j, i]; K[i] = s / S; }
            double[,] M = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    M[i, j] = Ad[i, j];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) M[i, j] -= Bd[i] * K[j];
            double[,] Pn = MatMul(Trans(Ad), MatMul(P, M));
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    Pn[i, j] += Qd[i, j];
            // The DARE solution is symmetric; enforce it so rounding asymmetry
            // (amplified by lambda_unstable*lambda_slow > 1) cannot destabilize the iteration.
            for (int i = 0; i < 4; i++)
                for (int j = i + 1; j < 4; j++)
                {
                    double avg = 0.5 * (Pn[i, j] + Pn[j, i]);
                    Pn[i, j] = avg; Pn[j, i] = avg;
                }
            double num = 0, den = 0;
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { double d = Pn[i, j] - P[i, j]; num += d * d; den += P[i, j] * P[i, j]; }
            P = Pn;
            if (Math.Sqrt(num) < 1e-12 * Math.Max(Math.Sqrt(den), 1e-300)) break;
        }
        double[] PBf = MatVec(P, Bd);
        double Sf = Rd;
        for (int i = 0; i < 4; i++) Sf += Bd[i] * PBf[i];
        double[,] PAdf = MatMul(P, Ad);
        double[] Kf = new double[4];
        for (int i = 0; i < 4; i++) { double s = 0; for (int j = 0; j < 4; j++) s += Bd[j] * PAdf[j, i]; Kf[i] = s / Sf; }
        return (P, Kf, it);
    }

    static (double[][] P, double[][] K) FiniteHorizon(double[,] Ad, double[] Bd, double[,] Qd, double Rd, double tsQFdiag, double[] qf)
    {
        double[][] P = new double[NFH + 1][];
        double[][] K = new double[NFH][];
        P[NFH] = new double[16];
        for (int i = 0; i < 4; i++) P[NFH][i * 4 + i] = tsQFdiag * qf[i];
        for (int k = NFH - 1; k >= 0; k--)
        {
            double[,] Pk1 = ToMat(P[k + 1]);
            double[] PB = MatVec(Pk1, Bd);
            double S = Rd; for (int i = 0; i < 4; i++) S += Bd[i] * PB[i];
            double[,] PAd = MatMul(Pk1, Ad);
            double[] Kk = new double[4];
            for (int i = 0; i < 4; i++) { double s = 0; for (int j = 0; j < 4; j++) s += Bd[j] * PAd[j, i]; Kk[i] = s / S; }
            K[k] = Kk;
            double[,] AdPAd = MatMul(Trans(Ad), PAd);
            double[] z = new double[4];
            for (int i = 0; i < 4; i++) { double s = 0; for (int j = 0; j < 4; j++) s += Ad[j, i] * PB[j]; z[i] = s; }
            double[,] Pn = new double[4, 4];
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    Pn[i, j] = AdPAd[i, j] - z[i] * z[j] / S;
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    Pn[i, j] += Qd[i, j];
            P[k] = ToArr(Pn);
        }
        return (P, K);
    }

    static double[,] ToMat(double[] a)
    {
        double[,] M = new double[4, 4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) M[i, j] = a[i * 4 + j];
        return M;
    }
    static double[] ToArr(double[,] M)
    {
        double[] a = new double[16];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[i * 4 + j] = M[i, j];
        return a;
    }

    static double[] Rhs(double[] x, double u, double m)
    {
        double s = Math.Sin(x[2]), c = Math.Cos(x[2]);
        double den = m + MPOLE * s * s;
        double ddx = (u + MPOLE * L * x[3] * x[3] * s - MPOLE * G * s * c) / den;
        double ddphi = (-c * (u + MPOLE * L * x[3] * x[3] * s) + (m + MPOLE) * G * s) / (L * den);
        return new double[] { x[1], ddx, x[3], ddphi };
    }
    static double[] Rk4(double[] x, double u, double dt, double m)
    {
        double[] k1 = Rhs(x, u, m);
        double[] x2 = new double[4]; for (int i = 0; i < 4; i++) x2[i] = x[i] + 0.5 * dt * k1[i];
        double[] k2 = Rhs(x2, u, m);
        double[] x3 = new double[4]; for (int i = 0; i < 4; i++) x3[i] = x[i] + 0.5 * dt * k2[i];
        double[] k3 = Rhs(x3, u, m);
        double[] x4 = new double[4]; for (int i = 0; i < 4; i++) x4[i] = x[i] + dt * k3[i];
        double[] k4 = Rhs(x4, u, m);
        double[] r = new double[4];
        for (int i = 0; i < 4; i++) r[i] = x[i] + dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0;
        return r;
    }

    // kfun(x, k) -> raw control; mseq(k) -> cart mass at step k.
    // Returns (xs[n,4] flat, us[n], J).
    static (double[] xs, double[] us, double J) Simulate(Func<double[], int, double> kfun,
        Func<int, double> mseq, double[] x0, double tEnd)
    {
        int n = (int)Math.Round(tEnd / TS) + 1;
        double[] xs = new double[4 * n], us = new double[n];
        double[] x = (double[])x0.Clone(); double J = 0;
        for (int i = 0; i < 4; i++) xs[i] = x[i];
        for (int k = 0; k < n - 1; k++)
        {
            double uRaw = kfun(x, k);
            double q = 0; for (int i = 0; i < 4; i++) q += x[i] * Q[i] * x[i];
            J += TS * (q + uRaw * uRaw);
            double u = Math.Max(-USAT, Math.Min(USAT, uRaw));
            x = Rk4(x, u, TS, mseq(k));
            for (int i = 0; i < 4; i++) xs[4 * (k + 1) + i] = x[i];
            us[k] = uRaw;
        }
        return (xs, us, J);
    }

    static double Halton(int i, int b)
    {
        double h = 0, f = 1;
        while (i > 0) { f /= b; h += f * (i % b); i /= b; }
        return h;
    }

    static string F12(double v) => FormattableString.Invariant($"{v:F12}");
    static string E12(double v) => FormattableString.Invariant($"{v:E12}");

    static double KinfSum = double.NaN;

    static void Main(string[] args)
    {
        Directory.CreateDirectory(ResultsDir);
        if (args.Length > 0 && args[0] == "dump")
        {
            var (A0d, B0d) = LinearAb(M0);
            var (Add, Bdd, Qdd, Rdd) = Discretize(A0d, B0d, TS);
            Console.Error.WriteLine("Ad=" + string.Join(";", Add.Cast<double>().Select(v => v.ToString("E17", CultureInfo.InvariantCulture))));
            Console.Error.WriteLine("Bd=" + string.Join(";", Bdd.Select(v => v.ToString("E17", CultureInfo.InvariantCulture))));
            Console.Error.WriteLine("Qd=" + string.Join(";", Qdd.Cast<double>().Select(v => v.ToString("E17", CultureInfo.InvariantCulture))));
            Console.Error.WriteLine(FormattableString.Invariant($"Rd={Rdd:E17}"));
            return;
        }
        if (args.Length > 0 && args[0] == "bench") { Bench(args.Length > 1 ? int.Parse(args[1]) : 1); return; }

        var (_, B0) = LinearAb(M0);
        var (Ad, Bd, Qd, Rd) = Discretize(LinearAb(M0).A, B0, TS);
        var (Pinf, Kinf, _) = Dare(Ad, Bd, Qd, Rd);
        double ksum = 0; foreach (double v in Kinf) ksum += v;
        KinfSum = ksum;
        Console.WriteLine(FormattableString.Invariant($"K_inf_sum={F12(ksum)}"));

        // ---- Part 1: finite-horizon Riccati ("MPC-lite") ----
        var (P, K) = FiniteHorizon(Ad, Bd, Qd, Rd, TS, QF);
        double dK = 0;
        for (int k = 0; k < NFH; k++)
        {
            double s = 0;
            for (int i = 0; i < 4; i++) s += (K[k][i] - Kinf[i]) * (K[k][i] - Kinf[i]);
            dK = Math.Max(dK, Math.Sqrt(s));
        }
        Console.WriteLine(FormattableString.Invariant($"fh_P0_sum={F12(Sum(P[0]))}"));
        Console.WriteLine(FormattableString.Invariant($"fh_K_first=[{F15(K[0][0])},{F15(K[0][1])},{F15(K[0][2])},{F15(K[0][3])}]"));
        Console.WriteLine(FormattableString.Invariant($"fh_K_last=[{F15(K[NFH-1][0])},{F15(K[NFH-1][1])},{F15(K[NFH-1][2])},{F15(K[NFH-1][3])}]"));
        Console.WriteLine(FormattableString.Invariant($"fh_max_dK={F12(dK)}"));
        double[] x0 = { 0, 0, 0.2, 0 };
        var (_, _, Ja) = Simulate((x, k) => -Dot(Kinf, x), k => M0, x0, 5.0);
        var (xsB, _, Jb) = Simulate((x, k) => -Dot(K[Math.Min(k, NFH - 1)], x), k => M0, x0, 5.0);
        var (xsA2, _, _) = Simulate((x, k) => -Dot(Kinf, x), k => M0, x0, 5.0);
        var (_, _, Jc) = Simulate((x, k) => -Dot(K[0], x), k => M0, x0, 5.0);
        var (xsC2, _, _) = Simulate((x, k) => -Dot(K[0], x), k => M0, x0, 5.0);
        Console.WriteLine(FormattableString.Invariant($"fh_J_inf={F12(Ja)} fh_J_tv={F12(Jb)} fh_J_receding={F12(Jc)}"));
        using (var w = new StreamWriter(Path.Combine(ResultsDir, "traj_fh_csharp_h2.csv")))
        {
            w.WriteLine("time,x,dotx,phi,dotphi,phi_inf,phi_rec");
            for (int k = 0; k < 501; k++)
                w.WriteLine(FormattableString.Invariant($"{E12(k * TS)},{E12(xsB[4*k])},{E12(xsB[4*k+1])},{E12(xsB[4*k+2])},{E12(xsB[4*k+3])},{E12(xsA2[4*k+2])},{E12(xsC2[4*k+2])}"));
        }

        // ---- Part 2: tracking LQR ----
        var (xsT, usT, _) = Simulate((x, k) =>
        {
            double t = k * TS;
            double[] xr = { 0.5 * Math.Sin(0.5 * t), 0.25 * Math.Cos(0.5 * t), 0, 0 };
            return -Dot(Kinf, Sub(x, xr)) + M0 * (-0.125 * Math.Sin(0.5 * t));
        }, k => M0, new double[] { 0.3, 0, 0, 0 }, 20.0);
        double Jtrack = 0;
        double maxPhi = 0;
        for (int k = 0; k < 2001; k++)
        {
            double t = k * TS;
            double e = xsT[4 * k] - 0.5 * Math.Sin(0.5 * t);
            Jtrack += e * e * TS;
            maxPhi = Math.Max(maxPhi, Math.Abs(xsT[4 * k + 2]));
        }
        Console.WriteLine(FormattableString.Invariant($"track_J={F12(Jtrack)} track_max_phi={F12(maxPhi)} track_x_final={F12(xsT[4*2000])}"));
        using (var w = new StreamWriter(Path.Combine(ResultsDir, "traj_track_csharp_h2.csv")))
        {
            w.WriteLine("time,x,dotx,phi,dotphi,u");
            for (int k = 0; k < 2001; k++)
                w.WriteLine(FormattableString.Invariant($"{E12(k * TS)},{E12(xsT[4*k])},{E12(xsT[4*k+1])},{E12(xsT[4*k+2])},{E12(xsT[4*k+3])},{E12(usT[k])}"));
        }

        // ---- Part 3: gain scheduling over payload mass ----
        double[][] fam = new double[MS.Length][];
        for (int i = 0; i < MS.Length; i++)
        {
            var (Am, Bm) = LinearAb(MS[i]);
            var (Adm, Bdm, Qdm, Rdm) = Discretize(Am, Bm, TS);
            fam[i] = Dare(Adm, Bdm, Qdm, Rdm).K;
        }
        double Kfam = 0; foreach (var Kk in fam) foreach (double v in Kk) Kfam += v;
        Console.WriteLine(FormattableString.Invariant($"sched_K_family_sum={F12(Kfam)}"));

        Func<double, double[]> Ksched = m =>
        {
            if (m <= MS[0]) return fam[0];
            if (m >= MS[MS.Length - 1]) return fam[MS.Length - 1];
            for (int i = 0; i < MS.Length - 1; i++)
                if (MS[i] <= m && m <= MS[i + 1])
                {
                    double w = (m - MS[i]) / (MS[i + 1] - MS[i]);
                    double[] r = new double[4];
                    for (int j = 0; j < 4; j++) r[j] = (1 - w) * fam[i][j] + w * fam[i + 1][j];
                    return r;
                }
            return fam[MS.Length - 1];
        };
        Func<int, double> mseq = k => { double t = k * TS; return (2.0 <= t && t < 4.0) ? 2.0 : (t >= 4.0 ? 0.5 : 1.0); };
        var (xsF, _, Jfix) = Simulate((x, k) => -Dot(Kinf, x), mseq, new double[] { 0, 0, 0.2, 0 }, T_SIM);
        var (xsS, _, Jsch) = Simulate((x, k) => -Dot(Ksched(mseq(k)), x), mseq, new double[] { 0, 0, 0.2, 0 }, T_SIM);
        double mpf = 0, mps = 0;
        for (int k = 0; k < 801; k++) { mpf = Math.Max(mpf, Math.Abs(xsF[4*k+2])); mps = Math.Max(mps, Math.Abs(xsS[4*k+2])); }
        Console.WriteLine(FormattableString.Invariant($"sched_J_fixed={F12(Jfix)} sched_J_scheduled={F12(Jsch)} sched_max_phi_fixed={F12(mpf)} sched_max_phi_sched={F12(mps)}"));
        using (var w = new StreamWriter(Path.Combine(ResultsDir, "traj_sched_csharp_h2.csv")))
        {
            w.WriteLine("time,x,dotx,phi,dotphi,phi_sched");
            for (int k = 0; k < 801; k++)
                w.WriteLine(FormattableString.Invariant($"{E12(k * TS)},{E12(xsF[4*k])},{E12(xsF[4*k+1])},{E12(xsF[4*k+2])},{E12(xsF[4*k+3])},{E12(xsS[4*k+2])}"));
        }
        using (var w = new StreamWriter(Path.Combine(ResultsDir, "sched_gains_csharp_h2.csv")))
        {
            w.WriteLine("M,K1,K2,K3,K4");
            for (int i = 0; i < MS.Length; i++)
                w.WriteLine(FormattableString.Invariant($"{MS[i].ToString(CultureInfo.InvariantCulture)},{E12(fam[i][0])},{E12(fam[i][1])},{E12(fam[i][2])},{E12(fam[i][3])}"));
        }
        double mc = 0;
        for (int i = 1; i <= 32; i++)
        {
            double phi0 = 0.05 + 0.25 * Halton(i, 2);
            mc += Simulate((x, k) => -Dot(Ksched(mseq(k)), x), mseq, new double[] { 0, 0, phi0, 0 }, T_SIM).J;
        }
        Console.WriteLine(FormattableString.Invariant($"sched_mc_J_sum={F12(mc)}"));

        File.WriteAllText(Path.Combine(ResultsDir, "summary_csharp_h2.json"),
            "{\n" +
            FormattableString.Invariant($" \"K_inf_sum\": {F12(ksum)},\n") +
            FormattableString.Invariant($" \"fh\": {{\"J_inf\": {F12(Ja)}, \"J_tv\": {F12(Jb)}, \"J_receding\": {F12(Jc)}}},\n") +
            FormattableString.Invariant($" \"track\": {{\"J\": {F12(Jtrack)}, \"max_phi\": {F12(maxPhi)}}},\n") +
            FormattableString.Invariant($" \"sched\": {{\"K_family_sum\": {F12(Kfam)}, \"J_fixed\": {F12(Jfix)}, \"J_scheduled\": {F12(Jsch)}, \"mc_J_sum\": {F12(mc)}}}\n") +
            "}\n");
    }

    static void Bench(int workers)
    {
        Directory.CreateDirectory(ResultsDir);
        int[] ws = { 1, 2, 4, 8, 12, 16, 20, 24 };
        var medians = new double[ws.Length];
        var all = new double[ws.Length][];
        double checksum = 0;
        for (int iw = 0; iw < ws.Length; iw++)
        {
            var times = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                double[] sums = new double[MS.Length];
                var t0 = System.Diagnostics.Stopwatch.StartNew();
                Parallel.For(0, MS.Length, new ParallelOptions { MaxDegreeOfParallelism = ws[iw] }, i =>
                {
                    var (Am, Bm) = LinearAb(MS[i]);
                    var (Adm, Bdm, Qdm, Rdm) = Discretize(Am, Bm, TS);
                    var K = Dare(Adm, Bdm, Qdm, Rdm).K;
                    double s = 0; foreach (double v in K) s += v;
                    sums[i] = s;
                });
                t0.Stop();
                times[rep] = t0.Elapsed.TotalSeconds;
                checksum = 0; foreach (double s in sums) checksum += s;
            }
            Array.Sort(times);
            all[iw] = times;
            medians[iw] = times[1];
        }
        using (var w = new StreamWriter(Path.Combine(ResultsDir, "speedup_44_csharp_h2.csv")))
        {
            w.WriteLine("workers,median_seconds,speedup,sample1,sample2,sample3");
            for (int iw = 0; iw < ws.Length; iw++)
                w.WriteLine(FormattableString.Invariant($"{ws[iw]},{medians[iw]:F6},{medians[0] / medians[iw]:F6},{all[iw][0]:F6},{all[iw][1]:F6},{all[iw][2]:F6}"));
        }
        Console.WriteLine(FormattableString.Invariant($"bench_done checksum={F12(checksum)}"));
    }

    static double Dot(double[] K, double[] x) { double s = 0; for (int i = 0; i < 4; i++) s += K[i] * x[i]; return s; }
    static double[] Sub(double[] a, double[] b) { double[] r = new double[4]; for (int i = 0; i < 4; i++) r[i] = a[i] - b[i]; return r; }
    static double Sum(double[] a) { double s = 0; foreach (double v in a) s += v; return s; }
    static string F15(double v) => FormattableString.Invariant($"{v:F15}");
}
