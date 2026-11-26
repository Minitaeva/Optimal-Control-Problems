// Constrained linear MPC of the cart-pendulum (SPEC ch6 2): the receding-horizon
// problem is condensed to a strictly convex BOX-CONSTRAINED QP in the N future
// controls (the state equation is substituted out) and solved by the OWN
// Goldfarb-Idnani dual active-set method (no feasible start needed, finite
// termination). Design model: analytic upright linearization, Taylor-2 ZOH
// discretization, the ch4 discrete criterion, and the DARE solution as the
// TERMINAL weight -- with no active bounds the MPC sequence coincides with the
// ch4 LQR, and the bounds are exactly where MPC differs. Plant: nonlinear RK4,
// one step per control period, the same rhs as ch4/ch5.
// The spectral-radius check follows ch4: orbit decay, no eigensolver.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

class Program
{
    const double M = 1.0, MPOLE = 0.1, L = 0.5, G = 9.81, USAT = 10.0;
    const double T_END = 5.0;

    // ---------------- small dense linear algebra (own, no NuGet) ----------------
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
    static double[] MatTVec(double[,] A, double[] x) => MatVec(Trans(A), x);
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
    static double[] SolveSmall(double[,] A, double[] b) => MatVec(GaussJordanInv(A), b);

    // ---------------- plant (phi from the UPRIGHT, ch4 constants) ----------------
    static double[] Rhs(double[] x, double u)
    {
        double s = Math.Sin(x[2]), c = Math.Cos(x[2]);
        double den = M + MPOLE * s * s;
        double ddx = (u + MPOLE * L * x[3] * x[3] * s - MPOLE * G * s * c) / den;
        double ddphi = (-c * (u + MPOLE * L * x[3] * x[3] * s) + (M + MPOLE) * G * s) / (L * den);
        return new double[] { x[1], ddx, x[3], ddphi };
    }
    static double[] Rk4(double[] x, double u, double dt)
    {
        var k1 = Rhs(x, u);
        var x2 = new[] { x[0] + 0.5 * dt * k1[0], x[1] + 0.5 * dt * k1[1], x[2] + 0.5 * dt * k1[2], x[3] + 0.5 * dt * k1[3] };
        var k2 = Rhs(x2, u);
        var x3 = new[] { x[0] + 0.5 * dt * k2[0], x[1] + 0.5 * dt * k2[1], x[2] + 0.5 * dt * k2[2], x[3] + 0.5 * dt * k2[3] };
        var k3 = Rhs(x3, u);
        var x4 = new[] { x[0] + dt * k3[0], x[1] + dt * k3[1], x[2] + dt * k3[2], x[3] + dt * k3[3] };
        var k4 = Rhs(x4, u);
        return new[] {
            x[0] + dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
            x[1] + dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
            x[2] + dt / 6.0 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]),
            x[3] + dt / 6.0 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) };
    }
    static void LinearAB(out double[,] A, out double[] B)
    {
        A = new double[4, 4] { { 0, 1, 0, 0 }, { 0, 0, -MPOLE * G / M, 0 }, { 0, 0, 0, 1 }, { 0, 0, (M + MPOLE) * G / (L * M), 0 } };
        B = new[] { 0.0, 1.0 / M, 0.0, -1.0 / (L * M) };
    }
    static readonly double[] QD = { 1.0, 0.1, 10.0, 0.1 };   // diag(Q)
    const double RVAL = 1.0;

    static void Discretize(double[,] A, double[] B, double ts,
        out double[,] Ad, out double[] Bd, out double[,] Qd, out double Rd)
    {
        // ZOH by the 2nd-order Taylor truncation (ch4 design formulas)
        var A2 = MatMul(A, A);
        Ad = new double[4, 4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                Ad[i, j] = (i == j ? 1.0 : 0.0) + ts * A[i, j] + 0.5 * ts * ts * A2[i, j];
        var AB = MatVec(A, B);
        Bd = new[] { ts * B[0] + 0.5 * ts * ts * AB[0], ts * B[1] + 0.5 * ts * ts * AB[1],
                     ts * B[2] + 0.5 * ts * ts * AB[2], ts * B[3] + 0.5 * ts * ts * AB[3] };
        Qd = new double[4, 4];
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
                Qd[i, j] = ts * (i == j ? QD[i] : 0.0)
                           + 0.5 * ts * ts * (A[j, i] * QD[j] + QD[i] * A[i, j]);
        Rd = ts * RVAL;
    }

    static double _prevP33 = 0;

    static void Dare(double[,] Ad, double[] Bd, double[,] Qd, double Rd,
        out double[,] P, out double[] K, out double rhoOrbit)
    {
        // DARE by value iteration from P=0 (ch4)
        P = new double[4, 4];
        for (int it = 0; it < 20000; it++)
        {
            var v = MatTVec(Ad, MatVec(P, Bd));   // (Bd' P Ad) = (Ad' P Bd)'
            double S = Rd + Dot(Bd, MatVec(P, Bd));
            K = new double[4];
            for (int i = 0; i < 4; i++) K[i] = v[i] / S;
            var BdK = new double[4, 4];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) BdK[i, j] = Bd[i] * K[j];
            var Acl = new double[4, 4];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Acl[i, j] = Ad[i, j] - BdK[i, j];
            var Pn = MatAdd(Qd, MatMul(Trans(Ad), MatMul(P, Acl)));
            Pn = MatAdd(Pn, Trans(Pn));   // symmetrize: kill the (unstable)
            for (int i = 0; i < 4; i++)   // floating-point asymmetric mode
                for (int j = 0; j < 4; j++) Pn[i, j] *= 0.5;
            double err = 0, pn = 0;
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { err = Math.Max(err, Math.Abs(Pn[i, j] - P[i, j])); pn = Math.Max(pn, Math.Abs(P[i, j])); }
            if (Environment.GetEnvironmentVariable("DAREDUMP") != null)
            {
                var its = Environment.GetEnvironmentVariable("DAREDUMP").Split(',');
                foreach (var s in its) if (it == int.Parse(s))
                {
                    var sw2 = new System.IO.StreamWriter($"cs_P_{it}.txt");
                    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) sw2.WriteLine($"{P[i,j]:R}");
                    sw2.Close();
                }
            }
            P = Pn;
            if (Environment.GetEnvironmentVariable("DAREDBG") != null && false)
                Console.WriteLine($"it={it} S={S:E6} K=[{K[0]:E6},{K[1]:E6},{K[2]:E6},{K[3]:E6}] P33={P[3, 3]:E6}");
            if (double.IsNaN(Pn[0, 0]) || double.IsInfinity(Pn[0, 0]))
            {
                Console.WriteLine($"NaN at it={it} S={S:E6} K0={K[0]:E6} pn={pn:E3} P00={P[0, 0]:E6}");
                break;
            }
            if (Environment.GetEnvironmentVariable("DAREDBG") != null && it < 3)
                Console.WriteLine($"it={it} S={S:E6} K0={K[0]:E6} Pn00={Pn[0,0]:E6} Pn02={Pn[0,2]:E6} err={err:E3} pn={pn:E3}");
            if (err < 1e-12 * Math.Max(1.0, pn)) break;
        }
        var v2 = MatTVec(Ad, MatVec(P, Bd));
        double S2 = Rd + Dot(Bd, MatVec(P, Bd));
        K = new double[4];
        for (int i = 0; i < 4; i++) K[i] = v2[i] / S2;
        // rho(Ad - Bd K) by orbit decay (ch4 idiom, no eigensolver)
        var Bdk2 = new double[4, 4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Bdk2[i, j] = Bd[i] * K[j];
        var Acl2 = new double[4, 4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Acl2[i, j] = Ad[i, j] - Bdk2[i, j];
        rhoOrbit = OrbitDecay(Acl2);
    }
    static double Dot(double[] a, double[] b) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i] * b[i]; return s; }
    static double[,] MatAdd(double[,] A, double[,] B)
    {
        var C = new double[A.GetLength(0), A.GetLength(1)];
        for (int i = 0; i < A.GetLength(0); i++) for (int j = 0; j < A.GetLength(1); j++) C[i, j] = A[i, j] + B[i, j];
        return C;
    }
    static double OrbitDecay(double[,] A)
    {
        // rho < 1 verified by orbit decay of a fixed start vector (ch4 idiom);
        // returns the m-th root of the final growth for reporting
        var v = new[] { 1.0, 0.3, -0.2, 0.5 };
        double n0 = Math.Sqrt(Dot(v, v));
        for (int m = 0; m < 200; m++) v = MatVec(A, v);
        double n1 = Math.Sqrt(Dot(v, v));
        return Math.Pow(Math.Max(n1, 1e-300) / n0, 1.0 / 200);
    }

    // ---------------- own Goldfarb-Idnani dual active-set QP ----------------
    static double[] GiQp(double[,] H, double[] g, double[,] C, double[] d, out int nactOut, out bool ok)
    {
        int n = g.Length, m = d.Length;
        var Hinv = GaussJordanInv(H);
        var x = new double[n];
        for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += Hinv[i, j] * g[j]; x[i] = -s; }
        var act = new List<int>();
        var mult = new List<double>();
        ok = false; nactOut = 0;
        for (int iter = 0; iter < 1000; iter++)
        {
            int p = -1; double vp = 1e-10;
            for (int i = 0; i < m; i++)
            {
                if (act.Contains(i)) continue;
                double v = Dot(Row(C, i), x) - d[i];
                if (v > vp) { vp = v; p = i; }
            }
            if (p < 0) { ok = true; nactOut = act.Count; return x; }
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
                    var Hin = MatMul(Hinv, Trans(Aact));       // n x nact
                    var Mm = MatMul(Aact, Hin);                // nact x nact
                    var rhs2 = MatVec(Aact, MatVec(Hinv, npr));
                    r = SolveSmall(Mm, rhs2);
                    var Ar = MatTVec(Aact, r);                 // nact' r
                    for (int j = 0; j < n; j++) z[j] -= MatVec(Hinv, Ar)[j];
                }
                double zmax = 0; foreach (double v in z) zmax = Math.Max(zmax, Math.Abs(v));
                if (zmax < 1e-13)
                {
                    if (act.Count == 0) break;
                    double mmin = double.PositiveInfinity; int jmin = -1;
                    for (int j = 0; j < act.Count; j++) if (mult[j] < mmin) { mmin = mult[j]; jmin = j; }
                    if (mmin >= -1e-12) break;                 // infeasible
                    double t = r[jmin] > 1e-16 ? mult[jmin] / r[jmin] : 0.0;
                    for (int j = 0; j < act.Count; j++) mult[j] -= t * r[j];
                    uP += t;
                    act.RemoveAt(jmin); mult.RemoveAt(jmin);
                    continue;
                }
                double nz = Dot(npr, z);
                if (nz <= 1e-14) break;                        // unreachable bound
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
        nactOut = act.Count;
        return x;
    }
    static double[] Row(double[,] A, int i)
    {
        var r = new double[A.GetLength(1)];
        for (int j = 0; j < r.Length; j++) r[j] = A[i, j];
        return r;
    }
    static double[] Col(double[,] A, int j)
    {
        var r = new double[A.GetLength(0)];
        for (int i = 0; i < r.Length; i++) r[i] = A[i, j];
        return r;
    }

    // ---------------- condensed QP for one MPC step ----------------
    static void BuildCondensed(double[,] Ad, double[] Bd, double[,] Qd, double Rd, double[,] P, int N,
        out double[,] H, out double[,] T, out double[,] Sfree, out double[,] Qbar)
    {
        // Qbar has N+1 state blocks: Qd at the period starts k=0..N-1 and the
        // terminal weight P at x_N; the linear term is added per step.
        int nx = 4;
        T = new double[(N + 1) * nx, N];
        Sfree = new double[(N + 1) * nx, nx];
        for (int i = 0; i < nx; i++) Sfree[i, i] = 1.0;
        var Ak = new double[nx, nx];
        for (int i = 0; i < nx; i++) Ak[i, i] = 1.0;
        for (int k = 1; k <= N; k++)
        {
            Ak = MatMul(Ad, Ak);
            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) Sfree[k * nx + i, j] = Ak[i, j];
            for (int j = 0; j < k - 1; j++)
                for (int i = 0; i < nx; i++)
                {
                    double s2 = 0;
                    for (int t = 0; t < nx; t++) s2 += Ad[i, t] * T[(k - 1) * nx + t, j];
                    T[k * nx + i, j] = s2;
                }
            for (int i = 0; i < nx; i++) T[k * nx + i, k - 1] = Bd[i];
        }
        Qbar = new double[(N + 1) * nx, (N + 1) * nx];
        for (int k = 0; k < N; k++)
            for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) Qbar[k * nx + i, k * nx + j] = Qd[i, j];
        for (int i = 0; i < nx; i++) for (int j = 0; j < nx; j++) Qbar[N * nx + i, N * nx + j] = P[i, j];
        H = MatAdd(MatMul(Trans(T), MatMul(Qbar, T)), Scale(Rd, N));
    }
    static double[,] Scale(double s, int N)
    {
        var R = new double[N, N];
        for (int i = 0; i < N; i++) R[i, i] = s;
        return R;
    }

    struct RunResult { public double J, MaxU, Dev, Med; public int Active; public bool Stable; public int N; public double Ts; }

    static RunResult Run(int N, double ts, double phi0, bool terminal, string outdir, string tag)
    {
        int nstep = (int)Math.Round(T_END / ts);
        LinearAB(out var A, out var B);
        Discretize(A, B, ts, out var Ad, out var Bd, out var Qd, out var Rd);
        double[] K = null; double rho = double.NaN;
        var P = new double[4, 4];
        if (terminal)
        {
            Dare(Ad, Bd, Qd, Rd, out P, out K, out var decay);
            rho = decay;   // orbit-decay growth rate per step; < 1 iff stable (ch4)
        }
        bool stable = terminal && rho < 1.0;
        BuildCondensed(Ad, Bd, Qd, Rd, P, N, out var H, out var T, out var Sfree, out var Qbar);
        var C = new double[2 * N, N];
        for (int i = 0; i < N; i++) { C[i, i] = 1.0; C[N + i, i] = -1.0; }
        var d = new double[2 * N]; for (int i = 0; i < 2 * N; i++) d[i] = USAT;
        var xs = new double[nstep + 1][];
        for (int k = 0; k <= nstep; k++) xs[k] = new double[4];
        var usHist = new double[nstep];
        var solveT = new double[nstep];
        int actSteps = 0;
        double devLqr = 0;
        var x = new[] { 0.0, 0.0, phi0, 0.0 };
        Array.Copy(x, xs[0], 4);
        var sw = new System.Diagnostics.Stopwatch();
        for (int k = 0; k < nstep; k++)
        {
            var Sx = MatVec(Sfree, x);
            var Qx = MatVec(Qbar, Sx);
            var g = MatTVec(T, Qx);
            sw.Restart();
            var u = GiQp(H, g, C, d, out _, out var ok);
            sw.Stop();
            solveT[k] = sw.Elapsed.TotalSeconds;
            if (!ok) throw new Exception($"QP failed at step {k}");
            if (terminal)
            {
                double ulqr = -Dot(K, x);
                if (Math.Abs(ulqr) < USAT - 1e-9)
                    devLqr = Math.Max(devLqr, Math.Abs(u[0] - ulqr));
            }
            double u1 = Math.Min(Math.Max(u[0], -USAT), USAT);
            if (Math.Abs(Math.Abs(u[0]) - USAT) < 1e-9) actSteps++;
            usHist[k] = u1;
            x = Rk4(x, u1, ts);
            Array.Copy(x, xs[k + 1], 4);
        }
        double jcl = 0;
        for (int k = 0; k < nstep; k++)
            jcl += ts * (QD[0] * xs[k][0] * xs[k][0] + QD[1] * xs[k][1] * xs[k][1]
                         + QD[2] * xs[k][2] * xs[k][2] + QD[3] * xs[k][3] * xs[k][3]
                         + RVAL * usHist[k] * usHist[k]);
        if (!terminal)
            stable = Math.Abs(xs[nstep][2]) < 1e-3 && Math.Abs(xs[nstep][0]) < 1e-2;
        var ci = CultureInfo.InvariantCulture;
        if (outdir == null)
            outdir = Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");
        var sbt = new System.Text.StringBuilder("step,solve_time_s,status\n");
        for (int k = 0; k < nstep; k++)
            sbt.Append(ci, $"{k + 1},{solveT[k].ToString("E9", ci)},solved\n");
        File.WriteAllText(Path.Combine(outdir, $"step_times_cartpole_{tag ?? $"{N}_{ts.ToString("R", ci)}_{(terminal ? "term" : "noterm")}_csharp"}.csv"), sbt.ToString());
        if (tag != null)
        {
            var s2 = tag == "csharp" ? "" : (tag == "constr_csharp" ? "_constr" : "_" + tag);
            var sb = new System.Text.StringBuilder("time,x,dotx,phi,dotphi,u\n");
            for (int k = 0; k < nstep; k++)
                sb.Append(ci, $"{(k * ts).ToString("E12", ci)},{xs[k][0].ToString("E12", ci)},{xs[k][1].ToString("E12", ci)},{xs[k][2].ToString("E12", ci)},{xs[k][3].ToString("E12", ci)},{usHist[k].ToString("E12", ci)}\n");
            sb.Append(ci, $"{T_END.ToString("E12", ci)},{xs[nstep][0].ToString("E12", ci)},{xs[nstep][1].ToString("E12", ci)},{xs[nstep][2].ToString("E12", ci)},{xs[nstep][3].ToString("E12", ci)},{usHist[nstep - 1].ToString("E12", ci)}\n");
            File.WriteAllText(Path.Combine(outdir, $"traj_mpc{s2}_csharp.csv"), sb.ToString());
            var tail = new double[nstep - 1]; Array.Copy(solveT, 1, tail, 0, nstep - 1); Array.Sort(tail);
            double med = tail.Length % 2 == 1 ? tail[tail.Length / 2] : 0.5 * (tail[tail.Length / 2 - 1] + tail[tail.Length / 2]);
            File.WriteAllText(Path.Combine(outdir, $"summary_mpc{s2}_csharp.json"),
                "{\n" +
                $"  \"setting\": \"N={N} Ts={ts.ToString("R", ci)} phi0={phi0.ToString("R", ci)} terminal={terminal}\", \"Q\": \"diag(1,0.1,10,0.1)\", \"R\": 1,\n" +
                "  \"solver\": \"own Goldfarb-Idnani dual active-set QP (condensed)\",\n" +
                $"  \"J_closed_loop\": {jcl.ToString("F12", ci)},\n" +
                $"  \"max_abs_u\": {usHist.Max(u => Math.Abs(u)).ToString("F12", ci)},\n" +
                $"  \"active_bound_steps\": {actSteps},\n" +
                $"  \"rho_Ad_BdK\": {rho.ToString("F12", ci)}, \"stability_margin_last10\": {MaxTail(xs, nstep).ToString("E3", ci)}, \"stable\": {(stable ? "true" : "false")},\n" +
                $"  \"max_dev_from_LQR_inactive_steps\": {devLqr.ToString("E3", ci)},\n" +
                $"  \"solve_median_s\": {med.ToString("E6", ci)}, \"solve_max_s\": {tail.Max().ToString("E6", ci)}\n" +
                "}\n");
        }
        var res = new RunResult { J = jcl, MaxU = usHist.Max(u => Math.Abs(u)), Dev = devLqr, Active = actSteps, Stable = stable, N = N, Ts = ts };
        Console.WriteLine(
            $"N={N} Ts={ts.ToString("R", ci)} phi0={phi0.ToString("R", ci)} term={terminal}: J={jcl.ToString("F9", ci)} max|u|={res.MaxU.ToString("F4", ci)} active={actSteps} stable={stable} devLQR={devLqr.ToString("E2", ci)}");
        return res;
    }
    static double MaxTail(double[][] xs, int nstep)
    {
        double mx = 0;
        for (int k = nstep - 9; k <= nstep; k++) for (int i = 0; i < 4; i++) mx = Math.Max(mx, Math.Abs(xs[k][i]));
        return mx;
    }

    // ---------------- parallel ensemble benchmark (SPEC ch6 2 parallel artifact) ----------------
    // 32 perturbed initial angles phi0 = 0.5 + 5e-3*(Halton(i,2)-0.5), i = 1..32
    // (deterministic radical inversion; 0.5 = the bound-riding start of SPEC 2b;
    // x0 = (0, 0, phi0, 0)); each run is the FIRST 100 closed-loop steps of the
    // baseline setting (N = 20, Ts = 0.01, terminal weight P = DARE solution,
    // plant = nonlinear RK4). The condensed QP matrices are built inside every
    // task (Dare + BuildCondensed are cheap). Checksum = sum over the ensemble
    // of phi after step 100, invariant to the worker count: Parallel.For writes
    // each result into a fixed index and the reduction is a sequential sum over
    // the index-ordered array. Run: dotnet run -- bench <workers>, workers in
    // {1,2,4,8,12,16,20,24}; the row of the given worker count in
    // ../results/speedup_62_csharp_h2.csv is created/updated and the speedup
    // column is recomputed against the stored workers = 1 median (run
    // workers = 1 first). The no-argument main path is unchanged.
    // Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
    // worker grid 1..24). Protocol otherwise identical to the host-1 benchmark;
    // the parallel loop is capped with MaxDegreeOfParallelism = workers.
    static double Halton(int i, int b)
    {
        double f = 1.0, r = 0.0;
        while (i > 0) { f /= b; r += f * (i % b); i /= b; }
        return r;
    }
    static double BenchPhi0(int i) => 0.5 + 5e-3 * (Halton(i, 2) - 0.5);

    static double BenchRunPhi100(double phi0)
    {
        const int N = 20, NBENCH_STEPS = 100;
        const double TS_BENCH = 0.01;
        LinearAB(out var A, out var B);
        Discretize(A, B, TS_BENCH, out var Ad, out var Bd, out var Qd, out var Rd);
        Dare(Ad, Bd, Qd, Rd, out var P, out _, out _);   // terminal weight = DARE solution
        BuildCondensed(Ad, Bd, Qd, Rd, P, N, out var H, out var T, out var Sfree, out var Qbar);
        var Cb = new double[2 * N, N];
        for (int i = 0; i < N; i++) { Cb[i, i] = 1.0; Cb[N + i, i] = -1.0; }
        var d = new double[2 * N];
        for (int i = 0; i < 2 * N; i++) d[i] = USAT;
        var x = new[] { 0.0, 0.0, phi0, 0.0 };
        for (int k = 0; k < NBENCH_STEPS; k++)
        {
            var g = MatTVec(T, MatVec(Qbar, MatVec(Sfree, x)));
            var u = GiQp(H, g, Cb, d, out _, out var ok);
            if (!ok) throw new Exception($"bench QP failed at step {k} for phi0 = {phi0}");
            double u1 = Math.Min(Math.Max(u[0], -USAT), USAT);   // defensive clip
            x = Rk4(x, u1, TS_BENCH);                            // plant = nonlinear RK4
        }
        return x[2];
    }

    static void WriteSpeedupRow(string path, int w, double med, double s1, double s2, double s3)
    {
        var ci = CultureInfo.InvariantCulture;
        var rows = new SortedDictionary<int, double[]>();
        if (File.Exists(path))
            foreach (var line in File.ReadAllLines(path))
            {
                if (line.Length == 0 || line.StartsWith("workers")) continue;
                var p = line.Split(',');
                rows[int.Parse(p[0], ci)] = new[]
                {
                    double.Parse(p[1], ci), double.Parse(p[3], ci),
                    double.Parse(p[4], ci), double.Parse(p[5], ci)
                };
            }
        rows[w] = new[] { med, s1, s2, s3 };
        double baseMed = rows.ContainsKey(1) ? rows[1][0] : 0.0;
        if (w != 1 && baseMed <= 0.0)
            throw new Exception("no workers=1 baseline in " + path + "; run `dotnet run -- bench 1` first");
        var sb = new System.Text.StringBuilder("workers,median_seconds,speedup,sample1,sample2,sample3\n");
        foreach (var kv in rows)
        {
            double sp = kv.Key == 1 ? 1.0 : baseMed / kv.Value[0];
            sb.Append(ci, $"{kv.Key},{kv.Value[0].ToString("F6", ci)},{sp.ToString("F6", ci)},"
                        + $"{kv.Value[1].ToString("F6", ci)},{kv.Value[2].ToString("F6", ci)},{kv.Value[3].ToString("F6", ci)}\n");
        }
        File.WriteAllText(path, sb.ToString());
    }

    static void RunBenchCartpole(string[] args)
    {
        var ci = CultureInfo.InvariantCulture;
        int workers = args.Length > 1 ? int.Parse(args[1], ci) : 1;
        if (workers != 1 && workers != 2 && workers != 4 && workers != 8 &&
            workers != 12 && workers != 16 && workers != 20 && workers != 24)
            throw new Exception("workers must be one of 1, 2, 4, 8, 12, 16, 20, 24 (got " + workers + ")");
        var outdir = Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");
        Directory.CreateDirectory(outdir);
        var phi0s = new double[32];
        for (int i = 1; i <= 32; i++) phi0s[i - 1] = BenchPhi0(i);
        // sequential reference ensemble: the checksum source and the JIT warm-up
        double refr = 0.0;
        for (int i = 0; i < 32; i++) refr += BenchRunPhi100(phi0s[i]);
        Console.WriteLine($"reference checksum sum_phi100={refr.ToString("F12", ci)}");
        var ps = new double[32];
        var times = new List<double>();
        for (int rep = 0; rep < 3; rep++)
        {
            var t0 = System.Diagnostics.Stopwatch.StartNew();
            if (workers == 1)
                for (int i = 0; i < 32; i++) ps[i] = BenchRunPhi100(phi0s[i]);
            else
                Parallel.For(0, 32, new ParallelOptions { MaxDegreeOfParallelism = workers },
                             i => ps[i] = BenchRunPhi100(phi0s[i]));
            t0.Stop();
            double chk = 0.0;
            for (int i = 0; i < 32; i++) chk += ps[i];   // sequential reduction
            if (Math.Abs(chk - refr) > 1e-9 * (1.0 + Math.Abs(refr)))
                throw new Exception($"checksum drift across reps/worker counts: {chk} vs {refr}");
            times.Add(t0.Elapsed.TotalSeconds);
            Console.WriteLine($"workers={workers} rep={rep + 1} checksum={chk.ToString("F12", ci)} seconds={times[times.Count - 1].ToString("F6", ci)}");
        }
        times.Sort();
        WriteSpeedupRow(Path.Combine(outdir, "speedup_62_csharp_h2.csv"),
                        workers, times[1], times[0], times[1], times[2]);
        Console.WriteLine("wrote speedup_62_csharp_h2.csv (workers=" + workers + ")");
    }

    static void Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "bench")
        {
            RunBenchCartpole(args);   // parallel ensemble benchmark; workers = args[1]
            return;
        }
        if (args.Length > 0 && args[0] == "daretest")
        {
            LinearAB(out var A, out var B);
            Discretize(A, B, 0.01, out var Ad, out var Bd, out var Qd, out var Rd);
            Dare(Ad, Bd, Qd, Rd, out var P, out var K, out var dec);
            Console.WriteLine($"decay={dec}");
            Console.WriteLine("K=" + string.Join(" ", K.Select(v => v.ToString("F6"))));
            Console.WriteLine("Pdiag=" + string.Join(" ", Enumerable.Range(0,4).Select(i => P[i, i].ToString("F6"))));
            Console.WriteLine("P=" + string.Join(" ", P.Cast<double>().Select(v => v.ToString("E6"))));
            Console.WriteLine("K=" + string.Join(" ", K.Select(v => v.ToString("E6"))));
            Console.WriteLine("Qd=" + string.Join(" ", Qd.Cast<double>().Select(v => v.ToString("E6"))));
            Console.WriteLine("Ad=" + string.Join(" ", Ad.Cast<double>().Select(v => v.ToString("E6"))));
            return;
        }
        var outdir = Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");
        Directory.CreateDirectory(outdir);
        int[] Ns = { 20, 5, 10, 40, 10, 20 };
        double[] Tss = { 0.01, 0.01, 0.01, 0.01, 0.02, 0.02 };
        // (a) baseline ethalon + (b) bound-riding demonstration
        Run(20, 0.01, 0.2, true, outdir, "csharp");
        Run(20, 0.01, 0.5, true, outdir, "constr_csharp");
        // (c) settings study WITH terminal P at phi0 = 0.2
        var ci = CultureInfo.InvariantCulture;
        var sb2 = new System.Text.StringBuilder();
        sb2.Append("{\n  \"design\": \"terminal P = DARE solution, phi0 = 0.2\",\n  \"runs\": [\n");
        for (int s = 0; s < Ns.Length; s++)
        {
            var r = Run(Ns[s], Tss[s], 0.2, true, null, null);
            sb2.Append(ci, $"    {{\"N\": {r.N}, \"Ts\": {r.Ts.ToString("R", ci)}, \"J\": {r.J.ToString("F12", ci)}, \"max_abs_u\": {r.MaxU.ToString("F12", ci)}, \"active_bound_steps\": {r.Active}, \"dev_from_LQR\": {r.Dev.ToString("E3", ci)}}}{(s < Ns.Length - 1 ? "," : "")}\n");
        }
        sb2.Append("  ]\n}\n");
        File.WriteAllText(Path.Combine(outdir, "summary_settings_study_csharp_h2.json"), sb2.ToString());
        // (d) horizon study WITHOUT terminal weight at phi0 = 0.5
        int[] Ns2 = { 2, 5, 10, 20, 40, 10, 20 };
        double[] Tss2 = { 0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02 };
        var sb3 = new System.Text.StringBuilder();
        sb3.Append("{\n  \"design\": \"NO terminal weight, phi0 = 0.5 (unstable plant)\",\n  \"runs\": [\n");
        for (int s = 0; s < Ns2.Length; s++)
        {
            var r = Run(Ns2[s], Tss2[s], 0.5, false, null, null);
            sb3.Append(ci, $"    {{\"N\": {r.N}, \"Ts\": {r.Ts.ToString("R", ci)}, \"J_over_5s\": {r.J.ToString("F6", ci)}, \"max_abs_u\": {r.MaxU.ToString("F6", ci)}, \"active_bound_steps\": {r.Active}, \"stable\": {(r.Stable ? "true" : "false")}}}{(s < Ns2.Length - 1 ? "," : "")}\n");
        }
        sb3.Append("  ]\n}\n");
        File.WriteAllText(Path.Combine(outdir, "summary_horizon_study_csharp_h2.json"), sb3.ToString());
    }
}
