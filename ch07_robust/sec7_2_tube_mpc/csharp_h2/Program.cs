// Tube-based robust MPC (ch7 sec7.2) - C# port of the Python ethalon
// python/cartpole_tube.py (layer A) and python/cstr_tube.py (layer B).
// Own code only (no NuGet packages); the dense linear algebra, the Goldfarb-Idnani
// dual active-set QP, the DARE value iteration and the condensed-QP construction
// are reused verbatim from ch06_mpc/sec6_2_cartpole/csharp/Program.cs.
//
// Layer A (cart-pole): a NOMINAL loop solves the ch6 condensed box-QP (terminal
// weight P_DARE) for the nominal dynamics; the PLANT runs the same first control
// plus the ancillary LQR feedback u = u_nom - K_anc (x - x_nom); the nominal state
// is propagated with the SAME NONLINEAR model (undisturbed). The error tube is the
// ellipsoidal RPI set from the ancillary closed loop: after the Lyapunov fixed
// point P0 (Acl' P0 Acl / (1-beta) + I = P0) the S-procedure scaling (corrected
// formula, verified against the persistent worst-case push) is
//     gamma = lam * w_max^2 * (1 + sqrt(1-beta))^2 / beta^2,  lam = Bd' P0 Bd,
//     Sig = gamma * inv(P0),  kappa = w_max * sqrt(K_anc Sig K_anc'),
// and the nominal bounds are tightened to |u_nom| <= USAT - kappa.
//
// Layer B (CSTR): the nominal program is the ch6 sec6.1 recorded NMPC trajectory
// (replayed, not re-solved); the plant runs u = u_nom(t_k) + K_k (x - x_nom(t_k))
// with a frozen-gain schedule (per-step linearization + Taylor-2 ZOH + 2x2 DARE);
// NO RPI claim - the tube is empirical (MC envelopes vs the linearized prediction).
//
// Modes (argv[0]):
//   cartpole (default) -> ../results/tube_radii_csharp.csv, traj_tube_<tag>_worst_csharp.csv,
//                         summary_tube_csharp.json
//   cstr               -> ../results/summary_ctube_csharp.json, traj_ctube_<tag>_csharp.csv
//   bench              -> ../results/speedup_72_csharp.csv (the 32 MC closed loops as the
//                         parallel ensemble; Task.Run chunks, workers 1/2/4/8, median of 3
//                         reps, checksum invariance across worker counts)
//   bench-cstr         -> ../results/speedup_72b_csharp.csv (same protocol for layer B)
// All C# artifacts carry the _csharp suffix (the ch6 multi-platform convention) so the
// Python ethalon results living in the same results/ folder are never overwritten.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading.Tasks;

class Program
{
    static readonly CultureInfo CI = CultureInfo.InvariantCulture;

    // ---------------- cart-pole constants (exact ch4/ch6 conventions) ----------------
    const double TS = 0.01;            // control period
    const int NH = 20;                 // MPC horizon (Python N)
    const int NSTEPS = 500;            // closed-loop steps per run
    const double MASS = 1.0, MPOLE = 0.1, LPOLE = 0.5, GRAV = 9.81, USAT = 10.0;
    static readonly double[] QD = { 1.0, 0.1, 10.0, 0.1 };   // diag(QMAT)
    const double RVAL = 1.0;
    static readonly double[] X0 = { 0.0, 0.0, 0.2, 0.0 };

    // ---------------- CSTR constants (exact sec6.1/ch7 conventions) ----------------
    const double TS_C = 0.1;
    const int NSUB_C = 4;
    const int NSTEPS_C = 100;
    const double C0_C = 0.9, T0_C = 1.0;
    const double USAT_C = 0.4, TCEIL_C = 1.35;
    static readonly double[] QLQR = { 10.0, 1.0 };
    const double RLQR = 1.0;
    const double K0NOM = 3.0 / 7.0, DHNOM = 3.0;

    static string ResDir() => Path.Combine(Directory.GetParent(Directory.GetCurrentDirectory()).FullName, "results");

    // ---------------- number formatting (Python %.12e / %.12f / repr) ----------------
    static string E12(double v) => v.ToString("0.000000000000e+00", CI);
    static string F12(double v) => v.ToString("F12", CI);
    static string Rfmt(double v) => v.ToString("R", CI);

    // ---------------- small dense linear algebra (own, no NuGet; ch6 verbatim) ----------------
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
    static double[] MatTVec(double[,] A, double[] x) => MatVec(Trans(A), x);
    static double[,] MatAdd(double[,] A, double[,] B)
    {
        var C = new double[A.GetLength(0), A.GetLength(1)];
        for (int i = 0; i < A.GetLength(0); i++) for (int j = 0; j < A.GetLength(1); j++) C[i, j] = A[i, j] + B[i, j];
        return C;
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
    static double[] SolveSmall(double[,] A, double[] b) => MatVec(GaussJordanInv(A), b);
    static double[] Row(double[,] A, int i)
    {
        var r = new double[A.GetLength(1)];
        for (int j = 0; j < r.Length; j++) r[j] = A[i, j];
        return r;
    }

    // ---------------- spectral radius of a small dense matrix (own; Python np.linalg.eigvals) ----
    // Faddeev-LeVerrier characteristic polynomial + Durand-Kerner simultaneous root iteration.
    static double SpectralRadius(double[,] A)
    {
        int n = A.GetLength(0);
        var c = new double[n + 1];              // p(l) = l^n + c[n-1] l^(n-1) + ... + c[0]
        c[n] = 1.0;
        var Mk = new double[n, n];
        for (int k = 1; k <= n; k++)
        {
            var Am = MatMul(A, Mk);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++) Mk[i, j] = Am[i, j];
                Mk[i, i] += c[n - k + 1];
            }
            var AMk = MatMul(A, Mk);            // Faddeev-LeVerrier: c_{n-k} = -tr(A M_k)/k
            double tr = 0.0;
            for (int i = 0; i < n; i++) tr += AMk[i, i];
            c[n - k] = -tr / k;
        }
        var re = new double[n]; var im = new double[n];   // Durand-Kerner init (0.4+0.9i)^i
        re[0] = 1.0; im[0] = 0.0;
        for (int i = 1; i < n; i++)
        {
            re[i] = re[i - 1] * 0.4 - im[i - 1] * 0.9;
            im[i] = re[i - 1] * 0.9 + im[i - 1] * 0.4;
        }
        for (int iter = 0; iter < 500; iter++)
        {
            double maxDelta = 0.0;
            for (int i = 0; i < n; i++)
            {
                double fr = c[n], fi = 0.0;                    // p(z_i), Horner
                for (int k = n - 1; k >= 0; k--)
                {
                    double tr2 = fr * re[i] - fi * im[i];
                    double ti = fr * im[i] + fi * re[i];
                    fr = tr2 + c[k]; fi = ti;
                }
                double dr = 1.0, di = 0.0;                     // prod_{j != i} (z_i - z_j)
                for (int j = 0; j < n; j++)
                {
                    if (j == i) continue;
                    double sr = re[i] - re[j], si = im[i] - im[j];
                    double nr = dr * sr - di * si;
                    double ni = dr * si + di * sr;
                    dr = nr; di = ni;
                }
                double den = dr * dr + di * di;
                if (den < 1e-300) continue;
                double qr = (fr * dr + fi * di) / den;
                double qi = (fi * dr - fr * di) / den;
                re[i] -= qr; im[i] -= qi;
                maxDelta = Math.Max(maxDelta, Math.Sqrt(qr * qr + qi * qi));
            }
            if (maxDelta < 1e-15) break;
        }
        double rho = 0.0;
        for (int i = 0; i < n; i++) rho = Math.Max(rho, Math.Sqrt(re[i] * re[i] + im[i] * im[i]));
        return rho;
    }

    // ---------------- cart-pole plant and design model (exact ch4/ch6 conventions) ----------------
    static double[] Rhs(double[] x, double u)
    {
        double s = Math.Sin(x[2]), c = Math.Cos(x[2]);
        double den = MASS + MPOLE * s * s;
        double ddx = (u + MPOLE * LPOLE * x[3] * x[3] * s - MPOLE * GRAV * s * c) / den;
        double ddphi = (-c * (u + MPOLE * LPOLE * x[3] * x[3] * s) + (MASS + MPOLE) * GRAV * s) / (LPOLE * den);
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
        A = new double[4, 4] { { 0, 1, 0, 0 }, { 0, 0, -MPOLE * GRAV / MASS, 0 }, { 0, 0, 0, 1 }, { 0, 0, (MASS + MPOLE) * GRAV / (LPOLE * MASS), 0 } };
        B = new[] { 0.0, 1.0 / MASS, 0.0, -1.0 / (LPOLE * MASS) };
    }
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
    static void Dare(double[,] Ad, double[] Bd, double[,] Qd, double Rd, out double[,] P, out double[] K)
    {
        // DARE by value iteration from P = 0 (ch4)
        P = new double[4, 4];
        K = new double[4];
        for (int it = 0; it < 20000; it++)
        {
            var v = MatTVec(Ad, MatVec(P, Bd));   // (Bd' P Ad) = (Ad' P Bd)'
            double S = Rd + Dot(Bd, MatVec(P, Bd));
            for (int i = 0; i < 4; i++) K[i] = v[i] / S;
            var BdK = new double[4, 4];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) BdK[i, j] = Bd[i] * K[j];
            var Acl = new double[4, 4];
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Acl[i, j] = Ad[i, j] - BdK[i, j];
            var Pn = MatAdd(Qd, MatMul(Trans(Ad), MatMul(P, Acl)));
            Pn = MatAdd(Pn, Trans(Pn));           // symmetrize: kill the (unstable)
            for (int i = 0; i < 4; i++)           // floating-point asymmetric mode
                for (int j = 0; j < 4; j++) Pn[i, j] *= 0.5;
            double err = 0, pn = 0;
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { err = Math.Max(err, Math.Abs(Pn[i, j] - P[i, j])); pn = Math.Max(pn, Math.Abs(P[i, j])); }
            P = Pn;
            if (err < 1e-12 * Math.Max(1.0, pn)) break;
        }
        var v2 = MatTVec(Ad, MatVec(P, Bd));
        double S2 = Rd + Dot(Bd, MatVec(P, Bd));
        for (int i = 0; i < 4; i++) K[i] = v2[i] / S2;
    }

    // ---------------- own Goldfarb-Idnani dual active-set QP (exact ch6 code) ----------------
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

    // ---------------- condensed QP for one MPC step (exact ch6 construction) ----------------
    static void BuildCondensed(double[,] Ad, double[] Bd, double[,] Qd, double Rd, double[,] P, int N,
        out double[,] H, out double[,] T, out double[,] Sfree, out double[,] Qbar)
    {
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

    // ---------------- ellipsoidal RPI tube (fixed beta grid, minimum kappa) ----------------
    class Tube { public double Beta, Kappa, Rho; public double[,] Sig; public double[] Radii; }

    static Tube BuildTube(double[,] Ad, double[] Bd, double[] Kanc, double wMax)
    {
        var Acl = new double[4, 4];
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Acl[i, j] = Ad[i, j] - Bd[i] * Kanc[j];
        double rho = SpectralRadius(Acl);
        Tube best = null;
        for (int ib = 1; ib <= 6; ib++)          // beta grid = [0.002*i for i in 1..6]
        {
            double beta = 0.002 * ib;
            double lim = 1.0 - beta;
            if (lim <= rho * rho) continue;
            var P0 = new double[4, 4];
            for (int i = 0; i < 4; i++) P0[i, i] = 1.0;
            for (int it = 0; it < 50000; it++)   // Lyapunov fixed point, rel tol 1e-12
            {
                var Pn = MatMul(Trans(Acl), MatMul(P0, Acl));
                double err = 0.0, p0max = 0.0;
                for (int i = 0; i < 4; i++)
                    for (int j = 0; j < 4; j++)
                    {
                        Pn[i, j] = Pn[i, j] / lim + (i == j ? 1.0 : 0.0);
                        err = Math.Max(err, Math.Abs(Pn[i, j] - P0[i, j]));
                        p0max = Math.Max(p0max, Math.Abs(P0[i, j]));
                    }
                bool conv = err < 1e-12 * Math.Max(1.0, p0max);
                P0 = Pn;
                if (conv) break;
            }
            double lam = Dot(MatVec(P0, Bd), Bd);
            // scalar disturbance channel; S-procedure bound (corrected formula):
            // gamma = lam * w_max^2 * (1 + sqrt(1-beta))^2 / beta^2
            double gamma = lam * (wMax * wMax) * Math.Pow(1.0 + Math.Sqrt(1.0 - beta), 2) / (beta * beta);
            var Sig = GaussJordanInv(P0);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Sig[i, j] *= gamma;
            double kap = wMax * Math.Sqrt(Dot(MatVec(Sig, Kanc), Kanc));
            if (best == null || kap < best.Kappa)
            {
                var radii = new double[4];
                for (int i = 0; i < 4; i++) radii[i] = Math.Sqrt(Math.Abs(Sig[i, i]));
                best = new Tube { Beta = beta, Kappa = kap, Sig = Sig, Radii = radii, Rho = rho };
            }
        }
        if (best == null) throw new Exception("no admissible beta in the tube grid (rho too close to 1)");
        return best;
    }

    // ---------------- Halton radical inverse (own deterministic sequence, 1-based index) --------
    static double Halton1(long i1, int b)
    {
        double f = 1.0, r = 0.0;
        long k = i1;
        while (k > 0) { f /= b; r += f * (k % b); k /= b; }
        return r;
    }

    // ---------------- cart-pole closed loop under the tube ----------------
    class RunOut
    {
        public double J, MaxU, FinalPhi;
        public int ViolU, ViolTube;
        public double[] Emax, Us;
        public double[][] Xs;
    }

    static RunOut RunLoop(double[,] Ad, double[] Bd, double[,] Qd, double Rd, double[,] P, double[] Kanc,
        double[,] H, double[,] T, double[,] Sfree, double[,] Qbar, Tube tube, double wMax, bool tighten,
        string mode, int seedOffset, double[] xStart)
    {
        double kap = tube.Kappa;
        double ubVal = tighten ? Math.Max(USAT - kap, 0.0) : USAT;
        var C = new double[2 * NH, NH];
        for (int i = 0; i < NH; i++) { C[i, i] = 1.0; C[NH + i, i] = -1.0; }
        var d = new double[2 * NH];
        for (int i = 0; i < 2 * NH; i++) d[i] = ubVal;
        var wseq = new double[NSTEPS];
        if (mode == "worst")
            for (int k = 0; k < NSTEPS; k++) wseq[k] = wMax;
        else
            for (int k = 0; k < NSTEPS; k++)
                wseq[k] = wMax * (2.0 * Halton1(seedOffset + k + 1, 13) - 1.0);
        var x0v = xStart ?? X0;
        var xn = new[] { x0v[0], x0v[1], x0v[2], x0v[3] };
        var x = new[] { x0v[0], x0v[1], x0v[2], x0v[3] };
        double maxu = 0.0;
        int violU = 0, violTube = 0;
        var emax = new double[4];
        var us = new double[NSTEPS];
        var xs = new double[NSTEPS + 1][];
        xs[0] = new[] { x[0], x[1], x[2], x[3] };
        var sigInv = GaussJordanInv(tube.Sig);   // Python inverts per step; identical up to rounding
        for (int k = 0; k < NSTEPS; k++)
        {
            var g = MatTVec(T, MatVec(Qbar, MatVec(Sfree, xn)));
            var useq = GiQp(H, g, C, d, out _, out var ok);
            if (!ok) throw new Exception($"QP failed at step {k}");
            double uNom = useq[0];
            var e = new[] { x[0] - xn[0], x[1] - xn[1], x[2] - xn[2], x[3] - xn[3] };
            double u = uNom - Dot(Kanc, e);      // ancillary correction: u_err = -K e (ch4 convention)
            maxu = Math.Max(maxu, Math.Abs(u));
            if (Math.Abs(u) > USAT + 1e-9) violU++;
            x = Rk4(x, u, TS);
            x[1] += wseq[k] / MASS * TS;         // disturbance applied to the cart velocity
            xn = Rk4(xn, uNom, TS);              // nominal = the same nonlinear model, undisturbed
            for (int i = 0; i < 4; i++) emax[i] = Math.Max(emax[i], Math.Abs(x[i] - xn[i]));
            var e2 = new[] { x[0] - xn[0], x[1] - xn[1], x[2] - xn[2], x[3] - xn[3] };
            if (Dot(e2, MatVec(sigInv, e2)) > 1.0 + 1e-9) violTube++;
            us[k] = u;
            xs[k + 1] = new[] { x[0], x[1], x[2], x[3] };
        }
        double J = 0.0;
        for (int k = 0; k < NSTEPS; k++)
            J += TS * (QD[0] * xs[k][0] * xs[k][0] + QD[1] * xs[k][1] * xs[k][1]
                     + QD[2] * xs[k][2] * xs[k][2] + QD[3] * xs[k][3] * xs[k][3]
                     + RVAL * us[k] * us[k]);
        return new RunOut { J = J, MaxU = maxu, ViolU = violU, ViolTube = violTube,
                            Emax = emax, Us = us, Xs = xs, FinalPhi = xs[NSTEPS][2] };
    }

    static (double J, int ViolU, int ViolTube, double FinalPhi) OneMc(double wMax, bool tighten, int off,
        double[] xStart = null)
    {
        LinearAB(out var A, out var B);
        Discretize(A, B, TS, out var Ad, out var Bd, out var Qd, out var Rd);
        Dare(Ad, Bd, Qd, Rd, out var P, out var Klqr);
        var tube = BuildTube(Ad, Bd, Klqr, wMax);
        BuildCondensed(Ad, Bd, Qd, Rd, P, NH, out var H, out var T, out var Sfree, out var Qbar);
        var r = RunLoop(Ad, Bd, Qd, Rd, P, Klqr, H, T, Sfree, Qbar, tube, wMax, tighten, "mc", off, xStart);
        return (r.J, r.ViolU, r.ViolTube, r.FinalPhi);
    }

    // one worst-case study + its 32-draw MC; returns the two JSON blocks and the traj file
    static void RunStudy(double[,] Ad, double[] Bd, double[,] Qd, double Rd, double[,] P, double[] Klqr,
        double[,] H, double[,] T, double[,] Sfree, double[,] Qbar, Tube tube, double wMax, bool tighten,
        double[] xStart, string tag, string res, ref double zSum, List<string> blocks, string printPrefix)
    {
        var r = RunLoop(Ad, Bd, Qd, Rd, P, Klqr, H, T, Sfree, Qbar, tube, wMax, tighten, "worst", 0, xStart);
        var sb = new StringBuilder();
        sb.Append(CI, $"  \"{tag}_worst\": {{\n");
        sb.Append(CI, $"   \"J\": {Rfmt(r.J)},\n");
        sb.Append(CI, $"   \"maxu\": {Rfmt(r.MaxU)},\n");
        sb.Append(CI, $"   \"viol_u\": {r.ViolU},\n");
        sb.Append(CI, $"   \"viol_tube\": {r.ViolTube},\n");
        sb.Append("   \"emax\": [\n");
        for (int i = 0; i < 4; i++)
            sb.Append(CI, $"    {Rfmt(r.Emax[i])}{(i < 3 ? "," : "")}\n");
        sb.Append("   ]\n  }");
        // trajectory file (rows k = 0..NSTEPS-1, like the Python file)
        var st = new StringBuilder("time,x,dx,phi,dphi,u\n");
        for (int k = 0; k < NSTEPS; k++)
            st.Append(CI, $"{E12(k * TS)},{E12(r.Xs[k][0])},{E12(r.Xs[k][1])},{E12(r.Xs[k][2])},{E12(r.Xs[k][3])},{E12(r.Us[k])}\n");
        File.WriteAllText(Path.Combine(res, $"traj_tube_{tag}_worst_csharp.csv"), st.ToString());
        zSum += r.Xs[NSTEPS][2];
        int vu = 0, vt = 0;
        double jsum = 0.0;
        for (int i = 0; i < 32; i++)
        {
            var m = OneMc(wMax, tighten, 100 * i, xStart);
            jsum += m.J; vu += m.ViolU; vt += m.ViolTube;
        }
        double jMean = jsum / 32.0;
        sb.Append(CI, $",\n  \"{tag}_mc\": {{\n");
        sb.Append(CI, $"   \"J_mean\": {Rfmt(jMean)},\n");
        sb.Append(CI, $"   \"viol_u_total\": {vu},\n");
        sb.Append(CI, $"   \"viol_tube_total\": {vt}\n  }}");
        blocks.Add(sb.ToString());
        Console.WriteLine($"{printPrefix} tighten={tighten}: worst J={r.J.ToString("F4", CI)} maxu={r.MaxU.ToString("F4", CI)} " +
            $"viol_u={r.ViolU} viol_tube={r.ViolTube} | mc32: viol_u={vu} viol_tube={vt}");
    }

    static void MainCartpole()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        var sw = System.Diagnostics.Stopwatch.StartNew();
        LinearAB(out var A, out var B);
        Discretize(A, B, TS, out var Ad, out var Bd, out var Qd, out var Rd);
        Dare(Ad, Bd, Qd, Rd, out var P, out var Klqr);
        var tubeRef = BuildTube(Ad, Bd, Klqr, 1.0);   // per-unit tube (w_max factor pulled out)
        var sbr = new StringBuilder("state,radius_per_unit_w\n");
        for (int i = 0; i < 4; i++)
            sbr.Append(E12((double)i)).Append(',').Append(E12(tubeRef.Radii[i])).Append('\n');
        File.WriteAllText(Path.Combine(res, "tube_radii_csharp_h2.csv"), sbr.ToString());
        BuildCondensed(Ad, Bd, Qd, Rd, P, NH, out var H, out var T, out var Sfree, out var Qbar);

        var kappaLines = new List<string>();
        var blocks = new List<string>();
        double zSum = 0.0;
        foreach (double wMax in new[] { 0.01, 0.02, 0.05 })
        {
            var tube = BuildTube(Ad, Bd, Klqr, wMax);
            kappaLines.Add($"  \"{Rfmt(wMax)}\": {Rfmt(tube.Kappa)}");
            string wTag = ("w" + Rfmt(wMax) + "_").Replace(".", "p");
            foreach (bool tighten in new[] { false, true })
            {
                string tag = wTag + (tighten ? "tight" : "raw");
                RunStudy(Ad, Bd, Qd, Rd, P, Klqr, H, T, Sfree, Qbar, tube, wMax, tighten, null,
                         tag, res, ref zSum, blocks, $"w={Rfmt(wMax)}");
            }
        }
        // bound-active study: phi0 = 0.5 (the ch6 riding scenario), w_max = 0.02
        var tube5 = BuildTube(Ad, Bd, Klqr, 0.02);
        var x5 = new[] { 0.0, 0.0, 0.5, 0.0 };
        foreach (bool tighten in new[] { false, true })
        {
            string tag = "phi5_" + (tighten ? "tight" : "raw");
            RunStudy(Ad, Bd, Qd, Rd, P, Klqr, H, T, Sfree, Qbar, tube5, 0.02, tighten, x5,
                     tag, res, ref zSum, blocks, "phi0=0.5");
        }

        var sb = new StringBuilder();
        sb.Append("{\n");
        sb.Append(" \"section\": \"sec7_2_tube_mpc layer A (cart-pole)\",\n");
        sb.Append(" \"platform\": \"csharp\",\n");
        sb.Append(CI, $" \"N\": {NH},\n");
        sb.Append(CI, $" \"Ts\": {Rfmt(TS)},\n");
        sb.Append(" \"ancillary\": \"ch4 LQR gain (K_lqr)\",\n");
        sb.Append(CI, $" \"beta\": {Rfmt(tubeRef.Beta)},\n");
        sb.Append(CI, $" \"rho_Acl\": {Rfmt(tubeRef.Rho)},\n");
        sb.Append(" \"kappa_at_wmax\": {\n");
        sb.Append(string.Join(",\n", kappaLines));
        sb.Append("\n },\n \"studies\": {\n");
        sb.Append(string.Join(",\n", blocks));
        sb.Append("\n },\n");
        sb.Append(CI, $" \"z_sum\": \"{F12(zSum)}\",\n");
        sb.Append(CI, $" \"wall_s\": {Rfmt(sw.Elapsed.TotalSeconds)}\n");
        sb.Append("}\n");
        File.WriteAllText(Path.Combine(res, "summary_tube_csharp_h2.json"), sb.ToString());
        Console.WriteLine("z_sum=" + F12(zSum));
        Console.WriteLine("done in " + sw.Elapsed.TotalSeconds.ToString("F1", CI) + " s");
    }

    // ---------------- parallel ensemble benchmark (chapter convention) ----------------
    // The parallel unit is one MC closed loop (500 steps, seed offset 100*i); results are
    // written into fixed slots and reduced sequentially, so the checksum is invariant to
    // the worker count. Output: workers,median_s,checksum rows (median of 3 reps).
    static void BenchEnsemble<TResult>(int nTasks, Func<int, TResult> taskFn, Func<TResult, double> chkValue,
        string csvPath, double wMax)
    {
        var rows = new List<string> { "workers,median_s,checksum" };
        string refr = null;
        foreach (int workers in new[] { 1, 2, 4, 8, 12, 16, 20, 24 })
        {
            var times = new List<double>();
            string chk = null;
            for (int rep = 0; rep < 3; rep++)
            {
                var outputs = new TResult[nTasks];
                var t0 = System.Diagnostics.Stopwatch.StartNew();
                if (workers == 1)
                {
                    for (int i = 0; i < nTasks; i++) outputs[i] = taskFn(i);
                }
                else
                {
                    int chunk = (nTasks + workers - 1) / workers;
                    var ts = new List<Task>();
                    for (int w = 0; w < workers; w++)
                    {
                        int lo = w * chunk, hi = Math.Min(nTasks, lo + chunk);
                        ts.Add(Task.Run(() => { for (int i = lo; i < hi; i++) outputs[i] = taskFn(i); }));
                    }
                    Task.WaitAll(ts.ToArray());
                }
                t0.Stop();
                times.Add(t0.Elapsed.TotalSeconds);
                double sum = 0.0;
                for (int i = 0; i < nTasks; i++) sum += chkValue(outputs[i]);
                chk = F10(sum);
            }
            if (refr == null) refr = chk;
            if (chk != refr) throw new Exception("checksum changed with worker count");
            times.Sort();
            double med = times[1];
            rows.Add($"{workers},{med.ToString("F3", CI)},{chk}");
            Console.WriteLine($"  workers={workers}: median {med.ToString("F2", CI)} s checksum {chk}");
        }
        File.WriteAllText(csvPath, string.Join("\n", rows) + "\n");
    }
    static string F10(double v) => v.ToString("F10", CI);

    static void BenchCartpole()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        BenchEnsemble(32, i => OneMc(0.02, true, 100 * i), m => m.FinalPhi,
            Path.Combine(res, "speedup_72_csharp_h2.csv"), 0.02);
    }

    // ---------------- CSTR layer B (port of cstr_tube.py) ----------------
    static double[] RhsCstr(double[] x, double u, double k0, double dH)
    {
        double c = x[0], T = x[1];
        double r = k0 * c * Math.Exp(dH * (1.0 / 1.15 - 1.0 / T));
        return new[] { 1.0 - c - r, 1.0 - T + 0.5 * r + u };
    }
    static double[] Rk4Cstr(double[] x, double u, double h, double k0, double dH)
    {
        var k1 = RhsCstr(x, u, k0, dH);
        var x2 = new[] { x[0] + 0.5 * h * k1[0], x[1] + 0.5 * h * k1[1] };
        var k2 = RhsCstr(x2, u, k0, dH);
        var x3 = new[] { x[0] + 0.5 * h * k2[0], x[1] + 0.5 * h * k2[1] };
        var k3 = RhsCstr(x3, u, k0, dH);
        var x4 = new[] { x[0] + h * k3[0], x[1] + h * k3[1] };
        var k4 = RhsCstr(x4, u, k0, dH);
        return new[] {
            x[0] + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]),
            x[1] + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) };
    }
    static double[,] Jacobian(double[] x, double u, double k0, double dH)
    {
        double c = x[0], T = x[1];
        double e = Math.Exp(dH * (1.0 / 1.15 - 1.0 / T));
        double r = k0 * c * e;
        double drDc = k0 * e;
        double drDT = k0 * c * e * dH / (T * T);
        return new double[2, 2] { { drDc * -1.0 + -1.0, 0.0 }, { 0.5 * drDc, -0.5 * drDT - 1.0 } };
    }

    static double[] DareSmall(double[,] Ad, double[] Bd, double[,] Qd, double Rd)
    {
        // 2x2 DARE by value iteration from P = 0 (same recursion as the 4x4 ch4 solver)
        var P = new double[2, 2];
        var K = new double[2];
        for (int it = 0; it < 30000; it++)
        {
            var v = new[] { Bd[0] * P[0, 0] + Bd[1] * P[1, 0], Bd[0] * P[0, 1] + Bd[1] * P[1, 1] };  // Bd' P
            double S = Rd + Dot(v, Bd);
            for (int j = 0; j < 2; j++) K[j] = (v[0] * Ad[0, j] + v[1] * Ad[1, j]) / S;
            var Acl = new double[2, 2];
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) Acl[i, j] = Ad[i, j] - Bd[i] * K[j];
            var Pn = MatAdd(Qd, MatMul(Trans(Ad), MatMul(P, Acl)));
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) Pn[i, j] = 0.5 * (Pn[i, j] + Pn[j, i]);
            double err = 0, pmax = 0;
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) { err = Math.Max(err, Math.Abs(Pn[i, j] - P[i, j])); pmax = Math.Max(pmax, Math.Abs(P[i, j])); }
            P = Pn;
            if (err < 1e-12 * Math.Max(1.0, pmax)) break;
        }
        var v2 = new[] { Bd[0] * P[0, 0] + Bd[1] * P[1, 0], Bd[0] * P[0, 1] + Bd[1] * P[1, 1] };
        double S2 = Rd + Dot(v2, Bd);
        for (int j = 0; j < 2; j++) K[j] = (v2[0] * Ad[0, j] + v2[1] * Ad[1, j]) / S2;
        return K;
    }

    // frozen ancillary gain schedule along the recorded nominal program
    static void GainSchedule(double[] uNom, double k0p, double dHp, out double[][] Ks, out double[][] xNom)
    {
        var x = new[] { C0_C, T0_C };
        Ks = new double[NSTEPS_C][];
        xNom = new double[NSTEPS_C + 1][];
        xNom[0] = new[] { x[0], x[1] };
        double h = TS_C / NSUB_C;
        for (int k = 0; k < NSTEPS_C; k++)
        {
            var Aj = Jacobian(x, uNom[k], k0p, dHp);
            double[] B = { 0.0, 1.0 };   // control enters only the T equation
            var A2 = MatMul(Aj, Aj);
            var Ad = new double[2, 2];
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    Ad[i, j] = (i == j ? 1.0 : 0.0) + TS_C * Aj[i, j] + 0.5 * TS_C * TS_C * A2[i, j];
            var AB = MatVec(Aj, B);
            var Bd = new[] { TS_C * B[0] + 0.5 * TS_C * TS_C * AB[0], TS_C * B[1] + 0.5 * TS_C * TS_C * AB[1] };
            var Qd = new double[2, 2];
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    Qd[i, j] = TS_C * (i == j ? QLQR[i] : 0.0)
                               + 0.5 * TS_C * TS_C * (QLQR[j] * Aj[j, i] + QLQR[i] * Aj[i, j]);
            double Rd = TS_C * RLQR;
            Ks[k] = DareSmall(Ad, Bd, Qd, Rd);
            for (int s2 = 0; s2 < NSUB_C; s2++)
                x = Rk4Cstr(x, uNom[k], h, k0p, dHp);
            xNom[k + 1] = new[] { x[0], x[1] };
        }
    }

    class CstrRun { public double[][] Xs; public double[] Us; public double TPeak, Final; public int Violations; }

    static CstrRun RunLoopCstr(double[][] Ks, double[][] xNom, double[] uNom, double k0p, double dHp,
        double wMax, double[] wseq, double k0, double dH, bool feedforward)
    {
        var x = new[] { C0_C, T0_C };
        var us = new double[NSTEPS_C];
        var xs = new double[NSTEPS_C + 1][];
        xs[0] = new[] { x[0], x[1] };
        int viol = 0;
        double Tpk = 0.0;
        double h = TS_C / NSUB_C;
        for (int k = 0; k < NSTEPS_C; k++)
        {
            double u = uNom[k] + (feedforward ? Dot(Ks[k], new[] { x[0] - xNom[k][0], x[1] - xNom[k][1] }) : 0.0);
            u = Math.Min(Math.Max(u, -USAT_C), USAT_C);
            for (int i = 0; i < NSUB_C; i++)
            {
                x = Rk4Cstr(x, u, h, k0, dH);
                x[1] += wseq[k] / NSUB_C;     // distributed T-disturbance over the period
            }
            us[k] = u;
            xs[k + 1] = new[] { x[0], x[1] };
            Tpk = Math.Max(Tpk, x[1]);
            if (x[1] > TCEIL_C + 1e-9) viol++;
        }
        return new CstrRun { Xs = xs, Us = us, TPeak = Tpk, Final = x[1], Violations = viol };
    }

    // shared read-only design data for the CSTR MC/bench tasks (thread-safe reads)
    static double[][] gKs;
    static double[][] gXNom;
    static double[] gUNom;
    static double[,] gScen;

    static (double TPeak, int Violations, double Final) OneMcCstr(double wMax, bool feedforward, int off)
    {
        var wseq = new double[NSTEPS_C];
        for (int k = 0; k < NSTEPS_C; k++)
            wseq[k] = wMax * (2.0 * Halton1((k + off) % NSTEPS_C + 1, 2) - 1.0);   // np.roll(h2, -off)
        int idx = (off * 7 + 3) % 32;
        double k0 = gScen[idx, 0], dH = gScen[idx, 1];
        var r = RunLoopCstr(gKs, gXNom, gUNom, k0, dH, wMax, wseq, k0, dH, feedforward);
        return (r.TPeak, r.Violations, r.Final);
    }

    static double[,] LoadScenarios(string path)
    {
        if (!File.Exists(path))
        {
            // own Halton K=32 generation, identical to sec7_1 python/cstr_scenarios.py make_scenarios()
            var sb = new StringBuilder("k0,dH\n");
            for (int k = 0; k < 32; k++)
            {
                double k0 = 0.35 + 0.15 * Halton1(k + 1, 2);
                double dH = 2.8 + 0.4 * Halton1(k + 1, 3);
                if (k == 0) { k0 = 3.0 / 7.0; dH = 3.0; }
                sb.Append(E12(k0)).Append(',').Append(E12(dH)).Append('\n');
            }
            string h2Path = Path.Combine(Path.GetDirectoryName(path) ?? ".",
                                         Path.GetFileNameWithoutExtension(path) + "_h2" + Path.GetExtension(path));
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(h2Path)));
            File.WriteAllText(h2Path, sb.ToString());
            Console.WriteLine("scenarios_32.csv was missing; generated " + Path.GetFileName(h2Path) + " (own Halton K=32 code)");
            path = h2Path;
        }
        var lines = File.ReadAllLines(path);
        var S = new double[32, 2];
        int row = 0;
        for (int i = 1; i < lines.Length && row < 32; i++)
        {
            if (lines[i].Length == 0) continue;
            var p = lines[i].Split(',');
            S[row, 0] = double.Parse(p[0], CI);
            S[row, 1] = double.Parse(p[1], CI);
            row++;
        }
        if (row != 32) throw new Exception("scenarios file must hold 32 rows: " + path);
        return S;
    }

    static double[] ReadNominalProgram(string path)
    {
        // column 4 (index 3) of the ch6 sec6.1 recorded trajectory, first NSTEPS_C rows
        var lines = File.ReadAllLines(path);
        var u = new List<double>();
        for (int i = 1; i < lines.Length && u.Count < NSTEPS_C; i++)
        {
            if (lines[i].Length == 0) continue;
            u.Add(double.Parse(lines[i].Split(',')[3], CI));
        }
        if (u.Count < NSTEPS_C) throw new Exception("nominal program too short: " + path);
        return u.ToArray();
    }

    static void MainCstr()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        string here = Directory.GetCurrentDirectory();
        string ch6 = Path.Combine(here, "..", "..", "..", "ch06_mpc", "sec6_1_cstr", "results", "traj_mpc_python.csv");
        string scen = Path.Combine(here, "..", "..", "sec7_1_scenarios", "results", "scenarios_32.csv");
        var sw = System.Diagnostics.Stopwatch.StartNew();
        gUNom = ReadNominalProgram(ch6);
        gScen = LoadScenarios(scen);
        GainSchedule(gUNom, K0NOM, DHNOM, out gKs, out gXNom);
        var blocks = new List<string>();
        foreach (double wMax in new[] { 0.005, 0.01, 0.02 })
        {
            foreach (bool ff in new[] { true, false })
            {
                string tag = ("w" + Rfmt(wMax) + "_" + (ff ? "fb" : "open")).Replace(".", "p");
                var wseq = new double[NSTEPS_C];
                for (int k = 0; k < NSTEPS_C; k++)
                    wseq[k] = wMax * (2.0 * Halton1(k + 1, 2) - 1.0);
                var r = RunLoopCstr(gKs, gXNom, gUNom, K0NOM, DHNOM, wMax, wseq, K0NOM, DHNOM, ff);
                var sb = new StringBuilder();
                sb.Append(CI, $"  \"{tag}\": {{\n");
                sb.Append(CI, $"   \"T_peak\": {Rfmt(r.TPeak)},\n");
                sb.Append(CI, $"   \"violations\": {r.Violations},\n");
                sb.Append(CI, $"   \"T_final\": {Rfmt(r.Final)}\n  }}");
                var st = new StringBuilder("time,c,T,u\n");
                for (int k = 0; k < NSTEPS_C; k++)
                    st.Append(CI, $"{E12(k * TS_C)},{E12(r.Xs[k][0])},{E12(r.Xs[k][1])},{E12(r.Us[k])}\n");
                File.WriteAllText(Path.Combine(res, $"traj_ctube_{tag}_csharp.csv"), st.ToString());
                // parameter-error MC (32 CRN scenarios)
                double tpkMax = double.NegativeInfinity, tfSum = 0.0;
                int violSum = 0;
                for (int i = 0; i < 32; i++)
                {
                    var m = OneMcCstr(wMax, ff, i);
                    tpkMax = Math.Max(tpkMax, m.TPeak);
                    violSum += m.Violations;
                    tfSum += m.Final;
                }
                double tfMean = tfSum / 32.0;
                sb.Append(CI, $",\n  \"{tag}_mc\": {{\n");
                sb.Append(CI, $"   \"T_peak_max\": {Rfmt(tpkMax)},\n");
                sb.Append(CI, $"   \"violations_total\": {violSum},\n");
                sb.Append(CI, $"   \"T_final_mean\": {Rfmt(tfMean)}\n  }}");
                blocks.Add(sb.ToString());
                Console.WriteLine($"w={Rfmt(wMax)} fb={ff}: Tpk={r.TPeak.ToString("F4", CI)} viol={r.Violations} | " +
                    $"mc32: Tpk_max={tpkMax.ToString("F4", CI)} viol={violSum}");
            }
        }
        double zSum = SumStudyTFinal(blocks);   // the 6 study T_final values, insertion order
        var sb2 = new StringBuilder();
        sb2.Append("{\n");
        sb2.Append(" \"section\": \"sec7_2_tube_mpc layer B (CSTR)\",\n");
        sb2.Append(" \"platform\": \"csharp\",\n");
        sb2.Append(" \"ancillary\": \"per-step linearization LQR\",\n");
        sb2.Append(" \"studies\": {\n");
        sb2.Append(string.Join(",\n", blocks));
        sb2.Append("\n },\n");
        sb2.Append(CI, $" \"z_sum\": \"{F12(zSum)}\",\n");
        sb2.Append(CI, $" \"wall_s\": {Rfmt(sw.Elapsed.TotalSeconds)}\n");
        sb2.Append("}\n");
        File.WriteAllText(Path.Combine(res, "summary_ctube_csharp_h2.json"), sb2.ToString());
        Console.WriteLine("z_sum=" + F12(zSum) + " done in " + sw.Elapsed.TotalSeconds.ToString("F1", CI) + " s");
    }
    static double SumStudyTFinal(List<string> blocks)
    {
        double s = 0.0;
        for (int b = 0; b < blocks.Count; b += 2) s += StudyTFinal(blocks[b]);
        return s;
    }
    static double StudyTFinal(string block)
    {
        foreach (var line in block.Split('\n'))
            if (line.Contains("\"T_final\":"))
                return double.Parse(line.Split(':')[1].Trim().TrimEnd(','), CI);
        throw new Exception("T_final not found in study block");
    }

    static void BenchCstr()
    {
        string res = ResDir();
        Directory.CreateDirectory(res);
        string here = Directory.GetCurrentDirectory();
        gUNom = ReadNominalProgram(Path.Combine(here, "..", "..", "..", "ch06_mpc", "sec6_1_cstr", "results", "traj_mpc_python.csv"));
        gScen = LoadScenarios(Path.Combine(here, "..", "..", "sec7_1_scenarios", "results", "scenarios_32.csv"));
        GainSchedule(gUNom, K0NOM, DHNOM, out gKs, out gXNom);
        BenchEnsemble(32, i => OneMcCstr(0.01, true, i), m => m.Final,
            Path.Combine(res, "speedup_72b_csharp_h2.csv"), 0.01);
    }

    static void Main(string[] args)
    {
        string mode = args.Length > 0 ? args[0] : "cartpole";
        switch (mode)
        {
            case "cstr": MainCstr(); break;
            case "bench": BenchCartpole(); break;
            case "bench-cstr": BenchCstr(); break;
            case "eigtest":
            {
                LinearAB(out var A, out var B);
                Discretize(A, B, TS, out var Ad, out var Bd, out var Qd, out var Rd);
                Dare(Ad, Bd, Qd, Rd, out _, out var K);
                var Acl = new double[4, 4];
                for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) Acl[i, j] = Ad[i, j] - Bd[i] * K[j];
                Console.WriteLine("rho(Acl) = " + Rfmt(SpectralRadius(Acl)) + "  (Python ethalon 0.9932546389321814)");
                break;
            }
            default: MainCartpole(); break;
        }
    }
}
