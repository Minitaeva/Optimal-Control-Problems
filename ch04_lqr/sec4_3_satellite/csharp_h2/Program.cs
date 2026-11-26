// LQR for a rigid satellite (Part A: attitude slew) and CW orbit stabilization (Part B).
// Single source of truth: _work/ch04/SPEC.md section 3. No NuGet: own matrix code
// (row-major double[]), Gaussian elimination with partial pivoting; eigenvalues of the
// closed-loop matrix via real Hessenberg reduction + complex shifted QR iteration.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
// grid 1..24). Protocol otherwise identical to the host-1 benchmark.
// Usage: dotnet run -- att|cw|bench [outdir]   (outdir default "results")
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

class Program
{
    // Part A constants (attitude).
    const double J1 = 200.0, J2 = 150.0, J3 = 100.0;   // kg m^2, principal inertias
    const double Usat = 2.0;                            // N m, simulation-only saturation
    const double DtRic = 0.01;                          // design period, s (A^2 = 0: Taylor-2 exact)
    const int NRic = 20000; const double TolRic = 1e-12;
    const double DtSim = 0.01; const int NSteps = 4000; // 40 s slew
    const double Theta0 = 0.3;                          // rad, nominal slew angle
    static readonly double[] Axis0 = { 1.0/Math.Sqrt(3.0), 1.0/Math.Sqrt(3.0), 1.0/Math.Sqrt(3.0) };
    static readonly double[] Thetas = { 0.1, 0.2, 0.3, 0.4 };
    static readonly double[][] Axes = {
        new double[]{1.0,0.0,0.0}, new double[]{0.0,1.0,0.0},
        new double[]{0.0,0.0,1.0},
        new double[]{1.0/Math.Sqrt(3.0),1.0/Math.Sqrt(3.0),1.0/Math.Sqrt(3.0)} };

    // Part B constants (CW orbit).
    const double Mu = 3.986004418e14;   // m^3/s^2
    const double R0 = 7.0e6;            // m
    static readonly double Norb = Math.Sqrt(Mu / (R0*R0*R0));
    static readonly double Torb = 2.0*Math.PI / Norb;
    const double Asat = 0.1;            // m/s^2, simulation-only saturation
    const double DtRicCw = 1.0;
    const double DtSimCw = 1.0;
    static readonly int NStepsCw = (int)Math.Round(2.0*Torb / 1.0);   // 2 orbital periods
    static readonly double[] Z0 = { 50.0, -30.0, 20.0, 0.05, -0.02, 0.01 };

    static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    // ---------- small matrix helpers (row-major) ----------
    static double[] Eye(int n) { var E = new double[n*n]; for (int i = 0; i < n; i++) E[i*n+i] = 1.0; return E; }
    static double[] Mul(double[] A, double[] B, int n, int m, int p)
    {
        var C = new double[n*p];
        for (int i = 0; i < n; i++)
            for (int k = 0; k < m; k++)
            {
                double a = A[i*m+k]; if (a == 0.0) continue;
                for (int j = 0; j < p; j++) C[i*p+j] += a * B[k*p+j];
            }
        return C;
    }
    static double[] Trans(double[] A, int n, int m)
    { var T = new double[m*n]; for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) T[j*n+i] = A[i*m+j]; return T; }
    static double[] Add(double[] A, double[] B) { var C = new double[A.Length]; for (int i = 0; i < A.Length; i++) C[i] = A[i] + B[i]; return C; }
    static double[] Sub(double[] A, double[] B) { var C = new double[A.Length]; for (int i = 0; i < A.Length; i++) C[i] = A[i] - B[i]; return C; }
    static double Frob(double[] A) { double s = 0.0; for (int i = 0; i < A.Length; i++) s += A[i]*A[i]; return Math.Sqrt(s); }

    // Solve A X = B (A n x n, B n x p) by Gaussian elimination with partial pivoting.
    static double[] SolveMat(double[] A, double[] B, int n, int p)
    {
        var M = (double[])A.Clone(); var X = (double[])B.Clone();
        for (int col = 0; col < n; col++)
        {
            int piv = col;
            for (int r = col+1; r < n; r++) if (Math.Abs(M[r*n+col]) > Math.Abs(M[piv*n+col])) piv = r;
            if (piv != col)
            {
                for (int j = 0; j < n; j++) (M[col*n+j], M[piv*n+j]) = (M[piv*n+j], M[col*n+j]);
                for (int j = 0; j < p; j++) (X[col*p+j], X[piv*p+j]) = (X[piv*p+j], X[col*p+j]);
            }
            double d = M[col*n+col];
            for (int j = 0; j < n; j++) M[col*n+j] /= d;
            for (int j = 0; j < p; j++) X[col*p+j] /= d;
            for (int r = 0; r < n; r++)
            {
                if (r == col) continue;
                double f = M[r*n+col];
                if (f == 0.0) continue;
                for (int j = 0; j < n; j++) M[r*n+j] -= f * M[col*n+j];
                for (int j = 0; j < p; j++) X[r*p+j] -= f * X[col*p+j];
            }
        }
        return X;
    }

    // ZOH discretization by the 2nd-order Taylor truncation (fixed design formulas):
    //   Ad = I + ts*A + ts^2/2*A^2, Bd = ts*B + ts^2/2*A*B,
    //   Qd = ts*Q + ts^2/2*(A'Q + Q*A), Rd = ts*R.  (n = state dim, m = input dim)
    static void Discretize(double[] A, double[] B, double[] Q, double[] R, double ts,
                           int n, int m, out double[] Ad, out double[] Bd, out double[] Qd, out double[] Rd)
    {
        double[] A2 = Mul(A, A, n, n, n);
        Ad = new double[n*n];
        for (int i = 0; i < n; i++) Ad[i*n+i] = 1.0;
        for (int i = 0; i < n*n; i++) Ad[i] += ts*A[i] + 0.5*ts*ts*A2[i];
        Bd = Add(Scale(B, ts), Scale(Mul(A, B, n, n, m), 0.5*ts*ts));
        double[] At = Trans(A, n, n);
        Qd = Add(Scale(Q, ts), Scale(Add(Mul(At, Q, n, n, n), Mul(Q, A, n, n, n)), 0.5*ts*ts));
        Rd = Scale(R, ts);
    }
    static double[] Scale(double[] A, double s) { var C = new double[A.Length]; for (int i = 0; i < A.Length; i++) C[i] = s*A[i]; return C; }

    // Discrete DARE by value iteration from P = 0; converges monotonically to the
    // stabilizing solution provided (Ad,Bd) is stabilizable and (Ad, Qd^(1/2)) detectable;
    // callers verify the tolerance, the DARE residual, and rho(Ad - Bd K). The discrete
    // criterion J_d = sum T_s*(x'Qx + u'Ru) is a self-standing formulation (the exact
    // continuous-criterion ZOH discretization adds a state-control cross term, neglected
    // at T_s = 0.01 s / 1 s respectively).
    static double[] Dare(double[] Ad, double[] Bd, double[] Qd, double[] Rd, out double[] Kout, out int iters)
    {
        int n = 6, m = 3;
        double[] At = Trans(Ad, n, n);
        double[] Bt = Trans(Bd, n, m);
        double[] P = new double[n*n];
        double[] K = new double[m*n];
        iters = 0;
        for (int it = 0; it < NRic; it++)
        {
            iters = it + 1;
            double[] S = Add(Rd, Mul(Bt, Mul(P, Bd, n, n, m), m, n, m));          // m x m
            double[] Knew = SolveMat(S, Mul(Bt, Mul(P, Ad, n, n, n), m, n, n), m, n); // m x n
            double[] AmBK = Sub(Ad, Mul(Bd, Knew, n, m, n));
            double[] Pn = Add(Qd, Mul(At, Mul(P, AmBK, n, n, n), n, n, n));
            double err = Frob(Sub(Pn, P)) / Math.Max(Frob(P), 1e-300);
            P = Pn; K = Knew;
            if (err < TolRic) break;
        }
        double[] Sf = Add(Rd, Mul(Bt, Mul(P, Bd, n, n, m), m, n, m));
        Kout = SolveMat(Sf, Mul(Bt, Mul(P, Ad, n, n, n), m, n, n), m, n);
        return P;
    }

    static double RiccatiResidual(double[] Ad, double[] Bd, double[] Qd, double[] Rd, double[] P, double[] K)
    {
        int n = 6, m = 3;
        double[] At = Trans(Ad, n, n); double[] Bt = Trans(Bd, n, m);
        double[] R = Sub(Sub(Add(Qd, Mul(At, Mul(P, Ad, n, n, n), n, n, n)), P),
                         Mul(At, Mul(P, Mul(Bd, K, n, m, n), n, n, n), n, n, n));
        return Frob(R);
    }

    // Spectral radius via real Hessenberg reduction + complex shifted QR iteration
    // (backward stable; the closed-loop spectrum is tightly clustered, so
    // characteristic-polynomial root finders are ill-conditioned and unusable).
    static double SpectralRadius(double[] Areal, int n)
    {
        // --- real Householder reduction to upper Hessenberg ---
        var H = (double[])Areal.Clone();
        for (int k = 0; k < n-2; k++)
        {
            double nrm = 0.0;
            for (int i = k+1; i < n; i++) nrm += H[i*n+k]*H[i*n+k];
            nrm = Math.Sqrt(nrm);
            if (nrm < 1e-300) continue;
            double x0 = H[(k+1)*n+k];
            double alpha = x0 >= 0.0 ? -nrm : nrm;
            var v = new double[n-k-1];
            double vv = 0.0;
            v[0] = x0 - alpha;
            for (int i = 1; i < v.Length; i++) v[i] = H[(k+1+i)*n+k];
            for (int i = 0; i < v.Length; i++) vv += v[i]*v[i];
            if (vv < 1e-300) continue;
            // P = I - 2 v v^T / (v^T v); apply from left to rows k+1..n-1, cols k..n-1
            for (int j = k; j < n; j++)
            {
                double dot = 0.0;
                for (int i = 0; i < v.Length; i++) dot += v[i]*H[(k+1+i)*n+j];
                double f = 2.0*dot/vv;
                for (int i = 0; i < v.Length; i++) H[(k+1+i)*n+j] -= f*v[i];
            }
            // apply from right to cols k+1..n-1, rows 0..n-1
            for (int i = 0; i < n; i++)
            {
                double dot = 0.0;
                for (int j = 0; j < v.Length; j++) dot += H[i*n+(k+1+j)]*v[j];
                double f = 2.0*dot/vv;
                for (int j = 0; j < v.Length; j++) H[i*n+(k+1+j)] -= f*v[j];
            }
        }
        // --- complex shifted QR with deflation ---
        var z = new Cx[n,n];
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) z[i,j] = new Cx(H[i*n+j], 0.0);
        var cs = new Cx[n]; var ccs = new double[n];
        int hi = n-1; int sweeps = 0;
        while (hi > 0 && sweeps < 1000)
        {
            sweeps++;
            // deflation checks
            for (int i = hi; i > 0; i--)
            {
                double t = Math.Abs(z[i-1,i-1].Re) + Math.Abs(z[i,i].Re);
                if (t == 0.0) t = 1.0;
                if (CxAbs(z[i,i-1]) <= 1e-14*t) z[i,i-1] = new Cx(0.0, 0.0);
            }
            while (hi > 0 && CxAbs(z[hi,hi-1]) == 0.0) hi--;
            if (hi == 0) break;
            int lo = hi;
            while (lo > 0 && CxAbs(z[lo,lo-1]) != 0.0) lo--;
            // Wilkinson shift from the trailing 2x2 of the active block
            Cx mu = WilkinsonShift(z[hi-1,hi-1], z[hi-1,hi], z[hi,hi-1], z[hi,hi]);
            // phase 1: R = G...(H - mu I) via Givens on the active block
            for (int i = lo; i <= hi; i++) z[i,i] = Cx.Sub(z[i,i], mu);
            for (int i = lo; i < hi; i++)
            {
                Cx a = z[i,i]; Cx b = z[i+1,i];
                double aa = CxAbs(a);
                if (aa < 1e-300) { ccs[i] = 0.0; cs[i] = new Cx(1.0, 0.0); }
                else
                {
                    double t = Math.Sqrt(aa*aa + CxAbs(b)*CxAbs(b));
                    ccs[i] = aa/t;
                    cs[i] = new Cx(a.Re/aa, a.Im/aa);
                    cs[i] = Cx.Mul(cs[i], new Cx(b.Re/t, -b.Im/t));
                }
                // apply G_i to rows i, i+1, columns i..hi
                for (int j = i; j <= hi; j++)
                {
                    Cx h1 = z[i,j], h2 = z[i+1,j];
                    z[i,j] = new Cx(ccs[i]*h1.Re + cs[i].Re*h2.Re - cs[i].Im*h2.Im,
                                    ccs[i]*h1.Im + cs[i].Re*h2.Im + cs[i].Im*h2.Re);
                    z[i+1,j] = new Cx(-cs[i].Re*h1.Re - cs[i].Im*h1.Im + ccs[i]*h2.Re,
                                      -cs[i].Re*h1.Im + cs[i].Im*h1.Re + ccs[i]*h2.Im);
                }
                z[i+1,i] = new Cx(0.0, 0.0);
            }
            // phase 2: H = R Q + mu I  (right-multiply by G_i^H in order)
            for (int i = lo; i < hi; i++)
            {
                int rmax = Math.Min(i+1, hi);
                for (int r = lo; r <= rmax; r++)
                {
                    Cx h1 = z[r,i], h2 = z[r,i+1];
                    // col_i <- c*col_i + conj(s)*col_{i+1};  col_{i+1} <- -s*col_i + c*col_{i+1}
                    z[r,i] = new Cx(ccs[i]*h1.Re + cs[i].Re*h2.Re + cs[i].Im*h2.Im,
                                    ccs[i]*h1.Im + cs[i].Re*h2.Im - cs[i].Im*h2.Re);
                    z[r,i+1] = new Cx(-cs[i].Re*h1.Re + cs[i].Im*h1.Im + ccs[i]*h2.Re,
                                      -cs[i].Re*h1.Im - cs[i].Im*h1.Re + ccs[i]*h2.Im);
                }
            }
            for (int i = lo; i <= hi; i++) z[i,i] = Cx.Add(z[i,i], mu);   // undo the shift
        }
        double rho = 0.0;
        for (int i = 0; i < n; i++) rho = Math.Max(rho, CxAbs(z[i,i]));
        return rho;
    }
    static double CxAbs(Cx a) => Math.Sqrt(a.Re*a.Re + a.Im*a.Im);
    static Cx WilkinsonShift(Cx a, Cx b, Cx c, Cx d)
    {
        // eigenvalues of [[a,b],[c,d]]: (a+d)/2 +- sqrt(((a-d)/2)^2 + b c); pick closer to d
        Cx tr = Cx.Add(a, d); tr = new Cx(0.5*tr.Re, 0.5*tr.Im);
        Cx disc = Cx.Add(Cx.Sq(Cx.Sub(a, d).Half()), Cx.Mul(b, c));
        Cx s = Cx.Sqrt(disc);
        Cx l1 = Cx.Add(tr, s); Cx l2 = Cx.Sub(tr, s);
        return CxAbs(Cx.Sub(l1, d)) <= CxAbs(Cx.Sub(l2, d)) ? l1 : l2;
    }
    struct Cx
    {
        public double Re, Im;
        public Cx(double re, double im) { Re = re; Im = im; }
        public Cx Half() => new Cx(0.5*Re, 0.5*Im);
        public static Cx Add(Cx a, Cx b) => new Cx(a.Re+b.Re, a.Im+b.Im);
        public static Cx Sub(Cx a, Cx b) => new Cx(a.Re-b.Re, a.Im-b.Im);
        public static Cx Mul(Cx a, Cx b) => new Cx(a.Re*b.Re - a.Im*b.Im, a.Re*b.Im + a.Im*b.Re);
        public static Cx Sq(Cx a) => Mul(a, a);
        public static Cx Sqrt(Cx a)
        {
            double r = Math.Sqrt(a.Re*a.Re + a.Im*a.Im);
            if (r == 0.0) return new Cx(0.0, 0.0);
            double re, im;
            if (a.Re >= 0.0) { re = Math.Sqrt(0.5*(r + a.Re)); im = a.Im/(2.0*re); }
            else
            {
                im = (a.Im >= 0.0 ? 1.0 : -1.0)*Math.Sqrt(0.5*(r - a.Re));
                re = a.Im/(2.0*im);
            }
            return new Cx(re, im);
        }
        public static Cx Div(Cx a, Cx b)
        {
            double d = b.Re*b.Re + b.Im*b.Im;
            return new Cx((a.Re*b.Re + a.Im*b.Im)/d, (a.Im*b.Re - a.Re*b.Im)/d);
        }
    }

    // ---------- Part A: attitude ----------
    static double[] Qmul(double[] a, double[] b)  // scalar-first quaternion product
    {
        return new double[] {
            a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
            a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
            a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
            a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0] };
    }

    static void DesignAB(out double[] A, out double[] B)
    {
        A = new double[36]; B = new double[18];
        for (int i = 0; i < 3; i++) { A[i*6 + (i+3)] = 1.0; B[(3+i)*3 + i] = 1.0 / new double[]{J1,J2,J3}[i]; }
    }
    static double[] QAtt() { return new double[] { 10,0,0,0,0,0, 0,10,0,0,0,0, 0,0,10,0,0,0, 0,0,0,1,0,0, 0,0,0,0,1,0, 0,0,0,0,0,1 }; }
    static double[] RAtt() { return new double[] { 1,0,0, 0,1,0, 0,0,1 }; }

    // Nonlinear right-hand side: qd = 0.5*q (x) [0;w], J*wd = u - w x (J w).
    static void RhsAtt(double[] q, double[] w, double[] u, double[] qd, double[] wd)
    {
        double[] wz = { 0.0, w[0], w[1], w[2] };
        double[] t = Qmul(q, wz);
        double jw0 = J1*w[0], jw1 = J2*w[1], jw2 = J3*w[2];
        double d0 = (u[0] - (w[1]*jw2 - w[2]*jw1)) / J1;
        double d1 = (u[1] - (w[2]*jw0 - w[0]*jw2)) / J2;
        double d2 = (u[2] - (w[0]*jw1 - w[1]*jw0)) / J3;
        qd[0] = 0.5*t[0]; qd[1] = 0.5*t[1]; qd[2] = 0.5*t[2]; qd[3] = 0.5*t[3];
        wd[0] = d0; wd[1] = d1; wd[2] = d2;
    }

    // One RK4 step with ZOH control; quaternion normalized AFTER the full step
    // (fixed order of operations on all platforms).
    static void Rk4Att(double[] q, double[] w, double[] u, double dt, double[] qn, double[] wn)
    {
        double[] q1 = new double[4], w1 = new double[3];
        double[] q2 = new double[4], w2 = new double[3];
        double[] q3 = new double[4], w3 = new double[3];
        double[] q4 = new double[4], w4 = new double[3];
        RhsAtt(q, w, u, q1, w1);
        for (int i = 0; i < 4; i++) q2[i] = q[i] + 0.5*dt*q1[i];
        for (int i = 0; i < 3; i++) w2[i] = w[i] + 0.5*dt*w1[i];
        RhsAtt(q2, w2, u, q2, w2);
        for (int i = 0; i < 4; i++) q3[i] = q[i] + 0.5*dt*q2[i];
        for (int i = 0; i < 3; i++) w3[i] = w[i] + 0.5*dt*w2[i];
        RhsAtt(q3, w3, u, q3, w3);
        for (int i = 0; i < 4; i++) q4[i] = q[i] + dt*q3[i];
        for (int i = 0; i < 3; i++) w4[i] = w[i] + dt*w3[i];
        RhsAtt(q4, w4, u, q4, w4);
        for (int i = 0; i < 4; i++) qn[i] = q[i] + dt*(q1[i] + 2.0*q2[i] + 2.0*q3[i] + q4[i]) / 6.0;
        for (int i = 0; i < 3; i++) wn[i] = w[i] + dt*(w1[i] + 2.0*w2[i] + 2.0*w3[i] + w4[i]) / 6.0;
        double s = Math.Sqrt(qn[0]*qn[0] + qn[1]*qn[1] + qn[2]*qn[2] + qn[3]*qn[3]);
        qn[0] /= s; qn[1] /= s; qn[2] /= s; qn[3] /= s;
    }

    // X = [2*sign(q0)*qv; w]: error attitude kept in the nearest hemisphere.
    static void DesignState(double[] q, double[] w, double[] X)
    {
        double s = q[0] >= 0.0 ? 1.0 : -1.0;
        X[0] = 2.0*s*q[1]; X[1] = 2.0*s*q[2]; X[2] = 2.0*s*q[3];
        X[3] = w[0]; X[4] = w[1]; X[5] = w[2];
    }

    static double[] MulVec(double[] K, double[] X, int n, int m)  // K m x n times X n
    {
        var y = new double[m];
        for (int i = 0; i < m; i++) { double s = 0.0; for (int j = 0; j < n; j++) s += K[i*n+j]*X[j]; y[i] = s; }
        return y;
    }

    static double QuadForm(double[] X, double[] Q, double[] u, double[] Rm)
    {
        double[] XQ = new double[6];
        for (int j = 0; j < 6; j++) { double s = 0.0; for (int k = 0; k < 6; k++) s += X[k]*Q[k*6+j]; XQ[j] = s; }
        double xqx = 0.0; for (int j = 0; j < 6; j++) xqx += XQ[j]*X[j];
        double[] uR = new double[3];
        for (int j = 0; j < 3; j++) { double s = 0.0; for (int k = 0; k < 3; k++) s += u[k]*Rm[k*3+j]; uR[j] = s; }
        double uRu = 0.0; for (int j = 0; j < 3; j++) uRu += uR[j]*u[j];
        return xqx + uRu;
    }

    static double Sat(double v, double lim) => Math.Max(-lim, Math.Min(lim, v));

    // Closed-loop slew; returns J (running-cost rectangle sum, u costed pre-saturation).
    static double RolloutJ(double[] K, double[] q0)
    {
        double[] q = (double[])q0.Clone(); double[] w = { 0.0, 0.0, 0.0 };
        double[] u = new double[3], qn = new double[4], wn = new double[3], X = new double[6];
        double[] Q = QAtt(), Rm = RAtt();
        double J = 0.0;
        for (int k = 0; k < NSteps; k++)
        {
            DesignState(q, w, X);
            var uRaw = MulVec(K, X, 6, 3);
            for (int i = 0; i < 3; i++) uRaw[i] = -uRaw[i];
            J += DtSim * QuadForm(X, Q, uRaw, Rm);
            for (int i = 0; i < 3; i++) u[i] = Sat(uRaw[i], Usat);
            Rk4Att(q, w, u, DtSim, qn, wn);
            for (int i = 0; i < 4; i++) q[i] = qn[i];
            for (int i = 0; i < 3; i++) w[i] = wn[i];
        }
        return J;
    }

    static double RolloutJcw(double[] K, double[] z0, double[] Acw, double[] Qcw, double[] Rc)
    {
        double[] z = (double[])z0.Clone();
        double[] u = new double[3], zn = new double[6];
        double J = 0.0;
        for (int k = 0; k < NStepsCw; k++)
        {
            var uRaw = MulVec(K, z, 6, 3);
            for (int i = 0; i < 3; i++) uRaw[i] = -uRaw[i];
            J += DtSimCw * QuadForm(z, Qcw, uRaw, Rc);
            for (int i = 0; i < 3; i++) u[i] = Sat(uRaw[i], Asat);
            Rk4Cw(z, u, DtSimCw, Acw, zn);
            for (int i = 0; i < 6; i++) z[i] = zn[i];
        }
        return J;
    }

    // Full rollout with trajectory recording (attitude).
    static double RolloutFull(double[] K, double[] q0, double[] qs, double[] ws, double[] us)
    {
        double[] q = (double[])q0.Clone(); double[] w = { 0.0, 0.0, 0.0 };
        double[] u = new double[3], qn = new double[4], wn = new double[3], X = new double[6];
        double[] Q = QAtt(), Rm = RAtt();
        double J = 0.0;
        for (int i = 0; i < 4; i++) qs[i] = q[i];
        for (int i = 0; i < 3; i++) ws[i] = w[i];
        for (int k = 0; k < NSteps; k++)
        {
            DesignState(q, w, X);
            var uRaw = MulVec(K, X, 6, 3);
            for (int i = 0; i < 3; i++) uRaw[i] = -uRaw[i];
            J += DtSim * QuadForm(X, Q, uRaw, Rm);
            for (int i = 0; i < 3; i++) u[i] = Sat(uRaw[i], Usat);
            for (int i = 0; i < 3; i++) us[k*3+i] = uRaw[i];
            Rk4Att(q, w, u, DtSim, qn, wn);
            for (int i = 0; i < 4; i++) q[i] = qn[i];
            for (int i = 0; i < 3; i++) w[i] = wn[i];
            for (int i = 0; i < 4; i++) qs[(k+1)*4+i] = q[i];
            for (int i = 0; i < 3; i++) ws[(k+1)*3+i] = w[i];
        }
        DesignState(q, w, X);
        var uF = MulVec(K, X, 6, 3);
        for (int i = 0; i < 3; i++) { uF[i] = -uF[i]; us[NSteps*3+i] = uF[i]; }
        return J;
    }

    // V1 consistency check: max |2*acos(|q0|) - ||2*qv||| over the trajectory.
    static double V1QuatAngle(double[] qs, int rows)
    {
        double m = 0.0;
        for (int i = 0; i < rows; i++)
        {
            double q0 = qs[i*4], q1 = qs[i*4+1], q2 = qs[i*4+2], q3 = qs[i*4+3];
            double c = Math.Min(1.0, Math.Abs(q0));
            m = Math.Max(m, Math.Abs(2.0*Math.Acos(c) - 2.0*Math.Sqrt(q1*q1 + q2*q2 + q3*q3)));
        }
        return m;
    }

    // ---------- Part B: CW ----------
    static void CwAB(out double[] A, out double[] B)
    {
        double n2 = Norb*Norb;
        A = new double[36]; B = new double[18];
        A[0*6+3] = 1.0; A[1*6+4] = 1.0; A[2*6+5] = 1.0;
        A[3*6+0] = 3.0*n2; A[3*6+4] = 2.0*Norb;
        A[4*6+3] = -2.0*Norb;
        A[5*6+2] = -n2;
        B[3*3+0] = 1.0; B[4*3+1] = 1.0; B[5*3+2] = 1.0;
    }
    static double[] QCw() { return new double[] { 1,0,0,0,0,0, 0,1,0,0,0,0, 0,0,1,0,0,0, 0,0,0,100,0,0, 0,0,0,0,100,0, 0,0,0,0,0,100 }; }
    static double[] RCw() { return new double[] { 1e4,0,0, 0,1e4,0, 0,0,1e4 }; }

    static void RhsCw(double[] z, double[] u, double[] Acw, double[] zd)
    {
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0, d4 = 0.0, d5 = 0.0;
        for (int j = 0; j < 6; j++)
        {
            d0 += Acw[0*6+j]*z[j]; d1 += Acw[1*6+j]*z[j]; d2 += Acw[2*6+j]*z[j];
            d3 += Acw[3*6+j]*z[j]; d4 += Acw[4*6+j]*z[j]; d5 += Acw[5*6+j]*z[j];
        }
        zd[0] = d0; zd[1] = d1; zd[2] = d2;
        zd[3] = d3 + u[0]; zd[4] = d4 + u[1]; zd[5] = d5 + u[2];   // B enters the lower block only
    }

    static void Rk4Cw(double[] z, double[] u, double dt, double[] Acw, double[] zn)
    {
        double[] k1 = new double[6], k2 = new double[6], k3 = new double[6], k4 = new double[6];
        RhsCw(z, u, Acw, k1);
        for (int i = 0; i < 6; i++) k2[i] = z[i] + 0.5*dt*k1[i];
        RhsCw(k2, u, Acw, k2);
        for (int i = 0; i < 6; i++) k3[i] = z[i] + 0.5*dt*k2[i];
        RhsCw(k3, u, Acw, k3);
        for (int i = 0; i < 6; i++) k4[i] = z[i] + dt*k3[i];
        RhsCw(k4, u, Acw, k4);
        for (int i = 0; i < 6; i++) zn[i] = z[i] + dt*(k1[i] + 2.0*k2[i] + 2.0*k3[i] + k4[i]) / 6.0;
    }

    static double RolloutFullCw(double[] K, double[] z0, double[] Acw, double[] zs, double[] us)
    {
        double[] z = (double[])z0.Clone();
        double[] u = new double[3], zn = new double[6];
        double[] Q = QCw(), Rm = RCw();
        double J = 0.0;
        for (int i = 0; i < 6; i++) zs[i] = z[i];
        for (int k = 0; k < NStepsCw; k++)
        {
            var uRaw = MulVec(K, z, 6, 3);
            for (int i = 0; i < 3; i++) uRaw[i] = -uRaw[i];
            J += DtSimCw * QuadForm(z, Q, uRaw, Rm);
            for (int i = 0; i < 3; i++) u[i] = Sat(uRaw[i], Asat);
            for (int i = 0; i < 3; i++) us[k*3+i] = uRaw[i];
            Rk4Cw(z, u, DtSimCw, Acw, zn);
            for (int i = 0; i < 6; i++) z[i] = zn[i];
            for (int i = 0; i < 6; i++) zs[(k+1)*6+i] = z[i];
        }
        var uF = MulVec(K, z, 6, 3);
        for (int i = 0; i < 3; i++) { uF[i] = -uF[i]; us[NStepsCw*3+i] = uF[i]; }
        return J;
    }

    // ---------- output helpers ----------
    static string F12(double v) => v.ToString("F12", Inv);
    static string Sci(double v) => v.ToString("0.000e+00", Inv);
    static string Exp12(double v)
    {
        string s = v.ToString("E12", Inv);           // e.g. 9.999928129680E-001
        int e = s.IndexOf('E');
        string mant = s.Substring(0, e).ToLower(Inv);
        int exp = int.Parse(s.Substring(e+1), Inv);
        return mant + "e" + (exp < 0 ? "-" : "+") + Math.Abs(exp).ToString("00", Inv);
    }

    static void WriteTrajAtt(string path, double[] qs, double[] ws, double[] us)
    {
        using var w = new StreamWriter(path);
        w.WriteLine("time,q0,q1,q2,q3,w1,w2,w3,u1,u2,u3");
        var sb = new System.Text.StringBuilder();
        for (int k = 0; k <= NSteps; k++)
        {
            sb.Clear();
            sb.Append(Exp12(k*DtSim));
            for (int i = 0; i < 4; i++) sb.Append(',').Append(Exp12(qs[k*4+i]));
            for (int i = 0; i < 3; i++) sb.Append(',').Append(Exp12(ws[k*3+i]));
            for (int i = 0; i < 3; i++) sb.Append(',').Append(Exp12(us[k*3+i]));
            w.WriteLine(sb.ToString());
        }
    }

    static void WriteTrajCw(string path, double[] zs, double[] us)
    {
        using var w = new StreamWriter(path);
        w.WriteLine("time,x,y,z,dotx,doty,dotz,ax,ay,az");
        var sb = new System.Text.StringBuilder();
        for (int k = 0; k <= NStepsCw; k++)
        {
            sb.Clear();
            sb.Append(Exp12(k*DtSimCw));
            for (int i = 0; i < 6; i++) sb.Append(',').Append(Exp12(zs[k*6+i]));
            for (int i = 0; i < 3; i++) sb.Append(',').Append(Exp12(us[k*3+i]));
            w.WriteLine(sb.ToString());
        }
    }

    static double Ksum(double[] K) { double s = 0.0; foreach (var v in K) s += v; return s; }
    static double MaxAbs(double[] a) { double m = 0.0; foreach (var v in a) m = Math.Max(m, Math.Abs(v)); return m; }

    // ---------- Part A ensemble (parallel artifact) ----------
    static double EnsembleSum(double[] K, double[][] q0s, int workers)
    {
        var js = new double[q0s.Length];
        if (workers <= 1)
        {
            for (int i = 0; i < q0s.Length; i++) js[i] = RolloutJ(K, q0s[i]);
        }
        else
        {
            Parallel.For(0, q0s.Length, new ParallelOptions { MaxDegreeOfParallelism = workers },
                i => js[i] = RolloutJ(K, q0s[i]));
        }
        double s = 0.0; foreach (var v in js) s += v;
        return s;
    }

    static void BenchAtt(double[] K, string outdir)
    {
        var q0s = new double[16][];
        int t = 0;
        foreach (var th in Thetas) foreach (var ax in Axes)
            q0s[t++] = new double[] { Math.Cos(0.5*th), ax[0]*Math.Sin(0.5*th),
                                      ax[1]*Math.Sin(0.5*th), ax[2]*Math.Sin(0.5*th) };
        EnsembleSum(K, q0s, 1);  // warm-up (JIT)
        var rows = new System.Collections.Generic.SortedDictionary<int, double[]>();
        double refSum = 0.0, baseMed = 0.0;
        foreach (int workers in new[] { 1, 2, 4, 8, 12, 16, 20, 24 })
        {
            var times = new double[3];
            double sum = 0.0;
            for (int rep = 0; rep < 3; rep++)
            {
                var sw = Stopwatch.StartNew();
                sum = EnsembleSum(K, q0s, workers);
                sw.Stop();
                times[rep] = sw.Elapsed.TotalSeconds;
            }
            if (workers == 1) refSum = sum;
            double rel = Math.Abs(sum - refSum) / Math.Max(1.0, Math.Abs(refSum));
            if (rel > 1e-9) throw new Exception($"checksum mismatch at workers={workers}: {sum} vs {refSum}");
            Array.Sort(times);
            rows[workers] = times;
            Console.WriteLine(FormattableString.Invariant(
                $"workers={workers} median_seconds={times[1]:F6} checksum={sum:F12}"));
        }
        baseMed = rows[1][1];
        using (var w = new StreamWriter(Path.Combine(outdir, "speedup_43_csharp_h2.csv")))
        {
            w.WriteLine("workers,median_seconds,speedup,sample1,sample2,sample3");
            foreach (var kv in rows)
                w.WriteLine(FormattableString.Invariant(
                    $"{kv.Key},{kv.Value[1]:F6},{baseMed/kv.Value[1]:F6},{kv.Value[0]:F6},{kv.Value[1]:F6},{kv.Value[2]:F6}"));
        }
        Console.WriteLine(FormattableString.Invariant($"ens_J_sum={refSum:F12}"));
        Console.WriteLine("wrote " + Path.Combine(outdir, "speedup_43_csharp_h2.csv"));
    }

    // ---------- mains ----------
    static void RunAtt(string outdir)
    {
        Directory.CreateDirectory(outdir);
        DesignAB(out var A, out var B);
        Discretize(A, B, QAtt(), RAtt(), DtRic, 6, 3, out var Ad, out var Bd, out var Qd, out var Rd);
        var P = Dare(Ad, Bd, Qd, Rd, out var K, out int iters);
        double v2 = RiccatiResidual(Ad, Bd, Qd, Rd, P, K);
        double v3 = SpectralRadius(Sub(Ad, Mul(Bd, K, 6, 3, 6)), 6);
        if (iters >= NRic) throw new Exception("DARE tolerance not reached within N iterations");
        if (v3 >= 1.0) throw new Exception("closed loop unstable: rho(Ad - Bd K) >= 1");
        Console.WriteLine("dare_tol_reached=" + (iters < NRic ? 1 : 0));
        Console.WriteLine("V2_riccati_residual=" + Sci(v2));
        Console.WriteLine("V3_spectral_radius=" + F12(v3));
        Console.WriteLine("riccati_iters=" + iters);

        var q0 = new double[] { Math.Cos(0.5*Theta0), Axis0[0]*Math.Sin(0.5*Theta0),
                                Axis0[1]*Math.Sin(0.5*Theta0), Axis0[2]*Math.Sin(0.5*Theta0) };
        var qs = new double[(NSteps+1)*4]; var ws = new double[(NSteps+1)*3]; var us = new double[(NSteps+1)*3];
        var sw = Stopwatch.StartNew();
        double J = RolloutFull(K, q0, qs, ws, us);
        sw.Stop();
        double v1 = V1QuatAngle(qs, NSteps+1);
        Console.WriteLine("V1_quat_angle_max=" + Sci(v1));
        Console.WriteLine("K_sum=" + F12(Ksum(K)) + " P_sum=" + F12(Ksum(P)) + " J_cost=" + F12(J));
        Console.WriteLine("q_final=[" + F12(qs[NSteps*4]) + "," + F12(qs[NSteps*4+1]) + ","
                          + F12(qs[NSteps*4+2]) + "," + F12(qs[NSteps*4+3]) + "]");
        Console.WriteLine("w_final=[" + F12(ws[NSteps*3]) + "," + F12(ws[NSteps*3+1]) + ","
                          + F12(ws[NSteps*3+2]) + "]");
        Console.WriteLine("u_max_abs=" + F12(MaxAbs(us)) + " rollout_seconds="
                          + FormattableString.Invariant($"{sw.Elapsed.TotalSeconds:F6}"));
        WriteTrajAtt(Path.Combine(outdir, "traj_attitude_csharp_h2.csv"), qs, ws, us);

        // Ensemble of 16 slews (sequential reference, fixed task order).
        var q0s = new double[16][];
        int t = 0;
        foreach (var th in Thetas) foreach (var ax in Axes)
            q0s[t++] = new double[] { Math.Cos(0.5*th), ax[0]*Math.Sin(0.5*th),
                                      ax[1]*Math.Sin(0.5*th), ax[2]*Math.Sin(0.5*th) };
        double ens = 0.0;
        foreach (var qe in q0s) ens += RolloutJ(K, qe);
        Console.WriteLine("ens_J_sum=" + F12(ens));
    }

    static void RunCw(string outdir)
    {
        Directory.CreateDirectory(outdir);
        Console.WriteLine("n_orbital=" + Exp12(Norb) + " T_orb=" + F12(Torb) + " n_steps=" + NStepsCw);
        CwAB(out var A, out var B);
        Discretize(A, B, QCw(), RCw(), DtRicCw, 6, 3, out var Ad, out var Bd, out var Qd, out var Rd);
        var P = Dare(Ad, Bd, Qd, Rd, out var K, out int iters);
        double v2 = RiccatiResidual(Ad, Bd, Qd, Rd, P, K);
        double v3 = SpectralRadius(Sub(Ad, Mul(Bd, K, 6, 3, 6)), 6);
        if (iters >= NRic) throw new Exception("DARE tolerance not reached within N iterations");
        if (v3 >= 1.0) throw new Exception("closed loop unstable: rho(Ad - Bd K) >= 1");
        Console.WriteLine("dare_tol_reached=" + (iters < NRic ? 1 : 0));
        Console.WriteLine("V2_riccati_residual=" + Sci(v2));
        Console.WriteLine("V3_spectral_radius=" + F12(v3));
        Console.WriteLine("riccati_iters=" + iters);

        var zs = new double[(NStepsCw+1)*6]; var us = new double[(NStepsCw+1)*3];
        var sw = Stopwatch.StartNew();
        double J = RolloutFullCw(K, Z0, A, zs, us);
        sw.Stop();
        Console.WriteLine("K_sum=" + F12(Ksum(K)) + " P_sum=" + F12(Ksum(P)) + " J_cost=" + F12(J));
        Console.WriteLine("z_final=[" + F12(zs[NStepsCw*6]) + "," + F12(zs[NStepsCw*6+1]) + ","
                          + F12(zs[NStepsCw*6+2]) + "," + F12(zs[NStepsCw*6+3]) + ","
                          + F12(zs[NStepsCw*6+4]) + "," + F12(zs[NStepsCw*6+5]) + "]");
        Console.WriteLine("a_max_abs=" + F12(MaxAbs(us)) + " rollout_seconds="
                          + FormattableString.Invariant($"{sw.Elapsed.TotalSeconds:F6}"));
        WriteTrajCw(Path.Combine(outdir, "traj_cw_csharp_h2.csv"), zs, us);
    }

    static int Main(string[] args)
    {
        string mode = args.Length > 0 ? args[0] : "att";
        string outdir = args.Length > 1 ? args[1] : "results";
        if (mode == "att") { RunAtt(outdir); return 0; }
        if (mode == "cw") { RunCw(outdir); return 0; }
        if (mode == "bench")
        {
            DesignAB(out var A, out var B);
            Discretize(A, B, QAtt(), RAtt(), DtRic, 6, 3, out var Ad, out var Bd, out var Qd, out var Rd);
            Dare(Ad, Bd, Qd, Rd, out var K, out _);
            BenchAtt(K, outdir);
            return 0;
        }
        Console.WriteLine("usage: SatelliteLqr att|cw|bench [outdir]");
        return 1;
    }
}
