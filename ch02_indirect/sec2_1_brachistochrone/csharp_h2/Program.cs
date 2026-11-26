// Brachistochrone reference implementation (book chapter, sec 2.1).
// Indirect method: cycloid shooting with a safeguarded Newton method,
// independent Simpson verification, analytic chord benchmark, one-parameter
// trial-family minimization by golden-section search, and a deterministic
// Halton(2,3) parallel ensemble (M = 256) with a timing/speedup protocol.
// Only BCL is used; all output is locale-independent (invariant culture).
// Deterministic: no randomness anywhere; the ensemble uses Halton sequences
// with a manual radical inverse, and the checksum is accumulated in a fixed
// index order so it is bit-identical for every thread count P.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Threading.Tasks;

internal static class Program
{
    // Problem constants (SPEC).
    private const double X1 = 1.0;   // horizontal distance  [m]
    private const double Y1 = 0.5;   // vertical drop        [m] (downward positive)
    private const double G = 9.81;   // gravity                [m/s^2]

    private const int EnsembleM = 256;
    private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

    // Reduced boundary-value problem: F(tau) = (tau - sin tau) - r (1 - cos tau).
    private static double F(double tau, double r)
        => (tau - Math.Sin(tau)) - r * (1.0 - Math.Cos(tau));

    // dF/dtau = (1 - cos tau) - r sin tau.
    private static double Fprime(double tau, double r)
        => (1.0 - Math.Cos(tau)) - r * Math.Sin(tau);

    // Result of one full member solve (base or ensemble member).
    private readonly struct SolveResult
    {
        public readonly double Tau, A, TStar, Alpha, TAlpha;
        public readonly int NewtonIters;
        public SolveResult(double tau, double a, double tStar, double alpha, double tAlpha, int iters)
        { Tau = tau; A = a; TStar = tStar; Alpha = alpha; TAlpha = tAlpha; NewtonIters = iters; }
    }

    // Safeguarded Newton solve for tau_f on the bracket [pi, 2*pi - 0.1]:
    // Newton step, bisection fallback whenever the iterate leaves the bracket.
    // Stops when |F| < 1e-13 or |dtau| < 1e-14 (max 100 iterations).
    private static SolveResult SolveMember(double x1, double y1, bool recordHistory, double[]? tauHist, double[]? fHist)
    {
        double r = x1 / y1;
        double lo = Math.PI;
        double hi = 2.0 * Math.PI - 0.1;

        // Bracket sanity checks (SPEC asserts F(lo) < 0, F(hi) > 0).
        double flo = F(lo, r);
        double fhi = F(hi, r);
        if (!(flo < 0.0)) throw new InvalidOperationException("bracket check failed: F(lo) >= 0");
        if (!(fhi > 0.0)) throw new InvalidOperationException("bracket check failed: F(hi) <= 0");

        double tau = lo;            // initial guess tau0 = pi
        double blo = lo, bhi = hi;  // maintained sign-changing bracket
        int k = 0;
        int iters = 0;
        if (recordHistory && tauHist != null && fHist != null)
        {
            tauHist[k] = tau; fHist[k] = flo; k++;
        }

        for (iters = 1; iters <= 100; iters++)
        {
            double ft = F(tau, r);
            double dt = ft / Fprime(tau, r);
            double tNew = tau - dt;
            // Safeguard: fall back to a bisection step outside the bracket
            // (also covers a non-finite Newton step defensively).
            if (double.IsNaN(tNew) || tNew <= blo || tNew >= bhi)
                tNew = 0.5 * (blo + bhi);

            double fNew = F(tNew, r);
            // Maintain the bracket (F is strictly increasing on [pi, 2*pi)).
            if (fNew < 0.0) blo = tNew; else bhi = tNew;

            if (recordHistory && tauHist != null && fHist != null && k < tauHist.Length)
            {
                tauHist[k] = tNew; fHist[k] = fNew; k++;
            }

            bool done = Math.Abs(fNew) < 1e-13 || Math.Abs(tNew - tau) < 1e-14;
            tau = tNew;
            if (done) break;
        }

        double a = y1 / (1.0 - Math.Cos(tau));
        double tStar = tau * Math.Sqrt(a / G);

        // Golden-section minimization of the trial-family time over alpha in [0.3, 3.0].
        double alpha = GoldenSection(x1, y1, out double tAlpha);

        return new SolveResult(tau, a, tStar, alpha, tAlpha, iters);
    }

    // Time of the trial curve y = y1 (x/x1)^alpha by Simpson quadrature
    // over phi in [0, pi/2] with the substitution x = x1 sin^2(phi) and
    // dx = 2 x1 sin(phi) cos(phi) dphi (SPEC), 400 panels.
    //
    // Endpoint teaching point (correcting the SPEC's smoothness claim): the
    // transformed integrand is NOT finite at phi = 0 except for alpha = 1.
    // Writing B = (alpha*y1/x1)^2 and s = sin(phi), it equals
    //   f(phi) = 2 x1 cos(phi)/sqrt(2 g y1) * s^(1-alpha) * sqrt(1 + B s^(4 alpha-4))
    // so f ~ C phi^(alpha-1) with C = 2 alpha y1/sqrt(2 g y1) for alpha < 1, and
    // f ~ D phi^(1-alpha) with D = 2 x1/sqrt(2 g y1) for 1 < alpha < 2. The
    // singularity is integrable, so the first panel [0, 2h] is integrated
    // analytically with the leading term, and Simpson runs over [2h, pi/2].
    // For alpha = 1 the integrand is smooth and its value at phi = 0 is the
    // exact limit. For alpha >= 2 the time diverges (logarithmically at
    // alpha = 2); the raw quadrature value is kept as a large finite
    // reference for the grid figure only.
    private static double TrialCurveTime(double alpha, double x1, double y1)
    {
        const int panels = 400;          // 400 panels, 401 points (SPEC)
        double h = (Math.PI / 2.0) / panels;
        double correction = 0.0;
        double f0 = 0.0;
        int start;
        if (alpha < 1.0)
        {
            double c = 2.0 * alpha * y1 / Math.Sqrt(2.0 * G * y1);
            correction = c * Math.Pow(2.0 * h, alpha) / alpha; // integral of C phi^(alpha-1) over [0, 2h]
            start = 2;
        }
        else if (alpha > 1.0 && alpha < 2.0)
        {
            double d = 2.0 * x1 / Math.Sqrt(2.0 * G * y1);
            correction = d * Math.Pow(2.0 * h, 2.0 - alpha) / (2.0 - alpha); // integral of D phi^(1-alpha) over [0, 2h]
            start = 2;
        }
        else if (Math.Abs(alpha - 1.0) < 1e-12)
        {
            // Exact endpoint value: f(0) = 2 x1 sqrt((1 + k^2)/(2 g y1)), k = y1/x1.
            double k = y1 / x1;
            f0 = 2.0 * x1 * Math.Sqrt((1.0 + k * k) / (2.0 * G * y1));
            start = 0;
        }
        else // alpha >= 2: divergent-time reference branch (figure/grid only)
        {
            start = 0;
        }

        double sum = 0.0;
        for (int i = start; i <= panels; i++)
        {
            double phi = i * h;
            double f;
            if (i == 0)
            {
                f = f0;
            }
            else
            {
                double s = Math.Sin(phi);
                double c = Math.Cos(phi);
                double x = x1 * s * s;
                double y = y1 * Math.Pow(x / x1, alpha);
                double yp = alpha * y / x;   // dy/dx for the power-law family
                f = Math.Sqrt((1.0 + yp * yp) / (2.0 * G * y)) * 2.0 * x1 * s * c;
            }
            sum += (i == start || i == panels) ? f : ((i & 1) == 1 ? 4.0 * f : 2.0 * f);
        }
        return correction + sum * h / 3.0;
    }

    // Golden-section search for min T(alpha) on [0.3, 3.0], tol 1e-10 on the
    // interval width, max 200 iterations. Deterministic: fixed iteration scheme.
    private static double GoldenSection(double x1, double y1, out double tMin)
    {
        double a = 0.3, b = 3.0;
        double gr = (Math.Sqrt(5.0) - 1.0) / 2.0; // 1/phi
        double c = b - gr * (b - a);
        double d = a + gr * (b - a);
        double fc = TrialCurveTime(c, x1, y1);
        double fd = TrialCurveTime(d, x1, y1);
        int it = 0;
        while ((b - a) > 1e-10 && it < 200)
        {
            it++;
            if (fc < fd)
            {
                b = d; d = c; fd = fc;
                c = b - gr * (b - a);
                fc = TrialCurveTime(c, x1, y1);
            }
            else
            {
                a = c; c = d; fc = fd;
                d = a + gr * (b - a);
                fd = TrialCurveTime(d, x1, y1);
            }
        }
        double alpha = 0.5 * (a + b);
        tMin = TrialCurveTime(alpha, x1, y1);
        return alpha;
    }

    // Radical inverse (Halton) in base b, implemented manually per SPEC.
    private static double RadicalInverse(int i, int b)
    {
        double f = 1.0, r = 0.0;
        int k = i;
        while (k > 0)
        {
            f /= b;
            r += f * (k % b);
            k /= b;
        }
        return r;
    }

    // Ensemble storage: per-member results are written into fixed slots so the
    // downstream checksum accumulation is order-independent of thread count.
    private static readonly double[] EnsT = new double[EnsembleM];
    private static readonly double[] EnsAlpha = new double[EnsembleM];

    private static void RunEnsemble(int p)
    {
        Parallel.For(0, EnsembleM, new ParallelOptions { MaxDegreeOfParallelism = p }, i =>
        {
            double u = RadicalInverse(i + 1, 2);
            double v = RadicalInverse(i + 1, 3);
            double x1i = X1 * (1.0 + 0.1 * (u - 0.2));
            double y1i = Y1 * (1.0 + 0.1 * (v - 0.2));
            SolveResult res = SolveMember(x1i, y1i, false, null, null);
            EnsT[i] = res.TStar;
            EnsAlpha[i] = res.Alpha;
        });
    }

    // Fixed-order accumulation -> bit-identical checksum for all P.
    private static double Checksum()
    {
        double cs = 0.0;
        for (int i = 0; i < EnsembleM; i++)
            cs += EnsT[i] + 0.01 * EnsAlpha[i];
        return cs;
    }

    // Independent Simpson verification of T*: integrate ds/v along the
    // reconstructed cycloid over tau in [0, tau_f] with N = 401 points.
    // Teaching point: y(0) = 0 makes the RAW quotient sqrt(x'^2+y'^2)/sqrt(2gy)
    // a 0/0 at tau = 0; the singularity is removable (analytically ds/v =
    // sqrt(a/g) d tau, the integrand is constant), so we evaluate the analytical
    // limit sqrt(a/g) at the left endpoint and the raw quotient elsewhere.
    private static double QuadTime(double a, double tauF)
    {
        const int panels = 400; // 401 points
        double h = tauF / panels;
        double sum = 0.0;
        for (int i = 0; i <= panels; i++)
        {
            double f;
            if (i == 0)
            {
                f = Math.Sqrt(a / G); // analytical limit at the removable singularity
            }
            else
            {
                double tau = i * h;
                double xp = a * (1.0 - Math.Cos(tau));
                double yp = a * Math.Sin(tau);
                double y = a * (1.0 - Math.Cos(tau));
                f = Math.Sqrt(xp * xp + yp * yp) / Math.Sqrt(2.0 * G * y);
            }
            sum += (i == 0 || i == panels) ? f : ((i & 1) == 1 ? 4.0 * f : 2.0 * f);
        }
        return sum * h / 3.0;
    }

    // ---------------- parallel ensemble benchmark (speedup_21_csharp_h2.csv) ----------------
    // Runs the frozen ensemble of sec2_1 (RunEnsemble/Checksum above) at the
    // worker counts given on the command line and writes one CSV row per
    // count into <section>/results/speedup_21_csharp_h2.csv.  Protocol (frozen,
    // as in Main): one untimed warmup pass RunEnsemble(1) is the checksum
    // source; then for each worker count three timed repetitions with the
    // fixed-order checksum asserted bit-identical to the reference; median =
    // middle of the 3 samples.  Worker counts are arbitrary positive
    // integers (several may be swept in one run); the speedup column of the
    // CSV is recomputed against the stored workers = 1 median, so run
    // workers = 1 first.  The no-argument main path is unchanged.
    private static void WriteSpeedupRow(string path, int w, double med, double s1, double s2, double s3)
    {
        var rows = new SortedDictionary<int, double[]>();
        if (File.Exists(path))
            foreach (var line in File.ReadAllLines(path))
            {
                if (line.Length == 0 || line.StartsWith("workers")) continue;
                var p = line.Split(',');
                rows[int.Parse(p[0], Inv)] = new[]
                {
                    double.Parse(p[1], Inv), double.Parse(p[3], Inv),
                    double.Parse(p[4], Inv), double.Parse(p[5], Inv)
                };
            }
        rows[w] = new[] { med, s1, s2, s3 };
        double baseMed = rows.ContainsKey(1) ? rows[1][0] : 0.0;
        if (w != 1 && baseMed <= 0.0)
            throw new InvalidOperationException("no workers=1 baseline in " + path + "; run `dotnet run --project csharp -c Release -- bench 1` first");
        var sb = new System.Text.StringBuilder("workers,median_seconds,speedup,sample1,sample2,sample3\n");
        foreach (var kv in rows)
        {
            double sp = kv.Key == 1 ? 1.0 : baseMed / kv.Value[0];
            sb.Append(Inv, $"{kv.Key},{kv.Value[0].ToString("F6", Inv)},{sp.ToString("F6", Inv)},"
                        + $"{kv.Value[1].ToString("F6", Inv)},{kv.Value[2].ToString("F6", Inv)},{kv.Value[3].ToString("F6", Inv)}\n");
        }
        File.WriteAllText(path, sb.ToString());
    }

    private static int RunBench(string[] args)
    {
        if (args.Length < 2)
            throw new ArgumentException("usage: dotnet run --project csharp -c Release -- bench <workers> [<workers> ...]");
        var ps = new int[args.Length - 1];
        for (int i = 0; i < ps.Length; i++)
            if (!int.TryParse(args[i + 1], NumberStyles.Integer, Inv, out ps[i]) || ps[i] < 1)
                throw new ArgumentException("worker counts must be integers >= 1 (got " + args[i + 1] + ")");
        // <section>/results, resolved from the built binary location so the
        // command works from any current directory.
        DirectoryInfo? dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && dir.Name != "csharp" && dir.Name != "csharp_h2") dir = dir.Parent;
        if (dir == null || dir.Parent == null)
            throw new InvalidOperationException("cannot locate the section directory");
        Directory.CreateDirectory(Path.Combine(dir.Parent.FullName, "results"));
        string csv = Path.Combine(dir.Parent.FullName, "results", "speedup_21_csharp_h2.csv" );

        // untimed warmup pass: the checksum source (frozen protocol)
        RunEnsemble(1);
        double refr = Checksum();
        Console.WriteLine(string.Format(Inv, "reference checksum S = {0:G12}", refr));

        foreach (int w in ps)
        {
            var times = new List<double>();
            for (int rep = 0; rep < 3; rep++)
            {
                var watch = Stopwatch.StartNew();
                RunEnsemble(w);
                watch.Stop();
                times.Add(watch.Elapsed.TotalSeconds);
                if (Checksum() != refr)
                    throw new InvalidOperationException("checksum not bit-identical across worker counts");
            }
            times.Sort();
            Console.WriteLine(string.Format(Inv, "workers={0} checksum={1:G12} seconds={2}", w, refr,
                string.Join(" ", times.ConvertAll(t => t.ToString("F6", Inv)))));
            WriteSpeedupRow(csv, w, times[1], times[0], times[1], times[2]);
        }
        Console.WriteLine("wrote " + csv);
        return 0;
    }

    private static int Main(string[] args)
    {
        if (args.Length > 0 && args[0] == "bench")
            return RunBench(args);   // parallel ensemble benchmark; workers = args[1..]

        // ---------- Section 1: base problem, cycloid shooting ----------
        const int histCap = 110;
        double[] tauHist = new double[histCap];
        double[] fHist = new double[histCap];
        SolveResult baseRes = SolveMember(X1, Y1, true, tauHist, fHist);

        double tauF = baseRes.Tau;
        double aCyc = baseRes.A;
        double tStar = baseRes.TStar;

        // Residuals of the boundary-value problem.
        double resF = F(tauF, X1 / Y1);
        double resX = aCyc * (tauF - Math.Sin(tauF)) - X1;
        double resY = aCyc * (1.0 - Math.Cos(tauF)) - Y1;

        // Save the Newton iteration history for the convergence figure.
        using (var sw = new StreamWriter("newton_history_h2.csv"))
        {
            sw.WriteLine("k,tau,F");
            for (int i = 0; i < histCap && (i == 0 || tauHist[i] != 0.0); i++)
                sw.WriteLine(string.Format(Inv, "{0},{1:G17},{2:G17}", i, tauHist[i], fHist[i]));
        }

        // Independent quadrature verification (Section 1b).
        double tQuad = QuadTime(aCyc, tauF);

        // ---------- Section 2: benchmarks ----------
        // Straight chord: analytic time.
        double k = Y1 / X1;
        double tLine = Math.Sqrt(2.0 * X1 * (1.0 + k * k) / (G * k));

        // Trial family on a grid -> trial_family.csv (figure data).
        using (var sw = new StreamWriter("trial_family_h2.csv"))
        {
            sw.WriteLine("alpha,T");
            for (int i = 0; i <= 16; i++)
            {
                double alpha = 0.4 + 0.1 * i; // {0.4, ..., 2.0}, 17 values
                sw.WriteLine(string.Format(Inv, "{0:G12},{1:G12}", alpha, TrialCurveTime(alpha, X1, Y1)));
            }
        }

        // ---------- Section 3: parallel ensemble + timing ----------
        RunEnsemble(1); // one small warmup run first (not timed)
        int[] ps = { 1, 2, 4, 8 };
        double[] medianMs = new double[ps.Length];
        double[] checksumPerP = new double[ps.Length];
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double[] times = new double[3];
            for (int rep = 0; rep < 3; rep++)
            {
                var watch = Stopwatch.StartNew();
                RunEnsemble(ps[pi]);
                watch.Stop();
                times[rep] = watch.Elapsed.TotalMilliseconds;
            }
            Array.Sort(times);
            medianMs[pi] = times[1];             // median wall time
            checksumPerP[pi] = Checksum();       // determinism check across P
        }
        for (int pi = 1; pi < ps.Length; pi++)
            if (checksumPerP[pi] != checksumPerP[0])
                throw new InvalidOperationException("checksum not bit-identical across thread counts");
        double checksum = checksumPerP[0];

        // ---------- Section 4: labelled output ----------
        Console.WriteLine("=== Brachistochrone: indirect method / cycloid shooting (sec 2.1) ===");
        Console.WriteLine("base problem: x1=1.0 y1=0.5 g=9.81");
        Console.WriteLine(string.Format(Inv, "tau_f        = {0:G12}", tauF));
        Console.WriteLine(string.Format(Inv, "a            = {0:G12}", aCyc));
        Console.WriteLine(string.Format(Inv, "T_star       = {0:G12}", tStar));
        Console.WriteLine(string.Format(Inv, "|F(tau_f)|   = {0:0.0e+00}", Math.Abs(resF)));
        Console.WriteLine(string.Format(Inv, "x(tf)-x1     = {0:0.0e+00}", resX));
        Console.WriteLine(string.Format(Inv, "y(tf)-y1     = {0:0.0e+00}", resY));
        Console.WriteLine(string.Format(Inv, "T_quad       = {0:G12}   (independent Simpson verification)", tQuad));
        Console.WriteLine(string.Format(Inv, "T_line       = {0:G12}", tLine));
        Console.WriteLine(string.Format(Inv, "T_line/T_star= {0:G12}", tLine / tStar));
        Console.WriteLine(string.Format(Inv, "alpha*       = {0:G12}  T(alpha*) = {1:G12}  (above T_star)", baseRes.Alpha, baseRes.TAlpha));
        Console.WriteLine(string.Format(Inv, "newton_iters = {0}", baseRes.NewtonIters));
        Console.WriteLine(string.Format(Inv, "ensemble: M=256 checksum = {0:G12}  (must be identical for all P)", checksum));
        for (int pi = 0; pi < ps.Length; pi++)
        {
            double speedup = medianMs[0] / medianMs[pi];
            Console.WriteLine(string.Format(Inv, "P={0}  t={1:F3}s  speedup={2:F2}x", ps[pi], medianMs[pi] / 1000.0, speedup));
        }

        // Console verification summary on stderr-free basis: report agreement.
        Console.WriteLine(string.Format(Inv, "|T_quad - T_star| = {0:0.0e+00}", Math.Abs(tQuad - tStar)));
        return 0;
    }
}
