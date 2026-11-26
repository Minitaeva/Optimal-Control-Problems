// LQR stabilization of a cart-pendulum: DARE by Riccati value iteration, closed-loop RK4.
// Model (single source of truth: _work/ch04/SPEC.md section 1):
//     x = [x, dx, phi, dphi], phi measured from the UPRIGHT (phi=0 upright),
//     pole = point mass m on a massless rod of length l, force u on the cart (N).
//     ddx   = (u + m*l*dphi^2*sin(phi) - m*g*sin(phi)*cos(phi)) / (M + m*sin(phi)^2)
//     ddphi = (-cos(phi)*(u + m*l*dphi^2*sin(phi)) + (M+m)*g*sin(phi)) / (l*(M + m*sin(phi)^2))
// Baseline Q = diag(1,0.1,10,0.1), R = 1; DARE by value iteration from P=0.
// Parallel artifact: batch of 9 (q,r) DARE solves + rollouts over initial angles.
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
// grid 1..24). Protocol otherwise identical to the host-1 benchmark.
// Own 4x4 matrix helpers only (no NuGet). Eigenvalues are NOT computed in C#
// (no eigensolver): the V3 spectral-radius check is skipped and a printed
// comment line takes its place; run the Python/Julia versions for V3.
using System;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text;
using System.Threading.Tasks;
class Program
{
    const double M=1.0,Mpole=.1,L=.5,G=9.81,Usat=10.0,Rval=1.0;
    const double DtRic=.01,TolRic=1e-12,DtSim=.01,TSim=5.0;
    const int NRic=20000;
    static readonly double[] Qdiag={1.0,.1,10.0,.1};
    static readonly double[] X0={0.0,0.0,.2,0.0};
    static readonly double[] Qs={.1,1.0,10.0},Rs={.1,1.0,10.0};
    static readonly CultureInfo Inv=CultureInfo.InvariantCulture;
    static readonly string OutDir=Path.Combine("..","results"); // shared section-level results/
    static readonly double[] Qm; // baseline Q as a full 4x4 row-major matrix
    static Program(){Qm=new double[16];for(int i=0;i<4;i++)Qm[i*4+i]=Qdiag[i];}
    // 4x4 helpers (row-major): MatMul C=A*B, MulTB C=A^T*B, Frobenius norm/diff,
    // Gaussian solve with partial pivoting for the 1x1 (and general n x n) systems
    static double[] MatMul(double[] a,double[] b)
    {
        double[] c=new double[16];
        for(int i=0;i<4;i++)for(int j=0;j<4;j++){double s=0;for(int k=0;k<4;k++)s+=a[i*4+k]*b[k*4+j];c[i*4+j]=s;}
        return c;
    }
    static double[] MulTB(double[] a,double[] b) // c = A^T * B
    {
        double[] c=new double[16];
        for(int i=0;i<4;i++)for(int j=0;j<4;j++){double s=0;for(int k=0;k<4;k++)s+=a[k*4+i]*b[k*4+j];c[i*4+j]=s;}
        return c;
    }
    static double FrobDiff(double[] a,double[] b){double s=0;for(int i=0;i<a.Length;i++)s+=(a[i]-b[i])*(a[i]-b[i]);return Math.Sqrt(s);}
    static double Frob(double[] a){double s=0;for(int i=0;i<a.Length;i++)s+=a[i]*a[i];return Math.Sqrt(s);}
    // Gaussian elimination with partial pivoting; a is n x n, b is n x m (row-major), returns n x m
    static double[] Solve(double[] a,double[] b,int n,int m)
    {
        double[] A=(double[])a.Clone(),X=(double[])b.Clone(),sol=new double[n*m];
        for(int col=0;col<n;col++)
        {
            int piv=col;
            for(int i=col+1;i<n;i++)if(Math.Abs(A[i*n+col])>Math.Abs(A[piv*n+col]))piv=i;
            if(piv!=col)for(int j=0;j<n;j++){double t=A[col*n+j];A[col*n+j]=A[piv*n+j];A[piv*n+j]=t;}
            if(piv!=col)for(int j=0;j<m;j++){double t=X[col*m+j];X[col*m+j]=X[piv*m+j];X[piv*m+j]=t;}
            double d=A[col*n+col];
            for(int j=col+1;j<n;j++)A[col*n+j]/=d;
            for(int j=0;j<m;j++)X[col*m+j]/=d;
            for(int i=col+1;i<n;i++)
            {
                double f=A[i*n+col];if(f==0)continue;
                for(int j=col+1;j<n;j++)A[i*n+j]-=f*A[col*n+j];
                for(int j=0;j<m;j++)X[i*m+j]-=f*X[col*m+j];
            }
        }
        for(int i=n-1;i>=0;i--)for(int j=0;j<m;j++){double s=X[i*m+j];for(int k=i+1;k<n;k++)s-=A[i*n+k]*sol[k*m+j];sol[i*m+j]=s;}
        return sol;
    }
    static double[] Rhs(double[] x,double u)
    {
        double s=Math.Sin(x[2]),c=Math.Cos(x[2]),x2=Math.Pow(x[3],2);
        double den=M+Mpole*s*s;
        double ddx=(u+Mpole*L*x2*s-Mpole*G*s*c)/den;
        double ddphi=(-c*(u+Mpole*L*x2*s)+(M+Mpole)*G*s)/(L*den);
        return new[]{x[1],ddx,x[3],ddphi};
    }
    static void LinAB(out double[] A,out double[] B)
    {
        A=new double[16];A[1]=1.0;A[6]=-Mpole*G/M;A[11]=1.0;A[14]=(M+Mpole)*G/(L*M);
        B=new double[]{0.0,1.0/M,0.0,-1.0/(L*M)};
    }
    static void JacNumeric(double[] x,double u,double h,out double[] A,out double[] B)
    {
        A=new double[16];B=new double[4];
        for(int j=0;j<4;j++)
        {
            double[] e=new double[4];e[j]=h;
            double[] xp=new double[4],xm=new double[4];
            for(int i=0;i<4;i++){xp[i]=x[i]+e[i];xm[i]=x[i]-e[i];}
            double[] fp=Rhs(xp,u),fm=Rhs(xm,u);
            for(int i=0;i<4;i++)A[i*4+j]=(fp[i]-fm[i])/(2*h);
        }
        double[] bp=Rhs(x,u+h),bm=Rhs(x,u-h);
        for(int i=0;i<4;i++)B[i]=(bp[i]-bm[i])/(2*h);
    }
    // ZOH discretization by the 2nd-order Taylor truncation (fixed design formulas,
    // identical on all platforms). The design minimizes the discrete-time criterion
    // J_d = sum_k ts*(x'Qx + u'Ru) -- a SELF-STANDING discrete formulation; the exact
    // ZOH discretization of the continuous criterion would add a state-control cross
    // term (Van Loan construction), deliberately not used here.
    static double[] DiscretizeAd(double[] A,double ts)
    {
        double[] A2=MatMul(A,A),ad=new double[16];
        double hf=.5*ts*ts;
        for(int i=0;i<16;i++)ad[i]=(i%5==0?1.0:0.0)+ts*A[i]+hf*A2[i];
        return ad;
    }
    static double[] DiscretizeBd(double[] A,double[] B,double ts)
    {
        double hf=.5*ts*ts;double[] bd=new double[4];
        for(int i=0;i<4;i++){double s=0;for(int k=0;k<4;k++)s+=A[i*4+k]*B[k];bd[i]=ts*B[i]+hf*s;}
        return bd;
    }
    static double[] DiscretizeQd(double[] A,double q,double ts)
    {
        double[] Q=new double[16];for(int i=0;i<4;i++)Q[i*4+i]=q*Qdiag[i];
        double[] AQ=MulTB(A,Q),QA=MatMul(Q,A),qd=new double[16];
        double hf=.5*ts*ts;
        for(int i=0;i<16;i++)qd[i]=ts*Q[i]+hf*(AQ[i]+QA[i]);
        return qd;
    }
    // Discrete DARE by value iteration from P=0; K is the ZOH gain applied at each period
    static double[] Dare(double[] Ad,double[] Bd,double[] Qd,double Rd,out double[] K,out int iters)
    {
        double[] P=new double[16];K=new double[4];iters=0;
        for(int it=0;it<NRic;it++)
        {
            iters++;
            double[] v=new double[4]; // Bd^T * P
            for(int i=0;i<4;i++){double s=0;for(int j=0;j<4;j++)s+=Bd[j]*P[j*4+i];v[i]=s;}
            double S=Rd;for(int i=0;i<4;i++)S+=v[i]*Bd[i];
            double[] w=new double[4]; // (Bd^T * P) * Ad
            for(int i=0;i<4;i++){double s=0;for(int k=0;k<4;k++)s+=v[k]*Ad[k*4+i];w[i]=s;}
            K=Solve(new[]{S},w,1,4);
            double[] M1=new double[16];
            for(int i=0;i<4;i++)for(int j=0;j<4;j++)M1[i*4+j]=Ad[i*4+j]-Bd[i]*K[j];
            double[] t=MulTB(Ad,P),t2=MatMul(t,M1),Pn=new double[16];
            for(int i=0;i<16;i++)Pn[i]=Qd[i]+t2[i];
            double err=FrobDiff(Pn,P)/Math.Max(Frob(P),1e-300);
            P=Pn;
            if(err<TolRic)break;
        }
        double[] vf=new double[4];
        for(int i=0;i<4;i++){double s=0;for(int j=0;j<4;j++)s+=Bd[j]*P[j*4+i];vf[i]=s;}
        double Sf=Rd;for(int i=0;i<4;i++)Sf+=vf[i]*Bd[i];
        double[] wf=new double[4];
        for(int i=0;i<4;i++){double s=0;for(int k=0;k<4;k++)s+=vf[k]*Ad[k*4+i];wf[i]=s;}
        K=Solve(new[]{Sf},wf,1,4);
        return P;
    }
    static double[] RiccatiResidual(double[] Ad,double[] Bd,double[] Qd,double[] P,double[] K)
    {
        double[] t=MulTB(Ad,P),tA=MatMul(t,Ad),tb=new double[4],r=new double[16];
        for(int i=0;i<4;i++){double s=0;for(int k=0;k<4;k++)s+=t[i*4+k]*Bd[k];tb[i]=s;}
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)r[i*4+j]=Qd[i*4+j]+tA[i*4+j]-P[i*4+j]-tb[i]*K[j];
        return r;
    }
    static double[] Rk4(double[] x,double u,double dt)
    {
        double[] k1=Rhs(x,u),k2=Rhs(XAddC(x,k1,.5*dt),u),k3=Rhs(XAddC(x,k2,.5*dt),u),k4=Rhs(XAddC(x,k3,dt),u),y=new double[4];
        for(int i=0;i<4;i++)y[i]=x[i]+dt*(k1[i]+2*k2[i]+2*k3[i]+k4[i])/6.0;
        return y;
    }
    static double[] XAddC(double[] x,double[] k,double c){return new[]{x[0]+c*k[0],x[1]+c*k[1],x[2]+c*k[2],x[3]+c*k[3]};}
    static double XQx(double[] x)
    {
        double[] r=new double[4];
        for(int i=0;i<4;i++){double s=0;for(int j=0;j<4;j++)s+=x[j]*Qm[j*4+i];r[i]=s;}
        double t=0;for(int i=0;i<4;i++)t+=r[i]*x[i];
        return t;
    }
    static double Ku(double[] K,double[] x){double s=0;for(int j=0;j<4;j++)s+=K[j]*x[j];return -s;}
    // Closed-loop trajectory; us holds the PRE-saturation u, and J uses u before clipping
    static double Rollout(double[] K,double[] x0,double dt,double tEnd,out double[] ts,out double[,] xs,out double[] us)
    {
        int n=(int)Math.Round(tEnd/dt)+1;
        ts=new double[n];xs=new double[n,4];us=new double[n];
        double step=tEnd/(n-1);
        for(int i=0;i<n;i++)ts[i]=i*step;
        ts[n-1]=tEnd;
        double[] x=(double[])x0.Clone();
        double J=0;
        for(int i=0;i<4;i++)xs[0,i]=x[i];
        for(int k=0;k<n-1;k++)
        {
            double uRaw=Ku(K,x);
            J+=dt*(XQx(x)+uRaw*Rval*uRaw);
            double u=Math.Max(-Usat,Math.Min(Usat,uRaw));
            x=Rk4(x,u,dt);
            for(int i=0;i<4;i++)xs[k+1,i]=x[i];
            us[k]=uRaw;
        }
        us[n-1]=Ku(K,x);
        return J;
    }
    // One (q,r) family member: DARE gain + rollout from [0,0,phi0,0]
    static double[] FamilyRow(double q,double r,double phi0,out double J,out double phiF,out int iters,out double res)
    {
        LinAB(out double[] A,out double[] B);
        double[] Ad=DiscretizeAd(A,DtRic),Bd=DiscretizeBd(A,B,DtRic),Qd=DiscretizeQd(A,q,DtRic);
        double[] P=Dare(Ad,Bd,Qd,DtRic*r,out double[] K,out iters);
        res=Frob(RiccatiResidual(Ad,Bd,Qd,P,K));
        J=Rollout(K,new[]{0.0,0.0,phi0,0.0},DtSim,TSim,out double[] _,out double[,] xsF,out double[] _);
        phiF=xsF[xsF.GetLength(0)-1,2];
        return K;
    }
    // Stability verification rho(Acl)<1 WITHOUT an eigensolver: orbit decay of the four
    // basis vectors under Acl. After 5000 steps, decay below 1e-2 of the initial norm
    // holds iff rho < 0.9991, far above any measured value here (max 0.9979).
    static bool OrbitStable(double[] Acl)
    {
        for(int b=0;b<4;b++)
        {
            double[] v={0.0,0.0,0.0,0.0};v[b]=1.0;
            for(int it=0;it<5000;it++)
            {
                double[] w=new double[4];
                for(int i=0;i<4;i++){double s=0;for(int j=0;j<4;j++)s+=Acl[i*4+j]*v[j];w[i]=s;}
                v=w;
            }
            double nf=Math.Sqrt(v[0]*v[0]+v[1]*v[1]+v[2]*v[2]+v[3]*v[3]);
            if(!(nf<1e-2))return false;
        }
        return true;
    }
    static double[] AclOf(double[] Ad,double[] Bd,double[] K)
    {
        double[] m=new double[16];
        for(int i=0;i<4;i++)for(int j=0;j<4;j++)m[i*4+j]=Ad[i*4+j]-Bd[i]*K[j];
        return m;
    }
    static string F(double v)=>v.ToString("F12",Inv);
    static string FmtE(double v,int digits)
    {
        if(v==0.0)return "0."+new string('0',digits)+"e+00";
        bool neg=v<0;v=Math.Abs(v);
        int e=(int)Math.Floor(Math.Log10(v));
        double m=v/Math.Pow(10,e);
        string s=m.ToString("F"+digits,Inv);
        if(double.Parse(s,NumberStyles.Float,Inv)>=10){m/=10;e++;s=m.ToString("F"+digits,Inv);}
        return (neg?"-":"")+s+"e"+(e<0?"-":"+")+Math.Abs(e).ToString("00",Inv);
    }
    static void Main(string[] args)
    {
        bool bench=args.Length>1&&args[1]=="bench";
        string outDir=OutDir;
        Directory.CreateDirectory(outDir);
        LinAB(out double[] A,out double[] B);
        // V1: analytic vs central-difference linearization
        JacNumeric(new double[4],0.0,1e-6,out double[] An,out double[] Bn);
        double v1=0;
        for(int i=0;i<16;i++)v1=Math.Max(v1,Math.Abs(A[i]-An[i]));
        for(int i=0;i<4;i++)v1=Math.Max(v1,Math.Abs(B[i]-Bn[i]));
        double[] Ad=DiscretizeAd(A,DtRic),Bd=DiscretizeBd(A,B,DtRic),Qd=DiscretizeQd(A,1.0,DtRic);
        double[] P=Dare(Ad,Bd,Qd,DtRic*Rval,out double[] K,out int iters);
        double v2=Frob(RiccatiResidual(Ad,Bd,Qd,P,K));
        Console.WriteLine(FormattableString.Invariant($"V1_linearization_max={FmtE(v1,3)}"));
        Console.WriteLine(FormattableString.Invariant($"V2_riccati_residual={FmtE(v2,3)}"));
        Console.WriteLine("V3_skipped_no_eig_solver"); // rho(Acl)=0.993254638932 from Python/Julia; no eigensolver in C#
        if(!OrbitStable(AclOf(Ad,Bd,K)))throw new Exception("baseline closed loop not stable"); // rho<1 verified by orbit decay
        Console.WriteLine(FormattableString.Invariant($"riccati_iters={iters}"));
        double ksum=0;for(int j=0;j<4;j++)ksum+=K[j];
        double psum=0;for(int i=0;i<16;i++)psum+=P[i];
        var watch=Stopwatch.StartNew();
        double J=Rollout(K,X0,DtSim,TSim,out double[] ts,out double[,] xs,out double[] us);
        watch.Stop();
        int n=ts.Length;
        Console.WriteLine(FormattableString.Invariant($"K_sum={F(ksum)} P_sum={F(psum)} J_cost={F(J)}"));
        Console.WriteLine(FormattableString.Invariant($"x_final=[{F(xs[n-1,0])},{F(xs[n-1,1])},{F(xs[n-1,2])},{F(xs[n-1,3])}]"));
        double umax=0;for(int k=0;k<n;k++)umax=Math.Max(umax,Math.Abs(us[k]));
        Console.WriteLine(FormattableString.Invariant($"u_max={umax.ToString("F9",Inv)} rollout_seconds={watch.Elapsed.TotalSeconds:F6}"));
        using(var sw=new StreamWriter(Path.Combine(outDir,"traj_csharp_h2.csv")))
        {
            sw.NewLine="\n";
            sw.WriteLine("time,x,dotx,phi,dotphi,u");
            for(int k=0;k<n;k++)
                sw.Write(FmtE(ts[k],12)+","+FmtE(xs[k,0],12)+","+FmtE(xs[k,1],12)+","+FmtE(xs[k,2],12)+","+FmtE(xs[k,3],12)+","+FmtE(us[k],12)+"\n");
        }
        // Q/R family: sequential reference (9 DARE solves + rollouts)
        double fam=0,famres=0;int idx=0;
        var rows=new (double q,double r,double[] K,double Jf,double phiF,int it,double res)[9];
        foreach(double q in Qs)foreach(double r in Rs)
        {
            double Jf,phiF,res;int it;
            double[] Kf=FamilyRow(q,r,0.2,out Jf,out phiF,out it,out res);
            rows[idx++]=(q,r,Kf,Jf,phiF,it,res);
            for(int j=0;j<4;j++)fam+=Kf[j];
            famres=Math.Max(famres,res);
        }
        foreach(var row in rows)
        {
            if(row.it>=NRic)throw new Exception("family DARE did not reach tolerance");
            if(!OrbitStable(AclOf(Ad,Bd,row.K)))throw new Exception("family closed loop not stable");
        }
        Console.WriteLine(FormattableString.Invariant($"K_family_sum={F(fam)} K_family_residual_max={FmtE(famres,3)}"));
        // summary_csharp_h2.json (hand-written; no external packages)
        string G17(double v)=>v.ToString("G17",Inv);
        var sb=new StringBuilder();
        sb.Append("{\n  \"checks\": {\n");
        sb.Append("    \"V1\": "+G17(v1)+",\n");
        sb.Append("    \"V2\": "+G17(v2)+",\n");
        sb.Append("    \"V3_skipped_no_eig_solver\": true,\n");
        sb.Append("    \"riccati_iters\": "+iters+"\n  },\n");
        sb.Append("  \"K_baseline\": ["+G17(K[0])+", "+G17(K[1])+", "+G17(K[2])+", "+G17(K[3])+"],\n");
        sb.Append("  \"P_baseline_sum\": "+G17(psum)+",\n");
        sb.Append("  \"K_sum\": "+G17(ksum)+",\n");
        sb.Append("  \"P_sum\": "+G17(psum)+",\n");
        sb.Append("  \"J_cost\": "+G17(J)+",\n");
        sb.Append("  \"x_final\": ["+G17(xs[n-1,0])+", "+G17(xs[n-1,1])+", "+G17(xs[n-1,2])+", "+G17(xs[n-1,3])+"],\n");
        sb.Append("  \"u_max_abs\": "+G17(umax)+",\n");
        sb.Append("  \"K_family_sum\": "+G17(fam)+",\n");
        sb.Append("  \"K_family_residual_max\": "+G17(famres)+"\n}");
        File.WriteAllText(Path.Combine(outDir,"summary_csharp_h2.json"),sb.ToString());
        if(bench)BenchAll();
    }
    // Parallel benchmark behind argv flag "bench": sweeps workers in {1,2,4,8,12,16,20,24},
    // 3 runs each, and writes results/speedup_41_csharp_h2.csv. Asserts K_family_sum
    // identical across all runs (printed in every run).
    static void BenchAll()
    {
        var tasks=new (double q,double r,double phi0)[9];int t=0;
        foreach(double q in Qs)foreach(double r in Rs)tasks[t++]=(q,r,0.2);
        double[] Ks=new double[36];
        double refSum=FamilySum(tasks,Ks,1);
        var sb=new StringBuilder("workers,median_seconds,speedup,sample1,sample2,sample3\n");
        double baseMed=0;
        foreach(int w in new[]{1,2,4,8,12,16,20,24})
        {
            var times=new double[3];
            for(int rep=0;rep<3;rep++)
            {
                var watch=Stopwatch.StartNew();
                double s=FamilySum(tasks,Ks,w);
                watch.Stop();
                if(s!=refSum)throw new Exception(FormattableString.Invariant($"K_family_sum mismatch at workers={w}: {s:G17} vs {refSum:G17}"));
                times[rep]=watch.Elapsed.TotalSeconds;
            }
            Console.WriteLine(FormattableString.Invariant($"K_family_sum={F(refSum)}"));
            Array.Sort(times);
            double med=times[1];
            Console.WriteLine(FormattableString.Invariant($"workers={w} median_seconds={med:F6}"));
            if(w==1)baseMed=med;
            sb.Append(FormattableString.Invariant($"{w},{med:F6},{baseMed/med:F6},{times[0]:F6},{times[1]:F6},{times[2]:F6}\n"));
        }
        File.WriteAllText(Path.Combine(OutDir,"speedup_41_csharp_h2.csv"),sb.ToString());
    }
    // K_family_sum over the 9 tasks, computed with MaxDegreeOfParallelism=workers
    static double FamilySum((double q,double r,double phi0)[] tasks,double[] Ks,int workers)
    {
        double sum=0;
        Parallel.For(0,tasks.Length,new ParallelOptions{MaxDegreeOfParallelism=workers},i=>{
            double Jf,phiF,res;int it;
            double[] Kf=FamilyRow(tasks[i].q,tasks[i].r,tasks[i].phi0,out Jf,out phiF,out it,out res);
            for(int j=0;j<4;j++)Ks[i*4+j]=Kf[j];
        });
        for(int i=0;i<tasks.Length;i++)for(int j=0;j<4;j++)sum+=Ks[i*4+j];
        return sum;
    }
}
