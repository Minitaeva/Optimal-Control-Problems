// Finite-horizon semi-Lagrangian DP for a dimensionless exothermic CSTR.
//
// Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24).
// Protocol otherwise identical to the host-1 benchmark; both output files are redirected to _h2
// names (cstr_csharp_h2.csv, cstr_csharp_h2_grid.csv). The CSTR_WORKERS environment variable is
// respected exactly as in the original, and the results directory still comes from args[0].
using System.Globalization;
using System.Diagnostics;
using System.Text;
class Program {
 const int N=61,H=120; const double Dt=.05,C0=.3,C1=1.05,T0=.85,T1=1.45,Dc=(C1-C0)/(N-1),Dth=(T1-T0)/(N-1),Penalty=50,Outside=1e6;
 static readonly double[] Controls={-.4,0,.4};
 static bool Goal(double c,double t)=>Math.Abs(c-.7)<=.035 && Math.Abs(t-1.15)<=.035;
 static (double,double) Dynamics(double c,double t,double u) { double rate=(3.0/7.0)*Math.Exp(3*(1/1.15-1/t))*c;return (1-c-rate,1-t+.5*rate+u); }
 static double Interp(double[,,] v,int k,double c,double t) {
  double x=(c-C0)/Dc,y=(t-T0)/Dth;if(x<0||x>N-1||y<0||y>N-1)return Outside;
  int i=Math.Clamp((int)Math.Floor(x),0,N-2),j=Math.Clamp((int)Math.Floor(y),0,N-2);double a=Math.Clamp(x-i,0,1),b=Math.Clamp(y-j,0,1);
  return (1-a)*(1-b)*v[k,i,j]+a*(1-b)*v[k,i+1,j]+(1-a)*b*v[k,i,j+1]+a*b*v[k,i+1,j+1];
 }
 static double[,,] Solve(){var v=new double[H+1,N,N];for(int i=0;i<N;i++)for(int j=0;j<N;j++)v[H,i,j]=Goal(C0+i*Dc,T0+j*Dth)?0:Penalty;
  int workers=int.TryParse(Environment.GetEnvironmentVariable("CSTR_WORKERS"),out var w)?w:1;
  for(int k=H-1;k>=0;k--){int step=k;Parallel.For(0,N,new ParallelOptions{MaxDegreeOfParallelism=workers},i=>{for(int j=0;j<N;j++){double c=C0+i*Dc,t=T0+j*Dth;if(Goal(c,t)){v[step,i,j]=0;continue;}double best=double.PositiveInfinity;
   foreach(double u in Controls){var(dc,dt)=Dynamics(c,t,u);best=Math.Min(best,Dt+Interp(v,step+1,c+Dt*dc,t+Dt*dt));}v[step,i,j]=best;}});}
  return v;
 }
 static (double,double) Rk4(double c,double t,double u,double h){var(a,b)=Dynamics(c,t,u);var(d,e)=Dynamics(c+h*a/2,t+h*b/2,u);var(f,g)=Dynamics(c+h*d/2,t+h*e/2,u);var(q,r)=Dynamics(c+h*f,t+h*g,u);return(c+h*(a+2*d+2*f+q)/6,t+h*(b+2*e+2*g+r)/6);}
 static void Main(string[] args){CultureInfo.CurrentCulture=CultureInfo.InvariantCulture;Solve();var sw=Stopwatch.StartNew();var v=Solve();sw.Stop();double c=.9,t=1;int steps=0;var lines=new List<string>{"time,concentration,temperature,control"};
  for(int k=0;k<H && !Goal(c,t);k++){double best=double.PositiveInfinity,control=Controls[0];foreach(double u in Controls){var(dc,dt)=Dynamics(c,t,u);double cost=Dt+Interp(v,k+1,c+Dt*dc,t+Dt*dt);if(cost<best){best=cost;control=u;}}
   lines.Add(FormattableString.Invariant($"{k*Dt:G17},{c:G17},{t:G17},{control:G17}"));for(int z=0;z<5;z++)(c,t)=Rk4(c,t,control,Dt/5);steps++;if(c<C0||c>C1||t<T0||t>T1)throw new Exception("rollout left grid");}
  lines.Add(FormattableString.Invariant($"{steps*Dt:G17},{c:G17},{t:G17},0"));string dir=args.Length>0?args[0]:"results";Directory.CreateDirectory(dir);File.WriteAllLines(Path.Combine(dir,"cstr_csharp_h2.csv"),lines);
  double sum=0;var grid=new List<string>();for(int i=0;i<N;i++)for(int j=0;j<N;j++){sum+=v[0,i,j];grid.Add(v[0,i,j].ToString("G17",CultureInfo.InvariantCulture));}File.WriteAllLines(Path.Combine(dir,"cstr_csharp_h2_grid.csv"),grid);Console.WriteLine(FormattableString.Invariant($"V0_initial={Interp(v,0,.9,1):G17} reached={Goal(c,t)} time={steps*Dt:G17} c={c:G17} T={t:G17}"));Console.WriteLine(FormattableString.Invariant($"value_sum={sum:G17} solve_seconds={sw.Elapsed.TotalSeconds:G9}"));if(!Goal(c,t))throw new Exception("goal not reached");
 }
}
