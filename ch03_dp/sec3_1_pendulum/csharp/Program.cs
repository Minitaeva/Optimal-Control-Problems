using System;
using System.Diagnostics;
using System.Globalization;
using System.Threading.Tasks;
class Program
{
    const int NTH=101,NW=81,Steps=200;
    const double Dt=.05,Wmax=8,Failure=100;
    static double Wrap(double x) { x=(x+Math.PI)%(2*Math.PI); return (x<0?x+2*Math.PI:x)-Math.PI; }
    static void Main(string[] args)
    {
        int workers=args.Length>0?int.Parse(args[0]):1;
        double[] theta=new double[NTH],omega=new double[NW],old=new double[NTH*NW],next=new double[NTH*NW];
        byte[] policy=new byte[Steps*NTH*NW];
        for(int i=0;i<NTH;i++) theta[i]=-Math.PI+i*2*Math.PI/NTH;
        for(int j=0;j<NW;j++) omega[j]=-Wmax+j*2*Wmax/(NW-1);
        for(int i=0;i<NTH;i++) for(int j=0;j<NW;j++) old[i*NW+j]=Math.Abs(theta[i])<=.15&&Math.Abs(omega[j])<=.5?0:Failure;
        var watch=Stopwatch.StartNew();
        for(int k=Steps-1;k>=0;k--)
        {
            Parallel.For(0,NTH,new ParallelOptions{MaxDegreeOfParallelism=workers},i=>{
                for(int j=0;j<NW;j++)
                {
                    int index=i*NW+j;
                    if(Math.Abs(theta[i])<=.15&&Math.Abs(omega[j])<=.5) {next[index]=0; continue;}
                    double x=(Wrap(theta[i]+Dt*omega[j])+Math.PI)*NTH/(2*Math.PI), fx=x-Math.Floor(x);
                    int i0=((int)Math.Floor(x))%NTH, i1=(i0+1)%NTH;
                    double best=double.PositiveInfinity; byte choice=0;
                    for(byte a=0;a<3;a++)
                    {
                        double u=(a-1)*3.0,wn=omega[j]+Dt*(u-.1*omega[j]+4.905*Math.Sin(theta[i]))/.25,val=Failure;
                        if(Math.Abs(wn)<=Wmax)
                        {
                            double y=Math.Clamp((wn+Wmax)*(NW-1)/(2*Wmax),0,NW-1);
                            int j0=Math.Min((int)Math.Floor(y),NW-2); double fy=y-j0;
                            val=Dt+(1-fx)*(1-fy)*old[i0*NW+j0]+fx*(1-fy)*old[i1*NW+j0]+(1-fx)*fy*old[i0*NW+j0+1]+fx*fy*old[i1*NW+j0+1];
                        }
                        if(val<best-1e-12){best=val;choice=a;}
                    }
                    next[index]=best;policy[k*NTH*NW+index]=choice;
                }
            });
            (old,next)=(next,old);
        }
        watch.Stop();double sum=0;int sumPolicy=0;
        for(int i=0;i<old.Length;i++){sum+=old[i];sumPolicy+=policy[i];}
        Console.WriteLine(FormattableString.Invariant($"value_sum={sum:F12} policy_sum={sumPolicy} start_value={old[NW/2]:F12} seconds={watch.Elapsed.TotalSeconds:F6} workers={workers}"));
        double th=-Math.PI,w=0,dt=.005;int step=0;
        double Acc(double q,double v,double u)=>(u-.1*v+4.905*Math.Sin(q))/.25;
        while(step<Steps && !(Math.Abs(Wrap(th))<=.15&&Math.Abs(w)<=.5))
        {
            int i=((int)Math.Floor((Wrap(th)+Math.PI)*NTH/(2*Math.PI)+.5))%NTH;
            int j=Math.Clamp((int)Math.Floor((w+Wmax)*(NW-1)/(2*Wmax)+.5),0,NW-1);
            double u=(policy[step*NTH*NW+i*NW+j]-1)*3.0;
            for(int q=0;q<10;q++)
            {
                double a1=w,a2=Acc(th,w,u),b1=w+dt*a2/2,b2=Acc(th+dt*a1/2,w+dt*a2/2,u);
                double c1=w+dt*b2/2,c2=Acc(th+dt*b1/2,w+dt*b2/2,u),d1=w+dt*c2,d2=Acc(th+dt*c1,w+dt*c2,u);
                th=Wrap(th+dt*(a1+2*b1+2*c1+d1)/6);w+=dt*(a2+2*b2+2*c2+d2)/6;
            }
            step++;if(Math.Abs(w)>Wmax)break;
        }
        Console.WriteLine(FormattableString.Invariant($"rollout time={step*Dt:F6} theta={th:F12} omega={w:F12} reached={Math.Abs(Wrap(th))<=.15&&Math.Abs(w)<=.5}"));
    }
}
