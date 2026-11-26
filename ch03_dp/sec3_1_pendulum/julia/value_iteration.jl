# Finite-horizon semi-Lagrangian dynamic programming for a torque-limited pendulum.
# The angle is measured from the upright, which is unstable without feedback.
using Printf
using Base.Threads
const NTH=101
const NW=81
const DT=0.05
const STEPS=200
const WMAX=8.0
const FAILURE=100.0
const CONTROLS=(-3.0,0.0,3.0)
wraptheta(t)=mod(t+pi,2pi)-pi
function solve()
    th=[-pi+(i-1)*2pi/NTH for i in 1:NTH]
    w=range(-WMAX,WMAX,length=NW)
    goal=[abs(th[i])<=0.15 && abs(w[j])<=0.5 for i in 1:NTH,j in 1:NW]
    old=fill(FAILURE,NTH,NW); old[goal].=0
    new=similar(old); policies=zeros(Int8,STEPS,NTH,NW)
    for k in STEPS:-1:1
        @threads for i in 1:NTH
            for j in 1:NW
                if goal[i,j]; new[i,j]=0; continue; end
                x=(wraptheta(th[i]+DT*w[j])+pi)*NTH/(2pi)
                i0=mod(floor(Int,x),NTH)+1; i1=mod(i0,NTH)+1; fx=x-floor(x)
                best=Inf; choice=0
                for (a,u) in enumerate(CONTROLS)
                    wn=w[j]+DT*(u-0.1*w[j]+4.905*sin(th[i]))/0.25
                    val=FAILURE
                    if abs(wn)<=WMAX
                        y=clamp((wn+WMAX)*(NW-1)/(2WMAX),0,NW-1)
                        j0=min(floor(Int,y),NW-2); fy=y-j0; j0+=1
                        val=DT+(1-fx)*(1-fy)*old[i0,j0]+fx*(1-fy)*old[i1,j0]+(1-fx)*fy*old[i0,j0+1]+fx*fy*old[i1,j0+1]
                    end
                    if val<best-1e-12; best=val; choice=a-1; end
                end
                new[i,j]=best; policies[k,i,j]=choice
            end
        end
        old,new=new,old
    end
    old,policies
end
function rhs(x,u)
    (x[2],(u-0.1*x[2]+4.905*sin(x[1]))/0.25)
end
function rollout(policy)
    th=-pi; w=0.0; dt=0.005; k=0
    while k<STEPS && !(abs(wraptheta(th))<=0.15 && abs(w)<=0.5)
        i=mod(floor(Int,(wraptheta(th)+pi)*NTH/(2pi)+0.5),NTH)+1
        j=clamp(floor(Int,(w+WMAX)*(NW-1)/(2WMAX)+0.5),0,NW-1)+1
        u=CONTROLS[policy[k+1,i,j]+1]
        for _ in 1:10
            a=rhs((th,w),u); b=rhs((th+dt*a[1]/2,w+dt*a[2]/2),u)
            c=rhs((th+dt*b[1]/2,w+dt*b[2]/2),u); d=rhs((th+dt*c[1],w+dt*c[2]),u)
            th=wraptheta(th+dt*(a[1]+2b[1]+2c[1]+d[1])/6)
            w+=dt*(a[2]+2b[2]+2c[2]+d[2])/6
        end
        k+=1
        abs(w)>WMAX && break
    end
    (k*DT,th,w,abs(wraptheta(th))<=0.15 && abs(w)<=0.5)
end
function run()
    solve() # Compile and warm the implementation before measuring it.
    t=@elapsed value,policy=solve()
    @printf("value_sum=%.12f policy_sum=%d start_value=%.12f seconds=%.6f threads=%d\n",
        sum(value),sum(policy[1,:,:]),value[1,(NW+1)÷2],t,nthreads())
    @printf("rollout time=%.6f theta=%.12f omega=%.12f reached=%s\n",rollout(policy)...)
end
run()
