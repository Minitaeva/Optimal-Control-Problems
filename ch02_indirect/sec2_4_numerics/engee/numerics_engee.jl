# Numerical building blocks for shooting: RK4, Dormand–Prince 5(4), and safeguarded Newton.
# Run with julia --threads=8 numerics.jl. The notebook contains exactly this code.
using Printf, Statistics
using Base.Threads

osc(t, y) = [y[2], -y[1]]
function goddard(t, y)
    h,v,m = y
    D = 310*v*v*exp(-500*(h-1))
    [v, (3.5-D)/m-1/h^2, -7.0]
end

function rk4step(f,t,y,h)
    k1=f(t,y); k2=f(t+h/2,y+h*k1/2); k3=f(t+h/2,y+h*k2/2); k4=f(t+h,y+h*k3)
    y+h*(k1+2*k2+2*k3+k4)/6
end

# Common interface returns final state, accepted steps, RHS evaluations and step sizes.
function integrate(f,y0,tend; method=:rk4, h=0.1, rtol=1e-8, atol=1e-10)
    t=0.0; y=copy(y0); n=0; evals=0; hs=Float64[]; attempts=0
    while t < tend
        attempts += 1
        attempts <= 1000000 || error("Too many integration attempts")
        step=min(h,tend-t)
        step > eps(max(abs(t),1.0)) || error("Integration step underflow")
        if method == :rk4
            y=rk4step(f,t,y,step); t+=step; abs(tend-t)<=32eps(tend) && (t=tend); n+=1; evals+=4; push!(hs,step)
        elseif method == :rk45
            k1=f(t,y)
            k2=f(t+step/5,y+step*(k1/5))
            k3=f(t+3step/10,y+step*(3k1/40+9k2/40))
            k4=f(t+4step/5,y+step*(44k1/45-56k2/15+32k3/9))
            k5=f(t+8step/9,y+step*(19372k1/6561-25360k2/2187+64448k3/6561-212k4/729))
            k6=f(t+step,y+step*(9017k1/3168-355k2/33+46732k3/5247+49k4/176-5103k5/18656))
            yn=y+step*(35k1/384+500k3/1113+125k4/192-2187k5/6784+11k6/84)
            k7=f(t+step,yn)
            low=y+step*(5179k1/57600+7571k3/16695+393k4/640-92097k5/339200+187k6/2100+k7/40)
            err=maximum(abs.(yn-low)./(atol .+ rtol.*max.(abs.(y),abs.(yn))))
            isfinite(err) || error("Non-finite adaptive error")
            evals+=7
            if err <= 1
                y=yn; t+=step; abs(tend-t)<=32eps(tend) && (t=tend); n+=1; push!(hs,step)
            end
            h=step*clamp(err == 0 ? 5.0 : 0.9*err^(-0.2),0.2,5.0)
        else
            error("Unknown integration method")
        end
    end
    (y=y, steps=n, evals=evals, hs=hs)
end

# Newton with an invariant sign-changing bracket and bisection fallback.
function solve_bracketed(f,df,a,b; tol=1e-12, maxiter=80)
    fa=f(a); fb=f(b); fa*fb <= 0 || error("Root is not bracketed")
    x=(a+b)/2
    for k in 1:maxiter
        fx=f(x)
        abs(fx)<tol && return (root=x,residual=abs(fx),iterations=k)
        if signbit(fx)==signbit(fa); a=x; fa=fx else b=x; fb=fx end
        d=df(x); candidate=x-fx/d
        x=isfinite(candidate) && a < candidate < b ? candidate : (a+b)/2
    end
    error("Newton iteration did not converge")
end

# Each indexed shooting problem has a known solution; work is independent.
function member(i)
    target=0.3+0.005*(i-1)
    f(s)=integrate(osc,[1.0,s],1.0;h=0.01).y[1]-target
    df(s)=(f(s+1e-5*max(1,abs(s)))-f(s-1e-5*max(1,abs(s))))/(2e-5*max(1,abs(s)))
    z=solve_bracketed(f,df,-4.0,4.0)
    z.root
end
function ensemble(p)
    values=zeros(64)
    @sync for worker in 1:p
        Threads.@spawn for i in worker:p:length(values)
            values[i]=member(i)
        end
    end
    sum(values)
end

function main()
    println("Julia ",VERSION,"; available threads ",Threads.nthreads())
    exact=[cos(10.0),-sin(10.0)]
    rows=String["problem,method,setting,error_inf,steps,rhs_evaluations,min_step,max_step"]
    for h in (0.4,0.2,0.1,0.05)
        r=integrate(osc,[1.0,0.0],10.0;h=h)
        err=maximum(abs.(r.y-exact))
        push!(rows,@sprintf("oscillator,rk4,%.8g,%.12g,%d,%d,%.12g,%.12g",h,err,r.steps,r.evals,minimum(r.hs),maximum(r.hs)))
    end
    for tol in (1e-4,1e-6,1e-8,1e-10)
        r=integrate(osc,[1.0,0.0],10.0;method=:rk45,h=0.5,rtol=tol,atol=tol)
        err=maximum(abs.(r.y-exact))
        push!(rows,@sprintf("oscillator,rk45,%.8g,%.12g,%d,%d,%.12g,%.12g",tol,err,r.steps,r.evals,minimum(r.hs),maximum(r.hs)))
    end
    ref=integrate(goddard,[1.0,0.0,1.0],0.02;h=0.000001).y
    println("Goddard reference = ",ref)
    for h in (0.004,0.002,0.001,0.0005)
        r=integrate(goddard,[1.0,0.0,1.0],0.02;h=h)
        push!(rows,@sprintf("goddard,rk4,%.8g,%.12g,%d,%d,%.12g,%.12g",h,maximum(abs.(r.y-ref)),r.steps,r.evals,minimum(r.hs),maximum(r.hs)))
    end
    for tol in (1e-4,1e-6,1e-8,1e-10)
        r=integrate(goddard,[1.0,0.0,1.0],0.02;method=:rk45,h=0.001,rtol=tol,atol=tol)
        push!(rows,@sprintf("goddard,rk45,%.8g,%.12g,%d,%d,%.12g,%.12g",tol,maximum(abs.(r.y-ref)),r.steps,r.evals,minimum(r.hs),maximum(r.hs)))
    end
    write("integration_results.csv",join(rows,"\n")*"\n")
    f(s)=integrate(osc,[1.0,s],1.0;h=0.01).y[1]-0.5
    df(s)=(f(s+1e-5*max(1,abs(s)))-f(s-1e-5*max(1,abs(s))))/(2e-5*max(1,abs(s)))
    root=solve_bracketed(f,df,-4.0,4.0)
    @assert root.residual<1e-12
    println("Shooting root = ",root)
    timings=String["workers,median_seconds,speedup,checksum"]
    available=Threads.nthreads(); maxp=min(8,available)
    checksum=ensemble(1); base=0.0
    for p in (1,2,4,8)
        p>maxp && continue
        ensemble(p)
        times=Float64[]
        for repeat in 1:3
            local s
            elapsed=@elapsed s=ensemble(p)
            @assert s==checksum
            push!(times,elapsed)
        end
        med=median(times); p==1 && (base=med)
        push!(timings,@sprintf("%d,%.9g,%.9g,%.15g",p,med,base/med,checksum))
    end
    write("speedup.csv",join(timings,"\n")*"\n")
    println(join(rows,"\n")); println(join(timings,"\n"))
end
# Bench mode: bench_parallel.jl defines BENCH_INCLUDE = true before including
# this file, so the top-level main() call is skipped there (direct runs and
# the Engee notebook are unaffected).
if !@isdefined(BENCH_INCLUDE)
    main()
end
