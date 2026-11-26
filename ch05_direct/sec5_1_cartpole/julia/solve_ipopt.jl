# Production-size swing-up solves with JuMP + Ipopt (hybrid protocol, SPEC 0).
# The SAME model as cartpole_swingup.jl at production sizes (trapezoid N=120,
# Hermite-Simpson N=60) plus the minimum-time feasibility bisection (N=60).
# This is also the solver the Engee notebooks use (JuMP/Ipopt are available there).
using JuMP, Ipopt, Printf

const M=1.0; const MPOLE=0.1; const L=0.5; const G=9.81; const USAT=10.0
const X0=[0.0,0.0,pi,0.0]; const XF=[0.0,0.0,0.0,0.0]
TF=4.0

function rhs(x,u)
    s,c=sin(x[3]),cos(x[3])
    den=M+MPOLE*s*s
    ddx=(u+MPOLE*L*x[4]^2*s-MPOLE*G*s*c)/den
    ddphi=(-c*(u+MPOLE*L*x[4]^2*s)+(M+MPOLE)*G*s)/(L*den)
    [x[2],ddx,x[4],ddphi]
end
function rk4(x,u,dt,nsub=1)
    h=dt/nsub
    for _ in 1:nsub
        k1=rhs(x,u); k2=rhs(x.+0.5h.*k1,u)
        k3=rhs(x.+0.5h.*k2,u); k4=rhs(x.+h.*k3,u)
        x=x.+h.*(k1.+2k2.+2k3.+k4)./6
    end
    x
end
function pumping_states(N,nper=8)
    us=zeros(N)
    for k in 1:N
        us[k]=USAT*(sin(2*pi*((k-0.5)*TF/N)/0.8)>0 ? 1.0 : -1.0)
    end
    x=copy(X0); xs=zeros(N+1,4); h=TF/N/nper
    for k in 1:N
        xs[k,:].=x
        for _ in 1:nper; x=rk4(x,us[k],h); end
    end
    xs[N+1,:].=x
    xs,us
end

function solve_trapezoid(N)
    dt=TF/N
    xs0,us0=pumping_states(N)
    m=Model(Ipopt.Optimizer)
    set_optimizer_attribute(m,"print_level",0)
    set_optimizer_attribute(m,"tol",1e-8)
    set_optimizer_attribute(m,"max_iter",1000)
    @variable(m,x[1:N+1,1:4])
    @variable(m,-USAT<=u[1:N]<=USAT)
    for k in 1:N+1, i in 1:4
        set_start_value(x[k,i], xs0[k,i])
    end
    for k in 1:N
        set_start_value(u[k], us0[k])
    end
    @objective(m,Min,dt*sum(u[k]^2 for k in 1:N))
    for k in 1:N
        @NLconstraint(m,[i=1:4],x[k+1,i]-x[k,i]
            == dt/2*(rhs(x[k,:],u[k])[i]+rhs(x[k+1,:],u[k])[i]))
    end
    for i in 1:4
        @NLconstraint(m,x[1,i]==X0[i])
        @NLconstraint(m,x[N+1,i]==XF[i])
    end
    t0=time()
    optimize!(m)
    dt_s=time()-t0
    z=[value(x[k,i]) for k in 1:N+1 for i in 1:4]
    us=[value(u[k]) for k in 1:N]
    (J=objective_value(m),z=z,us=us,term=termination_status(m),
     iters=MOI.get(m, MOI.BarrierIterations()),seconds=dt_s)
end

function solve_hs(N)
    dt=TF/N
    xs0,us0=pumping_states(N)
    m=Model(Ipopt.Optimizer)
    set_optimizer_attribute(m,"print_level",0)
    set_optimizer_attribute(m,"tol",1e-8)
    set_optimizer_attribute(m,"max_iter",1000)
    @variable(m,x[1:N+1,1:4])
    @variable(m,xm[1:N,1:4])
    @variable(m,-USAT<=u[1:2*N+1]<=USAT)
    for k in 1:N+1, i in 1:4; set_start_value(x[k,i],xs0[k,i]); end
    for k in 1:N, i in 1:4; set_start_value(xm[k,i],0.5*(xs0[k,i]+xs0[k+1,i])); end
    for k in 1:N; set_start_value(u[2k-1],us0[k]); set_start_value(u[2k],us0[k]); end
    set_start_value(u[2N+1],us0[N])
    @objective(m,Min,dt/6*sum(u[2k-1]^2+4u[2k]^2+u[2k+1]^2 for k in 1:N))
    for k in 1:N
        @NLconstraint(m,[i=1:4],xm[k,i]==0.5*(x[k,i]+x[k+1,i])
            +dt/8*(rhs(x[k,:],u[2k-1])[i]-rhs(x[k+1,:],u[2k+1])[i]))
        @NLconstraint(m,[i=1:4],x[k+1,i]-x[k,i]
            ==dt/6*(rhs(x[k,:],u[2k-1])[i]+4*rhs(xm[k,:],u[2k])[i]+rhs(x[k+1,:],u[2k+1])[i]))
    end
    for i in 1:4
        @NLconstraint(m,x[1,i]==X0[i])
        @NLconstraint(m,x[N+1,i]==XF[i])
    end
    t0=time(); optimize!(m); dt_s=time()-t0
    z=[value(x[k,i]) for k in 1:N+1 for i in 1:4]
    us=[value(u[k]) for k in 1:2N+1]
    (J=objective_value(m),z=z,us=us,term=termination_status(m),
     iters=MOI.get(m, MOI.BarrierIterations()),seconds=dt_s)
end

function save_traj(name,kind,N,z,us)
    here=dirname(@__DIR__); out=joinpath(here,"results"); mkpath(out)
    dt=TF/N; nx1=N+1
    xs=reshape(z,4,nx1)'
    open(joinpath(out,"ipopt_$(name).csv"),"w") do f
        println(f,"time,x,dotx,phi,dotphi,u")
        if kind=="trapezoid"
            for k in 1:N
                @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",(k-1)*dt,xs[k,:]...,us[k])
            end
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",TF,xs[N+1,:]...,us[N])
        else
            for k in 1:N
                @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",(k-1)*dt,xs[k,:]...,us[2k-1])
            end
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",TF,xs[N+1,:]...,us[2N+1])
        end
    end
end

function run()
    here=dirname(@__DIR__); out=joinpath(here,"results"); mkpath(out)
    # optional reduced-size mode: julia solve_ipopt.jl 30  ->  trapezoid N=30, HS N=15
    red = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 0
    summary=Dict{String,Any}()
    if red > 0
        r=solve_trapezoid(red)
        @printf("ipopt reduced trapezoid N=%d: J=%.12f iters=%d ok=%s
",red,r.J,r.iters,r.term==MOI.LOCALLY_SOLVED)
        summary["trapezoid_reduced"]=Dict("J"=>r.J,"iters"=>r.iters,"N"=>red)
        r=solve_hs(red ÷ 2)
        @printf("ipopt reduced hermite_simpson N=%d: J=%.12f iters=%d ok=%s
",2*(red÷2),r.J,r.iters,r.term==MOI.LOCALLY_SOLVED)
        summary["hermite_simpson_reduced"]=Dict("J"=>r.J,"iters"=>r.iters,"N"=>2*(red÷2))
        open(joinpath(out,"summary_ipopt_reduced.json"),"w") do f
            println(f,"{")
            @printf(f, "\"trapezoid\": {\"J\": %.12f, \"iters\": %d, \"N\": %d},\n",
                summary["trapezoid_reduced"]["J"],summary["trapezoid_reduced"]["iters"],red)
            @printf(f, "\"hermite_simpson\": {\"J\": %.12f, \"iters\": %d, \"N\": %d}\n",
                summary["hermite_simpson_reduced"]["J"],summary["hermite_simpson_reduced"]["iters"],2*(red÷2))
            println(f,"}")
        end
        return
    end
    r=solve_trapezoid(120)
    @printf("ipopt trapezoid: J=%.12f iters=%d ok=%s seconds=%.3f\n",
        r.J,r.iters,r.term==MOI.LOCALLY_SOLVED,r.seconds)
    save_traj("trapezoid","trapezoid",120,r.z,r.us)
    summary["trapezoid"]=Dict("J"=>r.J,"iters"=>r.iters,
        "ok"=>r.term==MOI.LOCALLY_SOLVED,"seconds"=>r.seconds)
    r=solve_hs(60)
    @printf("ipopt hermite_simpson: J=%.12f iters=%d ok=%s seconds=%.3f\n",
        r.J,r.iters,r.term==MOI.LOCALLY_SOLVED,r.seconds)
    save_traj("hermite_simpson","hs",60,r.z,r.us)
    summary["hermite_simpson"]=Dict("J"=>r.J,"iters"=>r.iters,
        "ok"=>r.term==MOI.LOCALLY_SOLVED,"seconds"=>r.seconds)
    # minimum-time feasibility bisection (N=60, Ipopt)
    lo,hi=1.0,10.0; hist=Any[]
    for b in 1:10
        mid=0.5*(lo+hi)
        global TF
        tf_save=TF; TF=mid
        ok=false
        try
            r=solve_trapezoid(60)
            ok=(r.term==MOI.LOCALLY_SOLVED)
        catch
            ok=false
        finally
            TF=tf_save
        end
        push!(hist,(mid,ok))
        if ok; hi=mid; else; lo=mid; end
    end
    @printf("tf_star_bisection=%.6f\n",hi)
    summary["bisection"]=Dict("tf_star"=>hi)
    # JSON by hand (no external writer dependency)
    open(joinpath(out,"summary_ipopt.json"),"w") do f
        println(f,"{")
        @printf(f,"\"trapezoid\": {\"J\": %.12f, \"iters\": %d, \"ok\": %s},\n",
            summary["trapezoid"]["J"],summary["trapezoid"]["iters"],
            summary["trapezoid"]["ok"] ? "true" : "false")
        @printf(f,"\"hermite_simpson\": {\"J\": %.12f, \"iters\": %d, \"ok\": %s},\n",
            summary["hermite_simpson"]["J"],summary["hermite_simpson"]["iters"],
            summary["hermite_simpson"]["ok"] ? "true" : "false")
        @printf(f,"\"bisection\": {\"tf_star\": %.6f}\n",summary["bisection"]["tf_star"])
        println(f,"}")
    end
end
run()
