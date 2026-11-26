# Finite-horizon semi-Lagrangian DP for a dimensionless exothermic CSTR.
#
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24).
# Protocol otherwise identical to the host-1 benchmark; both output files are redirected to
# _h2 names (cstr_julia_h2.csv, cstr_julia_h2_grid.csv). Invocation stays
# `julia --threads=W cstr_dp_h2.jl <resultsdir>`.
using Printf
const N, H, DT = 61, 120, 0.05
const C0, C1, T0, T1 = 0.3, 1.05, 0.85, 1.45
const DC, DTH = (C1-C0)/(N-1), (T1-T0)/(N-1)
const CONTROLS = (-0.4, 0.0, 0.4)
const PENALTY, OUTSIDE = 50.0, 1.0e6
goal(c,t) = abs(c-0.7)<=0.035 && abs(t-1.15)<=0.035
function dynamics(c,t,u)
    rate=(3.0/7.0)*exp(3.0*(1.0/1.15-1.0/t))*c
    return (1.0-c-rate, 1.0-t+0.5*rate+u)
end
function interp(v,c,t)
    x,y=(c-C0)/DC,(t-T0)/DTH
    (x<0 || x>N-1 || y<0 || y>N-1) && return OUTSIDE
    i,j=clamp(floor(Int,x),0,N-2),clamp(floor(Int,y),0,N-2)
    a,b=clamp(x-i,0,1),clamp(y-j,0,1)
    return (1-a)*(1-b)*v[i+1,j+1]+a*(1-b)*v[i+2,j+1]+(1-a)*b*v[i+1,j+2]+a*b*v[i+2,j+2]
end
function solve()
    values=Array{Float64}(undef,N,N,H+1)
    for i in 0:N-1,j in 0:N-1
        values[i+1,j+1,H+1]=goal(C0+i*DC,T0+j*DTH) ? 0.0 : PENALTY
    end
    for k in H:-1:1
        next=@view values[:,:,k+1]
        Threads.@threads for i in 0:N-1
          for j in 0:N-1
            c,t=C0+i*DC,T0+j*DTH
            if goal(c,t); values[i+1,j+1,k]=0.0; continue; end
            best=Inf
            for u in CONTROLS
                dc,dt=dynamics(c,t,u)
                best=min(best,DT+interp(next,c+DT*dc,t+DT*dt))
            end
            values[i+1,j+1,k]=best
          end
        end
    end
    return values
end
function rk4(c,t,u,h)
    a,b=dynamics(c,t,u); d,e=dynamics(c+h*a/2,t+h*b/2,u)
    f,g=dynamics(c+h*d/2,t+h*e/2,u); q,r=dynamics(c+h*f,t+h*g,u)
    (c+h*(a+2*d+2*f+q)/6,t+h*(b+2*e+2*g+r)/6)
end
function rollout(values)
    c,t=0.9,1.0; rows=Tuple{Float64,Float64,Float64,Float64}[]
    for k in 1:H
        goal(c,t) && break
        best,control=Inf,CONTROLS[1]
        for u in CONTROLS
            dc,dt=dynamics(c,t,u); cost=DT+interp(@view(values[:,:,k+1]),c+DT*dc,t+DT*dt)
            if cost<best; best,control=cost,u; end
        end
        push!(rows,((k-1)*DT,c,t,control))
        for _ in 1:5; c,t=rk4(c,t,control,DT/5); end
        (C0<=c<=C1 && T0<=t<=T1) || error("rollout left grid")
    end
    push!(rows,(length(rows)*DT,c,t,0.0))
    return rows,goal(c,t)
end
function main()
    solve() # Warm up compilation outside the measured run.
    start=time();values=solve();elapsed=time()-start;rows,reached=rollout(values)
    out=isempty(ARGS) ? "results" : ARGS[1]; mkpath(out)
    open(joinpath(out,"cstr_julia_h2.csv"),"w") do io
        println(io,"time,concentration,temperature,control")
        for row in rows; @printf(io,"%.17g,%.17g,%.17g,%.17g\n",row...); end
    end
    open(joinpath(out,"cstr_julia_h2_grid.csv"),"w") do io
        for i in 1:N,j in 1:N; @printf(io,"%.17g\n",values[i,j,1]); end
    end
    v=interp(@view(values[:,:,1]),0.9,1.0); lastrow=rows[end]
    @printf("V0_initial=%.17g reached=%s time=%.17g c=%.17g T=%.17g\n",v,string(reached),lastrow[1],lastrow[2],lastrow[3])
    @printf("value_sum=%.17g solve_seconds=%.9g workers=%d\n",sum(@view(values[:,:,1])),elapsed,Threads.nthreads())
    reached || error("goal not reached")
end
main()
