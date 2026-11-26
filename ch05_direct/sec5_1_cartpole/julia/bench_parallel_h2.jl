# Parallel speedup benchmark for sec5_1: an ensemble of 32 rollouts under the
# recorded optimal control profile (Ipopt trapezoid solution), initial states
# perturbed by 1e-3*(Halton(i,2)-0.5) on phi. Parallel unit = one full ensemble.
# Run with JULIA_NUM_THREADS=W; writes results/speedup_41_julia_h2.csv.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
# worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using Printf, LinearAlgebra, Base.Threads

TF = 4.0
function rhs(x,u)
    s,c=sin(x[3]),cos(x[3])
    den=M+MPOLE*s*s
    ddx=(u+MPOLE*L*x[4]^2*s-MPOLE*G*s*c)/den
    ddphi=(-c*(u+MPOLE*L*x[4]^2*s)+(M+MPOLE)*G*s)/(L*den)
    [x[2],ddx,x[4],ddphi]
end
M=1.0; MPOLE=0.1; L=0.5; G=9.81
function rk4(x,u,dt)
    k1=rhs(x,u); k2=rhs(x.+0.5dt.*k1,u)
    k3=rhs(x.+0.5dt.*k2,u); k4=rhs(x.+dt.*k3,u)
    x.+dt.*(k1.+2k2.+2k3.+k4)./6
end
function halton(i,b)
    h=0.0; f=1.0
    while i>0
        f/=b; h+=f*(i%b); i=div(i,b)
    end
    h
end
function ensemble_sum(phis,ts,us)
    dt=ts[2]-ts[1]; total=0.0
    for phi0 in phis
        x=[0.0,0.0,phi0,0.0]
        for k in 1:length(ts)-1
            x=rk4(x,us[k],dt)
        end
        total+=x[3]
    end
    total
end
function main()
    here=dirname(@__DIR__); out=joinpath(here,"results"); mkpath(out)
    d=zeros(0); open(joinpath(here,"results","ipopt_trapezoid.csv")) do f
        firstline=true
        for line in eachline(f)
            if firstline; firstline=false; continue; end
            v=split(strip(line),",")
            d=vcat(d, parse(Float64,v[1]), parse(Float64,v[6]))
        end
    end
    nn=Int(length(d)/2)
    ts=d[1:2:2nn-1]; us=d[2:2:2nn]
    phis=[pi+1e-3*(halton(i,2)-0.5) for i in 1:32]
    rows=[]; checksum_ref=0.0
    for w in (1,2,4,8,12,16,20,24)
        times=Float64[]; csum=0.0
        for rep in 1:3
            t0 = time_ns()
            idx=[collect(i:w:32) for i in 1:w]
            parts=zeros(w)
            Threads.@sync for c in 1:w
                Threads.@spawn parts[c]=ensemble_sum(phis[idx[c]],ts,us)
            end
            csum=sum(parts)
            push!(times,(time_ns() - t0) / 1e9)
            if checksum_ref==0.0; checksum_ref=csum; end
            abs(csum-checksum_ref)<1e-9 || error("checksum drift")
        end
        sort!(times)
        push!(rows,(w,times[2],copy(times)))
        @printf("workers=%d median_seconds=%.6f checksum=%.12f\n",w,times[2],csum)
    end
    open(joinpath(out,"speedup_41_julia_h2.csv"),"w") do f
        println(f,"workers,median_seconds,speedup,sample1,sample2,sample3")
        for (w,med,t) in rows
            @printf(f,"%d,%.6f,%.6f,%.6f,%.6f,%.6f\n",w,med,rows[1][2]/med,t...)
        end
    end
end
main()
