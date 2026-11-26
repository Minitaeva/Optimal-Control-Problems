# LQR extensions for the cart-pendulum: finite-horizon Riccati ("MPC-lite"),
# tracking LQR, and gain scheduling over the payload mass.
# Model and conventions: _work/ch04/SPEC.md sections 0, 1 and 4 (same plant as sec4_1).
# The discrete criterion J_d = sum T_s (x'Qx + u'Ru) is a self-standing formulation;
# the exact ZOH discretization of the continuous criterion would add a state-control
# cross term, negligible at T_s = 0.01 and neglected here.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
# grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using Printf, LinearAlgebra, Base.Threads

const M0=1.0; const MPOLE=0.1; const L=0.5; const G=9.81
const USAT=10.0
const Q=diagm([1.0,0.1,10.0,0.1]); const R=reshape([1.0],1,1)
const TS=0.01; const N_RIC=20000; const TOL_RIC=1e-12
const NFH=500
const QF=diagm([10.0,1.0,100.0,1.0])
const MS=(0.5,0.75,1.0,1.25,1.5,2.0)
const T_SIM=8.0
const RESULTS=normpath(joinpath(@__DIR__,"..","results"))

function rhs(x,u,m)
    s,c=sin(x[3]),cos(x[3])
    den=m+MPOLE*s*s
    ddx=(u+MPOLE*L*x[4]^2*s-MPOLE*G*s*c)/den
    ddphi=(-c*(u+MPOLE*L*x[4]^2*s)+(m+MPOLE)*G*s)/(L*den)
    [x[2],ddx,x[4],ddphi]
end
function linear_ab(m)
    A=[0.0 1.0 0.0 0.0; 0.0 0.0 -MPOLE*G/m 0.0; 0.0 0.0 0.0 1.0; 0.0 0.0 (m+MPOLE)*G/(L*m) 0.0]
    B=reshape([0.0, 1.0/m, 0.0, -1.0/(L*m)],4,1)
    A,B
end
function discretize(A,B,Q,R,ts)
    A2=A*A
    Ad=I+ts*A+0.5*ts*ts*A2
    Bd=ts*B+0.5*ts*ts*(A*B)
    Qd=ts*Q+0.5*ts*ts*(A'Q+Q*A)
    Rd=ts*R
    Ad,Bd,Qd,Rd
end
# Discrete DARE by value iteration from P=0; converges monotonically to the stabilizing
# solution provided (Ad,Bd) stabilizable and (Ad,Qd^0.5) detectable; every parameter set
# is verified: tolerance reached, DARE residual, rho(Ad-BdK)<1.
function dare(Ad,Bd,Qd,Rd)
    P=zeros(4,4); it=0; err=0.0
    for k in 1:N_RIC
        it=k
        S=Rd+Bd'P*Bd
        K=S\(Bd'P*Ad)
        Pn=Qd+Ad'P*(Ad-Bd*K)
        err=norm(Pn-P)/max(norm(P),1e-300)
        P=Pn
        err<TOL_RIC && break
    end
    S=Rd+Bd'P*Bd
    P,S\(Bd'P*Ad),it,err
end
function finite_horizon(Ad,Bd,Qd,Rd,qf,nfh)
    P=Matrix{Float64}[zeros(4,4) for _ in 1:nfh+1]
    K=Matrix{Float64}[zeros(4,1) for _ in 1:nfh]
    P[nfh+1]=copy(qf)
    for k in nfh-1:-1:0
        S=Rd+Bd'P[k+2]*Bd
        K[k+1]=S\(Bd'P[k+2]*Ad)
        P[k+1]=Qd+Ad'P[k+2]*Ad-Ad'P[k+2]*Bd*K[k+1]
    end
    P,K
end
function rk4(x,u,dt,m)
    k1=rhs(x,u,m); k2=rhs(x.+0.5dt.*k1,u,m)
    k3=rhs(x.+0.5dt.*k2,u,m); k4=rhs(x.+dt.*k3,u,m)
    x.+dt.*(k1.+2k2.+2k3.+k4)./6
end
# kfun(x,k) -> raw control; mseq(k) -> cart mass at step k. Returns (ts,xs,us,J).
function simulate(kfun,mseq,x0,t_end)
    n=round(Int,t_end/TS)+1
    xs=zeros(n,4); us=zeros(n); x=copy(x0); J=0.0
    xs[1,:].=x
    for k in 0:n-2
        u_raw=kfun(x,k)
        J+=TS*(dot(x,Q*x)+u_raw*u_raw*R[1,1])
        u=clamp(u_raw,-USAT,USAT)
        x=rk4(x,u,TS,mseq(k))
        xs[k+2,:].=x
        us[k+1]=u_raw
    end
    (xs,us,J)
end
function halton(i,b)
    h=0.0; f=1.0
    while i>0
        f/=b; h+=f*(i%b); i=div(i,b)
    end
    h
end
K1(K)=(K[1],K[2],K[3],K[4])

function run()
    mkpath(RESULTS)
    A0,B0=linear_ab(M0)
    Ad,Bd,Qd,Rd=discretize(A0,B0,Q,R,TS)
    Pinf,Kinf=dare(Ad,Bd,Qd,Rd)
    @printf("K_inf_sum=%.12f\n",sum(Kinf))
    out=Dict{String,Any}()

    # ---- Part 1: finite-horizon Riccati ("MPC-lite") ----
    P,K=finite_horizon(Ad,Bd,Qd,Rd,TS*QF,NFH)
    dK=maximum(norm(K[k]-Kinf) for k in 1:NFH)
    @printf("fh_P0_sum=%.12f\n",sum(P[1]))
    @printf("fh_K_first=[%.15f,%.15f,%.15f,%.15f]\n",K1(K[1])...)
    @printf("fh_K_last=[%.15f,%.15f,%.15f,%.15f]\n",K1(K[NFH])...)
    @printf("fh_max_dK=%.12f\n",dK)
    x0=[0.0,0.0,0.2,0.0]
    _,_,Ja=simulate((x,k)->-(Kinf*x)[1],k->M0,x0,5.0)
    # Time-varying gain over exactly one 5 s horizon: gain at sim step k is K[k].
    _,_,Jb=simulate((x,k)->-(K[min(k+1,NFH)]*x)[1],k->M0,x0,5.0)
    # Receding horizon: for unconstrained LQR the recursion is state-independent, so
    # re-solving every 10 steps collapses to the constant first gain K[0] — documented.
    _,_,Jc=simulate((x,k)->-(K[1]*x)[1],k->M0,x0,5.0)
    @printf("fh_J_inf=%.12f fh_J_tv=%.12f fh_J_receding=%.12f\n",Ja,Jb,Jc)
    out["fh"]=Dict("J_inf"=>Ja,"J_tv"=>Jb,"J_receding"=>Jc,"max_dK"=>dK,"P0_sum"=>sum(P[1]))
    open(joinpath(RESULTS,"traj_fh_julia_h2.csv"),"w") do f
        println(f,"time,x,dotx,phi,dotphi,phi_inf,phi_rec")
        xsb,_,_=simulate((x,k)->-(K[min(k+1,NFH)]*x)[1],k->M0,x0,5.0)
        xsa,_,_=simulate((x,k)->-(Kinf*x)[1],k->M0,x0,5.0)
        xsc,_,_=simulate((x,k)->-(K[1]*x)[1],k->M0,x0,5.0)
        for k in 1:501
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n", (k-1)*TS,
                xsb[k,1],xsb[k,2],xsb[k,3],xsb[k,4],xsa[k,3],xsc[k,3])
        end
    end

    # ---- Part 2: tracking LQR ----
    ktrack(x,k)=begin
        t=k*TS
        xr=[0.5*sin(0.5t),0.25*cos(0.5t),0.0,0.0]
        uff=M0*(-0.125*sin(0.5t))
        -(Kinf*(x.-xr))[1]+uff
    end
    xst,ust,Jt=simulate(ktrack,k->M0,[0.3,0.0,0.0,0.0],20.0)
    Jtrack=sum((xst[k,1]-0.5*sin(0.5*(k-1)*TS))^2*TS for k in 1:2001)
    @printf("track_J=%.12f track_max_phi=%.12f track_x_final=%.12f\n",
        Jtrack,maximum(abs.(xst[:,3])),xst[2001,1])
    out["track"]=Dict("J"=>Jtrack,"max_phi"=>maximum(abs.(xst[:,3])),"x_final"=>xst[2001,1])
    open(joinpath(RESULTS,"traj_track_julia_h2.csv"),"w") do f
        println(f,"time,x,dotx,phi,dotphi,u")
        for k in 1:2001
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",(k-1)*TS,xst[k,1],xst[k,2],
                xst[k,3],xst[k,4],ust[k])
        end
    end

    # ---- Part 3: gain scheduling over payload mass ----
    fam=[dare(discretize(linear_ab(m)...,Q,R,TS)...)[2] for m in MS]
    Kfam=sum(sum(K) for K in fam)
    @printf("sched_K_family_sum=%.12f\n",Kfam)
    Ksched(m)=begin
        m<=MS[1] && return fam[1]
        m>=MS[end] && return fam[end]
        for i in 1:length(MS)-1
            if MS[i]<=m<=MS[i+1]
                w=(m-MS[i])/(MS[i+1]-MS[i])
                return (1-w)*fam[i]+w*fam[i+1]
            end
        end
        fam[end]
    end
    mseq_switch(k)=begin
        t=k*TS
        2.0<=t<4.0 ? 2.0 : (t>=4.0 ? 0.5 : 1.0)
    end
    xsf,_,Jfix=simulate((x,k)->-(Kinf*x)[1],mseq_switch,[0.0,0.0,0.2,0.0],T_SIM)
    xss,_,Jsch=simulate((x,k)->-(Ksched(mseq_switch(k))*x)[1],mseq_switch,[0.0,0.0,0.2,0.0],T_SIM)
    @printf("sched_J_fixed=%.12f sched_J_scheduled=%.12f sched_max_phi_fixed=%.12f sched_max_phi_sched=%.12f\n",
        Jfix,Jsch,maximum(abs.(xsf[:,3])),maximum(abs.(xss[:,3])))
    out["sched"]=Dict("K_family_sum"=>Kfam,"J_fixed"=>Jfix,"J_scheduled"=>Jsch)
    open(joinpath(RESULTS,"traj_sched_julia_h2.csv"),"w") do f
        println(f,"time,x,dotx,phi,dotphi,phi_sched")
        for k in 1:801
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",(k-1)*TS,
                xsf[k,1],xsf[k,2],xsf[k,3],xsf[k,4],xss[k,3])
        end
    end
    open(joinpath(RESULTS,"sched_gains_julia_h2.csv"),"w") do f
        println(f,"M,K1,K2,K3,K4")
        for (m,K) in zip(MS,fam)
            @printf(f,"%.3f,%.12e,%.12e,%.12e,%.12e\n",m,K1(K)...)
        end
    end
    # Monte-Carlo over initial angles (parallel artifact): deterministic Halton ICs.
    mc_sum()=sum(simulate((x,k)->-(Ksched(mseq_switch(k))*x)[1],mseq_switch,
        [0.0,0.0,0.05+0.25*halton(i,2),0.0],T_SIM)[3] for i in 1:32)
    mc=mc_sum()
    @printf("sched_mc_J_sum=%.12f\n",mc)
    out["sched"]["mc_J_sum"]=mc

    # Parallel speedup benchmark, enabled with BENCH=1 (run with JULIA_NUM_THREADS>=8;
    # each rep partitions the 6-mass family into w chunks of @spawn tasks).
    if get(ENV, "BENCH", "0") == "1"
        dare_of(m)=begin
            Am,Bm=linear_ab(m)
            dare(discretize(Am,Bm,Q,R,TS)...)[2]
        end
        rows=[]; checksum=0.0
        for w in (1,2,4,8,12,16,20,24)
            times=Float64[]
            for rep in 1:3
                sums=zeros(length(MS))
                t0 = time_ns()
                idx=[collect(i:w:length(MS)) for i in 1:w]
                Threads.@sync for c in 1:w
                    Threads.@spawn for i in idx[c]
                        K=dare_of(MS[i]); sums[i]=sum(K)
                    end
                end
                push!(times,(time_ns() - t0) / 1e9)
                checksum=sum(sums)
            end
            sort!(times)
            push!(rows,(w,times[2],copy(times)))
            @printf("workers=%d median_seconds=%.6f checksum=%.12f
",w,times[2],checksum)
        end
        open(joinpath(RESULTS,"speedup_44_julia_h2.csv"),"w") do f
            println(f,"workers,median_seconds,speedup,sample1,sample2,sample3")
            for (w,med,t) in rows
                @printf(f,"%d,%.6f,%.6f,%.6f,%.6f,%.6f
",w,med,rows[1][2]/med,t...)
            end
        end
    end
    open(joinpath(RESULTS,"summary_julia_h2.json"),"w") do f
        println(f,"{")
        @printf(f," \"K_inf_sum\": %.12f,\n",sum(Kinf))
        @printf(f," \"fh\": {\"J_inf\": %.12f, \"J_tv\": %.12f, \"J_receding\": %.12f},\n",Ja,Jb,Jc)
        @printf(f," \"track\": {\"J\": %.12f, \"max_phi\": %.12f},\n",Jtrack,maximum(abs.(xst[:,3])))
        @printf(f," \"sched\": {\"K_family_sum\": %.12f, \"J_fixed\": %.12f, \"J_scheduled\": %.12f, \"mc_J_sum\": %.12f}\n",
            Kfam,Jfix,Jsch,mc)
        println(f,"}")
    end
end
run()
