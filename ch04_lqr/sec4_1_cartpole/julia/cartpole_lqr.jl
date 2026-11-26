# LQR stabilization of a cart-pendulum: DARE by Riccati value iteration, closed-loop RK4.
# Model (single source of truth: _work/ch04/SPEC.md section 1):
#     x = [x, dx, phi, dphi], phi measured from the UPRIGHT (phi=0 upright),
#     pole = point mass m on a massless rod of length l, force u on the cart (N).
#     ddx   = (u + m*l*dphi^2*sin(phi) - m*g*sin(phi)*cos(phi)) / (M + m*sin(phi)^2)
#     ddphi = (-cos(phi)*(u + m*l*dphi^2*sin(phi)) + (M+m)*g*sin(phi)) / (l*(M + m*sin(phi)^2))
# Baseline Q = diag(1,0.1,10,0.1), R = 1; DARE by value iteration from P=0.
# Parallel artifact: batch of 9 (q,r) DARE solves + rollouts over initial angles.
using LinearAlgebra
using Printf
using Base.Threads

LinearAlgebra.BLAS.set_num_threads(1) # deterministic reductions on any host

const M=1.0
const MPOLE=0.1
const L=0.5
const G=9.81
const USAT=10.0
const QMAT=[1.0 0.0 0.0 0.0; 0.0 0.1 0.0 0.0; 0.0 0.0 10.0 0.0; 0.0 0.0 0.0 0.1]
const RVAL=1.0
const DT_RIC=0.01
const N_RIC=20000
const TOL_RIC=1e-12
const DT_SIM=0.01
const T_SIM=5.0
const X0=[0.0,0.0,0.2,0.0]
const QS=(0.1,1.0,10.0)
const RS=(0.1,1.0,10.0)
const OUTDIR=joinpath(dirname(@__DIR__),"results") # shared section-level results/

function rhs(x,u)
    s,c=sin(x[3]),cos(x[3])
    den=M+MPOLE*s*s
    ddx=(u+MPOLE*L*x[4]^2*s-MPOLE*G*s*c)/den
    ddphi=(-c*(u+MPOLE*L*x[4]^2*s)+(M+MPOLE)*G*s)/(L*den)
    [x[2],ddx,x[4],ddphi]
end
function linear_ab()
    A=[0.0 1.0 0.0 0.0;
       0.0 0.0 -MPOLE*G/M 0.0;
       0.0 0.0 0.0 1.0;
       0.0 0.0 (M+MPOLE)*G/(L*M) 0.0]
    B=[0.0,1.0/M,0.0,-1.0/(L*M)]
    A,B
end
function jac_numeric(x,u,h=1e-6)
    A=zeros(4,4); B=zeros(4)
    for j in 1:4
        e=zeros(4); e[j]=h
        A[:,j]=(rhs(x.+e,u).-rhs(x.-e,u))./(2*h)
    end
    B=(rhs(x,u+h).-rhs(x,u-h))./(2*h)
    A,B
end
function discretize(A,B,Q,R,ts)
    # ZOH discretization by the 2nd-order Taylor truncation (fixed design formulas,
    # identical on all platforms): Ad = I + ts*A + ts^2/2*A^2, Bd = ts*B + ts^2/2*A*B,
    # Qd = ts*Q + ts^2/2*(A'Q + Q A), Rd = ts*R. The design minimizes the discrete-time
    # criterion J_d = sum_k ts*(x'Qx + u'Ru) -- a SELF-STANDING discrete formulation;
    # the exact ZOH discretization of the continuous criterion would add a state-control
    # cross term (Van Loan construction), deliberately not used here.
    A2=A*A
    Ad=Matrix{Float64}(I,4,4).+ts.*A.+0.5*ts*ts.*A2
    Bd=ts.*B.+0.5*ts*ts.*(A*B)
    Qd=ts.*Q.+0.5*ts*ts.*(A'*Q.+Q*A)
    Rd=ts*R
    Ad,Bd,Qd,Rd
end
function frob(A)
    s=0.0
    for i in 1:size(A,1), j in 1:size(A,2)
        s+=A[i,j]^2
    end
    sqrt(s)
end
function dare(Ad,Bd,Qd,Rd)
    # Discrete DARE by value iteration from P=0; K is the ZOH gain applied at each
    # period. Converges monotonically to the stabilizing solution provided (Ad,Bd) is
    # stabilizable and (Ad, Qd^0.5) detectable; callers verify the tolerance, the DARE
    # residual, and rho(Ad - Bd*K) for every parameter set.
    P=zeros(4,4)
    iters=0
    for _ in 1:N_RIC
        iters+=1
        v=Bd'*P
        S=Rd+(v*Bd)[1]
        K=S\(v*Ad)
        Pn=Qd.+Ad'*P*(Ad.-reshape(Bd,4,1)*K)
        err=frob(Pn.-P)/max(frob(P),1e-300)
        P=Pn
        if err<TOL_RIC
            break
        end
    end
    v=Bd'*P
    S=Rd+(v*Bd)[1]
    K=S\(v*Ad)
    P,K,iters
end
function riccati_residual(Ad,Bd,Qd,Rd,P,K)
    tb=Ad'*P*Bd
    Qd.+Ad'*P*Ad.-P.-reshape(tb,4,1)*K
end
function rk4(x,u,dt)
    k1=rhs(x,u)
    k2=rhs(x.+0.5*dt.*k1,u)
    k3=rhs(x.+0.5*dt.*k2,u)
    k4=rhs(x.+dt.*k3,u)
    x.+dt.*(k1.+2.0.*k2.+2.0.*k3.+k4)./6.0
end
function rollout(K,x0,dt=DT_SIM,t_end=T_SIM)
    n=Int(round(t_end/dt))+1
    ts=[i*(t_end/(n-1)) for i in 0:n-1]
    ts[end]=t_end
    xs=zeros(n,4)
    us=zeros(n)
    x=copy(x0)
    J=0.0
    xs[1,:]=x
    for k in 1:n-1
        u_raw=-(K*x)[1]
        xQx=((x'*QMAT)*x)[1]
        J+=dt*(xQx+u_raw*RVAL*u_raw)
        u=max(-USAT,min(USAT,u_raw))
        x=rk4(x,u,dt)
        xs[k+1,:]=x
        us[k]=u_raw
    end
    us[end]=-(K*x)[1]
    ts,xs,us,J
end
function family_task(q,r,phi0)
    A,B=linear_ab()
    Ad,Bd,Qd,Rd=discretize(A,B,q.*QMAT,r,DT_RIC)
    P,K,iters=dare(Ad,Bd,Qd,Rd)
    res=frob(riccati_residual(Ad,Bd,Qd,Rd,P,K))
    ts,xs,us,J=rollout(K,[0.0,0.0,phi0,0.0])
    rho=maximum(abs.(eigvals(Ad.-reshape(Bd,4,1)*K)))
    q,r,K,rho,J,xs[end,3],iters,res
end
function run()
    mkpath(OUTDIR)
    A,B=linear_ab()
    An,Bn=jac_numeric(zeros(4),0.0)
    v1=max(maximum(abs.(A-An)),maximum(abs.(B-Bn)))
    Ad,Bd,Qd,Rd=discretize(A,B,QMAT,RVAL,DT_RIC)
    P,K,iters=dare(Ad,Bd,Qd,Rd)
    v2=frob(riccati_residual(Ad,Bd,Qd,Rd,P,K))
    v3=maximum(abs.(eigvals(Ad.-reshape(Bd,4,1)*K)))
    @printf("V1_linearization_max=%.3e\n",v1)
    @printf("V2_riccati_residual=%.3e\n",v2)
    @printf("V3_spectral_radius=%.12f\n",v3)
    @printf("riccati_iters=%d\n",iters)
    ksum=0.0
    for j in 1:4
        ksum+=K[1,j]
    end
    psum=0.0
    for i in 1:4, j in 1:4
        psum+=P[i,j]
    end
    tsec=@elapsed (ts,xs,us,J)=rollout(K,X0)
    @printf("K_sum=%.12f P_sum=%.12f J_cost=%.12f\n",ksum,psum,J)
    @printf("x_final=[%.12f,%.12f,%.12f,%.12f]\n",xs[end,1],xs[end,2],xs[end,3],xs[end,4])
    @printf("u_max=%.9f rollout_seconds=%.6f\n",maximum(abs.(us)),tsec)
    open(joinpath(OUTDIR,"traj_julia.csv"),"w") do f
        write(f,"time,x,dotx,phi,dotphi,u\n")
        for k in eachindex(ts)
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",ts[k],xs[k,1],xs[k,2],xs[k,3],xs[k,4],us[k])
        end
    end
    tasks=[(q,r,0.2) for q in QS for r in RS]
    rows=[family_task(t...) for t in tasks]
    fam=0.0
    for row in rows
        Kf=row[3]
        for j in 1:4
            fam+=Kf[1,j]
        end
    end
    famres=0.0
    for row in rows
        famres=max(famres,row[8])
    end
    for row in rows
        if row[7]>=N_RIC
            error("family DARE did not reach tolerance")
        end
        if row[4]>=1.0
            error("family closed loop not stable")
        end
    end
    @printf("K_family_sum=%.12f K_family_residual_max=%.3e\n",fam,famres)
    open(joinpath(OUTDIR,"qr_family_julia.csv"),"w") do f
        write(f,"q,r,K1,K2,K3,K4,rho_cl,J_cost,phi_final,iters,residual\n")
        for (q,r,Kf,rho,Jf,phif,it,res) in rows
            @printf(f,"%g,%g,",q,r)
            for j in 1:4
                @printf(f,"%.12e,",Kf[1,j])
            end
            @printf(f,"%.12e,%.12e,%.12e,%d,%.3e\n",rho,Jf,phif,it,res)
        end
    end
    jn(v)=@sprintf("%.17g",v)
    open(joinpath(OUTDIR,"summary_julia.json"),"w") do f
        write(f,"{\n")
        write(f,"  \"checks\": {\n")
        @printf(f,"    \"V1\": %s,\n",jn(v1))
        @printf(f,"    \"V2\": %s,\n",jn(v2))
        @printf(f,"    \"V3\": %s,\n",jn(v3))
        @printf(f,"    \"riccati_iters\": %d\n",iters)
        write(f,"  },\n")
        @printf(f,"  \"K_baseline\": [%s, %s, %s, %s],\n",jn(K[1,1]),jn(K[1,2]),jn(K[1,3]),jn(K[1,4]))
        @printf(f,"  \"P_baseline_sum\": %s,\n",jn(psum))
        @printf(f,"  \"K_sum\": %s,\n",jn(ksum))
        @printf(f,"  \"P_sum\": %s,\n",jn(psum))
        @printf(f,"  \"J_cost\": %s,\n",jn(J))
        @printf(f,"  \"x_final\": [%s, %s, %s, %s],\n",jn(xs[end,1]),jn(xs[end,2]),jn(xs[end,3]),jn(xs[end,4]))
        @printf(f,"  \"u_max_abs\": %s,\n",jn(maximum(abs.(us))))
        @printf(f,"  \"K_family_sum\": %s,\n",jn(fam))
        @printf(f,"  \"K_family_residual_max\": %s\n",jn(famres))
        write(f,"}")
    end
end
# run() at file bottom (ch03 style); skipped when included by bench_parallel.jl
if !isdefined(Main,:__CARTPOLE_BENCH__)
    run()
end
