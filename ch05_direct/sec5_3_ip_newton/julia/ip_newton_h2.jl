# Section 5.3: the IP-Newton engine itself — validation, sparsity, parallelism.
# The engine (primal-dual interior-point Newton with L-BFGS Hessian, KKT-residual
# line search, feasibility restoration, own LDL^T) is a line-for-line copy from
# sec5_1_cartpole/julia/cartpole_swingup.jl (sections are self-contained).
# Demos here:
#   1. tiny QP with known analytic solution: min x0^2+x1^2 s.t. x0+x1=2, x0>=0.5,
#      solution x=(1,1), lambda=-2, nu=0 (convention L = f + lam'gE - nu'(gI-s)).
#   2. sparsity experiment: dense vs banded LDL^T on the condensed KKT of the
#      trapezoid transcription at N in {20,40,80,160}. The (1,1) block with the
#      engine's L-BFGS Hessian is DENSE (the two-loop operator has no banded
#      structure — L-BFGS densifies the KKT), while B^T D B is diagonal (simple
#      control bounds) and the defect Jacobian A is banded after the standard
#      interleaved reordering (x_k, u_k, lambda_k per segment). The banded
#      experiment therefore uses W = delta_w*I (diagonal Hessian approximation,
#      documented): dense-LDLT-with-dense-W vs banded-LDLT-with-diagonal-W is
#      exactly the production-solver argument for exact banded Hessians.
#   3. parallel assembly of the constraint Jacobian (rows = independent segments)
#      + parallel evaluation of defect residuals, workers 1/2/4/8/12/16/20/24
#      (run with julia -t 24); checksum = Frobenius norm of the assembled Jacobian
#      asserted identical across worker counts.
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
# worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
using LinearAlgebra, Printf

const M=1.0; const MPOLE=0.1; const L=0.5; const G=9.81; const USAT=10.0
const X0=[0.0,0.0,pi,0.0]; const XF=[0.0,0.0,0.0,0.0]
TF=4.0
const TFBA=0.995; const MU0=0.1; const TOL=1e-8; const MAX_IT=800

# ---------------- engine (verbatim from sec5_1) ----------------
function lbfgs_H_apply(S_hist,Y_hist,gamma,g)
    q=copy(g); m=length(S_hist); al=zeros(m)
    for i in m:-1:1
        d=dot(S_hist[i],Y_hist[i])
        abs(d)<1e-300 && continue
        al[i]=dot(S_hist[i],q)/d
        q=q.-al[i].*Y_hist[i]
    end
    r=gamma.*q
    for i in 1:m
        d=dot(S_hist[i],Y_hist[i])
        abs(d)<1e-300 && continue
        b=dot(Y_hist[i],r)/d
        r=r.+(al[i]-b).*S_hist[i]
    end
    r
end
function gauss_jordan_inverse(Min)
    n=size(Min,1); A=copy(Min); iv=Matrix{Float64}(I,n,n)
    for k in 1:n
        p=k+argmax(abs.(A[k:n,k]))-1
        abs(A[p,k])<1e-300 && error("singular in gauss_jordan_inverse")
        if p!=k
            A[[k,p],:]=A[[p,k],:]; iv[[k,p],:]=iv[[p,k],:]
        end
        piv=A[k,k]; A[k,:]./=piv; iv[k,:]./=piv
        rowA=copy(A[k,:]); rowI=copy(iv[k,:])
        col=copy(A[:,k]); col[k]=0.0
        for i in 1:n
            col[i]==0.0 && continue
            A[i,:].-=col[i].*rowA
            iv[i,:].-=col[i].*rowI
        end
    end
    iv
end
function ldl_solve(Mm,rhs,delta)
    n=size(Mm,1); dlt=delta
    for _ in 1:10
        A=copy(Mm); d=zeros(n); Lm=zeros(n,n); ok=true
        for j in 1:n
            dj=A[j,j]
            if !isfinite(dj)||abs(dj)<1e-300; ok=false; break; end
            d[j]=dj
            if j<n
                lij=A[j+1:n,j]./dj
                Lm[j+1:n,j]=lij
                A[j+1:n,j+1:n].-=dj.*(lij.*lij')
            end
        end
        if ok && all(isfinite,d) && all(x->abs(x)>1e-300,d)
            y=zeros(n)
            for i in 1:n
                y[i]=rhs[i]-dot(Lm[i,1:i-1],y[1:i-1])
            end
            x=y./d
            for i in n:-1:1
                x[i]=x[i]-dot(Lm[i+1:n,i],x[i+1:n])
            end
            all(isfinite,x) && return x,dlt
        end
        dlt*=100.0
    end
    error("ldl_solve failed")
end
function ipm_solve(n,mE,mI,f_val,f_grad,gE,gE_jac,gI,gI_jac,z0;verbose=false,delta0=1e-8,gn_H=nothing)
    z=copy(z0)
    s=max.(gI(z),0.1).+0.1
    lam=zeros(mE); nu=ones(mI); mu=MU0
    S_hist=Vector{Vector{Float64}}(); Y_hist=Vector{Vector{Float64}}(); gamma=1.0
    delta=delta0
    mu_trace=Float64[]; iters=0; ok=false
    for it in 1:MAX_IT
        gE_v=gE(z); gI_v=gI(z); r_s=gI_v.-s
        grad=f_grad(z); A=gE_jac(z); B=gI_jac(z)
        r_d=grad.+A'lam.-B'nu            # L = f + lam'gE - nu'(gI - s)
        r_c=s.*nu.-mu
        pinf=0.0
        if mE>0; pinf=max(pinf,maximum(abs.(gE_v))); end
        if mI>0; pinf=max(pinf,maximum(abs.(r_s))); end
        dinf=n>0 ? maximum(abs.(r_d)) : 0.0
        comp=mI>0 ? maximum(abs.(r_c)) : 0.0
        true_comp=mI>0 ? maximum(abs.(s.*nu)) : 0.0
        push!(mu_trace,mu)
        verbose && @printf("  it=%3d mu=%.2e pinf=%.2e dinf=%.2e comp=%.2e\n",it,mu,pinf,dinf,comp)
        if pinf<=TOL && dinf<=TOL && true_comp<=TOL
            iters=it; ok=true
            break
        end
        barrier_res=max(pinf,dinf,comp)
        if barrier_res<=0.01mu
            mu=max(0.2mu,1e-11)
        end
        if gn_H!==nothing
            W=gn_H(z,lam,nu)  # exact (Gauss-Newton) Hessian of the Lagrangian
        else
            H=zeros(n,n); e=zeros(n)
            for i in 1:n
                e[i]=1.0
                H[:,i]=lbfgs_H_apply(S_hist,Y_hist,gamma,e)
                e[i]=0.0
            end
            W=gauss_jordan_inverse(H.+Matrix{Float64}(I,n,n).*1e-10)
        end
        D=nu./s
        K=zeros(n+mE,n+mE)
        K[1:n,1:n]=W.+B'*(B.*D).+Matrix{Float64}(I,n,n).*delta
        if mE>0
            K[1:n,n+1:n+mE]=A'; K[n+1:n+mE,1:n]=A
            K[n+1:n+mE,n+1:n+mE].=-Matrix{Float64}(I,mE,mE).*delta
        end
        rhsv=zeros(n+mE)
        rhsv[1:n]=.-(r_d.+B'*(D.*r_s).+B'*(r_c./s))
        if mE>0; rhsv[n+1:n+mE].=-gE_v; end
        step,delta=ldl_solve(K,rhsv,delta)
        dz=step[1:n]; dl=step[n+1:n+mE]
        dnu=-(D.*(r_s.+B*dz)).-r_c./s
        ds=-(r_c.+s.*dnu)./nu
        amax=1.0
        if mI>0
            negs=ds.<0
            any(negs) && (amax=min(amax,TFBA*minimum(-s[negs]./ds[negs])))
            negn=dnu.<0
            any(negn) && (amax=min(amax,TFBA*minimum(-nu[negn]./dnu[negn])))
        end
        a=min(1.0,amax)
        function F_norm(zz,ss,ll,nn)
            rdd=f_grad(zz).+gE_jac(zz)'ll.-gI_jac(zz)'nn
            v=dot(rdd,rdd)
            if mE>0; ge2=gE(zz); v+=dot(ge2,ge2); end
            if mI>0
                gi=gI(zz).-ss; v+=dot(gi,gi)
                v+=sum((ss.*nn.-mu).^2)
            end
            sqrt(v)
        end
        f_cur=F_norm(z,s,lam,nu)
        for _ in 1:50
            zt=z.+a.*dz; st=s.+a.*ds
            lt=lam.+a.*dl; nt=max.(nu.+a.*dnu,1e-10)
            if F_norm(zt,st,lt,nt)<=(1.0-1e-4*a)*f_cur || a<1e-10
                break
            end
            a*=0.5
        end
        if a<1e-6
            # feasibility restoration (teaching version): least-norm corrections on
            # primal feasibility, then resume the barrier iteration with H = I.
            for _ in 1:5
                ge=gE(z)
                if mE==0 || maximum(abs.(ge))<1e-10; break; end
                Ae=gE_jac(z)
                y=(Ae*Ae'.+Matrix{Float64}(I,mE,mE).*1e-6)\ge
                z=z.-Ae'y
                s=max.(gI(z),1e-2)
            end
            S_hist=Vector{Vector{Float64}}(); Y_hist=Vector{Vector{Float64}}(); gamma=1.0
            continue
        end
        z_new=z.+a.*dz; s_new=s.+a.*ds
        lam_new=lam.+a.*dl
        nu_new=max.(nu.+a.*dnu,1e-10)
        rd_new=f_grad(z_new).+gE_jac(z_new)'lam_new.-gI_jac(z_new)'nu_new
        yv=rd_new.-r_d; sv=z_new.-z
        if dot(sv,yv)>1e-10*norm(sv)*norm(yv)
            push!(S_hist,sv); push!(Y_hist,yv)
            gamma=dot(sv,yv)/max(dot(yv,yv),1e-300)
            if !(1e-10<gamma<1e10)
                S_hist=Vector{Vector{Float64}}(); Y_hist=Vector{Vector{Float64}}(); gamma=1.0
            end
            if length(S_hist)>20
                popfirst!(S_hist); popfirst!(Y_hist)
            end
        end
        z,s,lam,nu=z_new,s_new,lam_new,nu_new
    end
    z,lam,nu,(iters=iters,ok=ok,mu_trace=mu_trace,z_sum=sum(z))
end

# ---------------- plant and analytic Jacobian ----------------
function rhs(x,u)
    s,c=sin(x[3]),cos(x[3])
    den=M+MPOLE*s*s
    ddx=(u+MPOLE*L*x[4]^2*s-MPOLE*G*s*c)/den
    ddphi=(-c*(u+MPOLE*L*x[4]^2*s)+(M+MPOLE)*G*s)/(L*den)
    [x[2],ddx,x[4],ddphi]
end
function rhs_jac(x,u)
    s,c=sin(x[3]),cos(x[3]); dphi=x[4]
    den=M+MPOLE*s*s; dden=2.0*MPOLE*s*c
    A1=u+MPOLE*L*dphi^2*s-MPOLE*G*s*c
    dA1_phi=MPOLE*L*dphi^2*c-MPOLE*G*(c*c-s*s)
    dA1_ddphi=2.0*MPOLE*L*dphi*s
    A2=-c*(u+MPOLE*L*dphi^2*s)+(M+MPOLE)*G*s
    dA2_phi=s*(u+MPOLE*L*dphi^2*s)-c*(MPOLE*L*dphi^2*c)+(M+MPOLE)*G*c
    dA2_ddphi=-c*2.0*MPOLE*L*dphi*s
    Jx=zeros(4,4); Ju=zeros(4)
    Jx[1,2]=1.0
    Jx[2,3]=(dA1_phi*den-A1*dden)/(den*den)
    Jx[2,4]=dA1_ddphi/den
    Ju[2]=1.0/den
    Jx[3,4]=1.0
    Jx[4,3]=(dA2_phi*den-A2*dden)/(L*den*den)
    Jx[4,4]=dA2_ddphi/(L*den)
    Ju[4]=-c/(L*den)
    Jx,Ju
end
function rk4(x,u,dt,nsub=1)
    h=dt/nsub
    for _ in 1:nsub
        k1=rhs(x,u)
        k2=rhs(x.+0.5h.*k1,u)
        k3=rhs(x.+0.5h.*k2,u)
        k4=rhs(x.+h.*k3,u)
        x=x.+h.*(k1.+2k2.+2k3.+k4)./6
    end
    x
end
function pumping_guess_states(N,nper=8)
    us=zeros(N)
    for k in 1:N
        tmid=(k-0.5)*TF/N
        us[k]=USAT*(sin(2*pi*tmid/0.8)>0 ? 1.0 : -1.0)
    end
    x=copy(X0); xs=zeros(N+1,4); h=TF/N/nper
    for k in 1:N
        xs[k,:].=x
        for _ in 1:nper; x=rk4(x,us[k],h); end
    end
    xs[N+1,:].=x
    xs,us
end

# ---------------- transcription (trapezoid, fixed tf) ----------------
function build_trapezoid(N)
    nx1=N+1; n=4*nx1+N; mE=4*N+8; mI=2*N; dt=TF/N
    split=z->(reshape(z[1:4*nx1],4,nx1)', z[4*nx1+1:4*nx1+N])
    f_val=z->begin _,us=split(z); dt*dot(us,us) end
    f_grad=z->begin g=zeros(n); g[4*nx1+1:4*nx1+N].=2.0dt.*z[4*nx1+1:4*nx1+N]; g end
    gE=z->begin
        xs,us=split(z); out=zeros(mE)
        for k in 1:N
            fk=rhs(xs[k,:],us[k]); fk1=rhs(xs[k+1,:],us[k])
            out[4k-3:4k].=xs[k+1,:].-xs[k,:].-0.5dt.*(fk.+fk1)
        end
        out[4N+1:4N+4].=xs[1,:].-X0
        out[4N+5:4N+8].=xs[N+1,:].-XF
        out
    end
    gE_jac=z->begin
        xs,us=split(z); J=zeros(mE,n)
        for k in 1:N
            Jxk,Juk=rhs_jac(xs[k,:],us[k])
            Jxk1,Juk1=rhs_jac(xs[k+1,:],us[k])
            r=4k-3
            J[r:r+3,4k-3:4k].=-Matrix{Float64}(I,4,4).-0.5dt.*Jxk
            J[r:r+3,4k+1:4k+4].=Matrix{Float64}(I,4,4).-0.5dt.*Jxk1
            J[r:r+3,4*nx1+k].=-0.5dt.*(Juk.+Juk1)
        end
        J[4N+1:4N+4,1:4].=Matrix{Float64}(I,4,4)
        J[4N+5:4N+8,4*nx1-3:4*nx1].=Matrix{Float64}(I,4,4)
        J
    end
    gI=z->begin _,us=split(z); vcat(USAT.-us, us.+USAT) end
    gI_jac=z->begin J=zeros(mI,n); off=4*nx1
        for k in 1:N; J[k,off+k]=-1.0; J[N+k,off+k]=1.0; end; J end
    z0=()->begin
        xs,us=pumping_guess_states(N); z=zeros(n)
        z[1:4*nx1].=vec(xs'); z[4*nx1+1:4*nx1+N].=us; z
    end
    (n=n,mE=mE,mI=mI,f_val=f_val,f_grad=f_grad,gE=gE,gE_jac=gE_jac,
     gI=gI,gI_jac=gI_jac,z0=z0,N=N,kind="trapezoid")
end

# ---------------- demo 1: tiny QP with known analytic solution ----------------
function tiny_qp_demo()
    n,mE,mI=2,1,1
    f_val=z->z[1]^2+z[2]^2
    f_grad=z->[2.0z[1],2.0z[2]]
    gE=z->[z[1]+z[2]-2.0]
    gE_jac=z->reshape([1.0,1.0],1,2)
    gI=z->[z[1]-0.5]
    gI_jac=z->reshape([1.0,0.0],1,2)
    z,lam,nu,info=ipm_solve(n,mE,mI,f_val,f_grad,gE,gE_jac,gI,gI_jac,zeros(2))
    J=f_val(z)
    err=max(abs(z[1]-1.0),abs(z[2]-1.0))
    ok=info.ok && err<1e-6
    @printf("tiny QP: J=%.12f x=(%.12f,%.12f) lam=%.12f nu=%.12e iters=%d z_sum=%.12f\n",
        J,z[1],z[2],lam[1],nu[1],info.iters,info.z_sum)
    @printf("tiny QP check |x-(1,1)|=%.2e (analytic x=(1,1), lam=-2, nu=0) -> %s\n",
        err, ok ? "PASS" : "FAIL")
    ok,info.z_sum
end

# ---------------- demo 2: dense vs banded LDL^T on the condensed KKT ----------------
function half_bandwidth(Mx)
    p=0; rows,cols=size(Mx)
    for j in 1:cols, i in 1:rows
        if abs(Mx[i,j])>1e-13
            p=max(p,abs(i-j))
        end
    end
    p
end
function dense_lbfgs_W(P,z,m_hist=20)
    # A genuine (dense) L-BFGS Hessian approximation W = H^{-1} with a full
    # m=20-pair history: deterministic dense probe directions s_i, curvature-
    # consistent y_i = A^T(A s_i) + s_i (s_i^T y_i > 0 by construction).
    n=P[:n]; A=P[:gE_jac](z)
    S_hist=Vector{Vector{Float64}}(); Y_hist=Vector{Vector{Float64}}()
    for i in 1:m_hist
        s=[sin(pi*(i)*(j)/(m_hist+1)) for j in 1:n]
        s.=s./norm(s)
        y=A'*(A*s).+s
        push!(S_hist,s); push!(Y_hist,y)
    end
    gamma=dot(S_hist[end],Y_hist[end])/max(dot(Y_hist[end],Y_hist[end]),1e-300)
    H=zeros(n,n); e=zeros(n)
    for i in 1:n
        e[i]=1.0
        H[:,i]=lbfgs_H_apply(S_hist,Y_hist,gamma,e)
        e[i]=0.0
    end
    gauss_jordan_inverse(H.+Matrix{Float64}(I,n,n).*1e-10)
end
function assemble_kkt(n,mE,W,A,BtDB,delta)
    # Condensed KKT of the engine: [[W + B^T D B + delta*I, A^T], [A, -delta*I]]
    K=zeros(n+mE,n+mE)
    K[1:n,1:n]=W.+BtDB.+Matrix{Float64}(I,n,n).*delta
    if mE>0
        K[1:n,n+1:n+mE]=A'; K[n+1:n+mE,1:n]=A
        K[n+1:n+mE,n+1:n+mE].=-Matrix{Float64}(I,mE,mE).*delta
    end
    K
end
function build_perm(N)
    # Bandwidth-preserving interleaved ordering (new index -> old index, 1-based):
    # cell k = [x_k, u_k, lambda_defect_k]; cell 1 also carries the x(0) boundary
    # multipliers, the final cell = [x_N, x(tf) boundary multipliers].
    n=5*N+4; mE=4*N+8
    perm=Int[]
    for i in 1:4; push!(perm,i); end                  # x_0
    push!(perm,4*(N+1)+1)                             # u_0
    for i in 1:4; push!(perm,n+i); end                # lambda_defect_1
    for i in 1:4; push!(perm,n+4*N+i); end            # lambda_boundary_x0
    for k in 1:N-1
        for i in 1:4; push!(perm,4*k+i); end          # x_k
        push!(perm,4*(N+1)+1+k)                       # u_k
        for i in 1:4; push!(perm,n+4*k+i); end        # lambda_defect_k
    end
    for i in 1:4; push!(perm,4*N+i); end              # x_N
    for i in 1:4; push!(perm,n+4*N+4+i); end          # lambda_boundary_xN
    @assert length(perm)==n+mE
    perm
end
function banded_ldl_solve(Bnd0,rhsv,delta)
    # Own banded LDL^T without pivoting (valid: the KKT is quasi-definite, so the
    # unpivoted factorization is stable under any symmetric permutation).
    # Bnd0[j, r] = A[j+r-1, j] (column band storage), r = 1..p+1; O(n p^2) work.
    n,pw=size(Bnd0); p=pw-1
    dlt=delta
    for _ in 1:10
        Bnd=copy(Bnd0)
        d=zeros(n); ok=true
        for j in 1:n
            dj=Bnd[j,1]
            if !isfinite(dj)||abs(dj)<1e-300; ok=false; break; end
            d[j]=dj
            imax=min(p,n-j)
            tmp=Bnd[j,2:imax+1]./dj
            for il in 1:imax, jl in 1:il
                Bnd[j+jl,il-jl+1]-=dj*tmp[il]*tmp[jl]  # entry A[j+il, j+jl]
            end
            if imax>0; Bnd[j,2:imax+1].=tmp; end
        end
        if ok && all(isfinite,d) && all(x->abs(x)>1e-300,d)
            y=zeros(n)
            for i in 1:n
                acc=rhsv[i]
                for k in max(1,i-p):i-1
                    acc-=Bnd[k,i-k+1]*y[k]  # L[i][k]
                end
                y[i]=acc
            end
            x=y./d
            for i in n:-1:1
                acc=x[i]
                for k in i+1:min(n,i+p)
                    acc-=Bnd[i,k-i+1]*x[k]  # L[k][i]
                end
                x[i]=acc
            end
            all(isfinite,x) && return x,dlt
        end
        dlt*=100.0
    end
    error("banded_ldl_solve failed")
end
median3(ts)=sort(ts)[2]
function sparsity_experiment(out)
    println("sparsity experiment: dense vs banded LDL^T on the condensed KKT ",
        "(trapezoid transcription; dense side = L-BFGS dense W, banded side = ",
        "diagonal W = delta_w*I, documented)")
    delta=1e-8
    rows=Any[]
    for N in (20,40,80,160)
        P=build_trapezoid(N)
        z=P[:z0]()
        A=P[:gE_jac](z); B=P[:gI_jac](z)
        n,mE=P[:n],P[:mE]
        D=ones(P[:mI])                       # nu/s = 1 at the reference point
        BtDB=B'*(B.*D)
        pA=half_bandwidth(A); pB=half_bandwidth(BtDB)
        Wd=dense_lbfgs_W(P,z)
        Kd=assemble_kkt(n,mE,Wd,A,BtDB,delta)
        Ki=assemble_kkt(n,mE,Matrix{Float64}(I,n,n),A,BtDB,delta)  # W = delta_w*I
        x_ref=sin.(0.7.*(1.0:(n+mE)))
        rhs_d=Kd*x_ref; rhs_i=Ki*x_ref
        perm=build_perm(N)
        Kp=Ki[perm,perm]
        pb=half_bandwidth(Kp)
        Bnd=zeros(n+mE,pb+1)
        for j in 1:n+mE
            imax=min(pb,n+mE-j)
            for il in 0:imax
                Bnd[j,il+1]=Kp[j+il,j]
            end
        end
        # correctness of the banded factorization (contention-independent)
        xd,_=ldl_solve(Ki,rhs_i,delta)
        xb,_=banded_ldl_solve(Bnd,rhs_i[perm],delta)
        dmax=maximum(abs.(xd.-xb[sortperm(perm)]))
        @assert dmax<1e-6 "banded LDL^T disagrees with dense LDL^T at N=$N"
        # timings: warmup + 3 reps, median (time_ns: the banded solve runs in <1 ms)
        ldl_solve(Kd,rhs_d,delta); banded_ldl_solve(Bnd,rhs_i[perm],delta)
        ldl_solve(Ki,rhs_i,delta)
        ts_d=Float64[]; ts_i=Float64[]; ts_b=Float64[]
        for _ in 1:3
            t0=time_ns(); ldl_solve(Kd,rhs_d,delta); push!(ts_d,(time_ns()-t0)/1e9)
        end
        for _ in 1:3
            t0=time_ns(); ldl_solve(Ki,rhs_i,delta); push!(ts_i,(time_ns()-t0)/1e9)
        end
        for _ in 1:3
            t0=time_ns(); banded_ldl_solve(Bnd,rhs_i[perm],delta); push!(ts_b,(time_ns()-t0)/1e9)
        end
        td,ti,tb=median3(ts_d),median3(ts_i),median3(ts_b)
        @printf("  N=%3d: dim=%5d hbw(A)=%5d hbw(BtDB)=%2d hbw(KKT interleaved)=%2d | dense(L-BFGS W)=%.4fs dense(diag W)=%.4fs banded(diag W)=%.6fs ratio=%9.1f | banded-vs-dense max diff=%.2e\n",
            N,n+mE,pA,pB,pb,td,ti,tb,td/tb,dmax)
        push!(rows,(N,td,tb,td/tb))
    end
    path=joinpath(out,"speedup_53_dense_vs_banded_julia_h2.csv")
    open(path,"w") do f
        println(f,"N,seconds_dense,seconds_banded,ratio")
        for (N,td,tb,r) in rows
            @printf(f,"%d,%.6f,%.6f,%.3f\n",N,td,tb,r)
        end
    end
    println("written ",path)
end

# ---------------- demo 3: parallel assembly of the constraint Jacobian ----------------
function split_ranges(Nseg,w)
    edges=[k*Nseg÷w for k in 0:w]
    [edges[i]+1:edges[i+1] for i in 1:w if edges[i]<edges[i+1]]
end
function seg_range!(Jf,res,r,xs,us,dt,I4)
    N=size(xs,1)-1; nx1=N+1
    for k in r
        fk=rhs(xs[k,:],us[k]); fk1=rhs(xs[k+1,:],us[k])
        res[4k-3:4k].=xs[k+1,:].-xs[k,:].-0.5dt.*(fk.+fk1)
        Jxk,Juk=rhs_jac(xs[k,:],us[k])
        Jxk1,Juk1=rhs_jac(xs[k+1,:],us[k])
        Jf[4k-3:4k,4k-3:4k].=-I4.-0.5dt.*Jxk
        Jf[4k-3:4k,4k+1:4k+4].=I4.-0.5dt.*Jxk1
        Jf[4k-3:4k,4*nx1+k].=-0.5dt.*(Juk.+Juk1)
    end
end
function parallel_experiment(out,N=160)
    # Timed unit: assembly of the trapezoid constraint Jacobian (defect rows are
    # independent per segment) + evaluation of the defect residuals; workers
    # 1/2/4/8/12/16/20/24 via Threads.@spawn (run with julia -t 24). Checksum:
    # Frobenius norm of the
    # assembled Jacobian, asserted identical across worker counts.
    P=build_trapezoid(N)
    z=P[:z0]()
    nx1=N+1
    xs=reshape(z[1:4*nx1],4,nx1)'
    us=z[4*nx1+1:4*nx1+N]
    n,mE=P[:n],P[:mE]
    dt=TF/N
    I4=Matrix{Float64}(I,4,4)
    function assemble(w)
        Jf=zeros(mE,n); res=zeros(mE)
        if w==1
            seg_range!(Jf,res,1:N,xs,us,dt,I4)
        else
            tsks=[Threads.@spawn seg_range!(Jf,res,r,xs,us,dt,I4) for r in split_ranges(N,w)]
            foreach(fetch,tsks)
        end
        Jf[4N+1:4N+4,1:4].=I4
        Jf[4N+5:4N+8,4nx1-3:4nx1].=I4
        res[4N+1:4N+4].=xs[1,:].-X0
        res[4N+5:4N+8].=xs[N+1,:].-XF
        Jf,res
    end
    Jf0,res0=assemble(1)
    Jref=P[:gE_jac](z)
    @assert maximum(abs.(Jf0.-Jref))==0.0 && maximum(abs.(res0.-P[:gE](z)))==0.0
    chk=norm(Jf0)
    @printf("parallel assembly N=%d: Frobenius norm of the Jacobian = %.12e\n",N,chk)
    base=NaN
    rows=Any[]
    for w in (1,2,4,8,12,16,20,24)
        assemble(w)  # warmup
        ts=Float64[]
        Jf=zeros(mE,n); res=zeros(mE)  # predeclare: loop destructuring is loop-local
        for _ in 1:3
            t0=time_ns(); Jf,res=assemble(w); push!(ts,(time_ns()-t0)/1e9)
        end
        @assert norm(Jf)==chk "checksum mismatch"
        med=median3(ts)
        w==1 && (base=med)
        push!(rows,(w,med,base/med,ts))
        @printf("  workers=%d: median=%.6fs speedup=%.3f samples=[%.6f, %.6f, %.6f]\n",
            w,med,base/med,ts...)
    end
    path=joinpath(out,"speedup_53_julia_h2.csv")
    open(path,"w") do f
        println(f,"workers,median_seconds,speedup,sample1,sample2,sample3")
        for (w,med,sp,ts) in rows
            @printf(f,"%d,%.6f,%.3f,%.6f,%.6f,%.6f\n",w,med,sp,ts...)
        end
    end
    println("written ",path)
end

# ---------------- driver ----------------
function run()
    here=dirname(@__DIR__)
    out=joinpath(here,"results"); mkpath(out)
    ok,z_sum=tiny_qp_demo()
    sparsity_experiment(out)
    parallel_experiment(out)
    @printf("tiny QP: %s; z_sum=%.12f\n", ok ? "PASS" : "FAIL", z_sum)
end
run()
