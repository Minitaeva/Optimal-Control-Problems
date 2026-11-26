# CSTR maneuver (0.9,1.0) -> (0.63,1.20) with the ACTIVE state constraint
# T <= 1.35, solved by the book's own
# primal-dual interior-point Newton engine (ch5). Line-for-line port of
# python/goddard_cstr.py (same operation order; agreement at solver tolerance).
# REDUCED-SIZE demo only (hybrid protocol, _work/ch05/SPEC.md 0): the CSTR NLP
# at N = 30; production sizes are solved by Ipopt (julia/solve_ipopt.jl).
# Engine settings (unified, SPEC 0): mu0=1e-3, kappa_eps=0.1, kappa_mu=0.2,
# TFBA=0.995, tol=1e-8, max 800 iterations, L-BFGS Hessian (gn_H = nothing).
using LinearAlgebra, Printf

const C0 = 0.9; const T0S = 1.0; const CF = 0.63; const TFS = 1.20
const TF_CSTR = 4.0; const TMAX = 1.35; const USAT = 0.4
const TFBA = 0.995; const MU0 = 1e-3; const TOL = 1e-8; const MAX_IT = 800
const KAPPA_EPS = 0.1; const KAPPA_MU = 0.2

# ---------------- engine (shared with all ch5 sections; identical order) ------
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
    pinf=0.0; dinf=0.0; tcomp=0.0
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
        tcomp=mI>0 ? maximum(abs.(s.*nu)) : 0.0
        push!(mu_trace,mu)
        verbose && @printf("  it=%3d mu=%.2e pinf=%.2e dinf=%.2e comp=%.2e\n",it,mu,pinf,dinf,comp)
        if pinf<=TOL && dinf<=TOL && tcomp<=TOL
            iters=it; ok=true
            break
        end
        barrier_res=max(pinf,dinf,comp)
        if barrier_res<=KAPPA_EPS*mu
            mu=max(KAPPA_MU*mu,1e-11)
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
    z,lam,nu,(iters=iters,ok=ok,mu_trace=mu_trace,z_sum=sum(z),
              res_final=(pinf,dinf,tcomp))
end

# ---------------- CSTR plant and analytic Jacobian -----------------------------
function cstr_rhs(x,u)
    c,T=x
    r=(3.0/7.0)*c*exp(3.0*(1.0/1.15-1.0/T))
    [1.0-c-r, 1.0-T+0.5*r+u]
end
function cstr_rhs_jac(x,u)
    c,T=x
    E=exp(3.0*(1.0/1.15-1.0/T))
    rc=3.0/7.0*E
    rT=3.0/7.0*c*E*3.0/(T*T)
    Jx=[-1.0-rc -rT; 0.5*rc -1.0+0.5*rT]
    Ju=[0.0,1.0]
    Jx,Ju
end

# ---------------- CSTR trapezoid NLP (tf = 6 fixed) ----------------------------
function build_cstr(N)
    nx1=N+1; n=2*nx1+N; mE=2*N+4; mI=nx1+2*N; dt=TF_CSTR/N
    offU=2*nx1+1   # first u index (1-based: states occupy 1..2*nx1)
    split=z->(reshape(z[1:2*nx1],2,nx1)', z[offU:offU+N-1])
    f_val=z->begin _,us=split(z); 0.05*dt*dot(us,us) end
    f_grad=z->begin g=zeros(n); g[offU:offU+N-1].=0.1*dt.*z[offU:offU+N-1]; g end
    gE=z->begin
        xs,us=split(z); out=zeros(mE)
        for k in 1:N
            fk=cstr_rhs(xs[k,:],us[k]); fk1=cstr_rhs(xs[k+1,:],us[k])
            out[2k-1:2k].=xs[k+1,:].-xs[k,:].-0.5dt.*(fk.+fk1)
        end
        out[2N+1]=xs[1,1]-C0; out[2N+2]=xs[1,2]-T0S
        out[2N+3]=xs[N+1,1]-CF; out[2N+4]=xs[N+1,2]-TFS
        out
    end
    gE_jac=z->begin
        xs,us=split(z); J=zeros(mE,n)
        for k in 1:N
            Jxk,Juk=cstr_rhs_jac(xs[k,:],us[k])
            Jxk1,Juk1=cstr_rhs_jac(xs[k+1,:],us[k])
            r=2k-1
            J[r:r+1,2k-1:2k].=-Matrix{Float64}(I,2,2).-0.5dt.*Jxk
            J[r:r+1,2k+1:2k+2].=Matrix{Float64}(I,2,2).-0.5dt.*Jxk1
            J[r:r+1,offU+k-1].=-0.5dt.*(Juk.+Juk1)
        end
        J[2N+1,1]=1.0; J[2N+2,2]=1.0
        J[2N+3,2*N+1]=1.0; J[2N+4,2*N+2]=1.0
        J
    end
    gI=z->begin xs,us=split(z); vcat(TMAX.-xs[:,2], USAT.-us, us.+USAT) end
    gI_jac=z->begin J=zeros(mI,n)
        for k in 1:nx1; J[k,2k]=-1.0; end   # T column of knot k
        for k in 1:N
            J[nx1+k,offU+k-1]=-1.0
            J[nx1+N+k,offU+k-1]=1.0
        end
        J
    end
    z0=begin
        z=zeros(n)
        for k in 1:nx1   # linear-interpolation guess, u = 0 (documented)
            w=(k-1)/N
            z[2k-1]=C0+(CF-C0)*w
            z[2k]=T0S+(TFS-T0S)*w
        end
        z
    end
    (n=n,mE=mE,mI=mI,f_val=f_val,f_grad=f_grad,gE=gE,gE_jac=gE_jac,
     gI=gI,gI_jac=gI_jac,z0=z0,N=N,kind="cstr")
end

# ---------------- driver: own-engine CSTR demo at reduced N ---------------------
function solve_problem(P;verbose=false,max_iter=MAX_IT)
    t0=time()
    z,lam,nu,info=ipm_solve(P[:n],P[:mE],P[:mI],P[:f_val],P[:f_grad],P[:gE],P[:gE_jac],
                            P[:gI],P[:gI_jac],P[:z0];verbose=verbose)
    dt=time()-t0
    viol=P[:mE]>0 ? maximum(abs.(P[:gE](z))) : 0.0
    iviol=P[:mI]>0 ? max(0.0, maximum(-P[:gI](z))) : 0.0
    J=P[:f_val](z)
    rf=info.res_final
    @printf("%s: J=%.12f iters=%d ok=%s viol=%.2e iviol=%.2e z_sum=%.12f seconds=%.3f res_final(pin,dinf,comp)=%.2e/%.2e/%.2e\n",
        P[:kind],J,info.iters,info.ok,viol,iviol,info.z_sum,dt,rf[1],rf[2],rf[3])
    (z=z,lam=lam,nu=nu,info=info,J=J,viol=viol,iviol=iviol,seconds=dt,P=P)
end

function run()
    here=dirname(@__DIR__)
    out=joinpath(here,"results"); mkpath(out)
    # V1: analytic Jacobian check against central finite differences
    xv=[0.85,1.08]; Jx_a,Ju_a=cstr_rhs_jac(xv,0.1); h=1e-6
    Jx_n=zeros(2,2)
    for j in 1:2
        e=zeros(2); e[j]=h
        Jx_n[:,j]=(cstr_rhs(xv.+e,0.1).-cstr_rhs(xv.-e,0.1))./(2h)
    end
    Ju_n=(cstr_rhs(xv,0.1.+h).-cstr_rhs(xv,0.1.-h))./(2h)
    v1=max(maximum(abs.(Jx_a.-Jx_n)),maximum(abs.(Ju_a.-Ju_n)))
    @printf("V1_jacobian_max=%.3e\n",v1)
    r=solve_problem(build_cstr(30))
    # trajectory CSV (trapezoid knots) and multipliers of T <= 1.35
    N=r.P[:N]; nx1=N+1; dt=TF_CSTR/N
    xs=reshape(r.z[1:2*nx1],2,nx1)'; us=r.z[2*nx1+1:2*nx1+N]
    open(joinpath(out,"traj_cstr_julia.csv"),"w") do f
        println(f,"time,c,T,u")
        for k in 1:N
            @printf(f,"%.12e,%.12e,%.12e,%.12e\n",(k-1)*dt,xs[k,1],xs[k,2],us[k])
        end
        @printf(f,"%.12e,%.12e,%.12e,%.12e\n",TF_CSTR,xs[N+1,1],xs[N+1,2],us[N])
    end
    open(joinpath(out,"own_cstr_Tmult_julia.csv"),"w") do f
        println(f,"time,nu_T")
        for k in 1:nx1
            @printf(f,"%.12e,%.12e\n",(k-1)*dt,r.nu[k])
        end
    end
    Tmax=maximum(xs[:,2])
    open(joinpath(out,"summary_julia.json"),"w") do f
        println(f,"{")
        @printf(f, " \"V1\": %.3e,\n", v1)
        @printf(f, " \"cstr\": {\"N\": 30, \"J\": %.12f, \"iters\": %d, \"ok\": %s, \"viol\": %.3e, \"iviol\": %.3e, \"z_sum\": %.12f, \"T_max\": %.12f, \"seconds\": %.3f, \"res_final\": [%.3e, %.3e, %.3e]}\n",
            r.J,r.info.iters,r.info.ok,r.viol,r.iviol,r.info.z_sum,Tmax,r.seconds,
            r.info.res_final[1],r.info.res_final[2],r.info.res_final[3])
        println(f,"}")
    end
end
run()
