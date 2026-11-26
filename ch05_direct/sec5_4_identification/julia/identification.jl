# Parameter identification for a damped pendulum as an NLP, solved by the
# book's own primal-dual interior-point Newton engine with the EXACT Gauss-Newton
# Hessian (ch5, sec5_4; _work/ch05/SPEC.md section 4, OWN-engine path at FULL
# data size — least-squares problems are the engine's strength).
# Line-for-line port of python/identification.py (same operation order).
# Model (theta from the DOWNWARD rest position, no cart):
#     theta'' = -G*sin(theta) - B*theta',  G = g/l [1/s^2], B [1/s].
# Data: results/data_theta.csv (generated ONCE by python/gen_data.py, seed 20260704,
# 81 samples at t = 0, 0.1, ..., 8.0 s; noise N(0,0.005^2) on theta and N(0,0.02^2)
# on theta' drawn at the kept samples).
# NLP: min over (G, B) of sum over 162 residuals (theta_pred - theta_meas)^2 +
# (dottheta_pred - dottheta_meas)^2, bounds 0.1 <= G <= 50, 0 <= B <= 2 as slacked
# inequalities (gI >= 0), initial guess (10.0, 1.0). Trajectory predicted by RK4
# dt = 0.01 over the full 8 s (800 steps), recorded at the kept sample times.
# Residual Jacobian dR/dp by forward sensitivities dS/dp = dF/dx * S + dF/dp
# (analytic, exact); the engine's L-BFGS Hessian path is BYPASSED via the gn_H hook
# with W = 2*J^T J (J is the 162x2 residual Jacobian).
# Standard errors from the Gauss-Newton covariance: sigma^2 = (J^T J)^{-1} *
# (J_res/(162-2)) diagonal (own 2x2 dense inverse).
# Anchor: closed-form small-angle linear fit on the same data (central differences
# of the measured theta; linear regression, no NLP).
# DOCUMENTED ENGINE LIMITATION (honest finding, identical on all three platforms):
# from the spec initial guess (10, 1) the teaching engine STALLS (its KKT-residual
# line search finds no descent step once the iterate crosses into the region where
# the (G,B) -> trajectory map is violently nonlinear; with mE = 0 the restoration
# phase is a no-op). The stall is reproduced and reported (stage 1). The reported
# solution (stage 2) is the SAME engine, SAME NLP, SAME exact Gauss-Newton Hessian,
# restarted from the closed-form anchor (G_lin, B_lin) — it converges to the
# 1e-8 tolerance in ~30 iterations. The bootstrap replicates are likewise
# warm-started from the full-data anchor.
# Parallel artifact (julia/bench_bootstrap.jl, Threads.@spawn): 32 bootstrap
# replicates — case resampling of the 81 samples with replacement using FIXED
# Halton-derived index vectors (no RNG at runtime); each replicate re-weights the
# residual rows by sqrt(multiplicity) (the drawn samples keep their own timestamps),
# and the parallel unit is the 32 NLP re-estimations, checksum = sum of G_est over
# the replicates, asserted identical across worker counts.
# Lagrangian-sign convention (engine): L = f + lam'gE - nu'(gI - s), nu >= 0.
using LinearAlgebra, Printf

const TFBA=0.995; const MU0=0.1; const TOL=1e-8; const MAX_IT=800

const G_TRUE=19.62; const B_TRUE=0.35
const THETA0=1.2; const OM0=0.0
const DT=0.01          # integration step of the predicted trajectory
const N_STEPS=800      # 8 s / dt
const KEEP_EVERY=10    # kept sample every 10th step -> 81 samples
const N_SAMP=81
const N_RES=2*N_SAMP   # 162 residuals
const G_LO=0.1; const G_HI=50.0; const B_LO=0.0; const B_HI=2.0
const Z0_GUESS=[10.0, 1.0]  # spec initial guess (stage 1)
const N_BOOT=32        # bootstrap replicates

# ---------------- engine ----------------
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

# ---------------- model: RK4 rollout with forward sensitivities ----------------------
function f_aug(y,G,B)
    th,om,s0,s1,s2,s3=y
    st,ct=sin(th),cos(th)
    (om,
     -G*st-B*om,
     s2,
     s3,
     -G*ct*s0-B*s2-st,
     -G*ct*s1-B*s3-om)
end
function rk4_step_aug(y,G,B,h)
    k1=f_aug(y,G,B)
    y2=(y[1]+0.5h*k1[1], y[2]+0.5h*k1[2], y[3]+0.5h*k1[3],
        y[4]+0.5h*k1[4], y[5]+0.5h*k1[5], y[6]+0.5h*k1[6])
    k2=f_aug(y2,G,B)
    y3=(y[1]+0.5h*k2[1], y[2]+0.5h*k2[2], y[3]+0.5h*k2[3],
        y[4]+0.5h*k2[4], y[5]+0.5h*k2[5], y[6]+0.5h*k2[6])
    k3=f_aug(y3,G,B)
    y4=(y[1]+h*k3[1], y[2]+h*k3[2], y[3]+h*k3[3],
        y[4]+h*k3[4], y[5]+h*k3[5], y[6]+h*k3[6])
    k4=f_aug(y4,G,B)
    (y[1]+h*(k1[1]+2k2[1]+2k3[1]+k4[1])/6.0,
     y[2]+h*(k1[2]+2k2[2]+2k3[2]+k4[2])/6.0,
     y[3]+h*(k1[3]+2k2[3]+2k3[3]+k4[3])/6.0,
     y[4]+h*(k1[4]+2k2[4]+2k3[4]+k4[4])/6.0,
     y[5]+h*(k1[5]+2k2[5]+2k3[5]+k4[5])/6.0,
     y[6]+h*(k1[6]+2k2[6]+2k3[6]+k4[6])/6.0)
end
function rollout(G,B)
    # RK4 dt = 0.01 over the full 8 s (800 steps); predicted (theta, dottheta)
    # and sensitivity Jacobian rows at the 81 kept sample times.
    y=(THETA0,OM0,0.0,0.0,0.0,0.0)
    preds=zeros(N_RES); Jm=zeros(N_RES,2)
    idx=1
    for k in 0:N_STEPS
        if k%KEEP_EVERY==0
            preds[idx]=y[1]; preds[idx+1]=y[2]
            Jm[idx,1]=y[3]; Jm[idx,2]=y[4]
            Jm[idx+1,1]=y[5]; Jm[idx+1,2]=y[6]
            idx+=2
        end
        k<N_STEPS && (y=rk4_step_aug(y,G,B,DT))
    end
    preds,Jm
end
function residuals_and_jac(G,B,meas,wsqrt=nothing)
    preds,Jm=rollout(G,B)
    if wsqrt===nothing
        r=[preds[i]-meas[i] for i in 1:N_RES]
    else
        r=[(preds[i]-meas[i])*wsqrt[i] for i in 1:N_RES]
        Jm2=zeros(N_RES,2)
        for i in 1:N_RES
            Jm2[i,1]=Jm[i,1]*wsqrt[i]
            Jm2[i,2]=Jm[i,2]*wsqrt[i]
        end
        Jm=Jm2
    end
    r,Jm
end

function build_nlp(meas,wsqrt=nothing)
    # NLP in z = (G, B): min sum r^2; bounds as slacked inequalities gI >= 0:
    # [G - G_LO, G_HI - G, B - B_LO, B_HI - B]. The gn_H hook supplies the exact
    # Gauss-Newton Hessian W = 2*J^T J (L-BFGS path bypassed).
    f_val=z->begin r,_=residuals_and_jac(z[1],z[2],meas,wsqrt); sum(ri*ri for ri in r) end
    f_grad=z->begin
        r,Jm=residuals_and_jac(z[1],z[2],meas,wsqrt)
        g=zeros(2)
        for i in 1:N_RES
            g[1]+=2.0*r[i]*Jm[i,1]
            g[2]+=2.0*r[i]*Jm[i,2]
        end
        g
    end
    gn_H=(z,lam,nu)->begin
        _,Jm=residuals_and_jac(z[1],z[2],meas,wsqrt)
        W=zeros(2,2)
        for i in 1:N_RES
            j0=Jm[i,1]; j1=Jm[i,2]
            W[1,1]+=2.0*j0*j0
            W[1,2]+=2.0*j0*j1
            W[2,1]+=2.0*j0*j1
            W[2,2]+=2.0*j1*j1
        end
        W
    end
    gE=z->zeros(0)
    gE_jac=z->zeros(0,2)
    gI=z->[z[1]-G_LO, G_HI-z[1], z[2]-B_LO, B_HI-z[2]]
    gI_jac=z->[1.0 0.0; -1.0 0.0; 0.0 1.0; 0.0 -1.0]
    (n=2,mE=0,mI=4,f_val=f_val,f_grad=f_grad,gE=gE,gE_jac=gE_jac,
     gI=gI,gI_jac=gI_jac,gn_H=gn_H)
end

function solve_nlp(meas,z_start,wsqrt=nothing;verbose=false)
    # Solve the NLP with the exact Gauss-Newton Hessian from z_start; returns
    # estimates, objective, bound violation, std errors (GN covariance).
    P=build_nlp(meas,wsqrt)
    t0=time()
    z,lam,nu,info=ipm_solve(P.n,P.mE,P.mI,P.f_val,P.f_grad,P.gE,P.gE_jac,
                            P.gI,P.gI_jac,z_start;verbose=verbose,gn_H=P.gn_H)
    dt=time()-t0
    iviol=max(0.0,-minimum(P.gI(z)))
    J_res=P.f_val(z)
    # standard errors from the Gauss-Newton covariance at the solution
    _,Jm=residuals_and_jac(z[1],z[2],meas,wsqrt)
    JtJ=zeros(2,2)
    for i in 1:N_RES
        j0=Jm[i,1]; j1=Jm[i,2]
        JtJ[1,1]+=j0*j0
        JtJ[1,2]+=j0*j1
        JtJ[2,1]+=j0*j1
        JtJ[2,2]+=j1*j1
    end
    sigma2=J_res/(N_RES-2)
    cov=gauss_jordan_inverse(JtJ)
    sigma_G=sqrt(cov[1,1]*sigma2)
    sigma_B=sqrt(cov[2,2]*sigma2)
    (z=z,info=info,J_res=J_res,iviol=iviol,seconds=dt,sigma_G=sigma_G,sigma_B=sigma_B)
end

# ---------------- anchor: closed-form small-angle linear fit --------------------------
function linear_fit_anchor(th_meas,dt_s=0.1)
    # Small-angle anchor (sin(theta) ~ theta): theta'' = -G*theta - B*theta'
    # is linear in (G, B); theta' and theta'' come from central differences of the
    # MEASURED theta at interior kept samples (k = 2..80 in 1-based Julia);
    # closed-form normal equations solved with the own 2x2 inverse. No NLP involved.
    M=zeros(2,2); v=zeros(2)
    for k in 2:N_SAMP-1
        ddth=(th_meas[k+1]-2.0*th_meas[k]+th_meas[k-1])/(dt_s*dt_s)
        dth=(th_meas[k+1]-th_meas[k-1])/(2.0*dt_s)
        M[1,1]+=th_meas[k]*th_meas[k]
        M[1,2]+=th_meas[k]*dth
        M[2,1]+=th_meas[k]*dth
        M[2,2]+=dth*dth
        v[1]+=th_meas[k]*(-ddth)
        v[2]+=dth*(-ddth)
    end
    p=gauss_jordan_inverse(M)*v
    (p[1],p[2])
end

# ---------------- bootstrap: FIXED Halton-derived resampling indices ------------------
function halton(index,base)
    # Radical-inverse (Halton) sequence, 1-based index; deterministic, no RNG.
    f=1.0; r=0.0
    while index>0
        f/=base
        r+=f*(index%base)
        index=div(index,base)
    end
    r
end
function bootstrap_indices(rep)
    # FIXED index mapping (documented, identical on all platforms): replicate
    # rep = 1..N_BOOT, draw j = 0..N_SAMP-1 (0-based); global draw counter
    # c = (rep-1)*81+j+1; even j draws from the base-2 Halton stream, odd j from
    # the base-3 stream (both at counter c); index = floor(81*u) in 0..80 (u < 1),
    # converted to the 1-based Julia index +1.
    idx=Vector{Int}(undef,N_SAMP)
    for j in 0:N_SAMP-1
        c=(rep-1)*N_SAMP+j+1
        u=j%2==0 ? halton(c,2) : halton(c,3)
        idx[j+1]=min(floor(Int,u*N_SAMP),N_SAMP-1)+1
    end
    idx
end
function bootstrap_weights(rep)
    # sqrt(multiplicity) of each original sample in the resample: the drawn
    # samples keep their own timestamps, so replicate data = weighted LS on the
    # SAME 162 residuals with row weights sqrt(w_k).
    idx=bootstrap_indices(rep)
    w=zeros(N_RES)
    for j in 1:N_SAMP
        w[2*idx[j]-1]+=1.0
        w[2*idx[j]]+=1.0
    end
    sqrt.(w)
end
function solve_replicate(rep,meas,z_start)
    # One bootstrap replicate: resample the 81 samples with replacement by the
    # fixed Halton index vector (as multiplicity weights), re-estimate (G, B) by
    # the GN-IPM warm-started from the full-data anchor.
    wsqrt=bootstrap_weights(rep)
    res=solve_nlp(meas,z_start,wsqrt)
    res.z[1]
end
function bootstrap_batch(meas,z_start)
    # Parallel unit = the 32 NLP re-estimations (serial here); returns the list
    # of G_est and the checksum (sum of G_est over replicates).
    gs=[solve_replicate(rep,meas,z_start) for rep in 1:N_BOOT]
    gs,sum(gs)
end

# ---------------- data and driver ------------------------------------------------------
function read_data(path)
    lines=readlines(path)
    th=Float64[]; om=Float64[]
    for l in lines[2:end]
        p=split(l,',')
        push!(th,parse(Float64,p[2]))
        push!(om,parse(Float64,p[3]))
    end
    @assert length(th)==N_SAMP
    th,om
end

function main(;verbose=false)
    here=dirname(@__DIR__)
    out=joinpath(here,"results"); mkpath(out)
    th_meas,om_meas=read_data(joinpath(out,"data_theta.csv"))
    meas=zeros(N_RES)
    for k in 1:N_SAMP
        meas[2*k-1]=th_meas[k]; meas[2*k]=om_meas[k]
    end

    # verification: analytic forward sensitivities vs central finite differences
    Gv=18.0; Bv=0.4
    _,Jm=residuals_and_jac(Gv,Bv,meas)
    h=1e-6; v1=0.0
    for (p,col) in ((1,1),(2,2))
        pp=[Gv,Bv]; pm=[Gv,Bv]
        pp[p]+=h; pm[p]-=h
        pred_p,_=rollout(pp[1],pp[2])
        pred_m,_=rollout(pm[1],pm[2])
        for i in 1:N_RES
            v1=max(v1,abs((pred_p[i]-pred_m[i])/(2h)-Jm[i,col]))
        end
    end
    @printf("V1_sensitivity_max=%.3e\n",v1)

    # anchor (i): closed-form small-angle linear fit on the same data
    G_lin,B_lin=linear_fit_anchor(th_meas)
    @printf("linear_fit_anchor: G_lin=%.12f B_lin=%.12f\n",G_lin,B_lin)

    # stage 1: the spec initial guess (10, 1) — DOCUMENTED ENGINE STALL: the
    # KKT-residual line search finds no descent step once the iterate crosses
    # into the violently nonlinear region (mE=0 restoration is a no-op).
    res1=solve_nlp(meas,Z0_GUESS;verbose=verbose)
    z1=res1.z
    @printf("stage1_from_(10,1): G=%.12f B=%.12f J=%.12f iters=%d ok=%s (documented stall)\n",
        z1[1],z1[2],res1.J_res,res1.info.iters,res1.info.ok)

    # stage 2 (REPORTED): same engine, same NLP, same exact Gauss-Newton Hessian,
    # restarted from the closed-form anchor.
    res=solve_nlp(meas,[G_lin,B_lin];verbose=verbose)
    z=res.z
    @printf("G_est=%.12f B_est=%.12f J_res=%.12f viol=%.2e iters=%d ok=%s z_sum=%.12f seconds=%.3f\n",
        z[1],z[2],res.J_res,res.iviol,res.info.iters,res.info.ok,res.info.z_sum,res.seconds)
    @printf("sigma_G=%.12e sigma_B=%.12e (G_true=%.2f B_true=%.2f)\n",
        res.sigma_G,res.sigma_B,G_TRUE,B_TRUE)

    # fit CSV: measured vs predicted at the kept sample times
    preds,_=rollout(z[1],z[2])
    open(joinpath(out,"fit_julia.csv"),"w") do f
        println(f,"time,theta_meas,theta_pred,dottheta_meas,dottheta_pred")
        for k in 1:N_SAMP
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e\n",(k-1)*0.1,
                    meas[2*k-1],preds[2*k-1],meas[2*k],preds[2*k])
        end
    end

    # bootstrap reference (serial, workers=1): checksum over the 32 replicates
    t0=time()
    gs,g_sum=bootstrap_batch(meas,[G_lin,B_lin])
    tb=time()-t0
    @printf("bootstrap_g_sum=%.12f replicates=%d seconds=%.3f (workers=1)\n",
        g_sum,N_BOOT,tb)

    open(joinpath(out,"summary_julia.json"),"w") do f
        println(f,"{")
        @printf(f,"\"V1\": %.3e,\n",v1)
        @printf(f,"\"linear_fit\": {\"G_lin\": %.12f, \"B_lin\": %.12f},\n",G_lin,B_lin)
        @printf(f,"\"stage1\": {\"G\": %.12f, \"B\": %.12f, \"J_res\": %.12f, \"iters\": %d, \"ok\": %s},\n",
            z1[1],z1[2],res1.J_res,res1.info.iters,res1.info.ok)
        @printf(f,"\"G_est\": %.12f, \"B_est\": %.12f, \"J_res\": %.12f,\n",z[1],z[2],res.J_res)
        @printf(f,"\"viol\": %.3e, \"iters\": %d, \"ok\": %s, \"z_sum\": %.12f,\n",
            res.iviol,res.info.iters,res.info.ok,res.info.z_sum)
        @printf(f,"\"sigma_G\": %.12e, \"sigma_B\": %.12e,\n",res.sigma_G,res.sigma_B)
        @printf(f,"\"bootstrap_g_sum\": %.12f,\n",g_sum)
        print(f,"\"bootstrap_G_est\": [")
        for i in 1:N_BOOT
            i>1 && print(f,", ")
            @printf(f,"%.12f",gs[i])
        end
        println(f,"]")
        println(f,"}")
    end
    (v1=v1,G_lin=G_lin,B_lin=B_lin,z1=z1,res1=res1,z=z,res=res,g_sum=g_sum,gs=gs)
end

# run standalone; julia/bench_bootstrap.jl defines __BOOTSTRAP_BENCH__ first
@isdefined(__BOOTSTRAP_BENCH__) || main(verbose="--verbose" in ARGS)
