# Cart-pendulum swing-up by direct collocation, solved by the book's own
# primal-dual interior-point Newton engine (ch5). Line-for-line port of
# python/cartpole_swingup.py (same operation order; agreement at solver tolerance).
# Plant identical to ch4 sec4_1; fixed tf = 4 s, min-energy swing-up,
# minimum time estimated by feasibility bisection (trapezoid N=60).
using LinearAlgebra, Printf

const M=1.0; const MPOLE=0.1; const L=0.5; const G=9.81; const USAT=10.0
const X0=[0.0,0.0,pi,0.0]; const XF=[0.0,0.0,0.0,0.0]
TF=4.0
const TFBA=0.995; const MU0=0.1; const TOL=1e-8; const MAX_IT=800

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

# ---------------- transcriptions (fixed tf) ----------------
function build_trapezoid(N)
    nx1=N+1; n=4*nx1+N; mE=4*N+8; mI=2*N; dt=TF/N
    split=z->(reshape(z[1:4*nx1],4,nx1)', z[4*nx1:4*nx1+N-1])
    f_val=z->begin _,us=split(z); dt*dot(us,us) end
    f_grad=z->begin g=zeros(n); g[4*nx1:4*nx1+N-1].=2.0dt.*z[4*nx1:4*nx1+N-1]; g end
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
        for k in 1:N; J[k,off+k-1]=-1.0; J[N+k,off+k-1]=1.0; end; J end
    z0=begin
        xs,us=pumping_guess_states(N); z=zeros(n)
        z[1:4*nx1].=vec(xs'); z[4*nx1:4*nx1+N-1].=us; z
    end
    (n=n,mE=mE,mI=mI,f_val=f_val,f_grad=f_grad,gE=gE,gE_jac=gE_jac,
     gI=gI,gI_jac=gI_jac,z0=z0,N=N,kind="trapezoid")
end
function build_hs(N)
    nx1=N+1; n=4*(2N+1)+(2N+1); mE=8N+8; mI=2*(2N+1); dt=TF/N
    split=z->(reshape(z[1:4*nx1],4,nx1)', reshape(z[4*nx1:8*N+3],4,N)',
              z[8*N+4:8*N+4+2*N])
    f_val=z->begin _,_,us=split(z)
        q=0.0
        for k in 1:N
            q+=us[2k-1]^2+4.0*us[2k]^2+us[2k+1]^2
        end
        dt/6.0*q
    end
    f_grad=z->begin g=zeros(n); off=8*N+4
        for k in 1:N
            g[off+2k-1]+=dt/6.0*2.0*z[off+2k-1]
            g[off+2k]+=dt/6.0*8.0*z[off+2k]
            g[off+2k+1]+=dt/6.0*2.0*z[off+2k+1]
        end
        g
    end
    gE=z->begin
        xs,xm,us=split(z); out=zeros(mE)
        for k in 1:N
            fk=rhs(xs[k,:],us[2k-1]); fm=rhs(xm[k,:],us[2k]); fk1=rhs(xs[k+1,:],us[2k+1])
            out[4k-3:4k].=xm[k,:].-0.5.*(xs[k,:].+xs[k+1,:]).-dt/8.0.*(fk.-fk1)
            r2=4N+4k-3
            out[r2:r2+3].=xs[k+1,:].-xs[k,:].-dt/6.0.*(fk.+4.0.*fm.+fk1)
        end
        out[8N+1:8N+4].=xs[1,:].-X0
        out[8N+5:8N+8].=xs[N+1,:].-XF
        out
    end
    gE_jac=z->begin
        xs,xm,us=split(z); J=zeros(mE,n)
        im=4*nx1; iu=8*N+4
        for k in 1:N
            fk=rhs(xs[k,:],us[2k-1]); fk1=rhs(xs[k+1,:],us[2k+1]); fm=rhs(xm[k,:],us[2k])
            Jxk,Juk=rhs_jac(xs[k,:],us[2k-1])
            Jxk1,Juk1=rhs_jac(xs[k+1,:],us[2k+1])
            Jxm,Jum=rhs_jac(xm[k,:],us[2k])
            r=4k-3
            J[r:r+3,im+4k-3:im+4k].=Matrix{Float64}(I,4,4)
            J[r:r+3,4k-3:4k].=-0.5.*Matrix{Float64}(I,4,4).-dt/8.0.*Jxk
            J[r:r+3,4k+1:4k+4].=-0.5.*Matrix{Float64}(I,4,4).+dt/8.0.*Jxk1
            J[r:r+3,iu+2k-2].=-dt/8.0.*Juk
            J[r:r+3,iu+2k].=dt/8.0.*Juk1
            r2=4N+4k-3
            J[r2:r2+3,4k-3:4k].=-Matrix{Float64}(I,4,4).-dt/6.0.*Jxk
            J[r2:r2+3,4k+1:4k+4].=Matrix{Float64}(I,4,4).-dt/6.0.*Jxk1
            J[r2:r2+3,im+4k-3:im+4k].=-dt*4.0/6.0.*Jxm
            J[r2:r2+3,iu+2k-2].=-dt/6.0.*Juk
            J[r2:r2+3,iu+2k-1].=-dt*4.0/6.0.*Jum
            J[r2:r2+3,iu+2k].=-dt/6.0.*Juk1
        end
        J[8N+1:8N+4,1:4].=Matrix{Float64}(I,4,4)
        J[8N+5:8N+8,im-3:im].=Matrix{Float64}(I,4,4)
        J
    end
    gI=z->begin _,_,us=split(z); vcat(USAT.-us, us.+USAT) end
    gI_jac=z->begin J=zeros(mI,n); off=8*N+4
        for k in 1:(2N+1); J[k,off+k-1]=-1.0; J[2N+1+k,off+k-1]=1.0; end; J end
    z0=begin
        xs,us_k=pumping_guess_states(N); z=zeros(n)
        z[1:4*nx1].=vec(xs')
        for k in 1:N; z[4*nx1+4k-3:4*nx1+4k].=0.5.*(xs[k,:].+xs[k+1,:]); end
        ufull=zeros(2N+1)
        for k in 1:N; ufull[2k-1]=us_k[k]; ufull[2k]=us_k[k]; end
        ufull[2N+1]=us_k[N]
        z[8*N+4:8*N+4+2*N].=ufull; z
    end
    (n=n,mE=mE,mI=mI,f_val=f_val,f_grad=f_grad,gE=gE,gE_jac=gE_jac,
     gI=gI,gI_jac=gI_jac,z0=z0,N=N,kind="hs")
end
function build_shooting(nu_nodes=24,nsub=240)
    n=nu_nodes; mE=4; mI=2*nu_nodes
    ctrl(us)=begin
        t=(collect(1:nsub).-0.5).*TF/nsub
        kn=t./TF*(nu_nodes-1)
        k0=min.(max.(floor.(Int,kn),0),nu_nodes-2).+1
        w=kn.-(k0.-1)
        us[k0].*(1.0.-w).+us[k0.+1].*w
    end
    rollout(us)=begin
        x=copy(X0); uc=ctrl(us); h=TF/nsub
        for k in 1:nsub; x=rk4(x,uc[k],h); end
        x
    end
    f_val=z->begin uc=ctrl(z); TF/nsub*dot(uc,uc) end
    f_grad=z->begin g=zeros(n); h=1e-6
        for j in 1:n
            e=zeros(n); e[j]=h
            g[j]=(f_val(z.+e)-f_val(z.-e))/(2h)
        end
        g
    end
    gE=z->rollout(z).-XF
    gE_jac=z->begin J=zeros(mE,n); h=1e-6
        for j in 1:n
            e=zeros(n); e[j]=h
            J[:,j]=(rollout(z.+e).-rollout(z.-e))./(2h)
        end
        J
    end
    gI=z->vcat(USAT.-z, z.+USAT)
    gI_jac=z->begin J=zeros(mI,n)
        for k in 1:nu_nodes; J[k,k]=-1.0; J[nu_nodes+k,k]=1.0; end; J end
    z0=begin _,us=pumping_guess_states(24); copy(us) end
    (n=n,mE=mE,mI=mI,f_val=f_val,f_grad=f_grad,gE=gE,gE_jac=gE_jac,
     gI=gI,gI_jac=gI_jac,z0=z0,N=nu_nodes,kind="shooting")
end

# ---------------- driver ----------------
function solve_problem(P;verbose=false,max_iter=MAX_IT)
    t0=time()
    z,lam,nu,info=ipm_solve(P[:n],P[:mE],P[:mI],P[:f_val],P[:f_grad],P[:gE],P[:gE_jac],
                            P[:gI],P[:gI_jac],P[:z0];verbose=verbose)
    dt=time()-t0
    viol=P[:mE]>0 ? maximum(abs.(P[:gE](z))) : 0.0
    J=P[:f_val](z)
    @printf("%s: J=%.12f iters=%d ok=%s viol=%.2e z_sum=%.12f seconds=%.3f\n",
        P[:kind],J,info.iters,info.ok,viol,info.z_sum,dt)
    (z=z,lam=lam,nu=nu,info=info,J=J,viol=viol,seconds=dt,P=P)
end
function save_traj(res,path)
    P=res.P; z=res.z; dt=TF/P[:N]
    if P[:kind]=="trapezoid"
        N=P[:N]; nx1=N+1
        xs=reshape(z[1:4*nx1],4,nx1)'; us=z[4*nx1:4*nx1+N-1]
        open(path,"w") do f
            println(f,"time,x,dotx,phi,dotphi,u")
            for k in 1:N
                @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",(k-1)*dt,xs[k,:]...,us[k])
            end
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",TF,xs[N+1,:]...,us[N])
        end
    elseif P[:kind]=="hs"
        N=P[:N]; nx1=N+1
        xs=reshape(z[1:4*nx1],4,nx1)'; us=z[8*N+4:8*N+4+2*N]
        open(path,"w") do f
            println(f,"time,x,dotx,phi,dotphi,u")
            for k in 1:N
                @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",(k-1)*dt,xs[k,:]...,us[2k-1])
            end
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",TF,xs[N+1,:]...,us[2N+1])
        end
    else
        nsub=240; us=z
        t=(collect(1:nsub).-0.5).*TF/nsub
        kn=t./TF*(length(us)-1)
        k0=min.(max.(floor.(Int,kn),0),length(us)-2).+1; w=kn.-(k0.-1)
        uc=us[k0].*(1.0.-w).+us[k0.+1].*w
        x=copy(X0); h=TF/nsub
        open(path,"w") do f
            println(f,"time,x,dotx,phi,dotphi,u")
            @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",0.0,X0...,0.0)
            for k in 1:nsub
                x=rk4(x,uc[k],h)
                @printf(f,"%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n",k*h,x...,uc[k])
            end
        end
    end
end
function run()
    here=dirname(@__DIR__)
    out=joinpath(here,"results"); mkpath(out)
    xv=[0.3,-0.2,0.9,1.1]
    Jx_a,Ju_a=rhs_jac(xv,2.0)
    h=1e-6; Jx_n=zeros(4,4)
    for j in 1:4
        e=zeros(4); e[j]=h
        Jx_n[:,j]=(rhs(xv.+e,2.0).-rhs(xv.-e,2.0))./(2h)
    end
    Ju_n=(rhs(xv,2.0.+h).-rhs(xv,2.0.-h))./(2h)
    v1=max(maximum(abs.(Jx_a.-Jx_n)),maximum(abs.(Ju_a.-Ju_n)))
    @printf("V1_jacobian_max=%.3e\n",v1)
    summary=Dict{String,Any}()
    # own-engine instances at reduced sizes (hybrid protocol, SPEC 0);
    # production instances are solved by Ipopt (julia/solve_ipopt.jl)
    for (nm,bd) in [("trapezoid",()->build_trapezoid(20)),
                    ("hermite_simpson",()->build_hs(10)),
                    ("shooting",()->build_shooting(24,120))]
        r=solve_problem(bd())
        save_traj(r,joinpath(out,"traj_$(nm)_julia.csv"))
        summary[nm]=Dict("J"=>r.J,"iters"=>r.info.iters,"ok"=>r.info.ok,
                         "viol"=>r.viol,"z_sum"=>r.info.z_sum,"seconds"=>r.seconds)
    end
    # the minimum-time bisection at production size belongs to the Ipopt path
    # (julia/solve_ipopt.jl); the own-engine run reports the three reduced variants.
    open(joinpath(out,"summary_julia.json"),"w") do f
        println(f,"{")
        first=true
        for (nm,v) in sort(collect(summary))
            first || println(f,",")
            first=false
            if nm=="bisection"
                @printf(f,"\"%s\": {\"tf_star\": %.6f}",nm,v["tf_star"])
            else
                @printf(f,"\"%s\": {\"J\": %.12f, \"iters\": %d, \"ok\": %s, \"viol\": %.3e, \"z_sum\": %.12f, \"seconds\": %.3f}",
                    nm,v["J"],v["iters"],v["ok"],v["viol"],v["z_sum"],v["seconds"])
            end
        end
        println(f,"\n}")
    end
end
run()
