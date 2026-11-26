# Parallel speedup benchmark for the 32 bootstrap replicates (sec5_4), Threads.@spawn.
# Run once per worker count with JULIA_NUM_THREADS=W for W in 1,2,4,8,12,16,20,24.
# The W=1 run writes results/speedup_54_julia_h2.csv (header + baseline row); later
# runs append their row and recompute the speedup column against the stored
# workers=1 median.
# Parallel unit = the 32 NLP re-estimations; checksum = sum of G_est over the
# replicates, asserted identical across worker counts (and per replicate).
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical;
# worker grid 1..24). Protocol otherwise identical to the host-1 benchmark.
const __BOOTSTRAP_BENCH__=true
include(joinpath(@__DIR__,"identification.jl"))

function bootstrap_parallel(meas,z_start)
    Gs=Vector{Float64}(undef,N_BOOT)
    tasks=Vector{Task}(undef,N_BOOT)
    for i in 1:N_BOOT
        tasks[i]=Threads.@spawn solve_replicate($i,meas,z_start)
    end
    for i in 1:N_BOOT
        Gs[i]=fetch(tasks[i])
    end
    Gs,sum(Gs)
end

function run_bench()
    out=joinpath(dirname(@__DIR__),"results"); mkpath(out)
    th_meas,om_meas=read_data(joinpath(out,"data_theta.csv"))
    meas=zeros(N_RES)
    for k in 1:N_SAMP
        meas[2*k-1]=th_meas[k]; meas[2*k]=om_meas[k]
    end
    G_lin,B_lin=linear_fit_anchor(th_meas)   # full-data anchor warm start
    gs_ref,g_sum_ref=bootstrap_batch(meas,[G_lin,B_lin]) # serial warm-up + reference
    w=Threads.nthreads()
    samples=Float64[]; sums=Float64[]; gs_last=nothing
    for _ in 1:3
        t=@elapsed (gs,s)=bootstrap_parallel(meas,[G_lin,B_lin])
        push!(samples,t); push!(sums,s)
        gs_last=gs
    end
    for s in sums
        if s!=g_sum_ref
            @printf("ERROR bootstrap checksum mismatch: %.17g vs %.17g\n",s,g_sum_ref)
            exit(1)
        end
    end
    for i in 1:N_BOOT
        if gs_last[i]!=gs_ref[i]
            @printf("ERROR replicate %d G_est mismatch: %.17g vs %.17g\n",i,gs_last[i],gs_ref[i])
            exit(1)
        end
    end
    sort!(samples)
    med=samples[2]
    @printf("bootstrap_g_sum=%.12f\n",g_sum_ref)
    @printf("workers=%d median_seconds=%.6f samples=%.6f,%.6f,%.6f\n",
        w,med,samples[1],samples[2],samples[3])
    path=joinpath(out,"speedup_54_julia_h2.csv")
    if w==1 || !isfile(path)
        open(path,"w") do f
            write(f,"workers,median_seconds,speedup,sample1,sample2,sample3\n")
            @printf(f,"1,%.6f,%.6f,%.6f,%.6f,%.6f\n",med,1.0,samples[1],samples[2],samples[3])
        end
    else
        lines=readlines(path)
        base=0.0
        for l in lines[2:end]
            p=split(l,",")
            if length(p)>=2 && p[1]=="1"
                base=parse(Float64,p[2])
            end
        end
        if base<=0.0
            @printf("ERROR: no workers=1 baseline in %s; run JULIA_NUM_THREADS=1 first\n",path)
            exit(1)
        end
        push!(lines,@sprintf("%d,%.6f,%.6f,%.6f,%.6f,%.6f",w,med,base/med,
                             samples[1],samples[2],samples[3]))
        open(path,"w") do f
            for l in lines
                write(f,l*"\n")
            end
        end
    end
end
run_bench()
