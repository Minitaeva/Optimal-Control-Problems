# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker
# grid 1..24). Protocol otherwise identical to the host-1 benchmark.
# Parallel speedup benchmark for the 9-task (q,r) DARE family, Threads.@threads.
# Run eight times with JULIA_NUM_THREADS=W for W in 1,2,4,8,12,16,20,24. The W=1 run writes
# results/speedup_41_julia_h2.csv (header + baseline row); later runs append their row
# and recompute the speedup column against the stored workers=1 median.
const __CARTPOLE_BENCH__=true
include(joinpath(@__DIR__,"cartpole_lqr.jl"))

function bench_family(tasks)
    Ks=Vector{Matrix{Float64}}(undef,length(tasks))
    @threads for i in eachindex(tasks)
        row=family_task(tasks[i]...)
        Ks[i]=row[3]
    end
    s=0.0
    for Kf in Ks, j in 1:4
        s+=Kf[1,j]
    end
    s
end
function run_bench()
    tasks=[(q,r,0.2) for q in QS for r in RS]
    ref=bench_family(tasks) # warm-up + reference checksum
    w=nthreads()
    samples=Float64[]
    sums=Float64[]
    for _ in 1:3
        t=@elapsed s=bench_family(tasks)
        push!(samples,t)
        push!(sums,s)
    end
    for s in sums
        if s!=ref
            @printf("ERROR K_family_sum mismatch: %.17g vs %.17g\n",s,ref)
            exit(1)
        end
    end
    sort!(samples)
    med=samples[2]
    @printf("K_family_sum=%.12f\n",ref)
    @printf("workers=%d median_seconds=%.6f samples=%.6f,%.6f,%.6f\n",w,med,samples[1],samples[2],samples[3])
    mkpath(OUTDIR)
    path=joinpath(OUTDIR,"speedup_41_julia_h2.csv")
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
        push!(lines,@sprintf("%d,%.6f,%.6f,%.6f,%.6f,%.6f",w,med,base/med,samples[1],samples[2],samples[3]))
        open(path,"w") do f
            for l in lines
                write(f,l*"\n")
            end
        end
    end
end
run_bench()
