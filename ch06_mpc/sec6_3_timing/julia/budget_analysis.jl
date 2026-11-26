# sec6_3 (SPEC ch6 3): budget statistics from the per-step solve-time records
# of sections 6.1/6.2 (the merge into the long step_times.csv is done by the
# Python script; this file recomputes the per-record statistics and writes its
# own summary, sharing the same conventions: solve-only timing, step 1 = cold
# first solve kept in the CSV and excluded from the statistics).
using Printf

function parse_name(fn)
    stem = fn[length("step_times_")+1:end-4]
    if startswith(stem, "cstr_")
        plat = split(stem, "_")[end]
        prob = occursin("_2_", stem) ? "cstr_nmpc2" : "cstr_nmpc"
        return prob, plat, prob == "cstr_nmpc" ? 10 : 3, 0.1
    end
partsall = split(stem, "_")
    plat = partsall[end]
    base = join(partsall[1:end-1], "_")
    if base == "cartpole"
        return "cartpole_qp_N20_Ts0.01", plat, 20, 0.01
    elseif base == "cartpole_constr"
        return "cartpole_qp_constr", plat, 20, 0.01
    end
    parts = split(base, "_")
    n = parse(Int, parts[2]); ts = parse(Float64, parts[3])
    prob = "cartpole_qp_N$(n)_Ts$(ts)" * (parts[4] == "noterm" ? "_noterm" : "")
    return prob, plat, n, ts
end

function stats(tail)
    n = length(tail)
    s = sort(tail)
    med = n % 2 == 1 ? s[(n + 1) ÷ 2] : 0.5 * (s[n ÷ 2] + s[n ÷ 2 + 1])
    p95 = s[min(n, max(1, Int(ceil(0.95 * n))))]
    med, sum(tail) / n, p95, s[end]
end

function main()
    root = joinpath(dirname(@__DIR__), "..")
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    summary = Dict{String,Any}()
    for section in ("sec6_1_cstr", "sec6_2_cartpole")
        rdir = joinpath(root, section, "results")
        isdir(rdir) || continue
        for fn in sort(readdir(rdir))
            startswith(fn, "step_times_") && endswith(fn, ".csv") || continue
            prob, plat, horizon, ts = parse_name(fn)
            times = Float64[]; statuses = String[]
            for (i, line) in enumerate(eachline(joinpath(rdir, fn)))
                i == 1 && continue
                parts = split(line, ",")
                isempty(parts) && continue
                push!(times, parse(Float64, parts[2]))
                push!(statuses, parts[3])
            end
            isempty(times) && continue
            med, mean_, p95, mx = stats(times[2:end])
            viol = count(>(ts), times[2:end]) / (length(times) - 1)
            summary["$prob|$plat"] = (steps=length(times), median=med, mean=mean_,
                                      p95=p95, max=mx, step1=times[1], viol=viol)
        end
    end
    open(joinpath(outdir, "summary_timing_julia.json"), "w") do f
        println(f, "{")
        ks = sort(collect(keys(summary)))
        for (i, k) in enumerate(ks)
            s = summary[k]
            @printf(f, "  \"%s\": {\"steps\": %d, \"median_s\": %.6e, \"mean_s\": %.6e, \"p95_s\": %.6e, \"max_s\": %.6e, \"step1_cold_s\": %.6e, \"budget_violation_rate\": %.6f}%s\n",
                    k, s.steps, s.median, s.mean, s.p95, s.max, s.step1, s.viol, i < length(ks) ? "," : "")
        end
        println(f, "}")
    end
    for k in sort(collect(keys(summary)))
        s = summary[k]
        @printf("%s: median %.3e p95 %.3e max %.3e viol(Ts) %.3f\n", k, s.median, s.p95, s.max, s.viol)
    end
end
main()
