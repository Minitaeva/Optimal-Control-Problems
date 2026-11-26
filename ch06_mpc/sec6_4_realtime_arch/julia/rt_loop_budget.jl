# sec6_4 (SPEC ch6 4): the real-time BUDGET experiment without the threading
# demo -- the cart-pole MPC baseline loop (sec6_2) run cycle-by-cycle with the
# measured per-cycle wall time (solve + plant step) compared against the
# control period Ts. The threading architecture itself is the C# demo.
using Printf

include(joinpath(dirname(@__DIR__), "..", "sec6_2_cartpole", "julia", "cartpole_mpc.jl"))

function main()
    outdir = joinpath(dirname(@__DIR__), "results"); mkpath(outdir)
    N, ts = 20, 0.01
    T_END = 5.0
    nstep = Int(round(T_END / ts))
    A, B = linear_ab()
    Ad, Bd, Qd, Rd = discretize(A, B, ts)
    P, Klqr = dare(Ad, Bd, Qd, Rd)
    H, T, Sfree, Qbar, Rbar = build_condensed(Ad, Bd, Qd, Rd, P, N)
    C = vcat(Matrix{Float64}(I, N, N), -Matrix{Float64}(I, N, N))
    d = fill(USAT, 2 * N)
    x = [0.0, 0.0, 0.2, 0.0]
    cyc = zeros(nstep)
    overruns = 0
    for k in 1:nstep
        t0 = time_ns()
        gvec = T' * Qbar * (Sfree * x)
        u, nact, ok = gi_qp(H, gvec, C, d)
        u1 = clamp(u[1], -USAT, USAT)
        x = rk4(x, u1, ts)
        cyc[k] = (time_ns() - t0) / 1e9
        overruns += cyc[k] > ts ? 1 : 0
    end
    tail = sort(cyc[2:end])
    n = length(tail)
    med = n % 2 == 1 ? tail[(n + 1) ÷ 2] : 0.5 * (tail[n ÷ 2] + tail[n ÷ 2 + 1])
    open(joinpath(outdir, "budget_overrun_julia.csv"), "w") do f
        println(f, "step,cycle_time_s,overrun")
        for k in 1:nstep
            @printf(f, "%d,%.9e,%s\n", k, cyc[k], cyc[k] > ts ? "yes" : "no")
        end
    end
    open(joinpath(outdir, "rt_budget_julia.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"cycles\": %d, \"Ts\": %g,\n", nstep, ts)
        @printf(f, "  \"median_cycle_s\": %.6e, \"p95_cycle_s\": %.6e, \"max_cycle_s\": %.6e,\n",
                med, tail[max(1, Int(ceil(0.95n)))], tail[end])
        @printf(f, "  \"overruns\": %d, \"overrun_rate\": %.4f\n", overruns, overruns / nstep)
        println(f, "}")
    end
    @printf("rt budget: median %.3e p95 %.3e max %.3e overruns %d/%d\n",
            med, tail[max(1, Int(ceil(0.95n)))], tail[end], overruns, nstep)
end
main()
