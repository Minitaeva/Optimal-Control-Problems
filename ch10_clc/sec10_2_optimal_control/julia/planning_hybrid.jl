# Combined learning-and-control, step 2: minimum-time planning on the hybrid model.
# - Julia production path (Flux residual + own grid machinery).
#
# The hybrid one-step map of section 10.1 (nominal kinematics + learned residual)
# defines a MINIMUM-TIME planning problem on the chapter-3 lattice (20 x 14 cells,
# 4 headings, three commands). Transitions are computed from the cell-center
# representatives; landings inside blocked cells or outside the arena are
# forbidden. Value iteration (the chapter-3 Bellman sweep) yields V and the
# greedy policy. Two planners are compared: hybrid (transitions from f_nom + RNN)
# and nominal (f_nom only). Model plans follow the table path (snap-to-snap);
# verification on the twin truth plant runs the recorded program open-loop and
# the grid policy closed-loop, from START and from an ensemble of 32 random
# free starts (ch8 stream protocol).
#
# The trained residual is identical to section 10.1 (same data, seed, recipe);
# this section is self-contained so that any platform can run it alone.
using LinearAlgebra
using Printf
using Statistics

const W_, H_, HEADINGS = 20, 14, 4
const START = (1.5, 1.5, 0.0)
const GOAL_CELL = (18, 12)
const TAU = 0.5
const V_FWD, V_TURN = 2.0, 0.5
const OMEGA = pi
const CMDS = [(V_FWD, 0.0), (V_TURN, OMEGA), (V_TURN, -OMEGA)]
const N_DATA = 20000
const EPOCHS = 300
const SEED = 20260704
const N_STARTS = 32
const A_DRIFT = 1.0
const KAPPA = 0.10
const NSUB = 5
const INF = 1e6
const MAX_STEPS = 120
const N = W_ * H_ * HEADINGS

const HERE = dirname(@__FILE__)
const RES = joinpath(HERE, "..", "results")

wrap(t) = mod(t + pi, 2.0 * pi) - pi

blocked(x, y) = (x == 9 && y <= 10 && y != 7) || (x == 14 && y >= 3 && y != 10)

function blocked_vec(cx, cy)
    return ((cx .== 9) .& (cy .<= 10) .& (cy .!= 7)) .|
           ((cx .== 14) .& (cy .>= 3) .& (cy .!= 10))
end

gidx(x, y, h) = (y * W_ + x) * HEADINGS + h + 1   # 1-based linear index

# ---------------- deterministic SplitMix64 streams (ch5-ch8 conventions) --------
const GOLD = 0x9E3779B97F4A7C15
const M1C = 0xBF58476D1CE4E5B9
const M2C = 0x94D049BB133111EB

function seed_states(seed::Integer, n, start = 0)
    base = UInt64(seed) << UInt64(32)
    return base .+ UInt64.(start + 1:start + n)
end

function splitmix_uniforms(states::Vector{UInt64})
    s1 = states .+ GOLD
    z1 = (s1 .⊻ (s1 .>> 30)) .* M1C
    z1 = (z1 .⊻ (z1 .>> 27)) .* M2C
    z1 = z1 .⊻ (z1 .>> 31)
    u1 = Float64.(z1 .>> 11) ./ 2.0^53
    return s1, min.(u1, 1.0 - 1e-16)
end

function perm_rng(n, seed)
    _, u = splitmix_uniforms(seed_states(seed, n))
    return sortperm(u; alg = Base.Sort.MergeSort)
end

function drift(a1, a2, px, py)
    for i in eachindex(px)
        a1[i] = A_DRIFT * sin(2.0 * pi * px[i] / W_) * cos(2.0 * pi * py[i] / H_)
        a2[i] = -A_DRIFT * cos(2.0 * pi * px[i] / W_) * sin(2.0 * pi * py[i] / H_)
    end
    return a1, a2
end

function rhs!(out, S, v, w, truth)
    n = size(S, 1)
    a1 = truth ? zeros(n) : zeros(0)
    a2 = truth ? zeros(n) : zeros(0)
    truth && drift(a1, a2, S[:, 1], S[:, 2])
    kk = truth ? KAPPA : 0.0
    for i in 1:n
        out[i, 1] = v[i] * cos(S[i, 3]) + (truth ? a1[i] : 0.0)
        out[i, 2] = v[i] * sin(S[i, 3]) + (truth ? a2[i] : 0.0)
        out[i, 3] = w[i] * (1.0 + kk)
    end
    return out
end

function dyn_batch(S, v, w, truth; nsub = NSUB)
    single = ndims(S) == 1
    S2 = single ? reshape(S, 1, 3) : S
    n = size(S2, 1)
    vv = v isa AbstractVector ? v : fill(v, n)
    ww = w isa AbstractVector ? w : fill(w, n)
    h = TAU / nsub
    Sn = copy(S2)
    k1, k2, k3, k4 = zeros(n, 3), zeros(n, 3), zeros(n, 3), zeros(n, 3)
    for _ in 1:nsub
        rhs!(k1, Sn, vv, ww, truth)
        rhs!(k2, Sn .+ h .* k1 ./ 2, vv, ww, truth)
        rhs!(k3, Sn .+ h .* k2 ./ 2, vv, ww, truth)
        rhs!(k4, Sn .+ h .* k3, vv, ww, truth)
        Sn = Sn .+ h .* (k1 .+ 2 .* k2 .+ 2 .* k3 .+ k4) ./ 6
    end
    Sn[:, 3] = wrap.(Sn[:, 3])
    return single ? vec(Sn) : Sn
end

function collect_data(ntr, seed = SEED; start = 0)
    s = seed_states(seed, ntr, start)
    us = Vector{Vector{Float64}}()
    for _ in 1:5
        s, u = splitmix_uniforms(s)
        push!(us, u)
    end
    px = 0.5 .+ 19.0 .* us[1]
    py = 0.5 .+ 13.0 .* us[2]
    hh = -pi .+ 2.0 .* pi .* us[3]
    v = 0.5 .+ 1.5 .* us[4]
    w = -OMEGA .+ 2.0 .* OMEGA .* us[5]
    ok = .!blocked_vec(floor.(Int, px), floor.(Int, py))
    px, py, hh, v, w = px[ok], py[ok], hh[ok], v[ok], w[ok]
    S = [px py hh]
    Sn_t = dyn_batch(S, v, w, true)
    Sn_n = dyn_batch(S, v, w, false)
    keep = .!blocked_vec(floor.(Int, Sn_t[:, 1]), floor.(Int, Sn_t[:, 2]))
    S, Sn_t, Sn_n, v, w = S[keep, :], Sn_t[keep, :], Sn_n[keep, :], v[keep], w[keep]
    X = [S[:, 1] S[:, 2] sin.(S[:, 3]) cos.(S[:, 3]) v w]
    Y = [Sn_t[:, 1] .- Sn_n[:, 1] Sn_t[:, 2] .- Sn_n[:, 2] wrap.(Sn_t[:, 3] .- Sn_n[:, 3])]
    return X, Y
end

# ---------------- Flux residual (identical recipe to section 10.1) ----------------
using Flux

function init_flux_model(inp, out, seed)
    model = Chain(Dense(inp, 32, tanh), Dense(32, 32, tanh), Dense(32, out))
    npar = inp * 32 + 32 + 32 * 32 + 32 + 32 * out + out
    _, uu = splitmix_uniforms(seed_states(seed, npar))
    vals = 2.0 .* uu .- 1.0
    idx = 1
    for layer in (model[1], model[2], model[3])
        din = size(layer.weight, 2); dout = size(layer.weight, 1)
        for p in 0:(dout - 1), q in 0:(din - 1)
            layer.weight[p + 1, q + 1] = Float32(vals[idx + p * din + q] * sqrt(1.0 / din))
        end
        idx += din * dout
        fill!(layer.bias, 0.0f0)
        idx += dout
    end
    return model
end

function flux_regress_train(X, Y, epochs, seed; lr = 1e-3)
    model = init_flux_model(size(X, 2), size(Y, 2), seed)
    opt = Flux.setup(Adam(Float32(lr)), model)
    Xt = Float32.(X)
    Yt = Float32.(Y)
    n = size(X, 1)
    for ep in 0:(epochs - 1)
        pp = perm_rng(n, seed * 1000 + ep)
        i0 = 1
        while i0 <= n
            mb = pp[i0:min(i0 + 512 - 1, n)]
            Flux.train!(model, [(Xt[mb, :]', Yt[mb, :]')], opt) do m, x, yb
                mean((m(x) .- yb) .^ 2)
            end
            i0 += 512
        end
    end
    return model
end

# ---------------- grid machinery ----------------
function snap_state(s)
    cx = floor(Int, s[1]); cy = floor(Int, s[2])
    ch = mod(round(Int, wrap(s[3]) / (pi / 2)), 4)
    return cx, cy, ch
end

function build_table(predict)
    tab = fill(Int64(-1), N, 3)
    for cy in 0:(H_ - 1), cx in 0:(W_ - 1)
        if (cx, cy) == GOAL_CELL || blocked(cx, cy)
            continue
        end
        for ch in 0:3
            I = gidx(cx, cy, ch)
            for (ci, (v, w)) in enumerate(CMDS)
                s = [cx + 0.5, cy + 0.5, ch * pi / 2]
                Z = reshape([s[1], s[2], sin(s[3]), cos(s[3]), v, w], 1, 6)
                sn = dyn_batch(s, v, w, false) .+ vec(predict(Z))
                ncx, ncy, nch = snap_state(sn)
                if 0 <= ncx < W_ && 0 <= ncy < H_ && !blocked(ncx, ncy)
                    tab[I, ci] = gidx(ncx, ncy, nch)
                end
            end
        end
    end
    return tab
end

function value_iteration(tab)
    V = fill(INF, N)
    for ch in 0:3
        V[gidx(GOAL_CELL[1], GOAL_CELL[2], ch)] = 0.0
    end
    for sweep in 1:N
        Vn = copy(V)
        for I in 1:N
            cell = (I - 1) ÷ HEADINGS
            cx = cell % W_; cy = cell ÷ W_
            if (cx, cy) == GOAL_CELL || blocked(cx, cy)
                continue
            end
            best = INF
            for ci in 1:3
                q = tab[I, ci]
                q >= 0 && V[q] < best && (best = V[q])
            end
            Vn[I] = min(INF, 1 + best)
        end
        if Vn == V
            return V, sweep
        end
        V = Vn
    end
    error("Bellman iteration did not converge")
end

function policy_cmd(V, tab)
    pol = fill(Int64(-1), N)
    for I in 1:N
        V[I] >= INF && continue
        best = INF; bi = -1
        for ci in 1:3
            q = tab[I, ci]
            if q >= 0 && V[q] < best
                best = V[q]; bi = ci
            end
        end
        pol[I] = bi
    end
    return pol
end

function plan_commands(pol, tab, x0 = START)
    """Follow the table path from x0; return the open-loop command program."""
    cx = floor(Int, x0[1]); cy = floor(Int, x0[2])
    ch = mod(round(Int, wrap(x0[3]) / (pi / 2)), 4)
    cmds = Int[]
    for _ in 1:MAX_STEPS
        if (cx, cy) == GOAL_CELL
            return cmds, true
        end
        ci = -1
        if 0 <= cx < W_ && 0 <= cy < H_ && !blocked(cx, cy)
            ci = pol[gidx(cx, cy, ch)]
        end
        ci < 0 && return cmds, false
        push!(cmds, ci)
        q = tab[gidx(cx, cy, ch), ci]
        cell = (q - 1) ÷ HEADINGS
        cx, cy, ch = cell % W_, cell ÷ W_, (q - 1) % HEADINGS
    end
    return cmds, false
end

function execute_open_loop(cmds, x0 = START)
    s = Float64[x0[1], x0[2], x0[3]]
    for (k, ci) in enumerate(cmds)
        v, w = CMDS[ci]
        s = dyn_batch(s, v, w, true)
        cx, cy = floor(Int, s[1]), floor(Int, s[2])
        if !(0 <= cx < W_ && 0 <= cy < H_) || blocked(cx, cy)
            return s, false, k
        end
    end
    cx, cy, _ = snap_state(s)
    return s, (cx, cy) == GOAL_CELL, length(cmds)
end

function execute_closed(pol, x0 = START, record = nothing)
    s = Float64[x0[1], x0[2], x0[3]]
    record === nothing || push!(record, copy(s))
    for k in 0:(MAX_STEPS - 1)
        cx, cy, chh = snap_state(s)
        if (cx, cy) == GOAL_CELL
            return s, true, k
        end
        if !(0 <= cx < W_ && 0 <= cy < H_) || blocked(cx, cy)
            return s, false, k
        end
        ci = pol[gidx(cx, cy, chh)]
        if ci < 0
            return s, false, k
        end
        v, w = CMDS[ci]
        s = dyn_batch(s, v, w, true)
        record === nothing || push!(record, copy(s))
    end
    cx, cy, _ = snap_state(s)
    return s, (cx, cy) == GOAL_CELL, MAX_STEPS
end

function save_path(fname, rows)
    open(joinpath(RES, fname), "w") do f
        println(f, "px,py,h")
        for r in rows
            @printf(f, "%.18e,%.18e,%.18e\n", r[1], r[2], r[3])
        end
    end
end

function main()
    mkpath(RES)
    t0 = time()

    X, Y = collect_data(N_DATA)
    cut = Int(floor(0.9 * size(X, 1)))
    sur = flux_regress_train(X[1:cut, :], Y[1:cut, :], EPOCHS, SEED)
    predict_h(Z) = permutedims(Float64.(sur(Float32.(Z)')))
    predict_z(Z) = zeros(size(Z, 1), 3)

    tab_h = build_table(predict_h)
    tab_n = build_table(predict_z)
    tab_diff = count(tab_h .!= tab_n)

    Vh, sw_h = value_iteration(tab_h)
    Vn, sw_n = value_iteration(tab_n)
    pol_h = policy_cmd(Vh, tab_h)
    pol_n = policy_cmd(Vn, tab_n)

    open(joinpath(RES, "values_julia.csv"), "w") do f
        println(f, "state,V_hybrid,V_nominal")
        for i in 1:N
            @printf(f, "%d,%.1f,%.1f\n", i - 1, Vh[i], Vn[i])
        end
    end

    b = wge = e = 0
    for I in 1:N
        if Vh[I] < INF && Vn[I] < INF
            if Vh[I] < Vn[I]; b += 1
            elseif Vh[I] > Vn[I]; wge += 1
            else; e += 1
            end
        end
    end

    cmds_h, okm_h = plan_commands(pol_h, tab_h)
    cmds_n, okm_n = plan_commands(pol_n, tab_n)
    _s, okh, kh = execute_open_loop(cmds_h)
    _s, okn, kn = execute_open_loop(cmds_n)
    path_h_cl = []; s_hc, okhc, khc = execute_closed(pol_h, START, path_h_cl)
    path_n_cl = []; s_nc, oknc, knc = execute_closed(pol_n, START, path_n_cl)
    model_path = [[1.5, 1.5, 0.0]]
    cx, cy, ch = 1, 1, 0
    for ci in cmds_h
        q = tab_h[gidx(cx, cy, ch), ci]
        cell = (q - 1) ÷ HEADINGS
        cx, cy, ch = cell % W_, cell ÷ W_, (q - 1) % HEADINGS
        push!(model_path, [cx + 0.5, cy + 0.5, ch * pi / 2])
    end
    save_path("path_hybrid_closed_julia.csv", path_h_cl)
    save_path("path_nominal_closed_julia.csv", path_n_cl)
    save_path("path_hybrid_model_julia.csv", model_path)

    # ---- ensemble of random free starts (three sequential streams, ch8 protocol) ----
    st = seed_states(SEED + 4, 3 * N_STARTS)
    st, ua = splitmix_uniforms(st)
    st, ub = splitmix_uniforms(st)
    st, uc = splitmix_uniforms(st)
    ol_h = ol_n = cl_h = cl_n = 0
    steps_h = steps_n = 0
    dgoal_h = dgoal_n = 0.0
    nused = 0
    ens_rows = Vector{Tuple}()
    for i in 1:N_STARTS
        s0 = (0.5 + 19.0 * ua[i], 0.5 + 13.0 * ub[i], -pi + 2.0 * pi * uc[i])
        cx0, cy0 = floor(Int, s0[1]), floor(Int, s0[2])
        if blocked(cx0, cy0) || (cx0, cy0) == GOAL_CELL
            continue
        end
        nused += 1
        cn_, okm1 = plan_commands(pol_n, tab_n, s0)
        ch_, okm2 = plan_commands(pol_h, tab_h, s0)
        _p, o1, _k1 = execute_open_loop(cn_, s0)
        _p, o2, _k2 = execute_open_loop(ch_, s0)
        s3, o3, k3 = execute_closed(pol_n, s0)
        s4, o4, k4 = execute_closed(pol_h, s0)
        d3 = hypot(s3[1] - (GOAL_CELL[1] + 0.5), s3[2] - (GOAL_CELL[2] + 0.5))
        d4 = hypot(s4[1] - (GOAL_CELL[1] + 0.5), s4[2] - (GOAL_CELL[2] + 0.5))
        ol_n += o1; ol_h += o2; cl_n += o3; cl_h += o4
        steps_n += o3 ? k3 : 0
        steps_h += o4 ? k4 : 0
        dgoal_n += d3; dgoal_h += d4
        push!(ens_rows, (s0[1], s0[2], s0[3], length(cn_), okm1, length(ch_), okm2,
                         o1, o2, o3, k3, o4, k4))
    end
    open(joinpath(RES, "ensemble_julia.csv"), "w") do f
        println(f, "start,px,py,h,len_nom,okm_nom,len_hyb,okm_hyb,",
                "ol_ok_nom,ol_ok_hyb,cl_ok_nom,cl_steps_nom,cl_ok_hyb,cl_steps_hyb")
        for (r, i) in zip(ens_rows, 1:length(ens_rows))
            @printf(f, "%d,%.18e,%.18e,%.18e,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n",
                    i - 1, r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9],
                    r[10], r[11], r[12], r[13])
        end
    end

    elapsed = time() - t0
    zsum = Float64(sum(Vh[Vh .< INF]) + sum(Vn[Vn .< INF]))
    env_str = "Windows-10-$(Sys.windows_version())-SP0"
    open(joinpath(RES, "summary_julia.json"), "w") do f
        println(f, "{")
        @printf(f, "  \"A_drift\": %.4f,\n", A_DRIFT)
        @printf(f, "  \"kappa\": %.4f,\n", KAPPA)
        println(f, "  \"tab_diff\": $tab_diff,")
        println(f, "  \"tab_total\": $(N * 3),")
        println(f, "  \"sweeps_hybrid\": $sw_h,")
        println(f, "  \"sweeps_nominal\": $sw_n,")
        @printf(f, "  \"V_start_hybrid\": %.1f,\n", Vh[gidx(1, 1, 0)])
        @printf(f, "  \"V_start_nominal\": %.1f,\n", Vn[gidx(1, 1, 0)])
        println(f, "  \"V_better_hybrid\": $b,")
        println(f, "  \"V_better_nominal\": $wge,")
        println(f, "  \"V_equal\": $e,")
        println(f, "  \"len_plan_hybrid\": $(length(cmds_h)),")
        println(f, "  \"len_plan_nominal\": $(length(cmds_n)),")
        println(f, "  \"ol_ok_hybrid\": $okh,")
        println(f, "  \"ol_ok_nominal\": $okn,")
        println(f, "  \"cl_ok_hybrid\": $okhc,")
        println(f, "  \"cl_steps_hybrid\": $khc,")
        println(f, "  \"cl_ok_nominal\": $oknc,")
        println(f, "  \"cl_steps_nominal\": $knc,")
        println(f, "  \"ens_open_hybrid\": $ol_h,")
        println(f, "  \"ens_open_nominal\": $ol_n,")
        println(f, "  \"ens_closed_hybrid\": $cl_h,")
        println(f, "  \"ens_closed_nominal\": $cl_n,")
        println(f, "  \"ens_steps_hybrid\": $steps_h,")
        println(f, "  \"ens_steps_nominal\": $steps_n,")
        @printf(f, "  \"ens_dgoal_hybrid\": %.12f,\n", dgoal_h / max(1, nused))
        @printf(f, "  \"ens_dgoal_nominal\": %.12f,\n", dgoal_n / max(1, nused))
        @printf(f, "  \"zsum_values\": %.12f,\n", zsum)
        @printf(f, "  \"elapsed_seconds\": %.3f,\n", elapsed)
        println(f, "  \"platform\": \"julia\",")
        println(f, "  \"environment\": {\"julia\": \"$(string(VERSION))\", " *
                "\"flux\": \"$(string(pkgversion(Flux)))\", \"platform\": \"$env_str\"}")
        println(f, "}")
    end
    println("tab_diff $tab_diff/$(N * 3); V(START) hybrid ", @sprintf("%.0f", Vh[gidx(1, 1, 0)]),
            " vs nominal ", @sprintf("%.0f", Vn[gidx(1, 1, 0)]),
            "; V-field $b/<$wge/=$e")
    println("START closed-loop on truth: hybrid ok=$okhc ($(khc) steps), nominal ok=$oknc ($(knc) steps)")
    println("ensemble $nused: open-loop $ol_h vs $ol_n; closed-loop $cl_h vs $cl_n; steps $steps_h vs $steps_n")
    println("elapsed ", @sprintf("%.1f", elapsed), " s")
    return
end

main()
