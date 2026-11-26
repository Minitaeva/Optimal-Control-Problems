# Measured double-buffered Bellman sweeps on periodic Cartesian grids (Julia port of scaling.py).
#
# Host-2 copy (Intel Core Ultra 9 275HX, 8 P-cores + 16 E-cores = 24 logical; worker grid 1..24).
# Protocol otherwise identical to the host-1 benchmark.
#
# Run as `julia -t W scaling_h2.jl`: one invocation measures ONE worker count (W = Threads.nthreads(),
# the driver loops W over 1, 2, 4, 8, 12, 16, 20, 24) and appends three rows (dimension 2, 3, 4) to
# ../results/scaling_julia_h2.csv next to this folder. Delete the CSV before a fresh run.
# Cross-worker array equality is verified by the driver through the checksum column: the
# sequential checksum is a deterministic function of the bit-identical final array.
#
# Bit-exactness with the Python/C# ports: initial value i/n by IEEE division of exact integers;
# per node best = old[i] + 0.01, then min with the (shifted-1) and (shifted+1) neighbours + 0.01;
# wrap shift delta*(1-grid) multiplied by the stride. The CSV checksum uses a sequential
# left-to-right sum, so its last bits may differ from the Python pairwise-sum column; the
# final arrays themselves are asserted bit-identical across the repetitions here.
#
# Timing uses time_ns() because time() has ~1 ms granularity on Windows. As in the Python
# benchmark, the measured interval covers the whole sweep loop. Not a cross-language benchmark.
const GRID = 24
const ITERATIONS = 20
const REPS = 3
const DIMS = (2, 3, 4)
const WORKER_GRID = (1, 2, 4, 8, 12, 16, 20, 24)
const CSV_NAME = "scaling_julia_h2.csv"

function sweep!(newv, oldv, grid, stride, lo, hi) # lo..hi inclusive, 1-based
    @inbounds for i0 in (lo - 1):(hi - 1) # 0-based linear index, as in the NumPy kernel
        coord = (i0 ÷ stride) % grid
        best = oldv[i0 + 1] + 0.01
        down = (coord - 1 < 0) ? (grid - 1) * stride : -stride  # delta=-1 wrapped: delta*(1-grid)
        best = min(best, oldv[i0 + down + 1] + 0.01)
        up = (coord + 1 >= grid) ? (1 - grid) * stride : stride # delta=+1 wrapped: delta*(1-grid)
        best = min(best, oldv[i0 + up + 1] + 0.01)
        newv[i0 + 1] = best
    end
end

function benchmark(dim, grid, workers, iterations)
    n = grid^dim
    oldv = [(i - 1) / n for i in 1:n] # (double)i/n, IEEE division of exact integers
    newv = Vector{Float64}(undef, n)
    chunks = [(n * i ÷ workers, n * (i + 1) ÷ workers) for i in 0:(workers - 1)]
    start = time_ns()
    for k in 0:(iterations - 1)
        stride = grid^(k % dim)
        Threads.@threads for c in eachindex(chunks)
            a, b = chunks[c]
            sweep!(newv, oldv, grid, stride, a + 1, b)
        end
        oldv, newv = newv, oldv
    end
    elapsed = (time_ns() - start) / 1e9
    return elapsed, oldv
end

function bitsame(a, b)
    length(a) == length(b) || return false
    @inbounds for i in eachindex(a)
        isequal(a[i], b[i]) || return false # bit-identical doubles (distinguishes -0.0/NaN)
    end
    return true
end

function seqsum(v) # sequential left-to-right sum; sum() would use pairwise summation
    s = 0.0
    @inbounds for x in v
        s += x
    end
    return s
end

function main()
    workers = Threads.nthreads()
    workers in WORKER_GRID || error("launch with -t W for W in $WORKER_GRID, got $workers")
    dest = abspath(joinpath(@__DIR__, "..", "results"))
    mkpath(dest)
    csv = joinpath(dest, CSV_NAME)
    rows = []
    for dim in DIMS
        runs = [benchmark(dim, GRID, workers, ITERATIONS) for _ in 1:REPS]
        elapsed = sort([run[1] for run in runs])[2] # median of three repetitions
        baseline = runs[1][2]
        all(run -> bitsame(run[2], baseline), runs) || error("repetition arrays differ at dim=$dim workers=$workers")
        push!(rows, (dim, GRID, GRID^dim, workers, elapsed, seqsum(baseline), 16 * GRID^dim))
    end
    need_header = !isfile(csv) || filesize(csv) == 0
    open(csv, "a") do io
        need_header && println(io, "dimension,nodes_per_axis,states,workers,median_seconds,checksum,two_array_bytes")
        for row in rows
            println(io, join(row, ","))
        end
    end
    println(csv)
    for row in rows
        println(row)
    end
end

main()
