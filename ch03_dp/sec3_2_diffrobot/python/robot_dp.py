"""Grid differential-drive robot: synchronous Bellman iteration and A*."""
import heapq
import json
import multiprocessing as mp
import math
import os
import platform
import statistics
import time
from pathlib import Path

W, H, HEADINGS = 20, 14, 4
START, GOAL = (1, 1, 0), (18, 12)
DIR = ((1, 0), (0, 1), (-1, 0), (0, -1))
INF = 1_000_000
N = W * H * HEADINGS

def idx(x, y, h):
    return (y * W + x) * HEADINGS + h

def decode(i):
    h = i % HEADINGS
    cell = i // HEADINGS
    return cell % W, cell // W, h

def blocked(x, y):
    return (x == 9 and y <= 10 and y != 7) or (x == 14 and y >= 3 and y != 10)

def transitions():
    result = []
    for s in range(N):
        x, y, h = decode(s)
        if blocked(x, y) or (x, y) == GOAL:
            result.append(())
            continue
        dx, dy = DIR[h]
        xx, yy = x + dx, y + dy
        fwd = idx(xx, yy, h) if 0 <= xx < W and 0 <= yy < H and not blocked(xx, yy) else -1
        result.append((fwd, idx(x, y, (h + 1) % 4), idx(x, y, (h - 1) % 4)))
    return result

NEXT = transitions()

def backup_chunk(args):
    first, last, old = args
    out = []
    for s in range(first, last):
        x, y, _ = decode(s)
        if blocked(x, y):
            out.append(INF)
        elif (x, y) == GOAL:
            out.append(0)
        else:
            out.append(min(INF, 1 + min(old[q] for q in NEXT[s] if q >= 0)))
    return out

def value_iteration(workers=1):
    old = [0 if decode(s)[:2] == GOAL else INF for s in range(N)]
    spans = [(N*k//workers, N*(k+1)//workers) for k in range(workers)]
    pool = mp.Pool(workers) if workers > 1 else None
    try:
        for sweep in range(1, N+1):
            tasks = [(a, b, old) for a, b in spans]
            chunks = pool.map(backup_chunk, tasks) if pool else [backup_chunk(tasks[0])]
            new = [v for chunk in chunks for v in chunk]
            if new == old:
                return new, sweep
            old = new
        raise RuntimeError('Bellman iteration did not converge')
    finally:
        if pool:
            pool.close()
            pool.join()

def policy_path(v):
    s, result = idx(*START), [START]
    while decode(s)[:2] != GOAL:
        choices = [q for q in NEXT[s] if q >= 0]
        q = min(choices, key=lambda z: v[z])
        if v[q] + 1 != v[s]:
            raise RuntimeError('unreachable state or invalid policy')
        s = q
        result.append(decode(s))
    return result

def astar():
    start = idx(*START)
    queue = [(abs(START[0]-GOAL[0])+abs(START[1]-GOAL[1]), 0, start)]
    dist = {start: 0}
    prev = {}
    expanded = 0
    while queue:
        _, g, s = heapq.heappop(queue)
        if g != dist[s]:
            continue
        expanded += 1
        x, y, _ = decode(s)
        if (x, y) == GOAL:
            path = [s]
            while s != start:
                s = prev[s]
                path.append(s)
            return [decode(z) for z in reversed(path)], expanded
        for q in NEXT[s]:
            if q < 0:
                continue
            g2 = g + 1
            if g2 < dist.get(q, INF):
                dist[q], prev[q] = g2, s
                xx, yy, _ = decode(q)
                heapq.heappush(queue, (g2+abs(xx-GOAL[0])+abs(yy-GOAL[1]), g2, q))
    raise RuntimeError('no path')

def verify_continuous(path):
    # Each primitive lasts one second: v=1 cell/s or |omega|=pi/2 rad/s.
    x, y, heading = float(START[0]), float(START[1]), 0.0
    for before, after in zip(path, path[1:]):
        turn = (after[2] - before[2]) % 4
        for _ in range(100):
            if turn == 0:
                x += math.cos(heading) / 100
                y += math.sin(heading) / 100
            else:
                heading += (1 if turn == 1 else -1) * math.pi / 200
        assert abs(x-after[0]) < 1e-9 and abs(y-after[1]) < 1e-9
        assert not blocked(after[0], after[1])
    return x, y, heading

def main():
    timings, results = {}, {}
    for workers in (1, 2, 4, 8):
        samples = []
        for repeat in range(3):
            t = time.perf_counter()
            v, sweeps = value_iteration(workers)
            samples.append(time.perf_counter() - t)
        timings[str(workers)] = statistics.median(samples)
        results[workers] = v
        assert v == results[1]
    path = policy_path(results[1])
    apath, expanded = astar()
    assert len(path) == len(apath) and len(path)-1 == results[1][idx(*START)]
    continuous_final = verify_continuous(path)
    data = {'grid':[W,H,HEADINGS], 'start':START, 'goal':GOAL, 'cost':len(path)-1,
            'sweeps':sweeps, 'finite_states':sum(z < INF for z in v),
            'value_checksum':sum(z for z in v if z < INF), 'astar_expanded':expanded,
            'values':results[1], 'path':path, 'continuous_final':continuous_final, 'seconds':timings,
            'speedup':{k:timings['1']/v for k,v in timings.items()},
            'environment':{'python':platform.python_version(),'platform':platform.platform(),
                           'processor':platform.processor(),'logical_cpus':os.cpu_count()}}
    out = Path(__file__).resolve().parents[1] / 'results'
    out.mkdir(exist_ok=True)
    (out/'robot_python.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(json.dumps(data,indent=2))

if __name__ == '__main__':
    main()
