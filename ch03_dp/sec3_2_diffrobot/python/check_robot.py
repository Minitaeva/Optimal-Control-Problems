"""Check the complete Bellman solution against graph and geometry invariants."""
from robot_dp import *

v, sweeps = value_iteration(1)
assert sweeps == 37
assert idx(*START) < N
assert NEXT[idx(0, 0, 2)][0] == -1
assert NEXT[idx(8, 1, 0)][0] == -1
for s in range(N):
    x, y, h = decode(s)
    if blocked(x, y):
        assert v[s] == INF and not NEXT[s]
    elif (x, y) == GOAL:
        assert v[s] == 0
    elif v[s] < INF:
        assert v[s] == 1 + min(v[q] for q in NEXT[s] if q >= 0)
path = policy_path(v)
apath, _ = astar()
assert len(path) == len(apath) == 34
assert all(not blocked(x,y) for x,y,h in path)
assert all(idx(*b) in NEXT[idx(*a)] for a,b in zip(path,path[1:]))
verify_continuous(path)
print('Graph boundary, obstacles, Bellman residual, A*, and fine-step rollout: OK')
