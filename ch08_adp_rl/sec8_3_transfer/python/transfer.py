"""Continuous differential-drive robot in the chapter-3 arena: surrogate dynamics,
behavior cloning (and its honest failure), and model-based control on the surrogate.

Kinematics: px' = v cos h, py' = v sin h, h' = omega; zero-order-held commands
(v, omega) over tau = 0.5 s, integrated by RK4 (5 substeps). The arena, obstacles,
start and goal are those of chapter 3; collision = entering a blocked cell.
Layers: (i) an MLP surrogate of the transition function fitted on random rollouts;
(ii) behavior cloning of a value-based teacher with DAgger rounds (the honest
distribution-shift lesson); (iii) model-based planning -- argmin over the three
commands of the chapter-3 grid value at the surrogate-predicted next cell.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = Path(__file__).parents[3]

W, H, HEADINGS = 20, 14, 4
START = (1.5, 1.5, 0.0)
GOAL_CELL = (18, 12)
TAU = 0.5
V_FWD, V_TURN = 2.0, 0.5
OMEGA = np.pi
CMDS = ((V_FWD, 0.0), (V_TURN, OMEGA), (V_TURN, -OMEGA))
N_DATA = 20000
N_DATA_PAR = 2000000
N_CLONE = 20000
EPOCHS = 300
DAGGER_ROUNDS = 3
SEED = 20260704


def blocked(x, y):
    return (x == 9 and y <= 10 and y != 7) or (x == 14 and y >= 3 and y != 10)


def blocked_vec(cx, cy):
    return ((cx == 9) & (cy <= 10) & (cy != 7)) | ((cx == 14) & (cy >= 3) & (cy != 10))


def reached_goal(px, py):
    return (int(np.floor(px)), int(np.floor(py))) == GOAL_CELL


def collision(px, py):
    x, y = int(np.floor(px)), int(np.floor(py))
    return not (0 <= x < W and 0 <= y < H) or blocked(x, y)


def dyn_batch(S, v, w, nsub=5):
    v = np.broadcast_to(np.asarray(v, float), (len(S),))
    w = np.broadcast_to(np.asarray(w, float), (len(S),))
    h = TAU / nsub
    def f(S):
        return np.stack([v * np.cos(S[:, 2]), v * np.sin(S[:, 2]), w], axis=1)
    Sn = S.copy()
    for _ in range(nsub):
        a = f(Sn); b = f(Sn + h * a / 2); c = f(Sn + h * b / 2); d = f(Sn + h * c)
        Sn = Sn + h * (a + 2 * b + 2 * c + d) / 6
    Sn[:, 2] = (Sn[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
    return Sn


def wrap(t):
    return (t + np.pi) % (2.0 * np.pi) - np.pi


_M64 = np.uint64((1 << 64) - 1)
_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1C = np.uint64(0xBF58476D1CE4E5B9)
_M2C = np.uint64(0x94D049BB133111EB)


def seed_states(seed, n):
    base = np.uint64((seed * 2**32) % (1 << 64))
    return base + np.arange(np.uint64(1), np.uint64(n + 1), dtype=np.uint64)


def splitmix_uniforms(states):
    s1 = (states + _GOLD) & _M64
    z1 = s1
    z1 = (z1 ^ (z1 >> np.uint64(30))) * _M1C & _M64
    z1 = (z1 ^ (z1 >> np.uint64(27))) * _M2C & _M64
    z1 = z1 ^ (z1 >> np.uint64(31))
    u1 = (z1 >> np.uint64(11)).astype(np.float64) / 2.0**53
    return s1, np.minimum(u1, 1.0 - 1e-16)


def perm_rng(n, seed):
    _, u = splitmix_uniforms(seed_states(seed, n))
    return np.argsort(u, kind="stable")


def collect_data(ntr=N_DATA, seed=SEED, start=0):
    """Random rollouts -> (px, py, sin h, cos h, v, w) -> (dpx, dpy, dh).
    Streams are per GLOBAL index (start + i), so any chunking yields identical data."""
    base = np.uint64((seed * 2**32) % (1 << 64))
    s = base + np.arange(np.uint64(start + 1), np.uint64(start + ntr + 1), dtype=np.uint64)
    s, u1 = splitmix_uniforms(s)
    s, u2 = splitmix_uniforms(s)
    s, u3 = splitmix_uniforms(s)
    s, u4 = splitmix_uniforms(s)
    s, u5 = splitmix_uniforms(s)
    px = 0.5 + 19.0 * u1
    py = 0.5 + 13.0 * u2
    h = -np.pi + 2.0 * np.pi * u3
    v = 0.5 + 1.5 * u4
    w = -OMEGA + 2.0 * OMEGA * u5
    cx, cy = np.floor(px).astype(int), np.floor(py).astype(int)
    ok = ~blocked_vec(cx, cy)
    px, py, h, v, w = px[ok], py[ok], h[ok], v[ok], w[ok]
    S = np.stack([px, py, h], axis=1)
    Sn = dyn_batch(S, v, w)
    cxn, cyn = np.floor(Sn[:, 0]).astype(int), np.floor(Sn[:, 1]).astype(int)
    keep = ~blocked_vec(cxn, cyn)
    S, Sn, v, w = S[keep], Sn[keep], v[keep], w[keep]
    X = np.stack([S[:, 0], S[:, 1], np.sin(S[:, 2]), np.cos(S[:, 2]), v, w], axis=1)
    Y = np.stack([Sn[:, 0] - S[:, 0], Sn[:, 1] - S[:, 1], wrap(Sn[:, 2] - S[:, 2])], axis=1)
    return X, Y


# ---------------- the chapter-3 value and the honest teacher ----------------
def load_grid_value():
    data = json.load(open(ROOT / 'ch03_dp' / 'sec3_2_diffrobot' / 'results' /
                          'robot_python.json'))
    return np.array(data['values'], dtype=float)


VGRID = None


def teacher(px, py, h):
    """One-step lookahead on the CONTINUOUS plant, scored by the ch3 grid value."""
    best, bi = 1e18, 0
    for i, (v, w) in enumerate(CMDS):
        xn = dyn_batch(np.array([[px, py, h]]), v, w)[0]
        cx, cy = int(np.floor(xn[0])), int(np.floor(xn[1]))
        if blocked(cx, cy) or not (0 <= cx < W and 0 <= cy < H):
            continue
        ch = int(round(wrap(xn[2]) / (np.pi / 2))) % 4
        val = VGRID[(cy * W + cx) * HEADINGS + ch]
        if val < best:
            best, bi = val, i
    return CMDS[bi]


def free_states(n, seed):
    s = seed_states(seed, n)
    s, u1 = splitmix_uniforms(s)
    s, u2 = splitmix_uniforms(s)
    s, u3 = splitmix_uniforms(s)
    px = 0.5 + 19.0 * u1
    py = 0.5 + 13.0 * u2
    h = -np.pi + 2.0 * np.pi * u3
    cx, cy = np.floor(px).astype(int), np.floor(py).astype(int)
    ok = ~blocked_vec(cx, cy)
    return np.stack([px[ok], py[ok], h[ok]], axis=1)


# ---------------- own NumPy MLP (the cross-platform anchor) ----------------
class OwnMLP:
    def __init__(self, inp, hid, out, seed):
        dims = [inp, hid, hid, out]
        npar = sum(dims[l] * dims[l + 1] + dims[l + 1] for l in range(3))
        _, uu = splitmix_uniforms(seed_states(seed, npar))
        vals = 2.0 * uu - 1.0
        self.W, self.b, idx = [], [], 0
        for l in range(3):
            self.W.append(vals[idx:idx + dims[l] * dims[l + 1]].reshape(dims[l + 1], dims[l])
                          * np.sqrt(1.0 / dims[l])); idx += dims[l] * dims[l + 1]
            self.b.append(np.zeros(dims[l + 1])); idx += dims[l + 1]
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.t = 0

    def forward(self, X):
        self.cache = [X]
        a = X
        for l in range(2):
            a = np.tanh(a @ self.W[l].T + self.b[l])
            self.cache.append(a)
        return a @ self.W[2].T + self.b[2]

    def backward(self, dOut):
        gradsW, gradsB = [None] * 3, [None] * 3
        d = dOut
        for l in range(2, -1, -1):
            gradsW[l] = d.T @ self.cache[l]
            gradsB[l] = d.sum(axis=0)
            if l > 0:
                d = (d @ self.W[l]) * (1.0 - self.cache[l] ** 2)
        return gradsW, gradsB

    def adam_step(self, gradsW, gradsB, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        c1 = 1.0 - b1 ** self.t
        c2 = 1.0 - b2 ** self.t
        for l in range(3):
            for (g, p, m, v) in ((gradsW[l], self.W[l], self.mW[l], self.vW[l]),
                                 (gradsB[l], self.b[l], self.mb[l], self.vb[l])):
                m[:] = b1 * m + (1.0 - b1) * g
                v[:] = b2 * v + (1.0 - b2) * g * g
                p -= lr * (m / c1) / (np.sqrt(v / c2) + eps)


def softmax_ce_train(X, T, epochs, seed, lr=1e-3, nclass=3):
    """Classification net (cross-entropy + softmax) with the own implementation."""
    net = OwnMLP(X.shape[1], 32, nclass, seed)
    Y = np.zeros((len(T), nclass))
    Y[np.arange(len(T)), T] = 1.0
    for ep in range(epochs):
        pp = perm_rng(len(X), seed * 1000 + ep)
        for i0 in range(0, len(X), 512):
            mb = pp[i0:i0 + 512]
            Z = net.forward(X[mb])
            Z = Z - Z.max(axis=1, keepdims=True)
            P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
            dZ = (P - Y[mb]) / len(mb)
            gw, gb = net.backward(dZ)
            net.adam_step(gw, gb, lr=lr)
    return net


def regress_train(X, Y, epochs, seed, lr=1e-3):
    net = OwnMLP(X.shape[1], 32, Y.shape[1], seed)
    for ep in range(epochs):
        pp = perm_rng(len(X), seed * 1000 + ep)
        for i0 in range(0, len(X), 512):
            mb = pp[i0:i0 + 512]
            out = net.forward(X[mb])
            gw, gb = net.backward(2.0 * (out - Y[mb]) / len(mb))
            net.adam_step(gw, gb, lr=lr)
    return net


def rollout_true(policy_fn, x0=START, max_steps=100):
    x = np.array(x0, dtype=float)
    path = [x.copy()]
    for k in range(max_steps):
        if reached_goal(x[0], x[1]):
            return np.array(path), True
        if collision(x[0], x[1]):
            return np.array(path), False
        v, w = policy_fn(x[0], x[1], x[2])
        x = dyn_batch(x[None, :], float(v), float(w))[0]
        path.append(x.copy())
    return np.array(path), reached_goal(x[0], x[1])


def data_chunk(args):
    lo, hi, seed = args
    X, Y = collect_data(hi - lo, seed, start=lo)
    return X, Y


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='../results')
    parser.add_argument('--mode', default='full', choices=('full', 'parallel'))
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    dest = Path(args.output); dest.mkdir(parents=True, exist_ok=True)
    global VGRID
    VGRID = load_grid_value()

    if args.mode == 'parallel':
        # surrogate-data generation as the parallel artifact
        spans = [(N_DATA_PAR * k // args.workers, N_DATA_PAR * (k + 1) // args.workers)
                 for k in range(args.workers)]
        times, checksum = [], None
        for _ in range(3):
            t0 = time.perf_counter()
            if args.workers == 1:
                results = [data_chunk((lo, hi, SEED)) for lo, hi in spans]
            else:
                with ProcessPoolExecutor(max_workers=args.workers) as pool:
                    results = list(pool.map(data_chunk,
                                            [(lo, hi, SEED) for lo, hi in spans]))
            times.append(time.perf_counter() - t0)
            s = float(np.sort(np.concatenate([x[0][:, 0] for x in results])).sum())
            assert abs(s - (checksum if checksum is not None else s)) < 1e-6 or checksum is None
            checksum = s if checksum is None else checksum
            assert abs(s - checksum) < 1e-9
        info = {'workers': args.workers, 'seconds': float(np.median(times)),
                'checksum': checksum, 'n_data': N_DATA_PAR}
        (dest / f'parallel_transfer_{args.workers}.json').write_text(
            json.dumps(info, indent=2), encoding='utf-8')
        print(json.dumps(info, indent=2))
        return

    t0 = time.perf_counter()
    # ---- layer A: surrogate dynamics ----
    X, Y = collect_data()
    np.savetxt(dest / 'surrogate_data.csv',
               np.column_stack([X, Y]), delimiter=',',
               header='px,py,sinh,cosh,v,w,dpx,dpy,dh', comments='')
    cut = int(0.9 * len(X))
    sur = regress_train(X[:cut], Y[:cut], EPOCHS, SEED)
    pred = sur.forward(X[cut:])
    err = np.abs(pred - Y[cut:])
    # multi-step drift: same command sequence, surrogate vs true world
    x0 = np.array(START, dtype=float)
    xt = x0.copy()
    drift = []
    rng_s = seed_states(SEED + 9, 3 * 60)
    for k in range(60):
        _, u1 = splitmix_uniforms(rng_s[:3]); rng_s = rng_s[3:]
        v, w = 0.5 + 1.5 * float(u1[0]), -OMEGA + 2.0 * OMEGA * float(u1[1])
        drift.append(float(np.abs(x0 - xt).sum()))
        x0 = dyn_batch(x0[None, :], v, w)[0]
        Z = np.array([[xt[0], xt[1], np.sin(xt[2]), np.cos(xt[2]), v, w]])
        d = sur.forward(Z)[0]
        xt = np.array([xt[0] + d[0], xt[1] + d[1], wrap(xt[2] + d[2])])
    np.savetxt(dest / 'drift.csv', np.array(drift), delimiter=',',
               header='drift', comments='')

    # ---- layer B: behavior cloning + DAgger (the honest lesson) ----
    S = free_states(N_CLONE, SEED + 1)
    acts = np.zeros(len(S), dtype=np.int64)
    for i, (px, py, h) in enumerate(S):
        v, w = teacher(px, py, h)
        acts[i] = 0 if v > 1.0 else (1 if w > 0 else 2)
    Sf = np.stack([S[:, 0], S[:, 1], np.sin(S[:, 2]), np.cos(S[:, 2])], axis=1)
    clone = softmax_ce_train(Sf, acts, EPOCHS, SEED + 2)

    def clone_act(px, py, h):
        z = clone.forward(np.array([[px, py, np.sin(h), np.cos(h)]]))[0]
        return CMDS[int(z.argmax())]

    agree0 = float(np.mean(clone.forward(Sf).argmax(axis=1) == acts))
    dag_hist = [agree0]
    starts = free_states(60, SEED + 3)
    for rnd in range(DAGGER_ROUNDS):
        newS, newA = [], []
        for xs in starts:
            x = np.array(xs, dtype=float)
            for k in range(40):
                if collision(x[0], x[1]) or reached_goal(x[0], x[1]):
                    break
                v, w = teacher(x[0], x[1], x[2])
                newS.append([x[0], x[1], np.sin(x[2]), np.cos(x[2])])
                newA.append(0 if v > 1.0 else (1 if w > 0 else 2))
                x = dyn_batch(x[None, :], float(v), float(w))[0]
        Sf = np.vstack([Sf, np.array(newS)])
        acts = np.concatenate([acts, np.array(newA, dtype=np.int64)])
        clone = softmax_ce_train(Sf, acts, EPOCHS, SEED + 2 + rnd)
        dag_hist.append(float(np.mean(clone.forward(Sf[-len(newS):]).argmax(axis=1)
                                      == np.array(newA, dtype=np.int64))))
    path_clone, ok_clone = rollout_true(clone_act)

    # ---- layer C: model-based planning on the surrogate ----
    def policy_mb(px, py, h):
        best, bi = 1e18, 0
        for i, (v, w) in enumerate(CMDS):
            Z = np.array([[px, py, np.sin(h), np.cos(h), v, w]])
            d = sur.forward(Z)[0]
            xn = np.array([px + d[0], py + d[1], wrap(h + d[2])])
            cx, cy = int(np.floor(xn[0])), int(np.floor(xn[1]))
            if blocked(cx, cy) or not (0 <= cx < W and 0 <= cy < H):
                continue
            ch = int(round(wrap(xn[2]) / (np.pi / 2))) % 4
            val = VGRID[(cy * W + cx) * HEADINGS + ch]
            if val < best:
                best, bi = val, i
        return CMDS[bi]

    path_mb, ok_mb = rollout_true(policy_mb)
    okn = 0
    for xs in free_states(32, SEED + 4):
        _, ok2 = rollout_true(policy_mb, x0=xs, max_steps=80)
        okn += ok2
    path_teacher, ok_teacher = rollout_true(teacher)

    elapsed = time.perf_counter() - t0
    np.savetxt(dest / 'path_true_mb.csv',
               np.column_stack([path_mb, np.arange(len(path_mb)) * TAU]),
               delimiter=',', header='px,py,h,time', comments='')
    np.savetxt(dest / 'path_teacher.csv',
               np.column_stack([path_teacher, np.arange(len(path_teacher)) * TAU]),
               delimiter=',', header='px,py,h,time', comments='')
    info = {
        'n_data': len(X), 'surrogate_mae': float(err.mean()),
        'surrogate_max_err': float(err.max()),
        'clone_agreement_uniform': agree0,
        'dagger_agreement': dag_hist,
        'clone_reached': ok_clone, 'clone_steps': len(path_clone),
        'mb_reached': ok_mb, 'mb_steps': len(path_mb),
        'mb_success_random32': okn,
        'teacher_reached': ok_teacher, 'teacher_steps': len(path_teacher),
        'drift_10_30_60': [drift[9], drift[29], drift[59]],
        'z_sum_mb_path': float(path_mb.sum()),
        'workers': args.workers, 'elapsed_seconds': elapsed,
        'environment': {'python': sys.version.split()[0], 'platform': platform.platform()},
    }
    (dest / 'summary_transfer.json').write_text(json.dumps(info, indent=2),
                                                encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
