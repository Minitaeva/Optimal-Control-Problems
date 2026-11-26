"""Fitted value iteration for the pendulum: approximators instead of a table.

The Bellman operator is the chapter-3 one (forward Euler, zero-order-held torque),
but the value is carried by function approximators fitted on quasi-random states:
(a) a partition-of-unity RBF network fitted by linear least squares (an averager in
the sense of Gordon), (b) an MLP trained by Adam -- both by torch (production stack)
and by an own NumPy implementation (the cross-platform anchor, bit-comparable with
the C# and Julia own implementations). The problem is the discounted minimum-time
task WITHOUT the chapter-3 failure cliff: gamma = 0.98, V in [0, 0.05/(1-gamma)],
and every fit is projected onto that known range.
"""
import argparse
import json
import platform
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np

GAMMA = 0.98
STEP_COST = 0.05
VUB = STEP_COST / (1.0 - GAMMA)          # the known value range of the no-cliff problem
FAILURE = 100.0                          # ch3 constant, quoted for the cliff experiment only
WMAX, TARGET_TH, TARGET_W = 8.0, 0.15, 0.5
UMAX = 3.0
TS, DT_SIM = 0.05, 0.005
NS = 6000
NU = 21
NSWEEP_RBF, NSWEEP_MLP, MLP_EPOCHS = 60, 30, 100
NTH_C, NW_C = 21, 17
RBF_S_TH, RBF_S_W = 0.5, 1.8
SEED = 20260704

US = np.linspace(-UMAX, UMAX, NU)


def wrap(t):
    return (t + np.pi) % (2.0 * np.pi) - np.pi


def in_target(x):
    return abs(x[0]) <= TARGET_TH and abs(x[1]) <= TARGET_W


def rhs(x, u):
    return np.array([x[1], (u - 0.1 * x[1] + 4.905 * np.sin(x[0])) / 0.25])


def rk4_substeps(x, u, nsub):
    h = TS / nsub
    for _ in range(nsub):
        a = rhs(x, u); b = rhs(x + h * a / 2, u)
        c = rhs(x + h * b / 2, u); d = rhs(x + h * c, u)
        x = x + h * (a + 2 * b + 2 * c + d) / 6
        x[0] = wrap(x[0])
    return x


def halton(n, base, start=0):
    out = np.zeros(n)
    for i in range(start, start + n):
        f, r, k = 1.0, 0.0, i + 1
        while k > 0:
            f /= base
            r += f * (k % base)
            k //= base
        out[i - start] = r
    return out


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


def sample_states(n):
    h1 = halton(n, 2, 1); h2 = halton(n, 3, 1)
    return np.stack([-np.pi + 2 * np.pi * h1, -WMAX + 2 * WMAX * h2], axis=1)


def transition_bank(X):
    """Per-u next states (Euler model, as ch3) with the goal masks."""
    th, w = X[:, 0], X[:, 1]
    thn = wrap(th + TS * w)
    wn0 = w + TS * (-0.1 * w + 4.905 * np.sin(th)) / 0.25
    banks = []
    for u in US:
        wn = wn0 + TS * u / 0.25
        goal = (np.abs(thn) <= TARGET_TH) & (np.abs(wn) <= TARGET_W)
        banks.append((np.stack([thn, wn], axis=1), goal))
    return banks


def backup(banks, vnext_list):
    """min over the u-grid of c + gamma V(x'); vnext_list[j] = V at bank j's next states."""
    best = np.full(banks[0][0].shape[0], np.inf)
    for j in range(NU):
        vn = np.where(banks[j][1], 0.0, np.clip(vnext_list[j], 0.0, VUB))
        best = np.minimum(best, STEP_COST + GAMMA * vn)
    return best


# ---------------- ladder (a): partition-of-unity RBF ----------------
_THC = -np.pi + np.arange(NTH_C) * 2 * np.pi / NTH_C
_WC = np.linspace(-WMAX, WMAX, NW_C)
_CT, _CW = np.meshgrid(_THC, _WC, indexing="ij")
CT, CW = _CT.ravel(), _CW.ravel()


def rbf_features(X):
    d2 = ((X[:, 0:1] - CT[None, :]) / RBF_S_TH) ** 2 + \
         ((X[:, 1:2] - CW[None, :]) / RBF_S_W) ** 2
    b = np.exp(-0.5 * d2)
    return b / b.sum(axis=1, keepdims=True)


def rbf_ladder(X, banks, sweeps):
    PhiX = rbf_features(X)
    Gram = PhiX.T @ PhiX + 1e-9 * np.eye(PhiX.shape[1])
    PhiNext = [rbf_features(b[0]).astype(np.float32) for b in banks]
    c = np.zeros(PhiX.shape[1])
    hist = []
    for it in range(sweeps):
        t = backup(banks, [PhiNext[j] @ c for j in range(NU)])
        c = np.linalg.solve(Gram, PhiX.T @ t)
        if it % 10 == 0 or it == sweeps - 1:
            hist.append((it, float(np.abs(t - PhiX @ c).mean())))
    Vf = lambda Z: rbf_features(Z) @ c
    return c, Vf, hist


# ---------------- own NumPy MLP (the cross-platform anchor) ----------------
class OwnMLP:
    """3-32-32-1 tanh network with own Adam; init and data order from the
    SplitMix64 stream, identical on all platforms."""

    def __init__(self, seed):
        dims = [3, 32, 32, 1]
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

    def adam_step(self, gradsW, gradsB, lr=3e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        c1 = 1.0 - b1 ** self.t
        c2 = 1.0 - b2 ** self.t
        for l in range(3):
            for (g, p, m, v) in ((gradsW[l], self.W[l], self.mW[l], self.vW[l]),
                                 (gradsB[l], self.b[l], self.mb[l], self.vb[l])):
                m[:] = b1 * m + (1.0 - b1) * g
                v[:] = b2 * v + (1.0 - b2) * g * g
                p -= lr * (m / c1) / (np.sqrt(v / c2) + eps)


def mlp_ladder_own(X, banks, sweeps, epochs=MLP_EPOCHS, seed=SEED):
    net = OwnMLP(seed)
    feats = np.stack([np.sin(X[:, 0]), np.cos(X[:, 0]), X[:, 1]], axis=1)
    bank_feats = [np.stack([np.sin(b[0][:, 0]), np.cos(b[0][:, 0]), b[0][:, 1]], axis=1)
                  for b in banks]
    tgt = np.zeros(len(X))
    hist = []
    for it in range(sweeps):
        pp = perm_rng(len(X), seed * 1000 + it)
        for ep_i in range(epochs):
            for i0 in range(0, len(X), 512):
                mb = pp[i0:i0 + 512]
                out = net.forward(feats[mb])
                gw, gb = net.backward(2.0 * (out - tgt[mb][:, None]) / len(mb))
                net.adam_step(gw, gb)
        vnext = [net.forward(f).ravel() for f in bank_feats]
        tgt = backup(banks, vnext)
        if it % 10 == 0 or it == sweeps - 1:
            hist.append((it, float(np.abs(tgt - net.forward(feats).ravel()).mean())))
    Vf = lambda Z: net.forward(np.stack([np.sin(Z[:, 0]), np.cos(Z[:, 0]), Z[:, 1]],
                                        axis=1)).ravel()
    return net, Vf, hist


# ---------------- torch MLP (production stack, Python-only) ----------------
def mlp_ladder_torch(X, banks, sweeps, epochs=MLP_EPOCHS, seed=SEED):
    import torch
    torch.set_num_threads(2)

    def init_model(s):
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 1))
        npar = sum(pp.numel() for pp in model.parameters())
        _, uu = splitmix_uniforms(seed_states(s, npar))
        vals = 2.0 * uu - 1.0
        idx = 0
        with torch.no_grad():
            for p in model.parameters():
                n = p.numel()
                scale = np.sqrt(1.0 / p.shape[1]) if p.dim() > 1 else 0.0
                p.copy_(torch.tensor(vals[idx:idx + n].reshape(p.shape) * scale,
                                     dtype=torch.float32))
                idx += n
        return model

    model = init_model(seed)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    feats = np.stack([np.sin(X[:, 0]), np.cos(X[:, 0]), X[:, 1]], axis=1)
    Xt = torch.tensor(feats, dtype=torch.float32)
    bank_t = [torch.tensor(np.stack([np.sin(b[0][:, 0]), np.cos(b[0][:, 0]), b[0][:, 1]],
                                    axis=1), dtype=torch.float32) for b in banks]
    tgt = np.zeros(len(X))
    hist = []
    for it in range(sweeps):
        yt = torch.tensor(tgt, dtype=torch.float32).unsqueeze(1)
        for ep_i in range(epochs):
            pp = perm_rng(len(X), seed * 1000 + it)
            mb_all = torch.tensor(pp, dtype=torch.long)
            for i0 in range(0, len(X), 512):
                mb = mb_all[i0:i0 + 512]
                opt.zero_grad()
                loss = ((model(Xt[mb]) - yt[mb]) ** 2).mean()
                loss.backward()
                opt.step()
        with torch.no_grad():
            vnext = [model(t).squeeze(1).numpy().astype(np.float64) for t in bank_t]
        tgt = backup(banks, vnext)
        if it % 10 == 0 or it == sweeps - 1:
            with torch.no_grad():
                fit = model(Xt).squeeze(1).numpy().astype(np.float64)
            hist.append((it, float(np.abs(tgt - fit).mean())))
    def Vf(Z):
        with torch.no_grad():
            Zt = torch.tensor(np.stack([np.sin(Z[:, 0]), np.cos(Z[:, 0]), Z[:, 1]],
                                       axis=1), dtype=torch.float32)
            return model(Zt).squeeze(1).numpy().astype(np.float64)
    return model, Vf, hist


def eval_grid(nth=101, nw=81):
    th = -np.pi + np.arange(nth) * 2 * np.pi / nth
    w = np.linspace(-WMAX, WMAX, nw)
    T, W = np.meshgrid(th, w, indexing="ij")
    return np.stack([T.ravel(), W.ravel()], axis=1), (nth, nw)


def rollout(Vf, x0=(-np.pi, 0.0), max_steps=400):
    x = np.array(x0, dtype=float)
    rows = []
    for k in range(max_steps):
        if in_target(x):
            return np.asarray(rows), x, True
        banks = transition_bank(x[None, :])
        best, bu = np.inf, 0.0
        for j, u in enumerate(US):
            xn, goal = banks[j][0][0], banks[j][1][0]
            vn = 0.0 if goal else float(np.clip(Vf(xn[None, :])[0], 0.0, VUB))
            val = STEP_COST + GAMMA * vn
            if val < best:
                best, bu = val, u
        rows.append((k * TS, wrap(x[0]), x[1], bu))
        x = rk4_substeps(x.copy(), bu, 10)
    return np.asarray(rows), x, in_target(x)


# ---------------- parallel backup benchmark (the section's parallel artifact) ----
def backup_chunk_range(args):
    """Backup targets for states [lo, hi) under the frozen RBF weights."""
    lo, hi, X, c = args
    banks = transition_bank(X[lo:hi])
    PhiNext = [rbf_features(b[0]).astype(np.float32) for b in banks]
    t = backup(banks, [PhiNext[j] @ c for j in range(NU)])
    return lo, t


NS_PAR = 24000


def parallel_benchmark(X, c, workers, reps=3):
    n = len(X)
    spans = [(n * k // workers, n * (k + 1) // workers) for k in range(workers)]
    times = []
    checksum = None
    for _ in range(reps):
        t0 = time.perf_counter()
        if workers == 1:
            results = [backup_chunk_range((lo, hi, X, c)) for lo, hi in spans]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(backup_chunk_range,
                                        [(lo, hi, X, c) for lo, hi in spans]))
        times.append(time.perf_counter() - t0)
        results.sort()
        s = float(np.sort(np.concatenate([r[1] for r in results])).sum())
        checksum = s if checksum is None else checksum
        assert abs(s - checksum) < 1e-9
    return float(np.median(times)), checksum


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='../results')
    parser.add_argument('--mode', default='full', choices=('full', 'parallel'))
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    dest = Path(args.output); dest.mkdir(parents=True, exist_ok=True)

    X = sample_states(NS)
    banks = transition_bank(X)

    if args.mode == 'parallel':
        c = np.loadtxt(dest / 'c_rbf.csv', delimiter=',')
        Xp = sample_states(NS_PAR)
        secs, checksum = parallel_benchmark(Xp, c, args.workers)
        info = {'workers': args.workers, 'seconds': secs, 'checksum': checksum,
                'n_states': NS_PAR}
        (dest / f'parallel_fvi_{args.workers}.json').write_text(
            json.dumps(info, indent=2), encoding='utf-8')
        print(json.dumps(info, indent=2))
        return

    t0 = time.perf_counter()
    c, Vf_rbf, hist_rbf = rbf_ladder(X, banks, NSWEEP_RBF)
    np.savetxt(dest / 'c_rbf.csv', c, delimiter=',')
    rows_rbf, xf_rbf, ok_rbf = rollout(Vf_rbf)
    grid, (nth, nw) = eval_grid()
    np.savetxt(dest / 'value_rbf.csv', np.clip(Vf_rbf(grid), 0.0, VUB).reshape(nth, nw),
               delimiter=',')

    net_own, Vf_own, hist_own = mlp_ladder_own(X, banks, NSWEEP_MLP)
    rows_own, xf_own, ok_own = rollout(Vf_own)
    np.savetxt(dest / 'value_mlp_own.csv',
               np.clip(Vf_own(grid), 0.0, VUB).reshape(nth, nw), delimiter=',')

    try:
        _, Vf_torch, hist_torch = mlp_ladder_torch(X, banks, NSWEEP_MLP)
        rows_torch, xf_torch, ok_torch = rollout(Vf_torch)
        np.savetxt(dest / 'value_mlp_torch.csv',
                   np.clip(Vf_torch(grid), 0.0, VUB).reshape(nth, nw), delimiter=',')
        torch_steps = len(rows_torch)
        torch_ok = ok_torch
    except ImportError:
        Vf_torch, hist_torch = None, []
        torch_steps, torch_ok = None, None

    elapsed = time.perf_counter() - t0
    np.savetxt(dest / 'rollout_rbf.csv', rows_rbf, delimiter=',',
               header='time,theta,omega,torque', comments='')
    np.savetxt(dest / 'rollout_mlp_own.csv', rows_own, delimiter=',',
               header='time,theta,omega,torque', comments='')
    np.savetxt(dest / 'residual_history.csv',
               np.array([(it, m, 0) for it, m in hist_rbf] +
                        [(it, m, 1) for it, m in hist_own] +
                        [(it, m, 2) for it, m in hist_torch]),
               delimiter=',', header='sweep,residual_mean,ladder', comments='')

    ch3 = json.load(open(Path(__file__).parents[3] / 'ch03_dp' / 'sec3_1_pendulum' /
                         'results' / 'summary.json'))
    info = {
        'gamma': GAMMA, 'step_cost': STEP_COST, 'vub': VUB, 'n_samples': NS,
        'u_grid': NU, 'sweeps_rbf': NSWEEP_RBF, 'sweeps_mlp': NSWEEP_MLP,
        'value_sum_rbf': float(np.clip(Vf_rbf(grid), 0.0, VUB).sum()),
        'value_sum_mlp_own': float(np.clip(Vf_own(grid), 0.0, VUB).sum()),
        'z_sum_rbf': float(rows_rbf.sum()) if len(rows_rbf) else 0.0,
        'z_sum_mlp_own': float(rows_own.sum()) if len(rows_own) else 0.0,
        'rollout_rbf_reached': ok_rbf, 'rollout_rbf_steps': len(rows_rbf),
        'rollout_mlp_own_reached': ok_own, 'rollout_mlp_own_steps': len(rows_own),
        'rollout_mlp_torch_reached': torch_ok, 'rollout_mlp_torch_steps': torch_steps,
        'residual_final_rbf': hist_rbf[-1][1], 'residual_final_mlp_own': hist_own[-1][1],
        'ch3_grid_rollout_time': ch3['rollout_time'],
        'mlp_own_weights_norm': float(sum(float((w ** 2).sum()) for w in net_own.W)),
        'workers': args.workers, 'elapsed_seconds': elapsed,
        'environment': {'python': sys.version.split()[0], 'platform': platform.platform()},
    }
    (dest / 'summary_fvi.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
