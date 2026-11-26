"""Imitation then actor-critic fine-tuning on the pendulum swing-up.

Stage 1: behavior cloning of a stationary teacher -- one-step lookahead on the
chapter-3 grid value function (Euler-consistent transitions). The clone is a
3-32-32-1 MLP (sin/cos/omega inputs), trained by torch (production) and by the
own NumPy implementation (the cross-platform anchor).
Stage 2: REINFORCE with an advantage baseline on vectorized episode batches;
Gaussian policy (fixed sigma schedule), critic 3-32-32-1. The criterion is the
same no-cliff discounted minimum-time task as in section 8.1 (gamma = 0.98).
A 16-seed ensemble with warm (clone) and cold starts is the honest report and
the section's parallel artifact.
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

GAMMA = 0.98
STEP_COST = 0.05
VUB = STEP_COST / (1.0 - GAMMA)
FAILURE = 100.0
WMAX, TARGET_TH, TARGET_W = 8.0, 0.15, 0.5
UMAX = 3.0
TS = 0.05
NTH3, NW3 = 101, 81
TEACH_U = (-3.0, 0.0, 3.0)
M_CLONE = 20000
CLONE_EPOCHS = 100
AC_EPOCHS = 40
N_EP, LEN_EP = 16, 200
SIGMA0, SIGMA1 = 0.30, 0.15
LR_PI, LR_V = 1e-4, 1e-3
N_SEEDS = 16
SEED = 20260704


def wrap(t):
    return (t + np.pi) % (2.0 * np.pi) - np.pi


def in_target(x):
    return abs(x[0]) <= TARGET_TH and abs(x[1]) <= TARGET_W


def rhs(x, u):
    return np.array([x[1], (u - 0.1 * x[1] + 4.905 * np.sin(x[0])) / 0.25])


def rk4_substeps(x, u, nsub=10):
    h = TS / nsub
    for _ in range(nsub):
        a = rhs(x, u); b = rhs(x + h * a / 2, u)
        c = rhs(x + h * b / 2, u); d = rhs(x + h * c, u)
        x = x + h * (a + 2 * b + 2 * c + d) / 6
        x[0] = wrap(x[0])
    return x


def rk4_batch(X, u, nsub=10):
    h = TS / nsub
    def f(S):
        return np.stack([S[:, 1], (u - 0.1 * S[:, 1] + 4.905 * np.sin(S[:, 0])) / 0.25],
                        axis=1)
    Xn = X.copy()
    for _ in range(nsub):
        a = f(Xn); b = f(Xn + h * a / 2); c = f(Xn + h * b / 2); d = f(Xn + h * c)
        Xn = Xn + h * (a + 2 * b + 2 * c + d) / 6
        Xn[:, 0] = wrap(Xn[:, 0])
    return Xn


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


def splitmix_normals(states):
    s1, u1 = splitmix_uniforms(states)
    s2, u2 = splitmix_uniforms(s1)
    r = np.sqrt(-2.0 * np.log(u1))
    return s2, r * np.cos(2.0 * np.pi * u2), r * np.sin(2.0 * np.pi * u2)


def perm_rng(n, seed):
    _, u = splitmix_uniforms(seed_states(seed, n))
    return np.argsort(u, kind="stable")


# ---------------- the chapter-3 teacher ----------------
V3 = np.loadtxt(ROOT / 'ch03_dp' / 'sec3_1_pendulum' / 'results' / 'value.csv',
                delimiter=',')
W3 = np.linspace(-WMAX, WMAX, NW3)
DW3 = W3[1] - W3[0]


def v_grid_eval(th, w):
    th = wrap(np.asarray(th, float))
    w = np.asarray(w, float)
    fx = (th + np.pi) * NTH3 / (2.0 * np.pi)
    ix = np.floor(fx).astype(int) % NTH3
    px = fx - np.floor(fx)
    fy = np.clip((w + WMAX) / DW3, 0.0, NW3 - 1.000001)
    iy = np.floor(fy).astype(int)
    py = fy - iy
    return ((1 - px) * (1 - py) * V3[ix, iy] + px * (1 - py) * V3[(ix + 1) % NTH3, iy]
            + (1 - px) * py * V3[ix, iy + 1] + px * py * V3[(ix + 1) % NTH3, iy + 1])


def teacher_actions(X):
    """argmin over {-3, 0, 3} of STEP_COST + V_grid(Euler next state)."""
    best = np.full(X.shape[0], np.inf)
    bu = np.zeros(X.shape[0])
    for u in TEACH_U:
        thn = wrap(X[:, 0] + TS * X[:, 1])
        wn = X[:, 1] + TS * (u - 0.1 * X[:, 1] + 4.905 * np.sin(X[:, 0])) / 0.25
        vn = np.where(np.abs(wn) > WMAX, FAILURE,
                      np.where((np.abs(thn) <= TARGET_TH) & (np.abs(wn) <= TARGET_W),
                               0.0, v_grid_eval(thn, wn)))
        val = STEP_COST + vn
        m = val < best - 1e-12
        best = np.where(m, val, best)
        bu = np.where(m, u, bu)
    return bu, best


def features(X):
    return np.stack([np.sin(X[:, 0]), np.cos(X[:, 0]), X[:, 1]], axis=1)


# ---------------- own NumPy MLP (identical to the C#/Julia anchors) ----------------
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


def train_own(X, y, epochs, seed, lr=3e-3):
    net = OwnMLP(X.shape[1], 32, 1, seed)
    for ep in range(epochs):
        pp = perm_rng(len(X), seed * 1000 + ep)
        for i0 in range(0, len(X), 512):
            mb = pp[i0:i0 + 512]
            out = net.forward(X[mb])
            gw, gb = net.backward(2.0 * (out - y[mb][:, None]) / len(mb))
            net.adam_step(gw, gb, lr=lr)
    return net


# ---------------- torch clone ----------------
def train_torch(X, y, epochs, seed, lr=1e-3):
    import torch
    torch.set_num_threads(2)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 1))
    npar = sum(p.numel() for p in model.parameters())
    _, uu = splitmix_uniforms(seed_states(seed, npar))
    vals = 2.0 * uu - 1.0
    idx = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            scale = np.sqrt(1.0 / p.shape[1]) if p.dim() > 1 else 0.0
            p.copy_(torch.tensor(vals[idx:idx + n].reshape(p.shape) * scale,
                                 dtype=torch.float32))
            idx += n
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        pp = perm_rng(len(X), seed * 1000 + ep)
        mb_all = torch.tensor(pp, dtype=torch.long)
        for i0 in range(0, len(X), 512):
            mb = mb_all[i0:i0 + 512]
            opt.zero_grad()
            loss = ((model(Xt[mb]) - yt[mb]) ** 2).mean()
            loss.backward()
            opt.step()
    def f(Z):
        Zf = features(Z)
        with torch.no_grad():
            return model(torch.tensor(Zf, dtype=torch.float32)).squeeze(1).numpy().astype(np.float64)
    return f, model


# ---------------- vectorized episode collection + REINFORCE with advantage ------
def collect_batch(mu_fn, n_ep, len_ep, sigma, states):
    X = np.tile(np.array([-np.pi + 0.2, 0.0]), (n_ep, 1))
    active = np.ones(n_ep, dtype=bool)
    done = np.zeros(n_ep, dtype=bool)
    trajs = [[] for _ in range(n_ep)]
    s = states
    for k in range(len_ep):
        idx_act = np.where(active)[0]
        if len(idx_act) == 0:
            break
        mu = mu_fn(X[idx_act])
        s, n1, _ = splitmix_normals(s)
        u = np.clip(mu + sigma * n1[:len(idx_act)], -UMAX, UMAX)
        for j, i in enumerate(idx_act):
            trajs[i].append((X[i].copy(), float(u[j])))
        for j, i in enumerate(idx_act):
            X[i] = rk4_batch(X[i:i + 1], float(u[j]))[0]
            if in_target(X[i]):
                active[i] = False
                done[i] = True
    return trajs, done, s


def returns_of(traj):
    G, gs = 0.0, np.zeros(len(traj))
    for t in range(len(traj) - 1, -1, -1):
        G = GAMMA * G - STEP_COST
        gs[t] = G
    return gs


def ac_train(pi_forward, pi_params, epochs=AC_EPOCHS, seed=SEED):
    """pi_forward: numpy callable of the policy mean; pi_params: the torch model."""
    import torch
    torch.set_num_threads(2)
    vf = torch.nn.Sequential(
        torch.nn.Linear(3, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 1))
    npar = sum(p.numel() for p in vf.parameters())
    _, uu = splitmix_uniforms(seed_states(seed + 777, npar))
    vals = 2.0 * uu - 1.0
    idx = 0
    with torch.no_grad():
        for p in vf.parameters():
            n = p.numel()
            scale = np.sqrt(1.0 / p.shape[1]) if p.dim() > 1 else 0.0
            p.copy_(torch.tensor(vals[idx:idx + n].reshape(p.shape) * scale,
                                 dtype=torch.float32))
            idx += n
    opt_pi = torch.optim.Adam(pi_params.parameters(), lr=LR_PI)
    opt_v = torch.optim.Adam(vf.parameters(), lr=LR_V)
    curve = []
    states = seed_states(seed, 2 * N_EP * LEN_EP)
    for ep in range(epochs):
        sigma = SIGMA1 + (SIGMA0 - SIGMA1) * (1.0 - ep / max(1, epochs - 1))
        trajs, done, states = collect_batch(pi_forward, N_EP, LEN_EP, sigma, states)
        S = np.concatenate([features(np.array([t[0] for t in tr])) for tr in trajs])
        A = np.array([t[1] for tr in trajs for t in tr])
        G = np.concatenate([returns_of(tr) for tr in trajs])
        St = torch.tensor(S, dtype=torch.float32)
        At = torch.tensor(A, dtype=torch.float32).unsqueeze(1)
        Gt = torch.tensor(G, dtype=torch.float32).unsqueeze(1)
        for _ in range(10):
            opt_v.zero_grad()
            lv = ((vf(St) - Gt) ** 2).mean()
            lv.backward()
            opt_v.step()
        with torch.no_grad():
            adv = Gt - vf(St)
        opt_pi.zero_grad()
        mu = pi_params(St)
        logp = -0.5 * np.log(2.0 * np.pi * sigma * sigma) - (At - mu) ** 2 / (2.0 * sigma * sigma)
        (-(logp * adv).mean()).backward()
        opt_pi.step()
        curve.append(float(-G.mean()))
    return curve, done


def torch_policy_fn(model):
    import torch
    def f(Z):
        with torch.no_grad():
            return model(torch.tensor(features(Z), dtype=torch.float32)).squeeze(1).numpy().astype(np.float64)
    return f


def greedy_steps(f, x0=(-np.pi, 0.0), max_steps=400):
    x = np.array(x0, dtype=float)
    for k in range(max_steps):
        if in_target(x):
            return k, True
        u = float(np.clip(f(x[None, :])[0], -UMAX, UMAX))
        x = rk4_batch(x[None, :], u)[0]
    return max_steps, bool(in_target(x))


# ---------------- parallel seed ensemble (reduced epochs, timing workload) ------
def train_one_seed(seed):
    """Clone + reduced AC for one seed; returns (seed, mean final cost)."""
    h1 = halton(M_CLONE, 2, 1); h2 = halton(M_CLONE, 3, 1)
    X = np.stack([-np.pi + 2 * np.pi * h1, -WMAX + 2 * WMAX * h2], axis=1)
    tu, _ = teacher_actions(X)
    net = train_own(features(X), tu, 15, seed)
    f = lambda Z: net.forward(features(Z)).ravel()
    import torch
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 1))
    # copy the trained own weights into the torch policy (identical start)
    params = []
    for w, b in zip(net.W, net.b):
        params.append(w); params.append(b)
    with torch.no_grad():
        for p, w in zip(model.parameters(), params):
            p.copy_(torch.tensor(np.asarray(w), dtype=torch.float32).reshape(p.shape))
    curve, _ = ac_train(lambda Z: f(Z), model, epochs=5, seed=seed)
    return seed, float(np.mean(curve[-3:]))


def parallel_benchmark(workers, reps=3):
    seeds = [SEED + 100 * k for k in range(N_SEEDS)]
    times, checksum = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        if workers == 1:
            results = [train_one_seed(s) for s in seeds]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(train_one_seed, seeds))
        results.sort()
        times.append(time.perf_counter() - t0)
        s = float(sum(r[1] for r in results))
        checksum = s if checksum is None else checksum
        assert abs(s - checksum) < 1e-9
    return float(np.median(times)), checksum


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='../results')
    parser.add_argument('--mode', default='full', choices=('full', 'parallel', 'timing'))
    parser.add_argument('--workers', type=int, default=1, choices=(1, 2, 4, 8))
    args = parser.parse_args()
    dest = Path(args.output); dest.mkdir(parents=True, exist_ok=True)

    if args.mode == 'parallel':
        secs, checksum = parallel_benchmark(args.workers)
        info = {'workers': args.workers, 'seconds': secs, 'checksum': checksum,
                'n_seeds': N_SEEDS, 'clone_epochs_reduced': 15, 'ac_epochs_reduced': 5}
        (dest / f'parallel_ac_{args.workers}.json').write_text(
            json.dumps(info, indent=2), encoding='utf-8')
        print(json.dumps(info, indent=2))
        return

    if args.mode == 'timing':
        import torch
        torch.set_num_threads(2)
        X = np.random.default_rng(0).standard_normal((20000, 3))
        y = np.random.default_rng(1).standard_normal(20000)
        reps = 3
        t_own = []
        for _ in range(reps):
            t0 = time.perf_counter()
            train_own(X, y, 20, 1)
            t_own.append(time.perf_counter() - t0)
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 1))
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        t_t = []
        for _ in range(reps):
            t0 = time.perf_counter()
            for ep in range(20):
                pp = perm_rng(len(X), ep)
                mb_all = torch.tensor(pp, dtype=torch.long)
                for i0 in range(0, len(X), 1024):
                    mb = mb_all[i0:i0 + 1024]
                    opt.zero_grad()
                    ((model(Xt[mb]) - yt[mb]) ** 2).mean().backward()
                    opt.step()
            t_t.append(time.perf_counter() - t0)
        info = {'workload': 'MLP 3-32-32-1, 20000x3, batch 1024, 20 epochs',
                'own_numpy_seconds': float(np.median(t_own)),
                'torch_seconds': float(np.median(t_t))}
        (dest / 'epoch_timing.json').write_text(json.dumps(info, indent=2),
                                                encoding='utf-8')
        print(json.dumps(info, indent=2))
        return

    t0 = time.perf_counter()
    h1 = halton(M_CLONE, 2, 1); h2 = halton(M_CLONE, 3, 1)
    X = np.stack([-np.pi + 2 * np.pi * h1, -WMAX + 2 * WMAX * h2], axis=1)
    tu, _ = teacher_actions(X)
    F = features(X)

    # ethalon: teacher actions on a deterministic evaluation grid
    Xe = np.stack([(-np.pi + 2 * np.pi * halton(2500, 2, 1)),
                   (-WMAX + 2 * WMAX * halton(2500, 3, 1))], axis=1)
    tue, _ = teacher_actions(Xe)
    np.savetxt(dest / 'teacher_eval.csv',
               np.column_stack([Xe, tue]), delimiter=',',
               header='theta,omega,u_teacher', comments='')

    # clone: torch (production) and own NumPy (anchor)
    f_torch, model = train_torch(F, tu, CLONE_EPOCHS, SEED)
    steps_t, ok_t = greedy_steps(f_torch)
    net_own = train_own(F, tu, CLONE_EPOCHS, SEED)
    f_own = lambda Z: net_own.forward(features(Z)).ravel()
    steps_o, ok_o = greedy_steps(f_own)
    agree = float(np.mean(np.abs(f_torch(X) - tu) < 1.5))
    agree_own = float(np.mean(np.abs(f_own(X) - tu) < 1.5))

    # teacher greedy rollout (the reference)
    x = np.array([-np.pi, 0.0])
    steps_teacher, ok_teacher = 400, False
    for k in range(400):
        if in_target(x):
            steps_teacher, ok_teacher = k, True
            break
        t, _ = teacher_actions(x[None, :])
        x = rk4_batch(x[None, :], float(t[0]))[0]

    # actor-critic fine-tune from the clone (torch)
    curve, _ = ac_train(lambda Z: f_torch(Z), model, epochs=AC_EPOCHS, seed=SEED + 1)
    steps_ac, ok_ac = greedy_steps(torch_policy_fn(model))

    elapsed = time.perf_counter() - t0
    np.savetxt(dest / 'ac_curve.csv', np.array(curve), delimiter=',',
               header='mean_cost', comments='')
    info = {
        'gamma': GAMMA, 'm_clone': M_CLONE, 'clone_epochs': CLONE_EPOCHS,
        'ac_epochs': AC_EPOCHS, 'n_ep': N_EP, 'len_ep': LEN_EP,
        'teacher_steps': steps_teacher, 'teacher_reached': ok_teacher,
        'clone_torch_agreement': agree, 'clone_torch_steps': steps_t,
        'clone_torch_reached': ok_t,
        'clone_own_agreement': agree_own, 'clone_own_steps': steps_o,
        'clone_own_reached': ok_o,
        'ac_steps': steps_ac, 'ac_reached': ok_ac,
        'ac_cost_first': curve[0], 'ac_cost_last': curve[-1],
        'z_sum_clone': float(f_own(X).sum()),
        'workers': args.workers, 'elapsed_seconds': elapsed,
        'environment': {'python': sys.version.split()[0], 'platform': platform.platform()},
    }
    (dest / 'summary_ac.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps(info, indent=2))


if __name__ == '__main__':
    main()
