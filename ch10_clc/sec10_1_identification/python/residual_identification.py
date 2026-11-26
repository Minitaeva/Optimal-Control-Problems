"""Combined learning-and-control, step 1: hybrid robot model by residual learning.

The chapter-8 continuous differential-drive robot (unicycle kinematics, three
zero-order-held commands, tau = 0.5 s, RK4 with 5 substeps, chapter-3 arena) is
perturbed into a TWIN-EXPERIMENT truth plant: an unknown-to-the-model drift
(current) field and a turn-rate (odometry) gain error,

    px' = v cos h + a1(px,py),  a1 =  A sin(2 pi px/W) cos(2 pi py/H)
    py' = v sin h + a2(px,py),  a2 = -A cos(2 pi px/W) sin(2 pi py/H)
    h'  = w (1 + kappa),

with A = 1.0, kappa = 0.10. The nominal model is the plain kinematics. The
current amplitude is deliberately comparable to the lattice scale of chapter 3
(one cell per step): a weaker current would vanish in the cell quantization
(the nominal forward step lands exactly on a cell center), a point quantified
in section 10.2.

A residual network RNN(px,py,sin h,cos h,v,w) -> (dpx,dpy,dh) learns the
PER-STEP correction truth_step - nominal_step on random rollouts, giving the
hybrid one-step map x+ = f_nom(x,u) + RNN(x,u). Network: MLP 6-32-32-3, tanh,
trained by torch (production) and by the own NumPy anchor (cross-platform
reference); both share the SplitMix64 init protocol of chapter 8 so that the
Python, Julia (Flux), and C# (own MLP) implementations agree numerically.

Outputs (results/): residual_test CSVs, drift CSVs (open-loop random-command
drift of the nominal map vs the hybrid map against the truth), the residual
field CSV for the chapter figure, and summary/environment JSON files.

Parallel mode (`parallel W`, W in {1,2,4,8}): chunk-invariant data generation
for the speedup study (section 10.5); median of 3 timed repetitions.
"""
import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[3]

W, H, HEADINGS = 20, 14, 4
TAU = 0.5
V_FWD, V_TURN = 2.0, 0.5
OMEGA = np.pi
N_DATA = 20000
N_DATA_PAR = 2000000
EPOCHS = 300
SEED = 20260704
A_DRIFT = 1.0
KAPPA = 0.10
NSUB = 5

OUT = Path(__file__).resolve().parents[1] / 'results'


def blocked(x, y):
    return (x == 9 and y <= 10 and y != 7) or (x == 14 and y >= 3 and y != 10)


def blocked_vec(cx, cy):
    return ((cx == 9) & (cy <= 10) & (cy != 7)) | ((cx == 14) & (cy >= 3) & (cy != 10))


def wrap(t):
    return (t + np.pi) % (2.0 * np.pi) - np.pi


_M64 = np.uint64((1 << 64) - 1)
_GOLD = np.uint64(0x9E3779B97F4A7C15)
_M1C = np.uint64(0xBF58476D1CE4E5B9)
_M2C = np.uint64(0x94D049BB133111EB)


def seed_states(seed, n, start=0):
    base = np.uint64((seed * 2**32) % (1 << 64))
    return base + np.arange(np.uint64(start + 1), np.uint64(start + n + 1), dtype=np.uint64)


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


def drift(px, py):
    a1 = A_DRIFT * np.sin(2.0 * np.pi * px / W) * np.cos(2.0 * np.pi * py / H)
    a2 = -A_DRIFT * np.cos(2.0 * np.pi * px / W) * np.sin(2.0 * np.pi * py / H)
    return a1, a2


def rhs(S, v, w, truth):
    """S: (n,3) or (3,); v, w: (n,) scalars-broadcast. truth adds the unmodeled terms."""
    if truth:
        a1, a2 = drift(S[..., 0], S[..., 1])
        kk = KAPPA
    else:
        a1 = a2 = 0.0
        kk = 0.0
    return np.stack([v * np.cos(S[..., 2]) + a1,
                     v * np.sin(S[..., 2]) + a2,
                     w * (1.0 + kk)], axis=-1)


def dyn_batch(S, v, w, truth):
    h = TAU / NSUB
    single = (S.ndim == 1)
    S2 = S[None] if single else S
    v2 = np.broadcast_to(np.asarray(v, float).ravel(), (len(S2),))
    w2 = np.broadcast_to(np.asarray(w, float).ravel(), (len(S2),))
    Sn = S2.copy()
    for _ in range(NSUB):
        k1 = rhs(Sn, v2, w2, truth)
        k2 = rhs(Sn + 0.5 * h * k1, v2, w2, truth)
        k3 = rhs(Sn + 0.5 * h * k2, v2, w2, truth)
        k4 = rhs(Sn + h * k3, v2, w2, truth)
        Sn = Sn + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    Sn[..., 2] = wrap(Sn[..., 2])
    return Sn[0] if single else Sn


def collect_data(ntr, seed=SEED, start=0):
    """Random rollouts -> X = (px,py,sin h,cos h,v,w), Y = truth_step - nominal_step.
    Streams are per GLOBAL index (start + i), so any chunking yields identical data."""
    s = seed_states(seed, ntr, start)
    us = []
    for _ in range(5):
        s, u = splitmix_uniforms(s)
        us.append(u)
    px = 0.5 + 19.0 * us[0]
    py = 0.5 + 13.0 * us[1]
    hh = -np.pi + 2.0 * np.pi * us[2]
    v = 0.5 + 1.5 * us[3]
    w = -OMEGA + 2.0 * OMEGA * us[4]
    ok = ~blocked_vec(np.floor(px).astype(int), np.floor(py).astype(int))
    px, py, hh, v, w = px[ok], py[ok], hh[ok], v[ok], w[ok]
    S = np.stack([px, py, hh], axis=1)
    Sn_t = dyn_batch(S, v, w, truth=True)
    Sn_n = dyn_batch(S, v, w, truth=False)
    keep = ~blocked_vec(np.floor(Sn_t[:, 0]).astype(int), np.floor(Sn_t[:, 1]).astype(int))
    S, Sn_t, Sn_n, v, w = S[keep], Sn_t[keep], Sn_n[keep], v[keep], w[keep]
    X = np.stack([S[:, 0], S[:, 1], np.sin(S[:, 2]), np.cos(S[:, 2]), v, w], axis=1)
    Y = Sn_t - Sn_n
    Y[:, 2] = wrap(Y[:, 2])
    return X, Y


def data_chunk(args):
    lo, hi = args
    return collect_data(hi - lo, start=lo)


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
        self.mW = [np.zeros_like(x) for x in self.W]
        self.vW = [np.zeros_like(x) for x in self.W]
        self.mb = [np.zeros_like(x) for x in self.b]
        self.vb = [np.zeros_like(x) for x in self.b]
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


# ---------------- torch residual (the production stack) ----------------
def train_torch(X, Y, epochs, seed, lr=1e-3):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(6, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 3))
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
    Yt = torch.tensor(Y, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for ep in range(epochs):
        pp = perm_rng(len(X), seed * 1000 + ep)
        mb_all = torch.tensor(pp, dtype=torch.long)
        for i0 in range(0, len(X), 512):
            mb = mb_all[i0:i0 + 512]
            opt.zero_grad()
            loss = ((model(Xt[mb]) - Yt[mb]) ** 2).mean()
            loss.backward()
            opt.step()

    def predict(Z):
        with torch.no_grad():
            return model(torch.tensor(Z, dtype=torch.float32)).numpy().astype(np.float64)

    return predict, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='full')
    ap.add_argument('workers', nargs='?', type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.mode == 'ensemble':
        # residual ensembles (section 10.5): E = 4 init seeds on the full train
        # split, then 4 chunk nets on disjoint quarters -- the data-diversity check
        X, Y = collect_data(N_DATA)
        cut = int(0.9 * len(X))
        Xtr, Ytr, Xte, Yte = X[:cut], Y[:cut], X[cut:], Y[cut:]
        covs, zsums, preds = [], [], []
        for i in range(4):
            net_i = regress_train(Xtr, Ytr, EPOCHS, SEED + 1000 + i)
            pi = net_i.forward(Xte)
            preds.append(pi)
            covs.append(1.0 - float(np.mean(np.abs(pi - Yte))) / float(np.mean(np.abs(Yte))))
            zsums.append(float(np.sum(np.abs(pi))))
        spread = 0.0
        for i in range(4):
            for j in range(i + 1, 4):
                spread = max(spread, float(np.max(np.abs(preds[i] - preds[j]))))
        chunk_cov = []
        n_chunks = 4
        for c in range(n_chunks):
            lo, hi = cut * c // n_chunks, cut * (c + 1) // n_chunks
            net_c = regress_train(X[lo:hi], Y[lo:hi], EPOCHS, SEED + 2000 + c)
            pc = net_c.forward(Xte)
            chunk_cov.append(1.0 - float(np.mean(np.abs(pc - Yte))) / float(np.mean(np.abs(Yte))))
        with open(OUT / 'summary_ensemble_python.json', 'w') as f:
            json.dump({'seeds': [SEED + 1000 + i for i in range(4)],
                       'coverage_seeds': covs, 'zsum_seeds': zsums,
                       'spread_max': spread,
                       'coverage_chunks': chunk_cov,
                       'mean_coverage_seeds': float(np.mean(covs)),
                       'mean_coverage_chunks': float(np.mean(chunk_cov))}, f, indent=2)
        print(f'ensemble: coverage per seed {[round(c, 4) for c in covs]}, '
              f'spread_max {spread:.2e}')
        print(f'chunk nets: coverage {[round(c, 4) for c in chunk_cov]}')
        return

    if args.mode == 'parallel':
        # timed chunk-invariant data generation (speedup study of section 10.5)
        workers = max(1, args.workers)
        spans = [(N_DATA_PAR * k // workers, N_DATA_PAR * (k + 1) // workers)
                 for k in range(workers)]
        checksum = None
        times = []
        for _rep in range(3):
            t0 = time.perf_counter()
            with ProcessPoolExecutor(workers) as ex:
                chunks = list(ex.map(data_chunk, spans))
            dt = time.perf_counter() - t0
            times.append(dt)
            allpx = np.concatenate([c[0][:, 0] for c in chunks])
            s = float(np.sum(np.sort(allpx)))
            if checksum is None:
                checksum = s
            assert abs(s - checksum) < 1e-9, 'checksum changed with worker count'
        med = float(np.median(times))
        with open(OUT / f'parallel_data_{workers}_python.json', 'w') as f:
            json.dump({'workers': workers, 'seconds': med, 'checksum': checksum,
                       'samples': [float(t) for t in times],
                       'n_data': N_DATA_PAR}, f, indent=2)
        print(f'workers={workers} seconds={med:.3f} checksum={checksum:.12f}')
        return

    t0 = time.perf_counter()
    X, Y = collect_data(N_DATA)
    cut = int(0.9 * len(X))
    Xtr, Ytr, Xte, Yte = X[:cut], Y[:cut], X[cut:], Y[cut:]
    with open(OUT / 'residual_train_python.csv', 'w') as f:
        f.write('px,py,sinh,cosh,v,w,dpx,dpy,dh\n')
        np.savetxt(f, np.concatenate([Xtr, Ytr], axis=1), delimiter=',', fmt='%.18e')

    predict, _model = train_torch(Xtr, Ytr, EPOCHS, SEED)
    pred = predict(Xte)
    err_res = np.abs(pred - Yte)
    mae_nom = float(np.mean(np.abs(Yte)))          # nominal model error = |residual|
    mae_res = float(np.mean(err_res))
    coverage = 1.0 - mae_res / mae_nom
    # one-step MAE of each map against the truth, in the three components
    pred_own = regress_train(Xtr, Ytr, EPOCHS, SEED).forward(Xte)
    mae_res_own = float(np.mean(np.abs(pred_own - Yte)))
    agree = float(np.max(np.abs(pred - pred_own)))  # torch vs own anchor

    # open-loop drift under the chapter-8 random command stream (SEED + 9)
    s = seed_states(SEED + 9, 180)
    s, u1 = splitmix_uniforms(s)
    s, u2 = splitmix_uniforms(s)
    vv = 0.5 + 1.5 * u1[:60]
    ww = -OMEGA + 2.0 * OMEGA * u2[:60]
    xt = np.array([1.5, 1.5, 0.0])     # truth
    xn = xt.copy()                     # nominal model
    xh = xt.copy()                     # hybrid model
    drift_n, drift_h = [], []
    for k in range(60):
        xt = dyn_batch(xt, vv[k], ww[k], truth=True)
        xn = dyn_batch(xn, vv[k], ww[k], truth=False)
        feat = np.array([[xh[0], xh[1], np.sin(xh[2]), np.cos(xh[2]), vv[k], ww[k]]])
        xh = dyn_batch(xh, vv[k], ww[k], truth=False) + predict(feat)[0]
        drift_n.append(float(np.abs(xt - xn).sum()))
        drift_h.append(float(np.abs(xt - xh).sum()))
    with open(OUT / 'drift_python.csv', 'w') as f:
        f.write('step,drift_nominal,drift_hybrid\n')
        for k in range(60):
            f.write('%d,%.18e,%.18e\n' % (k + 1, drift_n[k], drift_h[k]))

    # learned vs true residual field on a 41 x 29 lattice (heading 0, v = 0, w = 0)
    gx = np.linspace(0.5, 19.5, 41)
    gy = np.linspace(0.5, 13.5, 29)
    GG = np.stack(np.meshgrid(gx, gy, indexing='ij'), axis=-1).reshape(-1, 2)
    Z = np.zeros((len(GG), 6))
    Z[:, 0], Z[:, 1] = GG[:, 0], GG[:, 1]
    Z[:, 3] = 1.0
    Z[:, 4] = V_FWD
    R_true = np.stack(drift(GG[:, 0], GG[:, 1]), axis=1) * TAU
    R_learn = predict(Z)
    with open(OUT / 'field_residual_python.csv', 'w') as f:
        f.write('px,py,true_a1,true_a2,learned_dpx,learned_dpy\n')
        for i in range(len(GG)):
            f.write('%.12e,%.12e,%.12e,%.12e,%.12e,%.12e\n' % (
                GG[i, 0], GG[i, 1], R_true[i, 0], R_true[i, 1],
                R_learn[i, 0], R_learn[i, 1]))

    zsum = float(np.sum(np.abs(pred_own)))
    elapsed = time.perf_counter() - t0
    env = {'python': platform.python_version(), 'numpy': np.__version__,
           'platform': platform.platform(), 'processor': platform.processor(),
           'logical_cpus': __import__('os').cpu_count()}
    with open(OUT / 'summary_python.json', 'w') as f:
        json.dump({'n_data': len(X), 'n_train': cut, 'epochs': EPOCHS,
                   'A_drift': A_DRIFT, 'kappa': KAPPA,
                   'mae_nominal': mae_nom, 'mae_residual': mae_res,
                   'mae_residual_own': mae_res_own, 'coverage': coverage,
                   'torch_vs_own_max_abs': agree,
                   'drift_10_30_60_nominal': [drift_n[9], drift_n[29], drift_n[59]],
                   'drift_10_30_60_hybrid': [drift_h[9], drift_h[29], drift_h[59]],
                   'zsum_own_pred': zsum, 'elapsed_seconds': elapsed,
                   'environment': env}, f, indent=2)
    print(f'residual: nominal MAE {mae_nom:.5f}, hybrid MAE {mae_res:.5f} '
          f'(coverage {coverage:.3f}); torch vs own {agree:.2e}')
    print(f'drift@10/30/60: nominal {drift_n[9]:.2f}/{drift_n[29]:.2f}/{drift_n[59]:.2f} '
          f'hybrid {drift_h[9]:.2f}/{drift_h[29]:.2f}/{drift_h[59]:.2f}')
    print(f'elapsed {elapsed:.1f} s')


if __name__ == '__main__':
    main()
