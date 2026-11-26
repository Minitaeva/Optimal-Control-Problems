"""Combined learning-and-control, step 4: the same pipeline for the CSTR.

Twin experiment on the chapter-3/5/6 reactor (dimensionless, Ts = 0.1 s,
RK4 with 4 substeps per control period). The truth plant multiplies the
nominal kinetics by an unmodeled smooth correction

    r_true = r * m(c,T),   m(c,T) = 1 + B sin(pi c) sin(pi (T-1)/0.5),  B = 0.25,

which vanishes at c in {0,1} and at T = 1 (a bell-shaped kinetics
misdetection around the operating tube). A residual network
RNN(c,T,u) -> (dc,dT) learns the PERIOD-MAP correction
truth_step - nominal_step; the hybrid map is x+ = f_nom(x,u) + RNN(x,u).

Network: MLP 3-48-48-2 (tanh), 600 epochs, torch (production) and the own
NumPy f64 anchor (cross-platform reference; ch8 init/batching protocol).

Optimal control problem on the hybrid model: fixed tf = 10 s, N = 40
piecewise-constant controls, quadratic tracking to XB = (0.7, 1.15) with
0.05*u^2 effort, box |u| <= 0.4 (no temperature ceiling in this section).
The OCP INNER LOOP uses the own f64 anchor on every platform (the production
f32 nets agree with it to ~4e-5 per component; the anchor makes the
cross-platform OCP agreement tight). Production solver: scipy SLSQP with the
deterministic two-start protocol (zeros and full-heat); Julia solves the same
program with JuMP/Ipopt and C# with the chapter-5 interior-point Newton
engine. Both winning programs are applied OPEN-LOOP to the truth plant.

Outputs (results/): residual_train/field CSVs, traj_ocp_{hybrid,nominal}
CSVs, summary_ident/ocp JSONs. Parallel mode (`parallel W`): chunk-invariant
data generation for the section-10.5 speedup study.
"""
import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).parents[3]

TS = 0.1
NSUB = 4
USAT = 0.4
XB = np.array([0.7, 1.15])
TF = 10.0
NOC = 40
N_DATA = 20000
N_DATA_PAR = 2000000
EPOCHS = 600
HID = 48
SEED = 20260704
B_KIN = 0.25
PD = TF / NOC          # the OCP control period: 0.25 s

OUT = Path(__file__).resolve().parents[1] / 'results'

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


def mult(c, T):
    return 1.0 + B_KIN * np.sin(np.pi * c) * np.sin(np.pi * (T - 1.0) / 0.5)


def rhs(x, u, truth):
    c, T = x
    r = 3.0 / 7.0 * c * np.exp(3.0 * (1.0 / 1.15 - 1.0 / T))
    if truth:
        r = r * mult(c, T)
    return np.array([1.0 - c - r, 1.0 - T + 0.5 * r + u])


def rk4(x, u, dt, truth):
    h = dt / NSUB
    xn = np.array(x, dtype=float)
    for _ in range(NSUB):
        k1 = rhs(xn, u, truth)
        k2 = rhs(xn + 0.5 * h * k1, u, truth)
        k3 = rhs(xn + 0.5 * h * k2, u, truth)
        k4 = rhs(xn + h * k3, u, truth)
        xn = xn + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return xn


def collect_data(ntr, seed=SEED, start=0):
    """Random (c,T,u) -> X, Y = truth_period_map - nominal_period_map.
    Streams are per GLOBAL index (start + i), so any chunking yields identical data."""
    s = seed_states(seed, ntr, start)
    us = []
    for _ in range(3):
        s, u = splitmix_uniforms(s)
        us.append(u)
    c = 0.15 + 0.90 * us[0]
    T = 0.95 + 0.50 * us[1]
    u = -USAT + 2 * USAT * us[2]
    X, Y = [], []
    for i in range(ntr):
        xi = np.array([c[i], T[i]])
        Sn_t = rk4(xi, u[i], PD, truth=True)
        if not (0.02 < Sn_t[0] < 1.18 and 0.8 < Sn_t[1] < 1.75):
            continue
        Sn_n = rk4(xi, u[i], PD, truth=False)
        X.append([c[i], T[i], u[i]])
        Y.append([Sn_t[0] - Sn_n[0], Sn_t[1] - Sn_n[1]])
    return np.array(X), np.array(Y)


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
    net = OwnMLP(X.shape[1], HID, Y.shape[1], seed)
    for ep in range(epochs):
        pp = perm_rng(len(X), seed * 1000 + ep)
        for i0 in range(0, len(X), 512):
            mb = pp[i0:i0 + 512]
            out = net.forward(X[mb])
            gw, gb = net.backward(2.0 * (out - Y[mb]) / len(mb))
            net.adam_step(gw, gb, lr=lr)
    return net


def train_torch(X, Y, epochs, seed, lr=1e-3):
    import torch
    torch.set_num_threads(2)
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, HID), torch.nn.Tanh(),
        torch.nn.Linear(HID, HID), torch.nn.Tanh(),
        torch.nn.Linear(HID, 2))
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
            loss = ((model(Xt[mb]) - Yt[mb]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()

    def predict(Z):
        with torch.no_grad():
            return model(torch.tensor(Z, dtype=torch.float32)).numpy().astype(np.float64)

    return predict


# ---------------- the OCP on the hybrid / nominal model ----------------
def make_rollout(net):
    def rollout(x0, us, hybrid):
        dt = TF / NOC
        xs = np.empty((NOC + 1, 2))
        xs[0] = x0
        for k in range(NOC):
            xn = rk4(xs[k], us[k], PD, truth=False)
            if hybrid:
                xn = xn + net.forward(np.array([[xs[k][0], xs[k][1], us[k]]]))[0]
            xs[k + 1] = xn
        return xs
    return rollout


def solve_ocp(rollout, hybrid, verbose=False):
    dt = TF / NOC

    def cost(us):
        xs = rollout(x0, us, hybrid)
        return dt * sum(float((xs[k] - XB) @ (xs[k] - XB)) for k in range(NOC)) \
            + 0.05 * dt * float(us @ us)

    best = None
    for us0 in (np.zeros(NOC), np.full(NOC, USAT)):
        res = minimize(cost, us0, method="SLSQP", bounds=[(-USAT, USAT)] * NOC,
                       options={"ftol": 1e-9, "maxiter": 200})
        if verbose:
            print(f"  hybrid={hybrid} start J={cost(np.asarray(us0)):.5f} "
                  f"-> J={res.fun:.7f} nit={res.nit}")
        if best is None or res.fun < best.fun:
            best = res
    return best.x, best.fun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='full')
    ap.add_argument('workers', nargs='?', type=int, default=1)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    if args.mode == 'parallel':
        workers = max(1, args.workers)
        spans = [(N_DATA_PAR * k // workers, N_DATA_PAR * (k + 1) // workers)
                 for k in range(workers)]
        checksum = None
        times = []
        for _rep in range(3):
            t0 = time.perf_counter()
            with ProcessPoolExecutor(workers) as ex:
                chunks = list(ex.map(data_chunk, spans))
            times.append(time.perf_counter() - t0)
            allc = np.concatenate([ch[0][:, 0] for ch in chunks])
            s = float(np.sum(np.sort(allc)))
            if checksum is None:
                checksum = s
            assert abs(s - checksum) < 1e-9, 'checksum changed with worker count'
        med = float(np.median(times))
        with open(OUT / f'parallel_data_{workers}_python.json', 'w') as f:
            json.dump({'workers': workers, 'seconds': med, 'checksum': checksum,
                       'n_data': N_DATA_PAR}, f, indent=2)
        print(f'workers={workers} seconds={med:.3f} checksum={checksum:.12f}')
        return

    t0 = time.perf_counter()
    X, Y = collect_data(N_DATA)
    cut = int(0.9 * len(X))
    Xtr, Ytr, Xte, Yte = X[:cut], Y[:cut], X[cut:], Y[cut:]
    with open(OUT / 'residual_train_python.csv', 'w') as f:
        f.write('c,T,u,dc,dT\n')
        np.savetxt(f, np.concatenate([Xtr, Ytr], axis=1), delimiter=',', fmt='%.18e')

    predict_t = train_torch(Xtr, Ytr, EPOCHS, SEED)
    net = regress_train(Xtr, Ytr, EPOCHS, SEED)
    pred_t = predict_t(Xte)
    pred_o = net.forward(Xte)
    mae_nom = float(np.mean(np.abs(Yte)))
    mae_res_t = float(np.mean(np.abs(pred_t - Yte)))
    mae_res_o = float(np.mean(np.abs(pred_o - Yte)))
    agree = float(np.max(np.abs(pred_t - pred_o)))
    with open(OUT / 'residual_test_python.csv', 'w') as f:
        f.write('c,T,u,dc,dT\n')
        np.savetxt(f, np.concatenate([Xte, Yte], axis=1), delimiter=',', fmt='%.18e')

    # learned vs true dT residual on a (c,T) grid at u = 0 (figure)
    gc = np.linspace(0.2, 1.0, 33)
    gT = np.linspace(0.95, 1.45, 33)
    rows = []
    for ci in gc:
        for Ti in gT:
            xi = np.array([ci, Ti])
            st = rk4(xi, 0.0, PD, truth=True)
            sn = rk4(xi, 0.0, PD, truth=False)
            ldT = net.forward(np.array([[ci, Ti, 0.0]]))[0][1]
            rows.append((ci, Ti, st[1] - sn[1], ldT))
    with open(OUT / 'field_residual_python.csv', 'w') as f:
        f.write('c,T,true_dT,learned_dT\n')
        for r in rows:
            f.write('%.12e,%.12e,%.12e,%.12e\n' % r)

    # ---- OCP on the hybrid and the nominal model (own f64 anchor in the loop) ----
    global x0
    x0 = np.array([0.9, 1.0])
    rollout = make_rollout(net)
    us_h, Jm_h = solve_ocp(rollout, True)
    us_n, Jm_n = solve_ocp(rollout, False)

    def apply_truth(us):
        dt = TF / NOC
        xs = np.empty((NOC + 1, 2))
        xs[0] = x0
        for k in range(NOC):
            xs[k + 1] = rk4(xs[k], us[k], PD, truth=True)
        return xs

    def truth_J(us, xs):
        dt = TF / NOC
        return dt * sum(float((xs[k] - XB) @ (xs[k] - XB)) for k in range(NOC)) \
            + 0.05 * dt * float(us @ us)

    xs_h = apply_truth(us_h)
    xs_n = apply_truth(us_n)
    Jt_h = truth_J(us_h, xs_h)
    Jt_n = truth_J(us_n, xs_n)

    for tag, us, xs in (('hybrid', us_h, xs_h), ('nominal', us_n, xs_n)):
        dt = TF / NOC
        with open(OUT / f'traj_ocp_{tag}_python.csv', 'w') as f:
            f.write('time,c,T,u\n')
            for k in range(NOC + 1):
                uk = us[k] if k < NOC else 0.0
                f.write('%.12e,%.12e,%.12e,%.12e\n' % (k * dt, xs[k, 0], xs[k, 1], uk))

    elapsed = time.perf_counter() - t0
    env = {'python': platform.python_version(), 'numpy': np.__version__,
           'scipy': __import__('scipy').__version__,
           'platform': platform.platform(), 'processor': platform.processor()}
    with open(OUT / 'summary_ident_python.json', 'w') as f:
        json.dump({'n_data': len(X), 'n_train': cut, 'epochs': EPOCHS, 'hid': HID,
                   'B_kin': B_KIN, 'period': PD, 'mae_nominal': mae_nom,
                   'mae_residual_torch': mae_res_t, 'mae_residual_own': mae_res_o,
                   'coverage_torch': 1 - mae_res_t / mae_nom,
                   'coverage_own': 1 - mae_res_o / mae_nom,
                   'torch_vs_own_max_abs': agree,
                   'zsum_own_pred': float(np.sum(np.abs(pred_o))),
                   'elapsed_seconds': elapsed, 'environment': env}, f, indent=2)
    with open(OUT / 'summary_ocp_python.json', 'w') as f:
        json.dump({'J_model_hybrid': float(Jm_h), 'J_model_nominal': float(Jm_n),
                   'J_truth_hybrid': Jt_h, 'J_truth_nominal': Jt_n,
                   'term_err_hybrid': [float(xs_h[-1][0] - XB[0]), float(xs_h[-1][1] - XB[1])],
                   'term_err_nominal': [float(xs_n[-1][0] - XB[0]), float(xs_n[-1][1] - XB[1])],
                   'zsum_us': float(np.sum(us_h) + np.sum(us_n)),
                   'environment': env}, f, indent=2)
    print(f'residual: nominal MAE {mae_nom:.6f}, torch {mae_res_t:.6f} '
          f'(coverage {1-mae_res_t/mae_nom:.3f}), own {mae_res_o:.6f} '
          f'(coverage {1-mae_res_o/mae_nom:.3f}); torch vs own {agree:.2e}')
    print(f'OCP model J: hybrid {Jm_h:.6f}, nominal {Jm_n:.6f}')
    print(f'OCP truth J: hybrid {Jt_h:.6f}, nominal {Jt_n:.6f}')
    print(f'terminal err: hybrid ({xs_h[-1][0]-XB[0]:+.4f},{xs_h[-1][1]-XB[1]:+.4f}), '
          f'nominal ({xs_n[-1][0]-XB[0]:+.4f},{xs_n[-1][1]-XB[1]:+.4f})')
    print(f'elapsed {elapsed:.1f} s')


if __name__ == '__main__':
    main()
