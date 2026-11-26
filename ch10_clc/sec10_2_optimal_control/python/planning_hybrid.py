"""Combined learning-and-control, step 2: minimum-time planning on the hybrid model.

The hybrid one-step map of section 10.1 (nominal kinematics + learned residual
network) defines a MINIMUM-TIME planning problem on the chapter-3 lattice
(20 x 14 cells, 4 headings, three commands). Transitions are computed from the
cell-center representatives: for every free grid state and command the hybrid
map is integrated, the landing state is snapped (cell floor, heading to the
nearest multiple of pi/2), and landings inside blocked cells or outside the
arena are forbidden. Value iteration (the chapter-3 Bellman sweep) yields the
optimal cost-to-go V and the greedy policy. Two planners are compared:

  hybrid planner  -- transitions from f_nom + RNN (knows the drift and the
                     turn-rate error);
  nominal planner -- transitions from f_nom only (ignores them).

Model plans follow the table path (snap-to-snap). Verification on the TWIN
truth plant (the same source as section 10.1):
  open-loop  -- the recorded command program is applied without feedback;
  closed-loop -- the grid policy re-plans from the measured state each step.
An ensemble of 32 random free starts repeats the comparison.

The trained residual is identical to section 10.1 (same data, seed, torch
recipe); this section is self-contained so that any platform can run it alone.

Outputs (results/): value tables and paths CSV, ensemble CSV, summary JSON.
"""
import argparse
import json
import platform
import time
from pathlib import Path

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
EPOCHS = 300
SEED = 20260704
N_STARTS = 32
A_DRIFT = 1.0
KAPPA = 0.10
NSUB = 5
INF = 1e6
MAX_STEPS = 120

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

    return predict


# ---------------- grid, transitions, value iteration ----------------
def idx(x, y, h):
    return (y * W + x) * HEADINGS + h


N = W * H * HEADINGS


def snap_state(s):
    cx, cy = int(np.floor(s[0])), int(np.floor(s[1]))
    ch = int(round(wrap(s[2]) / (np.pi / 2))) % 4
    return cx, cy, ch


def make_predict(hybrid):
    """One-step residual predictor: zero if not hybrid."""
    if not hybrid:
        return lambda Z: np.zeros((len(Z), 3))
    X, Y = collect_data(N_DATA)
    cut = int(0.9 * len(X))
    return train_torch(X[:cut], Y[:cut], EPOCHS, SEED)


def build_table(predict):
    tab = np.full((N, 3), -1, dtype=np.int64)
    for cy in range(H):
        for cx in range(W):
            if (cx, cy) == GOAL_CELL or blocked(cx, cy):
                continue
            for ch in range(HEADINGS):
                I = idx(cx, cy, ch)
                for ci, (v, w) in enumerate(CMDS):
                    s = np.array([cx + 0.5, cy + 0.5, ch * np.pi / 2])
                    Z = np.array([[s[0], s[1], np.sin(s[2]), np.cos(s[2]), v, w]])
                    sn = dyn_batch(s, v, w, truth=False) + predict(Z)[0]
                    ncx, ncy, nch = snap_state(sn)
                    if 0 <= ncx < W and 0 <= ncy < H and not blocked(ncx, ncy):
                        tab[I, ci] = idx(ncx, ncy, nch)
    return tab


def value_iteration(tab):
    V = np.full(N, INF)
    for ch in range(HEADINGS):
        V[idx(GOAL_CELL[0], GOAL_CELL[1], ch)] = 0.0
    for sweep in range(1, N + 1):
        Vn = V.copy()
        for I in range(N):
            cell = I // HEADINGS
            cx, cy = cell % W, cell // W
            if (cx, cy) == GOAL_CELL or blocked(cx, cy):
                continue
            Vn[I] = min(INF, 1 + min((V[q] for q in tab[I] if q >= 0), default=INF))
        if np.array_equal(Vn, V):
            return V, sweep
        V = Vn
    raise RuntimeError('Bellman iteration did not converge')


def policy_cmd(V, tab):
    pol = np.full(N, -1, dtype=np.int64)
    for I in range(N):
        if V[I] >= INF:
            continue
        best, bi = INF, -1
        for ci in range(3):
            q = tab[I, ci]
            if q >= 0 and V[q] < best:
                best, bi = V[q], ci
        pol[I] = bi
    return pol


def plan_commands(pol, tab, x0=START):
    """Follow the table path from x0; return the open-loop command program."""
    cx, cy, ch = int(np.floor(x0[0])), int(np.floor(x0[1])), 0
    ch = int(round(wrap(x0[2]) / (np.pi / 2))) % 4
    cmds = []
    for _ in range(MAX_STEPS):
        if (cx, cy) == GOAL_CELL:
            return cmds, True
        I = idx(cx, cy, ch)
        ci = pol[I] if 0 <= cx < W and 0 <= cy < H and not blocked(cx, cy) else -1
        if ci < 0:
            return cmds, False
        cmds.append(ci)
        q = tab[I, ci]
        ncell = q // HEADINGS
        cx, cy, ch = ncell % W, ncell // W, q % HEADINGS
    return cmds, False


def execute_open_loop(cmds, x0=START):
    s = np.array(x0, dtype=float)
    for k, ci in enumerate(cmds):
        v, w = CMDS[ci]
        s = dyn_batch(s, v, w, truth=True)
        cx, cy = int(np.floor(s[0])), int(np.floor(s[1]))
        if not (0 <= cx < W and 0 <= cy < H) or blocked(cx, cy):
            return s, False, k + 1
    cx, cy, _ = snap_state(s)
    return s, (cx, cy) == GOAL_CELL, len(cmds)


def execute_closed(pol, x0=START, record=None):
    s = np.array(x0, dtype=float)
    if record is not None:
        record.append(s.copy())
    for k in range(MAX_STEPS):
        cx, cy, chh = snap_state(s)
        if (cx, cy) == GOAL_CELL:
            return s, True, k
        if not (0 <= cx < W and 0 <= cy < H) or blocked(cx, cy):
            return s, False, k
        ci = pol[idx(cx, cy, chh)]
        if ci < 0:
            return s, False, k
        v, w = CMDS[ci]
        s = dyn_batch(s, v, w, truth=True)
        if record is not None:
            record.append(s.copy())
    cx, cy, _ = snap_state(s)
    return s, (cx, cy) == GOAL_CELL, MAX_STEPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='full')
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)

    t0 = time.perf_counter()
    predict_h = make_predict(True)
    predict_z = make_predict(False)
    tab_h = build_table(predict_h)
    tab_n = build_table(predict_z)
    tab_diff = int(np.sum(tab_h != tab_n))

    Vh, sw_h = value_iteration(tab_h)
    Vn, sw_n = value_iteration(tab_n)
    pol_h = policy_cmd(Vh, tab_h)
    pol_n = policy_cmd(Vn, tab_n)

    with open(OUT / 'values_python.csv', 'w') as f:
        f.write('state,V_hybrid,V_nominal\n')
        for i in range(N):
            f.write('%d,%.1f,%.1f\n' % (i, Vh[i], Vn[i]))

    b = wge = e = 0
    for I in range(N):
        if Vh[I] < INF and Vn[I] < INF:
            if Vh[I] < Vn[I]:
                b += 1
            elif Vh[I] > Vn[I]:
                wge += 1
            else:
                e += 1

    cmds_h, okm_h = plan_commands(pol_h, tab_h)
    cmds_n, okm_n = plan_commands(pol_n, tab_n)
    s_h, okh, kh = execute_open_loop(cmds_h)
    s_n, okn, kn = execute_open_loop(cmds_n)
    path_h_cl = []
    s_hc, okhc, khc = execute_closed(pol_h, record=path_h_cl)
    path_n_cl = []
    s_nc, oknc, knc = execute_closed(pol_n, record=path_n_cl)
    model_path = []
    cx, cy, ch = int(np.floor(START[0])), int(np.floor(START[1])), 0
    model_path.append([cx + 0.5, cy + 0.5, 0.0])
    for ci in cmds_h:
        q = tab_h[idx(cx, cy, ch), ci]
        ncell = q // HEADINGS
        cx, cy, ch = ncell % W, ncell // W, q % HEADINGS
        model_path.append([cx + 0.5, cy + 0.5, ch * np.pi / 2])

    def save_path(name, rows):
        with open(OUT / name, 'w') as f:
            f.write('px,py,h\n')
            for r in rows:
                f.write('%.18e,%.18e,%.18e\n' % (r[0], r[1], r[2]))

    save_path('path_hybrid_closed_python.csv', path_h_cl)
    save_path('path_nominal_closed_python.csv', path_n_cl)
    save_path('path_hybrid_model_python.csv', model_path)

    # ---- ensemble of random free starts (three sequential streams, ch8 protocol) ----
    st = seed_states(SEED + 4, 3 * N_STARTS)
    st, ua = splitmix_uniforms(st)
    st, ub = splitmix_uniforms(st)
    st, uc = splitmix_uniforms(st)
    rows = []
    ol_h = ol_n = cl_h = cl_n = 0
    steps_h = steps_n = 0
    dgoal_h = dgoal_n = 0.0
    for i in range(N_STARTS):
        s0 = (0.5 + 19.0 * ua[i], 0.5 + 13.0 * ub[i], -np.pi + 2.0 * np.pi * uc[i])
        cx0, cy0 = int(np.floor(s0[0])), int(np.floor(s0[1]))
        if blocked(cx0, cy0) or (cx0, cy0) == GOAL_CELL:
            continue
        cn_, okm1 = plan_commands(pol_n, tab_n, x0=s0)
        ch_, okm2 = plan_commands(pol_h, tab_h, x0=s0)
        _s, o1, _k1 = execute_open_loop(cn_, x0=s0)
        _s, o2, _k2 = execute_open_loop(ch_, x0=s0)
        s3, o3, k3 = execute_closed(pol_n, x0=s0)
        s4, o4, k4 = execute_closed(pol_h, x0=s0)
        d3 = float(np.hypot(s3[0] - (GOAL_CELL[0] + 0.5), s3[1] - (GOAL_CELL[1] + 0.5)))
        d4 = float(np.hypot(s4[0] - (GOAL_CELL[0] + 0.5), s4[1] - (GOAL_CELL[1] + 0.5)))
        ol_n += o1; ol_h += o2; cl_n += o3; cl_h += o4
        steps_n += k3 if o3 else 0
        steps_h += k4 if o4 else 0
        dgoal_n += d3; dgoal_h += d4
        rows.append((i, s0[0], s0[1], s0[2], len(cn_), okm1, len(ch_), okm2,
                     o1, o2, o3, k3, o4, k4))
    with open(OUT / 'ensemble_python.csv', 'w') as f:
        f.write('start,px,py,h,len_nom,okm_nom,len_hyb,okm_hyb,'
                'ol_ok_nom,ol_ok_hyb,cl_ok_nom,cl_steps_nom,cl_ok_hyb,cl_steps_hyb\n')
        for r in rows:
            f.write('%d,%.18e,%.18e,%.18e,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n' % r)

    elapsed = time.perf_counter() - t0
    env = {'python': platform.python_version(), 'numpy': np.__version__,
           'platform': platform.platform(), 'processor': platform.processor()}
    with open(OUT / 'summary_python.json', 'w') as f:
        json.dump({'A_drift': A_DRIFT, 'kappa': KAPPA,
                   'tab_diff': tab_diff, 'tab_total': N * 3,
                   'sweeps_hybrid': sw_h, 'sweeps_nominal': sw_n,
                   'V_start_hybrid': float(Vh[idx(1, 1, 0)]),
                   'V_start_nominal': float(Vn[idx(1, 1, 0)]),
                   'V_better_hybrid': b, 'V_better_nominal': wge, 'V_equal': e,
                   'len_plan_hybrid': len(cmds_h), 'len_plan_nominal': len(cmds_n),
                   'ol_ok_hybrid': int(okh), 'ol_ok_nominal': int(okn),
                   'cl_ok_hybrid': int(okhc), 'cl_steps_hybrid': int(khc),
                   'cl_ok_nominal': int(oknc), 'cl_steps_nominal': int(knc),
                   'ens_open_hybrid': ol_h, 'ens_open_nominal': ol_n,
                   'ens_closed_hybrid': cl_h, 'ens_closed_nominal': cl_n,
                   'ens_steps_hybrid': steps_h, 'ens_steps_nominal': steps_n,
                   'ens_dgoal_hybrid': dgoal_h / max(1, len(rows)),
                   'ens_dgoal_nominal': dgoal_n / max(1, len(rows)),
                   'zsum_values': float(np.sum(Vh[Vh < INF]) + np.sum(Vn[Vn < INF])),
                   'elapsed_seconds': elapsed, 'environment': env}, f, indent=2)
    print(f'tab_diff {tab_diff}/{N*3}; V(START) hybrid {Vh[idx(1,1,0)]:.0f} '
          f'vs nominal {Vn[idx(1,1,0)]:.0f}; V-field {b}/<{wge}/={e}')
    print(f'START closed-loop on truth: hybrid ok={okhc} ({khc} steps), '
          f'nominal ok={oknc} ({knc} steps)')
    print(f'ensemble {len(rows)}: open-loop {ol_h} vs {ol_n}; closed-loop '
          f'{cl_h} vs {cl_n}; steps {steps_h} vs {steps_n}')
    print(f'elapsed {elapsed:.1f} s')


if __name__ == '__main__':
    main()
