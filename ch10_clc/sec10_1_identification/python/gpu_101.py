"""GPU variant of the sec10_1 data-generation kernel (2,000,000 rollout rows).

Same deterministic kernel as residual_identification.py -- per-global-row
SplitMix64 streams, RK4 with 5 substeps of the truth and nominal dynamics,
blocked-cell masks -- evaluated as one batched tensor computation on the CUDA
GPU. The 64-bit integer streams run in torch int64 with logical right shifts
(mask applied after the arithmetic shift); the first uniforms of the chain are
asserted bit-identical to the numpy uint64 reference implementation, so the
RNG port itself is verified, not assumed. The floating-point transcendentals
on the GPU differ from libm by ulps, so the sorted-sum checksum of the px
column is recorded per dtype (fp64/fp32) as a measured value, not asserted.

Protocol per dtype: one warmup + three timed repetitions, median reported;
torch.cuda.synchronize() brackets every timed repetition.

Run:  python gpu_101.py [rows]
Writes results/gpu_101_python.csv (dtype,seconds_median,seconds_s1,seconds_s2,
seconds_s3,checksum,rows).
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import residual_identification as ref   # constants + uint64 CPU reference chain

DEV = "cuda"
N_ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else ref.N_DATA_PAR

M64 = -1                      # int64 full mask (bit pattern of all ones)
GOLD = 0x9E3779B97F4A7C15
M1C = 0xBF58476D1CE4E5B9
M2C = 0x94D049BB133111EB


def _shr(x, k):
    """Logical (unsigned) right shift on an int64 tensor."""
    return (x >> k) & ((1 << (64 - k)) - 1)


def splitmix_round(s):
    """One SplitMix64 mix round: s -> advanced state s1 = s + GOLD, z = mix(s1)."""
    s1 = (s + GOLD) & M64
    z = s1
    z = (z ^ _shr(z, 30)) * M1C & M64
    z = (z ^ _shr(z, 27)) * M2C & M64
    z = z ^ _shr(z, 31)
    return s1, z


def uniforms_from(z):
    return (torch.bitwise_right_shift(z, 11) & ((1 << 53) - 1)).to(torch.float64) / 2.0**53


def blocked_torch(cx, cy):
    return ((cx == 9) & (cy <= 10) & (cy != 7)) | ((cx == 14) & (cy >= 3) & (cy != 10))


def wrap_torch(t):
    return (t + torch.pi) % (2.0 * torch.pi) - torch.pi


def rhs(S, v, w, truth):
    if truth:
        a1 = ref.A_DRIFT * torch.sin(2.0 * torch.pi * S[..., 0] / ref.W) * \
            torch.cos(2.0 * torch.pi * S[..., 1] / ref.H)
        a2 = -ref.A_DRIFT * torch.cos(2.0 * torch.pi * S[..., 0] / ref.W) * \
            torch.sin(2.0 * torch.pi * S[..., 1] / ref.H)
        kk = ref.KAPPA
    else:
        a1 = a2 = torch.zeros_like(S[..., 0])
        kk = 0.0
    return torch.stack([v * torch.cos(S[..., 2]) + a1,
                        v * torch.sin(S[..., 2]) + a2,
                        w * (1.0 + kk)], dim=-1)


def collect_data_gpu(ntr, seed=ref.SEED, start=0, dtype=torch.float64):
    base = (seed * 2**32) % (1 << 64)
    states = (base + torch.arange(start + 1, start + ntr + 1, dtype=torch.int64, device=DEV)) & M64
    us = []
    for _ in range(5):
        states, z = splitmix_round(states)
        us.append(uniforms_from(z).to(dtype))
    px = 0.5 + 19.0 * us[0]
    py = 0.5 + 13.0 * us[1]
    hh = -torch.pi + 2.0 * torch.pi * us[2]
    v = 0.5 + 1.5 * us[3]
    w = -ref.OMEGA + 2.0 * ref.OMEGA * us[4]
    ok = ~blocked_torch(torch.floor(px).to(torch.int64), torch.floor(py).to(torch.int64))
    S = torch.stack([px[ok], py[ok], hh[ok]], dim=1)
    v, w = v[ok], w[ok]

    h = ref.TAU / ref.NSUB
    Sn_t = S.clone()
    Sn_n = S.clone()
    for _ in range(ref.NSUB):
        for target, truth in ((Sn_t, True), (Sn_n, False)):
            k1 = rhs(target, v, w, truth)
            k2 = rhs(target + 0.5 * h * k1, v, w, truth)
            k3 = rhs(target + 0.5 * h * k2, v, w, truth)
            k4 = rhs(target + h * k3, v, w, truth)
            target.add_(h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0)
    Sn_t[..., 2] = wrap_torch(Sn_t[..., 2])
    Sn_n[..., 2] = wrap_torch(Sn_n[..., 2])

    keep = ~blocked_torch(torch.floor(Sn_t[:, 0]).to(torch.int64),
                          torch.floor(Sn_t[:, 1]).to(torch.int64))
    px_keep = S[keep, 0]
    return px_keep


def verify_rng():
    """First-round uniforms for states 1..5 must match the uint64 reference bit-for-bit."""
    _, ref_u = ref.splitmix_uniforms(ref.seed_states(ref.SEED, 5))
    states = ((ref.SEED * 2**32) % (1 << 64) +
              torch.arange(1, 6, dtype=torch.int64, device=DEV)) & M64
    _, z = splitmix_round(states)
    got = uniforms_from(z).cpu().numpy()
    assert np.allclose(got, ref_u, rtol=0.0, atol=0.0), (got, ref_u)
    # integer-chain wraparound sanity: mul must wrap modulo 2^64 like uint64
    probe = 0xDEADBEEFCAFEBABE - (1 << 64)          # the same bits as signed int64
    z_t = torch.tensor([probe], dtype=torch.int64, device=DEV)
    z_t = ((z_t ^ _shr(z_t, 30)) * M1C) & M64
    z_np = np.uint64(0xDEADBEEFCAFEBABE)
    z_np = (z_np ^ (z_np >> np.uint64(30))) * np.uint64(M1C)
    assert (z_t.item() & (1 << 64) - 1) == int(z_np), "int64 mul does not wrap"


def main():
    assert torch.cuda.is_available()
    verify_rng()
    print(f"GPU kernel verified against the uint64 reference chain; rows={N_ROWS}")

    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, dtype in (("fp64", torch.float64), ("fp32", torch.float32)):
        times = []
        chk = None
        for rep in range(4):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            px = collect_data_gpu(N_ROWS, dtype=dtype)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            if rep == 0:
                continue  # warmup
            times.append(dt)
            chk = float(torch.sort(px).values.to(torch.float64).sum().item())
        med = statistics.median(times)
        rows.append((label, f"{med:.6f}", *(f"{t:.6f}" for t in times), f"{chk:.12f}", N_ROWS))
        print(f"  {label}: median {med:.3f} s, checksum {chk:.12f}")
    with (dest / "gpu_101_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("dtype", "seconds_median", "seconds_s1", "seconds_s2",
                    "seconds_s3", "checksum", "rows"))
        w.writerows(rows)
    print("wrote", dest / "gpu_101_python.csv")


if __name__ == "__main__":
    main()
