"""GPU epoch timing for the chapter-8 MLP workload (torch on CUDA).

The exact Table 8.4 timing workload -- MLP 3-32-32-1, 20000x3 inputs,
batch 1024, 20 Adam epochs (lr 1e-3) -- moved to the CUDA device of the
host-2 GPU (NVIDIA GeForce RTX 5080 Laptop). Data and the per-epoch
permutation streams are produced on the CPU exactly as in the host-1 timing
mode (numpy default_rng seeds 0/1; the actor_critic perm_rng SplitMix64
shuffles), then the training loop runs on the GPU.

Protocol: one warmup pass + three timed repetitions of the full 20-epoch set,
median reported, torch.cuda.synchronize() brackets. The recorded
allow_tf32 flag documents the matmul precision mode in force.

Run:  python gpu_epochs.py
Writes results/gpu_82_python.csv (stack,dtype,seconds_median,seconds_s1,
seconds_s2,seconds_s3,allow_tf32).
"""
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import actor_critic as ref   # perm_rng + workload conventions

DEV = "cuda"


def train_cuda(X, y, epochs=20, batch=1024, lr=1e-3):
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 32), torch.nn.Tanh(),
        torch.nn.Linear(32, 1)).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    yt = torch.tensor(y, dtype=torch.float32, device=DEV).unsqueeze(1)
    for ep in range(epochs):
        pp = ref.perm_rng(len(X), ep)
        mb_all = torch.tensor(pp, dtype=torch.long, device=DEV)
        for i0 in range(0, len(X), batch):
            mb = mb_all[i0:i0 + batch]
            opt.zero_grad()
            ((model(Xt[mb]) - yt[mb]) ** 2).mean().backward()
            opt.step()
    return model


def main():
    assert torch.cuda.is_available()
    tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    X = np.random.default_rng(0).standard_normal((20000, 3))
    y = np.random.default_rng(1).standard_normal(20000)

    train_cuda(X, y)  # warmup (JIT + allocator)
    times = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        train_cuda(X, y)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)

    dest = Path(__file__).resolve().parents[1] / "results"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "gpu_82_python.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("stack", "dtype", "seconds_median", "seconds_s1",
                    "seconds_s2", "seconds_s3", "allow_tf32"))
        w.writerow(("PyTorch CUDA " + torch.cuda.get_device_name(0), "fp32",
                    f"{med:.4f}", *(f"{t:.4f}" for t in times), tf32))
    print(f"PyTorch CUDA epoch set (20 epochs): median {med:.3f} s "
          f"(samples {', '.join(f'{t:.3f}' for t in times)}), allow_tf32={tf32}")
    print("wrote", dest / "gpu_82_python.csv")


if __name__ == "__main__":
    main()
