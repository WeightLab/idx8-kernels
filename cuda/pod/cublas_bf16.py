"""BF16 cuBLAS matvec (torch F.linear, one row of x) on the Llama-8B matrix shapes, for Nsight Compute.

Only the F.linear calls are inside cudaProfilerStart/Stop, so `ncu --profile-from-start off` captures
nothing else. Run with the same shapes as the fused kernel: lm_head 128256x4096 and the layer matrices.
    ncu --profile-from-start off --set full -o OUT python pod/cublas_bf16.py [--json OUT.json]
Also times each shape with CUDA events (no profiler attached when run without ncu).
"""
import argparse, json
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--json"); ap.add_argument("--reps", type=int, default=3)
a = ap.parse_args()
SHAPES = {"lm_head": (128256, 4096), "gate_up": (14336, 4096), "down": (4096, 14336), "q_o": (4096, 4096), "k_v": (1024, 4096)}
torch.manual_seed(0)
ws = {n: torch.randn(*s, dtype=torch.bfloat16, device="cuda") for n, s in SHAPES.items()}
xs = {n: torch.randn(1, s[1], dtype=torch.bfloat16, device="cuda") for n, s in SHAPES.items()}
for n in SHAPES:                                   # warm-up outside the profiled range
    for _ in range(3): F.linear(xs[n], ws[n])
torch.cuda.synchronize()
out = {}
cudart = torch.cuda.cudart()
cudart.cudaProfilerStart()
for n in SHAPES:
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(a.reps): F.linear(xs[n], ws[n])
    t1.record(); torch.cuda.synchronize()
    ms = t0.elapsed_time(t1) / a.reps
    nb = ws[n].numel() * 2
    out[n] = {"shape": SHAPES[n], "ms": ms, "weight_bytes": nb, "GBs": nb / ms / 1e6}
    print(f"{n:8s} {SHAPES[n]} {ms:.4f} ms {nb/ms/1e6:.0f} GB/s", flush=True)
cudart.cudaProfilerStop()
if a.json:
    json.dump({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "reps": a.reps, "shapes": out}, open(a.json, "w"), indent=1)
