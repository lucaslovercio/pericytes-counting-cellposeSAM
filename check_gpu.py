import platform
import time

import torch

# ---------------- Inputs ----------------
MATRIX_SIZE = 4096        # Size of the test matrices for the benchmark
N_REPEATS = 10            # Number of multiplications to time
CHECK_CELLPOSE = True     # Also check which device Cellpose uses
# ----------------------------------------


def time_matmul(device: str) -> float:
    """Return average seconds per matrix multiplication on the given device."""
    a = torch.rand(MATRIX_SIZE, MATRIX_SIZE, device=device)
    b = torch.rand(MATRIX_SIZE, MATRIX_SIZE, device=device)
    _ = a @ b  # Warm-up run
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(N_REPEATS):
        _ = a @ b
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / N_REPEATS


print(f"Python:         {platform.python_version()}")
print(f"PyTorch:        {torch.__version__}  ('+cpu' means CPU-only build)")
print(f"CUDA build:     {torch.version.cuda}  (None means no CUDA support)")
print(f"CUDA available: {torch.cuda.is_available()}")
print()

if torch.cuda.is_available():
    print(f"CUDA devices seen by PyTorch: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} -> {props.name}, {props.total_memory / 1024**3:.1f} GB")
    print()

print("Benchmarking (lower is better)...")
cpu_time = time_matmul("cpu")
print(f"  CPU: {cpu_time * 1000:.1f} ms per multiplication")

if torch.cuda.is_available():
    gpu_time = time_matmul("cuda:0")
    print(f"  GPU: {gpu_time * 1000:.1f} ms per multiplication")
    print(f"  GPU is {cpu_time / gpu_time:.1f}x faster than CPU")
else:
    print("  GPU: not available -> install the CUDA build of PyTorch")
print()

if CHECK_CELLPOSE:
    from cellpose import models

    model = models.CellposeModel(gpu=True)
    print(f"Cellpose model device: {getattr(model, 'device', 'unknown')}")
