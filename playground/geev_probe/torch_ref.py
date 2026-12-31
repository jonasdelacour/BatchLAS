"""Reference timings: torch.linalg.eigvals on the GPU and the CPU, numpy.linalg.eigvals. Best of 3 after a warm-up."""
import time

import numpy as np
import torch

print("torch", torch.__version__, "threads", torch.get_num_threads(), torch.cuda.get_device_name(0))
for n, batch in [(8, 32768), (16, 16384), (32, 8192), (64, 2048), (128, 512), (256, 128)]:
    for dt in (torch.float32, torch.float64, torch.complex64):
        sub = max(8, batch // 32)  # both loop over the matrices: time a part and scale up
        a = torch.randn(sub, n, n, dtype=dt)
        row = [f"n={n:3d} batch={batch:6d} {str(dt)[6:]:9s}"]
        for dev in ("cuda", "cpu"):
            x = a.to(dev)
            best = 1e9
            for r in range(4):
                t0 = time.perf_counter()
                torch.linalg.eigvals(x)
                if dev == "cuda":
                    torch.cuda.synchronize()
                if r:
                    best = min(best, time.perf_counter() - t0)
            row.append(f"torch {dev} {best * batch / sub * 1e3:10.1f} ms")
        x = a.numpy()
        t0 = time.perf_counter()
        np.linalg.eigvals(x)
        row.append(f"numpy {(time.perf_counter() - t0) * batch / sub * 1e3:10.1f} ms")
        print("  ".join(row), flush=True)
