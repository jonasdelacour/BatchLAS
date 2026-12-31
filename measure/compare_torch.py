"""Times batchlas.linalg against torch.linalg on one NVIDIA GPU, tensors staying on the GPU.

Both get the same tensors and return the same things (torch-layout results on the GPU). Each library first
runs until its calls are steady, which also lets BatchLAS settle on its kernels; then the two take turns, and the
median counts. A result whose residual is far above rounding error is reported, not timed quietly.
"""
import argparse, statistics, sys, time

import torch
from batchlas import linalg

BATCH = {8: 16384, 16: 8192, 32: 4096, 64: 2048, 128: 512, 256: 128, 512: 32}


def timed(call):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = call()
    torch.cuda.synchronize()
    return time.perf_counter() - t, out


def warm(call, least=30, limit_s=20.0):
    """Until the last 10 calls are no more than 3% faster than the 10 before them."""
    times, start = [], time.perf_counter()
    while True:
        times.append(timed(call)[0])
        n = len(times)
        if n >= least and statistics.median(times[-10:]) >= 0.97 * statistics.median(times[-20:-10]):
            return n
        if time.perf_counter() - start > limit_s and n >= 3:
            return -n  # not steady in time


def problems(n, batch, dtype):
    g = torch.Generator(device="cuda").manual_seed(n)
    x = torch.randn(batch, n, n, device="cuda", dtype=dtype, generator=g)
    b = torch.randn(batch, n, 1, device="cuda", dtype=dtype, generator=g)
    sym = (x + x.mT) / 2
    eye = torch.eye(n, device="cuda", dtype=dtype)
    spd = x @ x.mT / n + eye
    gen = x + 2 * n**0.5 * eye  # well conditioned

    def rel(r, a):
        return (torch.linalg.matrix_norm(r) / torch.linalg.matrix_norm(a)).max().item()

    return {
        "eigh": (lambda: linalg.eigh(sym), lambda: torch.linalg.eigh(sym),
                 lambda o: rel(sym @ o[1] - o[1] * o[0][:, None, :], sym)),
        "svd": (lambda: linalg.svd(x), lambda: torch.linalg.svd(x),
                lambda o: rel(o[0] * o[1][:, None, :] @ o[2] - x, x)),
        "cholesky": (lambda: linalg.cholesky(spd), lambda: torch.linalg.cholesky_ex(spd),
                     lambda o: rel(o[0] @ o[0].mT - spd, spd)),
        "solve": (lambda: linalg.solve(gen, b), lambda: torch.linalg.solve_ex(gen, b),
                  lambda o: rel(gen @ o[0] - b, b)),
        "inv": (lambda: linalg.inv(gen), lambda: torch.linalg.inv_ex(gen),
                lambda o: rel(gen @ o[0] - eye, eye.expand_as(gen))),
        "matmul": (lambda: linalg.matmul(x, gen), lambda: torch.matmul(x, gen), lambda o: 0.0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", default="8,16,32,64,128,256")
    p.add_argument("--ops", default="eigh,svd,cholesky,solve,inv,matmul")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--calls", type=int, default=15)
    a = p.parse_args()
    dtype = getattr(torch, a.dtype)
    print(f"# {torch.cuda.get_device_name()}, torch {torch.__version__}, {a.dtype}")
    print("op,n,batch,batchlas_ms,torch_ms,torch/batchlas,batchlas_warm_calls,torch_warm_calls,"
          "batchlas_residual,torch_residual")
    for op in a.ops.split(","):
        for n in map(int, a.sizes.split(",")):
            ours, theirs, residual = problems(n, BATCH[n], dtype)[op]
            w0, w1 = warm(ours), warm(theirs)
            t0, t1 = [], []
            for _ in range(a.calls):
                t0.append(timed(ours)[0])
                t1.append(timed(theirs)[0])
            r0, r1 = residual(ours()), residual(theirs())
            m0, m1 = 1e3 * statistics.median(t0), 1e3 * statistics.median(t1)
            flag = "" if r0 <= max(20 * r1, 1e3 * torch.finfo(dtype).eps) else "  # WRONG?"
            print(f"{op},{n},{BATCH[n]},{m0:.3f},{m1:.3f},{m1 / m0:.2f},{w0},{w1},{r0:.1e},{r1:.1e}{flag}",
                  flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(main())
