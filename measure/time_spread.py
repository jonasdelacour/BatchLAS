"""How far apart may the sizes of matrices be that share one padded call? Times PR 326's list calls on a GPU.
Run with PYTHONPATH=<build>/python of PR 326. Milliseconds, best of 5 after a warm-up; the cold column is the first call."""
import time

import numpy as np
from batchlas import _sizes
from batchlas import linalg as L

rng = np.random.default_rng(0)


def matrices(sizes):
    out = []
    for n in sizes:
        x = rng.standard_normal((n, n)).astype(np.float32)
        out.append(x @ x.T + n * np.eye(n, dtype=np.float32))
    return out


def once(f):
    start = time.perf_counter()
    f()
    return (time.perf_counter() - start) * 1e3


for low, high, count in [(2, 12, 20000), (4, 32, 10000), (16, 24, 10000), (16, 64, 4000), (32, 128, 1000)]:
    a = matrices(rng.integers(low, high + 1, count))
    b = [np.ones((len(x), 1), np.float32) for x in a]
    for name, f in (("eigh", lambda: L.eigh(a, device="gpu")), ("solve", lambda: L.solve(a, b, device="gpu"))):
        for spread in (1, 1.25, 1.5, 2, 4, 1e9):
            _sizes._SPREAD = spread
            cold = once(f)
            once(f), once(f)
            print(f"{low:3}-{high:<3} x {count:5} {name:5} spread {spread:<6g} cold {cold:8.0f}  warm "
                  f"{min(once(f) for _ in range(5)):8.1f}", flush=True)
