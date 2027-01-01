# SPDX-License-Identifier: MIT
"""``python -m batchlas``: solve a small batch on every device, and say why a GPU is not used.

Exit status 0 means that everything found works; 1 means that something needs fixing.
"""
import ctypes
import os
import sys

import numpy as np

import batchlas
from batchlas import linalg
from batchlas._quiet import nvidia_card_absent

# Each can hide a GPU from the library.
_FILTERS = ("CUDA_VISIBLE_DEVICES", "ACPP_VISIBILITY_MASK", "ONEAPI_DEVICE_SELECTOR")


def solve_on(device: str) -> str | None:
    """None if ``device`` solves 1000 eigenproblems correctly, else what went wrong."""
    x = np.random.default_rng(0).standard_normal((1000, 16, 16)).astype(np.float32)
    a = x + x.transpose(0, 2, 1)
    try:
        w, v, info = linalg.eigh(a, device=device)
    except Exception as error:  # whatever it is, the user should read it
        return f"{type(error).__name__}: {error}"
    if info.any() or not np.abs(a @ v - v * w[:, None, :]).max() < 1e-3:
        return "wrong results"
    return None


def cuda_driver() -> int | None:
    """The CUDA version of the NVIDIA driver, such as 13000 for 13.0; None if it can't be loaded."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    version = ctypes.c_int(0)
    driver.cuDriverGetVersion(ctypes.byref(version))
    return version.value


def why_no_gpu() -> tuple[str, bool]:
    """Why no GPU is listed, and whether that is something to fix."""
    if not batchlas.compiled_features()["has_gpu_backend"]:
        return "this build of BatchLAS has no GPU support", False
    if nvidia_card_absent():
        return "this computer has no NVIDIA card", False
    hidden = [f"{name}={os.environ[name]}" for name in _FILTERS if name in os.environ]
    if hidden:
        return "none visible; it may be hidden by " + ", ".join(hidden), True
    version = cuda_driver()
    if version is None:
        return "no NVIDIA driver could be loaded (libcuda.so.1); install one, or start the container with GPUs", True
    return (f"the NVIDIA driver is for CUDA {version // 1000}.{version % 1000 // 10}, but no GPU is usable; "
            "a build with CUDA 13 needs driver 580 or newer"), True


def main() -> int:
    features = batchlas.compiled_features()
    print(f"BatchLAS {batchlas.__version__} ({features['sycl_implementation']}, "
          f"backends: {', '.join(features['backends'][1:])})")
    devices = batchlas.available_devices()
    names = {f"gpu:{i}": d["name"] for i, d in enumerate(d for d in devices if d["type"] == "gpu")}
    names.update({"cpu": d["name"] for d in devices if d["type"] == "cpu"})
    fine = True
    for device, name in names.items():
        problem = solve_on(device)
        fine = fine and problem is None
        print(f"  {device}: {name}: {'works' if problem is None else problem}")
    if not any(device.startswith("gpu") for device in names):
        reason, fixable = why_no_gpu()
        fine = fine and not fixable
        print(f"  gpu: not used: {reason}")
    return 0 if fine else 1


if __name__ == "__main__":
    sys.exit(main())
