# SPDX-License-Identifier: MIT
"""The installed package solves a batch of symmetric eigenproblems as NumPy does."""
import sys

import batchlas
import numpy as np

assert batchlas.__version__ == sys.argv[1], "recipe.yaml and version.hh disagree"

x = np.random.default_rng(0).standard_normal((64, 24, 32))
a = x @ x.transpose(0, 2, 1)
values, vectors = batchlas.syev(a)
scale = np.abs(a).max()
assert np.abs(values - np.linalg.eigvalsh(a)).max() < 1e-12 * scale
assert np.abs(a @ vectors - vectors * values[:, None, :]).max() < 1e-12 * scale
print(batchlas.available_devices())
