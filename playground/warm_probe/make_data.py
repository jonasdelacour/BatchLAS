"""TEMPORARY. python make_data.py GEO.xyz OUT.bin [displacement in Angstrom]: the reduced matrices of one GFN2 run."""
import glob, os, sys
import numpy as np, scipy.linalg as sl
from tblite.interface import Calculator

geo, out = sys.argv[1], sys.argv[2]
disp = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
Z = {"H": 1, "C": 6, "N": 7, "O": 8}
rows = [r.split() for r in open(geo).read().splitlines()[2:] if r.strip()]
num = np.array([Z[r[0]] for r in rows]); x = np.array([[float(v) for v in r[1:4]] for r in rows])
d = np.random.default_rng(11).standard_normal(x.shape); d /= np.sqrt((d**2).sum(1).mean())
def run(pos, seed=None):
    c = Calculator("GFN2-xTB", num, pos / 0.529177210903); c.set("verbosity", 0)
    r = c.singlepoint(seed); mats = []
    for f in sorted(glob.glob(os.environ["GVDUMP"] + ".*")):
        v = np.fromfile(f); os.remove(f); n = int(v[0]); A = v[2:2 + n * n].reshape(n, n).T; B = v[2 + n * n:].reshape(n, n).T
        if v[1] > 0: H = np.triu(A) + np.triu(A, 1).T; L = np.triu(B).T
        else: H = np.tril(A) + np.tril(A, -1).T; L = np.tril(B)
        Y = sl.solve_triangular(L, H, lower=True); Y = sl.solve_triangular(L, Y.T, lower=True); mats.append((Y + Y.T) / 2)
    return r, mats
r, m = run(x)
if disp: m = [m[-1]] + run(x + disp * d, r)[1]      # first matrix: the converged one of the old geometry
with open(out, "wb") as f:
    np.array([len(m[0]), len(m)], np.int32).tofile(f); np.array(m, np.float32).tofile(f)
print(out, "n", len(m[0]), "matrices", len(m))
