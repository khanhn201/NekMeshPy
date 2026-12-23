"""fluid | solid walls of the final mesh against the walls the stack was built with: every wall node of assembled_r
(before the boundary layer) must still lie on that wall in the final mesh -- the layer and the repairs may slide a
node along its wall, never off it.
usage: wallcheck.py assembled_r.pkl msre_r3_o2.pkl   (exit 1 when a node is more than WALL_TOL mm off its wall)"""
import os, sys, pickle, collections
import numpy as np
from nekmeshpy.hexmesh import smoother as hs
FACES = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
TOL = float(os.environ.get("WALL_TOL", "0.01"))


def bilinear_surface(X, F, n=8):
    """the bilinear faces F (K,4) of X, each cut n x n and every piece into two triangles: a triangle surface within
    the faces' own warp / n^2 of them, whichever diagonal a mesher took."""
    t = np.linspace(0, 1, n + 1); u, v = np.meshgrid(t, t, indexing="ij"); u, v = u.ravel(), v.ravel()
    P = (((1 - u) * (1 - v))[None, :, None] * X[F[:, 0]][:, None]
         + (u * (1 - v))[None, :, None] * X[F[:, 1]][:, None] + (u * v)[None, :, None] * X[F[:, 2]][:, None] + ((1 - u) * v)[None, :, None] * X[F[:, 3]][:, None])
    g = np.arange((n + 1) ** 2).reshape(n + 1, n + 1); a, b, c, d = g[:-1, :-1].ravel(), g[1:, :-1].ravel(), g[1:, 1:].ravel(), g[:-1, 1:].ravel()
    T = np.r_[np.c_[a, b, c], np.c_[a, c, d]]; off = (np.arange(len(F)) * (n + 1) ** 2)[:, None, None]
    return hs.surface_from_trimesh(P.reshape(-1, 3), (T[None] + off).reshape(-1, 3), k=16)


def load(f):
    M = pickle.load(open(f, "rb")); M = M["mesh"] if isinstance(M, dict) else M
    return np.asarray(M.points, float), np.asarray(M.corners), np.asarray(M.element_tags.to_dense()) == "solid"


X0, H0, s0 = load(sys.argv[1])
F_ = H0[:, FACES].reshape(-1, 4); sf = np.repeat(s0, 6); k_ = np.sort(F_, 1); o_ = np.lexsort(k_.T[::-1])
k_, F_, sf = k_[o_], F_[o_], sf[o_]; i_ = np.flatnonzero((k_[1:] == k_[:-1]).all(1) & (sf[1:] != sf[:-1]))
WF = F_[i_]; WV = np.unique(WF); del H0, F_, k_, sf
X1, H1, s1 = load(sys.argv[2])
assert len(X1) >= len(X0), "the final mesh lost nodes"
d = np.linalg.norm(X1[WV] - X0[WV], axis=1); mv = WV[d > 0]
S = bilinear_surface(X0, WF[np.isin(WF, mv).any(1)]) if len(mv) else None   # the wall faces a moved node sat on, as they were
off = np.zeros(len(WV)); 
for lo in range(0, len(mv), 200000):
    c = mv[lo:lo + 200000]; off[np.searchsorted(WV, c)] = np.linalg.norm(S.project(X1[c]) - X1[c], axis=1)
bad = WV[off > TOL]; r = np.hypot(*X1[bad, :2].T)
print("walls: %d fluid|solid faces, %d wall nodes, %d moved (largest move %.3g mm); off their wall by more than %g mm: %d (largest %.3g mm)"
      % (len(WF), len(WV), len(mv), d.max() if len(d) else 0, TOL, len(bad), off.max() if len(off) else 0), flush=True)
if len(bad):
    print("  where: r %.0f..%.0f, z %.0f..%.0f; by z bin %s" % (r.min(), r.max(), X1[bad, 2].min(), X1[bad, 2].max(),
          sorted(collections.Counter((np.round(X1[bad, 2] / 50) * 50).astype(int).tolist()).items())[:20]))
    sys.exit(1)
