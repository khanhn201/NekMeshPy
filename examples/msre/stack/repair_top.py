"""The 8 folded top-head skin hexes at the dome flat / outlet-pipe corner: boundary nodes on the flat
(z = ZF) may slide in its plane, boundary nodes on the pipe wall (r = RP) around it, interior nodes free."""
import sys, pickle, time
import numpy as np
from scipy.spatial import cKDTree
from nekmeshpy import HexMesh, hexmesh
from nekmeshpy.hexmesh import smoother as hs
t0 = time.time()
_FP = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
def twisted(P, hx):                                   # a face whose corner turns disagree with its mean normal (a bow-tie)
    q = P[hx[:, _FP]]; n = np.cross(np.roll(q, -1, axis=2) - q, np.roll(q, 1, axis=2) - q)
    return ((n * n.mean(2, keepdims=True)).sum(3) <= 0).any(2).any(1)
ZF, RP = 2277.08, 136.54
D = pickle.load(open(sys.argv[1], "rb")); m = D["mesh"]
X = np.asarray(m.points, float).copy(); H = np.asarray(m.corners)
qc = np.asarray(m.quad_mesh.corners); bf = np.asarray(hexmesh.boundary_face_ids(m))
bn = np.zeros(len(X), bool); bn[np.unique(qc[bf])] = True
sj = hs.corner_metrics(X, H).sj.min(1)
bad = np.flatnonzero(sj < 0.05); bad = bad[np.abs(X[H[bad]][:, :, 2].mean(1) - 2273) < 15]
print("top-head bad hexes:", len(bad), flush=True)
for b in bad:
    v1 = np.unique(H[b]); near = np.flatnonzero(np.isin(H, v1).any(1))
    v2 = np.unique(H[near]); near = np.flatnonzero(np.isin(H, v2).any(1))
    sub = np.unique(H[near]); loc = -np.ones(len(X), np.int64); loc[sub] = np.arange(len(sub))
    sm = HexMesh.from_corners(X[sub], loc[H[near]])
    P = X[sub]; r = np.hypot(P[:, 0], P[:, 1])
    onflat = bn[sub] & (np.abs(P[:, 2] - ZF) < 1e-6) & (r > RP + 1e-3) & np.isin(sub, v1)
    inner = np.isin(sub, v2) & ~bn[sub]
    free = np.flatnonzero(inner | onflat)
    cons = [hs.Frozen(np.setdiff1d(np.arange(len(sub)), free))]
    if onflat.any(): cons.append(hs.OnSurface(np.flatnonzero(onflat), hs.plane(np.array([0, 0, ZF]), np.array([0, 0, 1.0]))))
    res = hs.resolve(sm, cons, boundary="frozen")
    sm2, _ = hs.optimize(sm, res, iters=150, samples=3)
    Y = np.asarray(sm2.points)
    ring = np.flatnonzero(np.isin(H, sub).any(1))
    s_old = hs.corner_metrics(X, H[ring]).sj.min(1).min(); tw0 = twisted(X, H[ring]).sum()
    old = X[sub].copy(); X[sub] = Y
    s_new = hs.corner_metrics(X, H[ring]).sj.min(1).min()
    if s_new < s_old or twisted(X, H[ring]).sum() > tw0: X[sub] = old; s_new = s_old      # one hex at a time: all or nothing
    print("  hex %d: %d free (%d on the flat): %.4f -> %.4f" % (b, len(free), onflat.sum(), s_old, max(s_new, s_old)), flush=True)
sj = hs.corner_metrics(X, H).sj.min(1)
print("after: min %.4f, inverted %d, below 0.05: %d (%.0fs)" % (sj.min(), (sj <= 0).sum(), (sj < 0.05).sum(), time.time() - t0), flush=True)
tr = cKDTree(np.asarray(m.points, float))
D["mesh"] = hexmesh.transform_fn(m, lambda P: X[tr.query(P)[1]])
pickle.dump(D, open(sys.argv[2], "wb"))
