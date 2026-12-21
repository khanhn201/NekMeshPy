"""Local repair of folded / poor hexes after assembly: interior nodes only (boundary and fluid/solid
interface nodes stay on their geometry), 2-ring patches, toolkit hex optimizer.
usage: repair.py in.pkl out.pkl"""
import sys, pickle, time
import numpy as np
from nekmeshpy import HexMesh, hexmesh
from nekmeshpy.hexmesh import smoother as hs
t0 = time.time()
_FP = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
def twisted(P, hx):                                   # a face whose corner turns disagree with its mean normal (a bow-tie)
    q = P[hx[:, _FP]]; n = np.cross(np.roll(q, -1, axis=2) - q, np.roll(q, 1, axis=2) - q)
    return ((n * n.mean(2, keepdims=True)).sum(3) <= 0).any(2).any(1)
D = pickle.load(open(sys.argv[1], "rb")); m = D["mesh"]
X = np.asarray(m.points, float).copy(); H = np.asarray(m.corners)
solid = m.element_tags.to_dense() == "solid"
HF = np.asarray(m.hexes); qc = np.asarray(m.quad_mesh.corners)
ns = np.zeros(len(qc), int); nf = np.zeros(len(qc), int)
for k in range(6): np.add.at(ns, HF[:, k], solid); np.add.at(nf, HF[:, k], ~solid)
fixed = np.zeros(len(X), bool)
fixed[np.unique(qc[(ns + nf == 1) | ((ns == 1) & (nf == 1))])] = True
sj = hs.corner_metrics(X, H).sj.min(1)
print("before: min %.4f, inverted %d, below 0.05: %d (%.0fs)" % (sj.min(), (sj <= 0).sum(), (sj < 0.05).sum(), time.time() - t0), flush=True)
for rnd in range(5):
    bad = np.flatnonzero(sj < 0.05)
    if not len(bad): break
    v1 = np.unique(H[bad]); near = np.flatnonzero(np.isin(H, v1).any(1))
    v2 = np.unique(H[near]); near = np.flatnonzero(np.isin(H, v2).any(1))
    sub = np.unique(H[near]); freeg = np.intersect1d(v2, np.flatnonzero(~fixed))
    import scipy.sparse as _sp, multiprocessing as _mp, os as _os     # the patch falls apart into node-disjoint pieces: one worker each
    from scipy.sparse.csgraph import connected_components as _cc
    _hn = _sp.csr_matrix((np.ones(near.size * 8), (np.repeat(np.arange(near.size), 8), H[near].ravel())), shape=(near.size, len(X)))
    _nc, _lab = _cc(_hn @ _hn.T, directed=False)
    PIECES = [near[_lab == c] for c in range(_nc)]
    def _solve(i):
        nr = PIECES[i]; sb = np.unique(H[nr]); lc = -np.ones(len(X), np.int64); lc[sb] = np.arange(len(sb))
        fr = lc[np.intersect1d(freeg, sb)]
        if not len(fr): return sb, X[sb]
        sm = HexMesh.from_corners(X[sb], lc[H[nr]])
        rs = hs.resolve(sm, [hs.Frozen(np.setdiff1d(np.arange(len(sb)), fr))], boundary="frozen")
        sm2, _ = hs.optimize(sm, rs, iters=100, samples=3)      # on the 3^3 lattice: sees a twisted face
        return sb, np.asarray(sm2.points)
    _np = min(int(_os.environ.get("NPROC", "48")), len(PIECES))
    with _mp.get_context("fork").Pool(_np) as _pool: RES = _pool.map(_solve, range(len(PIECES)), chunksize=1)
    free = freeg
    ring = np.flatnonzero(np.isin(H, sub).any(1)); tw0 = twisted(X, H[ring])
    old = X[sub].copy(); X0r = X.copy()
    for sb, Yp in RES: X[sb] = Yp
    for _ in range(20):                               # cells this round twisted: their nodes go back, until none are
        newtw = ring[twisted(X, H[ring]) & ~tw0]
        if not len(newtw): break
        back = np.unique(H[newtw]); X[back] = X0r[back]
    sj2 = hs.corner_metrics(X, H).sj.min(1); nrev = 0
    for (sb, _), nr in zip(RES, PIECES):                         # each piece is kept only if it did not lower its own worst cell
        cells = np.flatnonzero(np.isin(H, sb).any(1))
        if sj2[cells].min() < sj[cells].min(): X[sb] = X0r[sb]; nrev += 1
    if nrev: sj2 = hs.corner_metrics(X, H).sj.min(1); print("  round %d: %d of %d pieces made worse, reverted" % (rnd, nrev, len(PIECES)), flush=True)
    if nrev == len(PIECES): break
    stall = sj2.min() <= sj.min() + 1e-6 and (sj2 < 0.05).sum() > 0.98 * (sj < 0.05).sum()
    sj = sj2
    print("round %d: patch %d hexes in %d pieces, %d free nodes -> min %.4f, inverted %d, below 0.05: %d (%.0fs)" % (
        rnd, len(near), len(PIECES), len(free), sj.min(), (sj <= 0).sum(), (sj < 0.05).sum(), time.time() - t0), flush=True)
    if stall: print("  no further gain: stop", flush=True); break
from scipy.spatial import cKDTree
X0 = np.asarray(m.points, float); tr = cKDTree(X0)
D["mesh"] = hexmesh.transform_fn(m, lambda P: X[tr.query(P)[1]])
pickle.dump(D, open(sys.argv[2], "wb"))
print("done (%.0fs)" % (time.time() - t0))
