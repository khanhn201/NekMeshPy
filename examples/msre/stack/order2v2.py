"""Order 2 for the assembled, pillowed mesh (after bl/order2.py): edge mid-nodes straight, then
  * boundary / interface edges of the old order-2 parts take their exact mid-node (matched by corners);
  * edges of the new stack on a circle take the arc point: pins, posts, central posts, tubes, the R_OPEN
    bites, the rim rings (R_W, RG, RC) and the lower-head annulus rings, the fuel-channel stadium caps;
  * edges on the lower-head shell z = s0(r) are projected onto it;
  * the boundary layer's copy edges follow their wall edge;
faces and centres by Coons from the edges (what Nek builds from a .re2), and every hex that curving takes
below min(0.1, its straight reading) at N=5 or 7 is straightened, with every face on its edges.
usage: order2v2.py MSRE_ROOT pillowed.pkl OUT    -> OUT.pkl (order-2 HexMesh)"""
import os, sys, pickle, time
import numpy as np
from scipy.spatial import cKDTree
from nekmeshpy import HexMesh, hexmesh
from nekmeshpy.linemesh import LineMesh
from nekmeshpy.pointmesh import PointMesh
from nekmeshpy.quadmesh import QuadMesh
from nekmeshpy.core import interp
t0 = time.time()
ROOT = sys.argv[1]
sys.path[:0] = [os.path.join(ROOT, "p1"), os.path.join(ROOT, "p4"), os.path.join(ROOT, "p5")]
from q2d import Sec                                              # noqa: F401
D = pickle.load(open(sys.argv[2], "rb")); m, split, nX = D["mesh"], D["split"], D["nX"]
X = np.asarray(m.points, float)
qm, lm = m.quad_mesh, m.quad_mesh.line_mesh
L = np.asarray(lm.lines); Qc = np.asarray(qm.corners); Ql = np.asarray(qm.quads); Hc = np.asarray(m.corners)
emid = 0.5 * (X[L[:, 0]] + X[L[:, 1]])
A, B = X[L[:, 0]], X[L[:, 1]]
print("mesh: %d hexes, %d lines (%.0fs)" % (len(Hc), len(L), time.time() - t0), flush=True)
TOL = 1e-6
# ---- old order-2 parts
def match(refA, refB, refV, A, B):
    tr = cKDTree(0.5 * (refA + refB)); d, k = tr.query(0.5 * (A + B), distance_upper_bound=TOL * 10)
    ok = np.isfinite(d); k = np.where(ok, k, 0)
    e1 = np.maximum(np.linalg.norm(refA[k] - A, axis=1), np.linalg.norm(refB[k] - B, axis=1))
    e2 = np.maximum(np.linalg.norm(refA[k] - B, axis=1), np.linalg.norm(refB[k] - A, axis=1))
    return ok & (np.minimum(e1, e2) < TOL), refV[k]
nh = 0
for f in ("p4/dc3.pkl", "p4/volute_o2.pkl", "p4/volute.pkl", "p5/head_top.pkl", "p5/pocket.pkl"):
    if not os.path.exists(os.path.join(ROOT, f)): continue
    pm = pickle.load(open(os.path.join(ROOT, f), "rb")); pm = pm["mesh"] if isinstance(pm, dict) else pm
    if pm.order != 2: continue
    P_ = np.asarray(pm.points); pl = pm.quad_mesh.line_mesh; LL = np.asarray(pl.lines)
    hit, val = match(P_[LL[:, 0]], P_[LL[:, 1]], np.asarray(pl.interior)[:, 0], A, B)
    emid[hit] = val[hit]; nh += hit.sum()
print("old parts: %d edges take their exact mid-node (%.0fs)" % (nh, time.time() - t0), flush=True)
# ---- circles of the new stack: from its curve labels (sec2d.curves), carried over by node correspondence
S_ = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "stack_raw.pkl"), "rb"))
arcs = S_["arcs"]; sn = np.asarray(D["stack_node"])
au, aw = sn[arcs[:, 0].astype(int)], sn[arcs[:, 1].astype(int)]
M_ = np.int64(len(X) + 1)
lcode = np.minimum(L[:, 0], L[:, 1]) * M_ + np.maximum(L[:, 0], L[:, 1]); lo_ = np.argsort(lcode); lcs_ = lcode[lo_]
q_ = np.minimum(au, aw) * M_ + np.maximum(au, aw)
p_ = np.minimum(np.searchsorted(lcs_, q_), len(lcs_) - 1); ok_ = lcs_[p_] == q_
li_ = lo_[p_[ok_]]; c_ = arcs[ok_, 2:4]; r_ = arcs[ok_, 4]
w_ = (A[li_, :2] - c_) + (B[li_, :2] - c_); w_ /= np.linalg.norm(w_, axis=1)[:, None]
emid[li_, :2] = c_ + r_[:, None] * w_
print("stack arcs: %d labelled edges, %d found in the mesh (%.0fs)" % (len(arcs), ok_.sum(), time.time() - t0), flush=True)
# ---- lower head (vane part, coordinate-located by design): its rings at the wall, can and vessel radii
part = np.asarray(D["part"]); l2h = np.flatnonzero(part == "L2")
inL2 = np.zeros(len(X), bool); inL2[np.unique(Hc[l2h])] = True
stk = np.zeros(len(X), bool); stk[sn[sn >= 0]] = True
horiz = (np.abs(A[:, 2] - B[:, 2]) < 1e-9) & (np.linalg.norm(A - B, axis=1) > 1e-9)
cand = np.flatnonzero(horiz & inL2[L[:, 0]] & inL2[L[:, 1]] & ~(stk[L[:, 0]] & stk[L[:, 1]]))
def arc_fix(sel, cen, R):
    da = np.hypot(*(A[sel, :2] - cen).T); db = np.hypot(*(B[sel, :2] - cen).T)
    ok = (np.abs(da - R) < 1e-6) & (np.abs(db - R) < 1e-6)
    s = sel[ok]; c = cen[ok]; r = R[ok]
    va, vb = A[s, :2] - c, B[s, :2] - c
    ok2 = (va * vb).sum(1) / (r * r) > 0.0
    s, c, r, va, vb = s[ok2], c[ok2], r[ok2], va[ok2], vb[ok2]
    w = va + vb; w /= np.linalg.norm(w, axis=1)[:, None]
    emid[s, :2] = c + r[:, None] * w
    return len(s)
nl2 = sum(arc_fix(cand, np.zeros((len(cand), 2)), np.full(len(cand), R)) for R in (704.85, 711.2, 0.5 * (711.2 + 738.4990768478899), 738.4990768478899))
print("lower-head rings: %d edges (%.0fs)" % (nl2, time.time() - t0), flush=True)
# ---- lower-head shell
gz = lambda r: np.clip(206.4985 + (r - 386.48) / 2.8637, 206.4985, 298.987)
def head_z(r):
    r = np.asarray(r, float)
    z = 1401.56 - np.sqrt(np.maximum(1376.159 ** 2 - (r + 3.03) ** 2, 0))
    z = np.where(r > 652.95, 404.44 - np.sqrt(np.maximum(232.739 ** 2 - (r - 558.34) ** 2, 0)), z)
    z = np.where(r > 708.34, 298.99 - np.sqrt(np.maximum(102.215 ** 2 - (r - 636.28) ** 2, 0)), z)
    return z
s0 = lambda r: np.minimum(head_z(r), gz(r) - 6.0)
onA = np.abs(A[:, 2] - s0(np.hypot(*A[:, :2].T))) < 1e-6; onB = np.abs(B[:, 2] - s0(np.hypot(*B[:, :2].T))) < 1e-6
sh = np.flatnonzero(onA & onB & (A[:, 2] < 299.5))
emid[sh, 2] = s0(np.hypot(*emid[sh, :2].T))
print("shell: %d edges (%.0fs)" % (len(sh), time.time() - t0), flush=True)
L2DIR = os.environ.get("L2DIR")
if L2DIR:                                                      # vane surfaces of the lower head
    sys.path.insert(0, L2DIR)
    import vskin_twist_lib as VT
    cv = np.flatnonzero((A[:, 2] < 300) & (np.hypot(*A[:, :2].T) > 440))
    onv = (np.linalg.norm(VT.onvane(A[cv]) - A[cv], axis=1) < 1e-6) & (np.linalg.norm(VT.onvane(B[cv]) - B[cv], axis=1) < 1e-6)
    vv = cv[onv]; new = VT.onvane(emid[vv]); Le = np.linalg.norm(A[vv] - B[vv], axis=1)
    ok = np.linalg.norm(new - emid[vv], axis=1) < 0.25 * Le
    emid[vv[ok]] = new[ok]
    print("vanes: %d edges on the vane surfaces (%d refused) (%.0fs)" % (ok.sum(), (~ok).sum(), time.time() - t0), flush=True)
# ---- the boundary layer's copies follow their wall edge
cmap = -np.ones(len(X), np.int64)
for a, cl in split.items():
    for c in cl: cmap[c] = a
dlt = emid - 0.5 * (A + B)
M = np.int64(len(X) + 1)
code = lambda a, b: np.minimum(a, b) * M + np.maximum(a, b)
lc = code(L[:, 0], L[:, 1]); o = np.argsort(lc); lcs = lc[o]
cl_ = np.flatnonzero((cmap[L[:, 0]] >= 0) & (cmap[L[:, 1]] >= 0))
wa, wb = cmap[L[cl_, 0]], cmap[L[cl_, 1]]
p = np.minimum(np.searchsorted(lcs, code(wa, wb)), len(lcs) - 1); ok = lcs[p] == code(wa, wb)
emid[cl_[ok]] += dlt[o[p[ok]]]
print("boundary layer: %d copy edges follow their wall edge (%.0fs)" % (ok.sum(), time.time() - t0), flush=True)
# ---- build order 2 (Coons faces / centres), straighten what folds
el = Ql
lat = np.array([(i, j, k) for k in range(3) for j in range(3) for i in range(3)])
n1 = (lat == 1).sum(1)
corner_n, edge_n, face_n = np.where(n1 == 0)[0], np.where(n1 == 1)[0], np.where(n1 == 2)[0]
NS = [5, 7]; FLOOR = 0.1
HQ = np.asarray(m.hexes)
def build(emid):
    fc = 0.5 * emid[el].sum(1) - 0.25 * X[Qc].sum(1)
    new_lm = LineMesh(PointMesh(X, lm.point_mesh.element_tags), L, emid[:, None, :], lm.element_tags)
    new_qm = QuadMesh(new_lm, qm.quads, qm.orient, fc[:, None, :], qm.element_tags)
    m2 = HexMesh(new_qm, m.hexes, m.orient, X[Hc].mean(1)[:, None, :], m.element_tags)
    blk = hexmesh.element_blocks(m2)
    centre = 0.5 * blk[:, face_n].sum(1) - 0.25 * blk[:, edge_n].sum(1) + 0.125 * blk[:, corner_n].sum(1)
    blk[:, 13] = centre
    return HexMesh(new_qm, m.hexes, m.orient, centre[:, None, :], m.element_tags), blk
straight = 0.5 * (A + B)
curved = np.linalg.norm(emid - straight, axis=1) > 1e-12
cur_h = np.flatnonzero(np.isin(HQ, np.flatnonzero(np.isin(el, np.flatnonzero(curved)).any(1))).any(1))
lblk = np.empty((len(Hc), 8, 3)); lblk[:, interp.corner_indices(1, 3)] = X[Hc]
lin = np.min([np.asarray(interp.sampled_scaled_jacobian(lblk[cur_h], 1, n, 3)) for n in NS], axis=0)
floor = np.minimum(FLOOR, lin) - 1e-9
print("%d curved edges, %d hexes touched; straight min there %.4f (%.0fs)" % (curved.sum(), len(cur_h), lin.min(), time.time() - t0), flush=True)
for it in range(12):
    m2, blk = build(emid)
    sj = np.min([np.asarray(interp.sampled_scaled_jacobian(blk[cur_h], 2, n, 3)) for n in NS], axis=0)
    bad = cur_h[sj < floor]
    print("pass %d: %d below the floor (min %.4f) (%.0fs)" % (it, len(bad), sj.min(), time.time() - t0), flush=True)
    if not len(bad): break
    lids = np.unique(el[np.unique(HQ[bad])])
    emid[lids] = straight[lids]
pickle.dump(m2, open(sys.argv[3] + ".pkl", "wb"))
print("order-2 mesh written (%.0fs)" % (time.time() - t0))
