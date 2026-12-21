"""The whole section with the new rim: regular tiling (rimmesh_s, sectlev_<li>.npz) outside both non-regular regions, the
centre block (cenmesh / cenlev) and the rim (rimmesh2 / rimlev), joined at the regular-tiling nodes on each region boundary.
  python fullsec2.py  -> fullsec2.pkl (Q, X per level, owner 0 regular / 1 centre / 2 rim, label per quad), fullsec2.vtu"""
import pickle, collections, numpy as np
from scipy.spatial import cKDTree
LIS = list(range(15))
R = pickle.load(open("rimmesh_s.pkl", "rb")); Qr, Pr, LABr = np.asarray(R["Q"]), np.asarray(R["P"], float), R["LAB"]
cen_out = np.asarray(pickle.load(open("tubereg.pkl", "rb"))["REG"]) < 0
keep = cen_out & ~np.asarray(R["isrim"])
Qr = Qr[keep]; LABr = [l for l, k in zip(LABr, keep) if k]
C = pickle.load(open("cenmesh.pkl", "rb")); Qc, Pc, QFc = np.asarray(C["Q"]), np.asarray(C["P0"], float), np.asarray(C["QF"])
LC = pickle.load(open("cenlev.pkl", "rb"))["LV"]
M = pickle.load(open("rimmesh2.pkl", "rb")); Qm, Pm, QFm = np.asarray(M["Q"]), np.asarray(M["P"], float), np.asarray(M["QF"])
LM = pickle.load(open("rimlev.pkl", "rb"))["LV"]
ur = np.unique(Qr); nid = {v: i for i, v in enumerate(ur)}; NV = len(ur)
tree = cKDTree(Pr[ur])


def join(Qx, Px):
    global NV
    bc = collections.Counter(frozenset((q[a], q[(a + 1) % 4])) for q in Qx for a in range(4))
    bnd = sorted({v for e, n in bc.items() if n == 1 for v in e})
    d, j = tree.query(Px[bnd]); onreg = d < 1e-6
    same = {v: ur[k] for v, k, o in zip(bnd, j, onreg) if o}
    ids = {}
    for v in np.unique(Qx):
        if v in same: ids[v] = nid[same[v]]
        else: ids[v] = NV; NV += 1
    return ids, same, int((~onreg).sum())


cid, csame, cfree = join(Qc, Pc)
mid, msame, mfree = join(Qm, Pm)
print("centre: %d boundary nodes on the regular tiling, %d free; rim: %d on the regular tiling, %d free (the can)" % (len(csame), cfree, len(msame), mfree))
Q = np.vstack([np.vectorize(nid.get)(Qr), np.vectorize(cid.get)(Qc), np.vectorize(mid.get)(Qm)])
own = np.r_[np.zeros(len(Qr), int), np.ones(len(Qc), int), np.full(len(Qm), 2)]
LAB = list(LABr) + [("cen", int(f)) for f in QFc] + [("rim2", int(f)) for f in QFm]
X = {}; gap = {}
for li in LIS:
    xr = np.load("sectlev_%d.npz" % li)["X"]; xc = LC[li]["X"]; xm = LM[li]["X"]
    x = np.full((NV, 2), np.nan); x[[nid[v] for v in ur]] = xr[ur]
    g = 0.0
    for ids, same, xs in ((cid, csame, xc), (mid, msame, xm)):
        for v, i in ids.items():
            if v in same: g = max(g, np.hypot(*(xs[v] - x[i])))
            else: x[i] = xs[v]
    assert not np.isnan(x).any()
    X[li] = x; gap[li] = g


def csj(X_, Q_):
    p = X_[Q_]; o = []
    for a in range(4):
        u = p[:, (a + 1) % 4] - p[:, a]; w = p[:, a - 1] - p[:, a]
        o.append((u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-30))
    return np.min(o, 0)


ec = collections.Counter(frozenset((q[a], q[(a + 1) % 4])) for q in Q for a in range(4))
print("quads %d (regular %d, centre %d, rim %d), nodes %d; non-manifold edges %d, boundary edges %d" % (
    len(Q), len(Qr), len(Qc), len(Qm), NV, sum(n > 2 for n in ec.values()), sum(n == 1 for n in ec.values())))
SJ = {}
for li in LIS:
    SJ[li] = csj(X[li], Q)
    print("level %2d: interface mismatch %.2e; sj min %.3f (regular %.3f, centre %.3f, rim %.3f), inverted %d" % (
        li, gap[li], SJ[li].min(), SJ[li][own == 0].min(), SJ[li][own == 1].min(), SJ[li][own == 2].min(), (SJ[li] <= 0).sum()))
pickle.dump(dict(Q=Q, X=X, own=own, LAB=LAB, QFc=QFc, QFm=QFm, sj=SJ, rim_nodes=nid, cen_nodes=cid, rim2_nodes=mid), open("fullsec2.pkl", "wb"))
with open("fullsec2.vtu", "w") as fh:
    n = len(LIS)
    fh.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1"><UnstructuredGrid><Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (NV * n, len(Q) * n))
    fh.write('<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">%s</DataArray></Points>\n'
             % " ".join("%.4f %.4f %.1f" % (p[0], p[1], -100.0 * k) for k, li in enumerate(LIS) for p in X[li]))
    fh.write('<Cells><DataArray type="Int64" Name="connectivity" format="ascii">%s</DataArray>' % " ".join(map(str, np.concatenate([Q + k * NV for k in range(n)]).ravel())))
    fh.write('<DataArray type="Int64" Name="offsets" format="ascii">%s</DataArray>' % " ".join(str(4 * (k + 1)) for k in range(len(Q) * n)))
    fh.write('<DataArray type="UInt8" Name="types" format="ascii">%s</DataArray></Cells>\n' % " ".join(["9"] * (len(Q) * n)))
    fh.write('<CellData><DataArray type="Float32" Name="sj" format="ascii">%s</DataArray><DataArray type="Int32" Name="level" format="ascii">%s</DataArray><DataArray type="Int32" Name="owner" format="ascii">%s</DataArray></CellData>\n'
             % (" ".join("%.4f" % v for li in LIS for v in SJ[li]), " ".join(str(li) for li in LIS for _ in range(len(Q))), " ".join(str(o) for _ in LIS for o in own)))
    fh.write('</Piece></UnstructuredGrid></VTKFile>\n')
