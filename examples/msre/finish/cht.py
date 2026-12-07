"""Conjugate heat transfer model: the finished fluid + the graphite solid (p1/graphite.py).

The graphite was lofted from the same section and height fields as the fluid core, so each of its
interface nodes is an exact copy of a node of the assembled fluid (msre_wt.pkl, before smoothing).
The finishing steps may have moved some of those fluid nodes; the matching graphite nodes are moved
with them (by node id, wt -> fin), then the two regions are welded.

Faces after the weld:
  channel          fluid/graphite interface on the fuel-channel walls (velocity W; temperature E)
  interface        every other fluid/graphite interface (pyramid and post tops, ...) (W; E)
  wall             fluid walls, incl. the channel walls in the gap below the graphite (W; I)
  graphite_bottom  the graphite's bottom, clear of the bottom zone (no velocity; I)
  inlet / outlet   (v / O; t / O)
The .re2 lists the fluid first (nelgv) and carries a velocity and a temperature boundary block.
usage: cht.py wt.pkl fin.pkl graphite.pkl OUTNAME [--vtu]"""
import os, sys, pickle, time, collections
import numpy as np
from scipy.spatial import cKDTree
from nekmeshpy import HexMesh, hexmesh
from nekmeshpy.tags.tags import Tags
from nekmeshpy.hexmesh import smoother as hs
import bcs

t0 = time.time()
wt, fin, gr = (pickle.load(open(f, "rb")) for f in sys.argv[1:4])
OUT = sys.argv[4]
if gr.order > 1:
    gr = hs.linearize(gr)
assert fin.order == 1 and wt.n_points == fin.n_points and np.array_equal(np.asarray(wt.corners), np.asarray(fin.corners)), \
    "msre_fin.pkl must be msre_wt.pkl with nodes moved"
Xw, Xf, Xg = np.asarray(wt.points), np.asarray(fin.points), np.asarray(gr.points)
d, j = cKDTree(Xw).query(Xg, workers=-1)
hit = d < 1e-6
mv = hit & (np.linalg.norm(Xf[j] - Xw[j], axis=1) > 0)
print("graphite nodes %d: %d on the fluid, %d of them moved by the finishing (max %.3g mm) (%.0fs)"
      % (len(Xg), hit.sum(), mv.sum(), np.linalg.norm(Xf[j] - Xw[j], axis=1)[mv].max() if mv.any() else 0, time.time() - t0), flush=True)
if mv.any():
    Y = Xg.copy()
    Y[mv] = Xf[j[mv]]
    gr = hexmesh.transform_fn(gr, lambda P: Y[cKDTree(Xg).query(P)[1]])
    print("graphite after the move:", hexmesh.corner_summary(gr), flush=True)
fl = HexMesh(fin.quad_mesh, fin.hexes, fin.orient, fin.interior,
             Tags(np.arange(fin.n_hexes), np.full(fin.n_hexes, "fluid"), fin.n_hexes))
m = hexmesh.merge([fl, gr])
print("welded: %d fluid + %d graphite = %d hexes (%.0fs)" % (fl.n_hexes, gr.n_hexes, m.n_hexes, time.time() - t0), flush=True)

# faces -> their one or two hexes, and which region each side is
dense = m.face_tags.to_dense().copy()
H = np.asarray(m.hexes)
solid = m.element_tags.to_dense() == "solid"
ns = np.zeros(len(dense), int); nf = np.zeros(len(dense), int)
for k in range(6):
    np.add.at(ns, H[:, k], solid)
    np.add.at(nf, H[:, k], ~solid)
iface = (ns == 1) & (nf == 1)
bnd = (ns + nf) == 1
print("interface faces %d by old name %s" % (iface.sum(), collections.Counter(dense[iface].tolist()).most_common()), flush=True)
assert (dense[iface] != "").all(), "an interface face carries no name"
dense[iface & (dense != "channel")] = "interface"
dense[bnd & (nf == 1) & (dense == "channel")] = "wall"
assert not ((ns == 2) & (dense != "")).any() and not ((nf == 2) & np.isin(dense, ["channel", "interface"])).any()
un = bnd & (dense == "")
assert not un.any(), "%d untagged boundary faces" % un.sum()
solid_bnd = collections.Counter(dense[bnd & (ns == 1)].tolist())
assert set(solid_bnd) == {"graphite_bottom"}, solid_bnd
for name in ("channel", "interface", "wall", "graphite_bottom"):
    ids = np.where(dense == name)[0]
    m = hexmesh.tag_faces(m, ids, name)
print("faces:", collections.Counter(dense[dense != ""].tolist()).most_common(), flush=True)
if not os.environ.get("NOREPORT"):
    print(hexmesh.report(m), flush=True)
pickle.dump(m, open(OUT + ".pkl", "wb"))
bcs.export(m, OUT, vtu="--vtu" in sys.argv)
print("written: nelgv %d, nelgt %d (%.0fs)" % (int((~solid).sum()), m.n_hexes, time.time() - t0), flush=True)
print("done (%.0fs)" % (time.time() - t0))
