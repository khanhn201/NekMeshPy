"""Merge the new stack (core + bands + lower head, fluid and solid) with the old p4/p5 parts rebuilt on its
interfaces (downcomer + bores, volute + inlet, top head, pocket), all linear, and name every face:
  inlet, outlet            end planes (geometric, as p4/assemble.py)
  wall                     every other fluid boundary face
  solid_wall               a solid face on the domain boundary
  channel                  fluid/solid interface on a fuel-channel wall
  interface                every other fluid/solid interface
usage: assemble2.py MSRE_ROOT OUT.pkl   (MSRE_ROOT: the examples/msre tree the old parts were built in)"""
import os, sys, pickle, time, collections
import numpy as np
from nekmeshpy import HexMesh, hexmesh
from nekmeshpy.tags.tags import Tags
from nekmeshpy.hexmesh import smoother as hs
t0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = sys.argv[1]; OUT = sys.argv[2]
sys.path[:0] = [os.path.join(ROOT, "p1"), os.path.join(ROOT, "p4"), os.path.join(ROOT, "p5")]
from q2d import Sec                                              # noqa: F401
S = pickle.load(open(os.path.join(HERE, "stack_raw.pkl"), "rb"))
stack = HexMesh.from_corners(S["P"], S["H"], Tags.from_dense(np.asarray(S["tags"])))
print("stack: %d hexes (%.0fs)" % (stack.n_hexes, time.time() - t0), flush=True)
parts = [stack]
names = ["stack"]
L2F = os.environ.get("L2PKL")
for nm, f in ((("L2", L2F),) if L2F else ()) + (("downcomer", "p4/dc3.pkl"), ("volute", "p4/volute.pkl"), ("head_top", "p5/head_top.pkl"), ("pocket", "p5/pocket.pkl")):
    pm = pickle.load(open(f if os.path.isabs(f) else os.path.join(ROOT, f), "rb"))
    pm = pm["mesh"] if isinstance(pm, dict) else pm
    if pm.order > 1: pm = hs.linearize(pm)
    pm = HexMesh(pm.quad_mesh, pm.hexes, pm.orient, pm.interior, Tags(np.arange(pm.n_hexes), np.full(pm.n_hexes, "fluid"), pm.n_hexes))
    parts.append(pm); names.append(nm)
    print("%-10s %8d hexes" % (nm, pm.n_hexes), flush=True)
mesh = hexmesh.merge(parts, clear_seam_tags=True)
print("merged: %d hexes, %d points (%.0fs)" % (mesh.n_hexes, mesh.n_points, time.time() - t0), flush=True)
X = np.asarray(mesh.points); C = np.asarray(mesh.corners)
assert np.allclose(X[C[:stack.n_hexes]], S["P"][S["H"]]), "the stack's hexes are not first, in order"
stack_node = -np.ones(len(S["P"]), np.int64); stack_node[S["H"].ravel()] = C[:stack.n_hexes].ravel()   # by hex correspondence
old = mesh.face_tags.to_dense()
solid = mesh.element_tags.to_dense() == "solid"
HF = np.asarray(mesh.hexes); nF = len(old)
ns = np.zeros(nF, int); nf = np.zeros(nF, int)
for k in range(6):
    np.add.at(ns, HF[:, k], solid); np.add.at(nf, HF[:, k], ~solid)
bnd, iface = (ns + nf) == 1, (ns == 1) & (nf == 1)
qc = np.asarray(mesh.quad_mesh.corners); fp = X[qc]
dense = np.full(nF, "", dtype=object)
dense[bnd & (nf == 1)] = "wall"
dense[bnd & (ns == 1)] = "solid_wall"
out_f = bnd & (np.abs(fp[..., 0] - 635.0) < 1e-6).all(1) & (fp[..., 2] > 2400).all(1)
PA = np.load(os.path.join(ROOT, "p4", "pipe_axis.npy"))
in_f = bnd & (np.abs((fp - PA[:3]) @ PA[3:6] + 635.0) < 1e-6).all(1)
dense[out_f] = "outlet"; dense[in_f] = "inlet"
# channel: a vertical interface face in the channel zone, on the fluid side of a fuel-channel quad
nrm = np.cross(fp[:, 2] - fp[:, 0], fp[:, 3] - fp[:, 1]); nrm /= np.linalg.norm(nrm, axis=1)[:, None]
vert = np.abs(nrm[:, 2]) < 1e-6
zc = fp[..., 2].mean(1)
layer = np.r_[S["layer"], np.full(mesh.n_hexes - stack.n_hexes, "old")]
fluid_core = np.zeros(nF, bool)
for k in range(6):
    m_ = (layer == "core") & ~solid
    np.logical_or.at(fluid_core, HF[m_, k], True)
chq = np.zeros(nF, bool)
cq = S.get("chan_hex")
if cq is not None:
    for k in range(6): np.logical_or.at(chq, HF[cq, k], True)
dense[iface] = "interface"
dense[iface & vert & chq] = "channel"
print("faces:", collections.Counter(dense[dense != ""].tolist()).most_common(), flush=True)
print("inlet %d faces, outlet %d faces" % (in_f.sum(), out_f.sum()), flush=True)
mesh = hexmesh.retag_face(mesh, {t: "" for t in set(old.tolist()) if t})
for nm in ("inlet", "outlet", "wall", "solid_wall", "channel", "interface"):
    ids = np.where(dense == nm)[0]
    if len(ids): mesh = hexmesh.tag_faces(mesh, ids, nm)
print(hexmesh.topology_report(mesh), flush=True)
cs = hs.corner_metrics(X, C).sj.min(1)
print("corner sj: min %.4f, inverted %d, below 0.05: %d (%.0fs)" % (cs.min(), (cs <= 0).sum(), (cs < 0.05).sum(), time.time() - t0), flush=True)
pickle.dump(dict(mesh=mesh, layer=layer, part=np.repeat(names, [p.n_hexes for p in parts]), stack_node=stack_node), open(OUT, "wb"))
print("done (%.0fs)" % (time.time() - t0))
