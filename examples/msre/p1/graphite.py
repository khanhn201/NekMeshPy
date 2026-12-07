"""The graphite stringers as a solid region, for a conjugate heat transfer mesh.

Lofted from the same section and height fields as the fluid core (upper.py), so every graphite/fluid
interface is node-for-node conformal:
  stringers   : gr + hchan + post quads, Z_G0 -> F1 (pyramid tops / shoulders), NZ - K_GAP layers
  posts, tall : post + tall-cell graphite, F1 -> Z_POST, 3*U_REF layers
  tall        : tall-cell graphite, Z_POST -> F2 (tall pyramid tops), 3*U_REF layers
The graphite stops at Z_G0, K_GAP channel layers above the bottom zone (z 411.29), so the bottom
lattice is free to have its own topology; that face is named "graphite_bottom" (insulated).  Every
other graphite face is an interface, welded to the fluid in finish/cht.py.
usage: graphite.py ORDER NZ  -> graphite_o{ORDER}_nz{NZ}.pkl / .vtu"""
import pickle, time
import numpy as np
import upper as U
from q2d import Sec                                              # noqa: F401  (unpickling)
from nekmeshpy import quadmesh, hexmesh
from nekmeshpy.io.writer import to_vtu


def loft(sec, lo, hi, n, first):
    slices = [quadmesh.transform_fn(sec, lambda P, t=k / n: np.stack([P[:, 0], P[:, 1], (1 - t) * lo(P) + t * hi(P)], 1))
              for k in range(n + 1)]
    return hexmesh.loft(slices, element_tags="solid", first_tag=first, last_tag="")


if __name__ == "__main__":
    t0 = time.time()
    S = pickle.load(open("section.pkl", "rb"))
    lab = np.array(S.lab)
    X = np.array(S.X)
    cen = X[np.array(S.quads)].mean(1)
    qcell = [tuple(c) for c in np.round(cen / U.PITCH).astype(int)]
    tallq = np.array([c in U.TALL for c in qcell])
    graph = np.isin(lab, ("gr", "gr_post", "gr_tip"))
    post = lab == "post"
    full = S.to_quadmesh(U.ORDER)
    sub = lambda m: quadmesh.select(full, m)
    blocks = [loft(sub(np.isin(lab, ("gr", "hchan", "post"))), U.flat(U.Z_G0), U.F1, U.NZ - U.K_GAP, "graphite_bottom"),
              loft(sub(post | (tallq & graph)), U.F1, U.flat(U.Z_POST), 3 * U.U_REF, ""),
              loft(sub(tallq & graph), U.flat(U.Z_POST), U.F2, 3 * U.U_REF, "")]
    print("graphite blocks %s, Z_G0 %.3f (%.0fs)" % ([len(b.hexes) for b in blocks], U.Z_G0, time.time() - t0), flush=True)
    mesh = hexmesh.merge(blocks)
    print("graphite: %d hexes (%.0fs)" % (len(mesh.hexes), time.time() - t0))
    print(hexmesh.topology_report(mesh))
    print(hexmesh.tag_report(mesh))
    print(hexmesh.quality_summary(mesh))
    print("corner:", hexmesh.corner_summary(mesh))
    pickle.dump(mesh, open("graphite_o%d_nz%d.pkl" % (U.ORDER, U.NZ), "wb"))
    to_vtu(mesh, "graphite_o%d_nz%d.vtu" % (U.ORDER, U.NZ))
    print("done %.1fs" % (time.time() - t0))
