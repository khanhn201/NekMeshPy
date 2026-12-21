"""Conjugate .re2 (fluid listed first, velocity + temperature blocks, 'm' curve records) and .vtu.
usage: export2.py order2.pkl OUTNAME [--vtu]"""
import sys, pickle, time, collections
import numpy as np
from nekmeshpy import hexmesh
from nekmeshpy.core.boundary_condition import BoundaryConditions
from nekmeshpy.io.writer import to_re2, to_vtu
t0 = time.time()
m = pickle.load(open(sys.argv[1], "rb"))
BC = BoundaryConditions(
    velocity={"inlet": ("v  ", 1), "outlet": ("O  ", 2), "wall": ("W  ", 3), "channel": ("W  ", 4), "interface": ("W  ", 5)},
    temperature={"inlet": ("t  ", 1), "outlet": ("O  ", 2), "wall": ("I  ", 3), "solid_wall": ("I  ", 4)})
et = m.element_tags.to_dense()
print("hexes %d: fluid %d, solid %d; order %d" % (m.n_hexes, (et == "fluid").sum(), (et == "solid").sum(), m.order), flush=True)
print("faces:", collections.Counter(m.face_tags.to_dense()[m.face_tags.to_dense() != ""].tolist()).most_common(), flush=True)
to_re2(m, sys.argv[2] + ".re2", bc=BC, fluid="fluid")
print("re2 written (%.0fs)" % (time.time() - t0), flush=True)
if "--vtu" in sys.argv:
    to_vtu(m, sys.argv[2] + ".vtu", bc=BC)
    print("vtu written (%.0fs)" % (time.time() - t0), flush=True)
