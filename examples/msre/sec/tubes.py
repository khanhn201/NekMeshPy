"""The tube sites' two fixed materials (formerly applied inside matilp, before its ILP): the tube disk is not meshed in
the bands it passes through (core, hi, U1a, U1b, U2), and the graphite opening (r R_OPEN about each tube) is fluid in
core_lo, where the thimble ends.  No other quad changes.
  python tubes.py fullsec2.pkl fullmat3.pkl   (rewrites fullmat3.pkl)"""
import sys, pickle, numpy as np
sys.path.insert(0, "../p1")
from geom import PITCH, R_OPEN
F = pickle.load(open(sys.argv[1], "rb")); Q = np.asarray(F["Q"]); D = pickle.load(open(sys.argv[2], "rb")); R = D["REG"]
CELLS = dict(pickle.load(open("../p1/lattice.pkl", "rb"))["cells"])
c0 = np.asarray(F["X"][0])[Q].mean(1)[:, :2]; OPEN = np.zeros(len(Q), bool)
for c, t in CELLS.items():
    if t in ("thimble", "basket"): OPEN |= np.hypot(*(c0 - np.array(c, float) * PITCH).T) < R_OPEN
TD = np.asarray(F["TUBE_DISK"], bool)
R["core_lo"] = np.where(OPEN, 1, R["core_lo"])
for b in ("core", "hi", "U1a", "U1b", "U2"): R[b] = np.where(TD, -1, R[b])
print("tube disks %d quads (not meshed in core/hi/U), core_lo opening %d quads fluid" % (TD.sum(), OPEN.sum()))
pickle.dump(D, open(sys.argv[2], "wb"))
