"""Level-14 tube outlines onto their circles: the tube disk is the level-0 flood fill inside the tube circle (closed
there); at level 14 its outline nodes go radially onto the circle and the nodes within 8 mm are re-smoothed (toolkit
smoother, everything else frozen).  Rewrites fullsec.pkl X[14] (original kept as X14_raw) and stores TUBE_DISK."""
import pickle, collections, sys, numpy as np
sys.path.insert(0, "../../..")
from nekmeshpy.quadmesh.quadmesh import QuadMesh
from nekmeshpy.quadmesh.smoother import constrain as cn, smooth
F = pickle.load(open("fullsec2.pkl", "rb")); Q = F["Q"]; X = F["X"]
X14 = F.get("X14_raw", X[14]).copy()
TUBES = [((-50.8, -50.8), 27.051), ((50.8, -50.8), 27.051), ((-50.8, 50.8), 27.051), ((50.8, 50.8), 30.137)]
ek = collections.defaultdict(list)
for k, q in enumerate(Q):
    for a in range(4): ek[frozenset((q[a], q[(a + 1) % 4]))].append(k)
def csj(x, Q_):
    p = x[Q_]; o = []
    for a in range(4):
        u = p[:, (a + 1) % 4] - p[:, a]; w = p[:, a - 1] - p[:, a]
        o.append((u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-30))
    return np.min(o, 0)
_src = open("cenlev.py").read(); _g = {}
exec(_src[:_src.index("POST = pickle.load")], _g)
CN = F["cen_nodes"]                                  # cen node -> full-section node
TUBE_WALL = collections.defaultdict(set)              # the arrangement's tube circle (r28.74 at the tube sites): every edge of
TFAM = collections.defaultdict(set)                   # its curve family, chords of short arcs included
for ei, e in enumerate(_g["EDG"]):
    cv = _g["CUR"][e[2]]
    if cv[0] != "A" or abs(cv[2] - 28.74) > 0.01: continue
    for c, _ in TUBES:
        if np.hypot(*(np.asarray(cv[1]) - c)) < 0.1: TFAM[c] |= {f for f in _g["CURF"][e[2]] if f >= 0}
for ei, e in enumerate(_g["EDG"]):
    fs = {f for f in _g["CURF"][e[2]] if f >= 0}
    for c, _ in TUBES:
        if fs & TFAM[c]:
            ids = [CN[v] for v in _g["ENODES"][ei]]
            TUBE_WALL[c] |= {frozenset(p) for p in zip(ids[:-1], ids[1:])}


def disk(c, rt, x):
    """the quads inside the tube's arrangement circle: flood fill from the quad at the tube centre, never across it."""
    wall = TUBE_WALL[c]
    k0 = int(np.argmin(np.hypot(*(x[Q].mean(1) - np.array(c)).T))); seen = {k0}; st = [k0]
    while st:
        k = st.pop(); q = Q[k]
        for a in range(4):
            e = frozenset((q[a], q[(a + 1) % 4]))
            if e in wall: continue
            for k2 in ek[e]:
                if k2 not in seen: seen.add(k2); st.append(k2)
        assert len(seen) < 3000, "tube disk leaks at level 0"
    return np.array(sorted(seen))
x = X14.copy(); s0 = csj(x, Q); TD = np.zeros(len(Q), bool); OUT = []; near = np.zeros(len(x), bool)
HW = np.zeros(len(x), bool)                           # walls of the hi band (lofted level 0 -> 14): held at their level-0 xy, so
if len(sys.argv) > 1:                                 # they rise vertically instead of leaning into the level-14 smoothing
    _M = np.asarray(pickle.load(open(sys.argv[1], "rb"))["REG"]["hi"])
    _E = np.sort(np.concatenate([Q[:, [a_, (a_ + 1) % 4]] for a_ in range(4)]), 1); _K = np.tile(np.arange(len(Q)), 4); _o = np.lexsort(_E.T[::-1])
    _E, _K = _E[_o], _K[_o]; _i = np.flatnonzero((_E[1:] == _E[:-1]).all(1))
    HW[np.unique(_E[_i[_M[_K[_i]] != _M[_K[_i + 1]]]])] = True
    print("hi wall nodes held at level 0: %d (moved by up to %.2f)" % (HW.sum(), np.hypot(*(x[HW] - X[0][HW]).T).max()))
    x[HW] = X[0][HW]
for c, rt in TUBES:
    s = disk(c, rt, X[0]); TD[s] = True
    ec = collections.Counter(frozenset((q[a], q[(a + 1) % 4])) for q in Q[s] for a in range(4))
    bv = np.unique([v for e, n in ec.items() if n == 1 for v in e]); d = x[bv] - np.array(c); r = np.hypot(*d.T)
    print("tube %s: %d quads, level-14 outline dev %.3f..%.3f" % (c, len(s), (r - rt).min(), (r - rt).max()))
    x[bv] = np.array(c) + rt * d / r[:, None]; OUT += list(bv)
    near |= np.abs(np.hypot(*(X14 - np.array(c)).T) - rt) < 8.0
used = np.unique(Q); free = near.copy(); free[OUT] = False; free[HW] = False
qm = QuadMesh.from_corners(np.c_[x, np.zeros(len(x))], Q)
fz = np.flatnonzero(~free)
res = cn.resolve(qm, [cn.Frozen(fz)], boundary="frozen")
out, _ = smooth.run_schedule(qm, res, smooth.untangle_schedule() + smooth.user_schedule(outer=8), normals=np.tile([0.0, 0.0, 1.0], (len(Q), 1)))
x2 = np.asarray(out.points)[:, :2]
s1 = csj(x, Q); s2 = csj(x2, Q)
print("level 14 sj: raw %.3f, snapped %.3f (inverted %d), smoothed %.3f (inverted %d); %d nodes free" % (s0.min(), s1.min(), (s1 <= 0).sum(), s2.min(), (s2 <= 0).sum(), free.sum()))
if s2.min() > 0:
    F["X14_raw"] = X14; X[14] = x2; F["TUBE_DISK"] = TD; F["sj"][14] = s2
    pickle.dump(F, open("fullsec2.pkl", "wb")); print("fullsec2.pkl updated")
