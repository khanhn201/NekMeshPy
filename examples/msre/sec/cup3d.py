"""Cup layers on the 7x7 block: below the band zone (KN) the section sheds its rings one cup at a time.
A cup removing the closed chord loop(s) gamma: take the coarse section M_bot = M_top / gamma, extrude it one
layer, pillow the hexes over S (the cells gamma encloses) on every face except the top -> the top face is M_top
again, the bottom stays M_bot.  Stack:  KN plane (full section) -> cup 1 (junction + pin pillows) -> cup 2
(stringer ring) -> cup 3 (strip wall rows) -> 2 coarse layers.  -> cup3d.vtu, cup_*.png"""
import pickle, collections, sys, numpy as np
sys.path.insert(0, "../../..")
from nekmeshpy.quadmesh.quadmesh import QuadMesh
from nekmeshpy.quadmesh.smoother import constrain as cn, smooth

d = pickle.load(open("topo.pkl", "rb"))
Q0, LAB0, X0 = d["Q"].copy(), list(d["LAB"]), d["POS"][-1].copy()


def chords(Q):
    em = collections.defaultdict(list)
    for k, q in enumerate(Q):
        for a in range(4): em[frozenset((q[a], q[(a + 1) % 4]))].append((k, a))
    seen, out = {}, []
    for k0 in range(len(Q)):
        for p in (0, 1):
            if (k0, p) in seen: continue
            cid = len(out); cells = [(k0, p)]; seen[(k0, p)] = cid; closed = False
            for st in (p, p + 2):
                k, a = k0, st
                while True:
                    q = Q[k]; e = frozenset((q[(a + 2) % 4], q[(a + 3) % 4]))
                    nx = [c for c in em[e] if c[0] != k]
                    if not nx: break
                    k, a = nx[0]
                    if seen.get((k, a % 2)) == cid: closed = True; break
                    seen[(k, a % 2)] = cid; cells.append((k, a % 2))
                if closed: break
            out.append((closed, cells))
    return out


def enclosed(Q, ring_cells):
    """cells on the bounded side of a closed ring of cells (flood fill that never reaches the boundary)."""
    ring = set(ring_cells)
    em = collections.defaultdict(list)
    for k, q in enumerate(Q):
        for a in range(4): em[frozenset((q[a], q[(a + 1) % 4]))].append(k)
    bnd = {k for e, ks in em.items() if len(ks) == 1 for k in ks}
    nb = collections.defaultdict(set)
    for ks in em.values():
        if len(ks) == 2: nb[ks[0]].add(ks[1]); nb[ks[1]].add(ks[0])
    starts = {x for k in ring for x in nb[k] if x not in ring}
    seen = set()
    for s0 in starts:
        if s0 in seen: continue
        comp, st, hit = {s0}, [s0], False
        while st:
            x = st.pop(); hit |= x in bnd
            for y in nb[x]:
                if y not in ring and y not in comp: comp.add(y); st.append(y)
        seen |= comp
        if not hit: return comp
    return set()


def collapse(Q, X, loops):
    """2D chord collapse: every crossed edge of every loop cell shrinks to a point."""
    par = list(range(len(X)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    dead = set()
    for cells in loops:
        for k, p in cells:
            dead.add(k); q = Q[k]
            for a in (p, p + 2):
                u, w = f(q[a]), f(q[(a + 1) % 4])
                if u != w: par[max(u, w)] = min(u, w)
    keep = [k for k in range(len(Q)) if k not in dead]
    rep = np.array([f(v) for v in range(len(X))])
    used = np.unique(rep[np.array([Q[k] for k in keep]).ravel()])
    new = -np.ones(len(X), int); new[used] = np.arange(len(used))
    Xn = np.zeros((len(used), 2)); cnt = np.zeros(len(used))
    for v in range(len(X)):
        if new[rep[v]] >= 0: Xn[new[rep[v]]] += X[v]; cnt[new[rep[v]]] += 1
    Xn /= cnt[:, None]
    Qn = np.array([[new[rep[v]] for v in Q[k]] for k in keep])
    return Qn, Xn, keep, new[rep]


def smooth2d(Q, X, frozen_pts=None):
    qm = QuadMesh.from_corners(np.c_[X, np.zeros(len(X))], Q)
    cons = [cn.Frozen(np.array(sorted(frozen_pts)))] if frozen_pts else []
    res = cn.resolve(qm, cons, boundary="frozen")
    out, _ = smooth.run_schedule(qm, res, smooth.untangle_schedule() + smooth.user_schedule(outer=8), normals=np.tile([0.0, 0.0, 1.0], (len(Q), 1)))
    return np.asarray(out.points)[:, :2]


def nm(l):
    if l[0] in ("junc", "disk"): return l[0] + ":" + l[-1]
    if l[0] in ("vstrip", "hstrip"): return "row%d" % l[4]
    return l[0]


STEPS = [("junction + pin pillows", [{"junc:ring"}, {"disk:ring"}]),
         ("stringer ring", [{"ring"}]),
         ("strip wall rows", [{"junc:ring", "junc:star", "row0", "row3"}, {"junc:star", "row0", "row3"}])]

# ---------------------------------------------------------- 2D sequence ------------------------------------
meshes = [(Q0, X0, LAB0)]
cuts = []
STEPNAME = []
for name, sigs in STEPS:
    while True:
        Q, X, LAB = meshes[-1]
        loops = [cells for closed, cells in chords(Q) if closed and {nm(LAB[k]) for k, _ in cells} in sigs]
        if not loops: break
        pick, usedc, usedv = [], set(), set()                    # loops of one cup must not cross or touch
        for cells in loops:
            cs = {k for k, _ in cells}; vs = {v for k in cs for v in Q[k]}
            if cs & usedc or vs & usedv: continue
            pick.append(cells); usedc |= cs; usedv |= vs
        Qn, Xn, keep, vmap = collapse(Q, X, pick)
        newk = -np.ones(len(Q), int); newk[keep] = np.arange(len(keep))
        S = set(); empty = 0
        for cells in pick:
            en = enclosed(Q, [k for k, _ in cells]); empty += not en
            S |= {int(newk[k]) for k in en}
        if empty: print("   %d loops enclose nothing" % empty)
        S.discard(-1)
        finS_ = {v for k in S for v in Q[keep[k]]}               # merged node sits on its outer rail
        Xs = smooth2d(Qn, Xn)
        print("%-24s cup with %d loops: %d -> %d quads, enclosed %d cells" % (name, len(pick), len(Q), len(Qn), len(S)), flush=True)
        meshes.append((Qn, Xs, [LAB[k] for k in keep])); cuts.append((vmap, keep, S, pick)); STEPNAME.append(name)
STEPS = [(n_, None) for n_ in STEPNAME]

# ---------------------------------------------------------- 3D stack ---------------------------------------
pts, hexes, tag = [], [], []
def addp(p): pts.append(tuple(p)); return len(pts) - 1
DZ = 6.0
Qc, Xc, Lc = meshes[-1]
z = -DZ * (len(STEPS) + 2)
cur = [addp((x, y, z)) for x, y in Xc]
for L in range(2):                                # coarse far-field layers
    z += DZ; up = [addp((x, y, z)) for x, y in Xc]
    for q in Qc: hexes.append([cur[v] for v in q] + [up[v] for v in q]); tag.append(0)
    cur = up
for si in range(len(STEPS) - 1, -1, -1):          # each cup: pillow of S (all faces but the top) over the coarse prism
    Qt, Xt, Lt = meshes[si]; Qb, Xb, Lb = meshes[si + 1]; vmap, keep, S, loops = cuts[si]
    zb, zt = z, z + DZ; z = zt
    pre = collections.defaultdict(list)
    for v in range(len(Xt)): pre[vmap[v]].append(v)
    finS = {v for k in S for v in Qt[keep[k]]}
    inS = {b for k in S for b in Qb[k]}
    outS = {b for k in range(len(Qb)) if k not in S for b in Qb[k]}
    bndS = {b for b in inS if len(pre[b]) == 2}
    ecS = collections.Counter(frozenset((Qb[k][a], Qb[k][(a + 1) % 4])) for k in S for a in range(4))
    ecA = collections.Counter(frozenset((q[a], q[(a + 1) % 4])) for q in Qb for a in range(4))
    dS = [e for e, c in ecS.items() if c == 1 and ecA[e] == 2]
    nring = sum(len(c) for c in loops)
    T, Tp = {}, {}
    for b, vs in pre.items():
        inn = [v for v in vs if v in finS]; out = [v for v in vs if v not in finS]
        if b in bndS:
            assert len(inn) == 1 and len(out) == 1, (b, vs, inn, out)
            T[b], Tp[b] = addp((*Xt[out[0]], zt)), addp((*Xt[inn[0]], zt))
        else:
            assert len(vs) == 1, (b, vs)
            T[b] = addp((*Xt[vs[0]], zt))
    Bp = {b: addp((*(Xt[[v for v in pre[b] if v in finS][0]]), zb + 0.4 * DZ)) for b in inS}
    for k in range(len(Qb)):
        q = Qb[k]
        if k not in S:
            hexes.append([cur[b] for b in q] + [T[b] for b in q]); tag.append(1)
        else:
            hexes.append([cur[b] for b in q] + [Bp[b] for b in q]); tag.append(2)                     # cup floor
            hexes.append([Bp[b] for b in q] + [Tp.get(b, T[b]) if b in bndS else T[b] for b in q]); tag.append(3)
    for cells in loops:                                                                         # cup walls, one per ring cell
        for k, p in cells:
            q = Qt[k]; bq = [vmap[v] for v in q]
            hexes.append([Bp[b] if v in finS else cur[b] for v, b in zip(q, bq)] + [Tp[b] if v in finS else T[b] for v, b in zip(q, bq)])
            tag.append(4)
    print("cup %-24s S %d cells, ring cells %d" % (STEPS[si][0], len(S), nring), flush=True)
    cur = [None] * len(Xt)
    for b, vs in pre.items():
        for v in vs: cur[v] = Tp[b] if (b in bndS and v in finS) else T[b]
for k_ in range(2):                                 # two layers of the full section above (the band zone)
    Qt, Xt, Lt = meshes[0]; z += DZ; up = [addp((x, y, z)) for x, y in Xt]
    for q in Qt: hexes.append([cur[v] for v in q] + [up[v] for v in q]); tag.append(5)
    cur = up
P_ = np.array(pts); H_ = np.array(hexes); T_ = np.array(tag)
FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
fc = collections.Counter(frozenset(h[list(f)]) for h in H_ for f in FACES)
print("hexes", len(H_), dict(collections.Counter(T_)), "degenerate", sum(len(set(h)) < 8 for h in H_),
      "faces in >2 hexes", sum(c > 2 for c in fc.values()))
pickle.dump(dict(P=P_, H=H_, T=T_, meshes=meshes, cuts=cuts), open("cup3d.pkl", "wb"))

from nekmeshpy.hexmesh.hexmesh import HexMesh
from nekmeshpy.hexmesh import smoother as hs
from nekmeshpy.tags.tags import Tags
m = HexMesh.from_corners(P_, H_, Tags.from_dense(np.array(["c%d" % t for t in T_])))
sj0 = hs.corner_metrics(P_, H_).sj.min(1)
res = hs.resolve(m, [], boundary="frozen")
for it in range(3):
    m, _ = hs.optimize(m, res, iters=60)
    P2 = np.asarray(m.points); sj1 = hs.corner_metrics(P2, H_).sj.min(1)
    print("3D optimize pass %d: min sj %.3f -> %.3f, inverted %d -> %d" % (it, sj0.min(), sj1.min(), (sj0 <= 0).sum(), (sj1 <= 0).sum()), flush=True)
    if (sj1 > 0.05).all(): break
pickle.dump(dict(P=P2, H=H_, T=T_, P0=P_, meshes=meshes, cuts=cuts), open("cup3d.pkl", "wb"))
