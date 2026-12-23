"""Boundary layer: one pillow of hexes on the fluid side of every fluid/solid face, per fluid group.  A group
ends at every band plane where the walls above and below face apart (no single copy direction serves both), so
the pillow also runs across the channel there: core | core_lo | A | B | C..D | E | F3..F0 | H..lower head +
downcomer.  Copies sit DELTA (0.762 mm, at most 30% of the shortest fluid edge there) into the fluid,
sliding along the domain boundary where they touch it; the few hexes the averaged normal folds get their
copies re-placed by the hex optimizer on a local patch.
usage: bl_pillow.py assembled.pkl OUT.pkl   -> OUT.pkl (mesh, layer, part, split: wall node -> copy)"""
import os, sys, pickle, time, collections
import numpy as np
from nekmeshpy import HexMesh, hexmesh
from nekmeshpy.tags.tags import Tags
from nekmeshpy.hexmesh import smoother as hs
t0 = time.time()
_FPT = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
def twisted(P, hx):                                   # a face whose corner turns disagree with its mean normal (a bow-tie)
    q = P[hx[:, _FPT]]; n = np.cross(np.roll(q, -1, axis=2) - q, np.roll(q, 1, axis=2) - q)
    return ((n * n.mean(2, keepdims=True)).sum(3) <= 0).any(2).any(1)
DELTA = float(os.environ.get("DELTA", "0.762"))
FRAC = float(os.environ.get("FRAC", "0.3"))
LPCOS = float(os.environ.get("LPCOS", "0.3"))
D = pickle.load(open(sys.argv[1], "rb")); m, layer, part = D["mesh"], D["layer"], D["part"]
X = np.asarray(m.points, float); H = np.asarray(m.corners).copy(); E = len(H)
tags = m.element_tags.to_dense(); fluid = tags == "fluid"
fdense = m.face_tags.to_dense()
GRP = {"U1a": 1, "U1b": 1, "U2": 1, "U3c": 1, "core": 1, "core_lo": 2, "A": 3, "B": 4, "C": 1, "D": 1, "E": 2,
       "F3": 3, "F2": 3, "F1": 3, "F0": 3}           # a new group at every plane where the walls above and below face apart:
                                                     # core|core_lo, core_lo|A, A|B, B|C, D|E, E|F3, F0|H (one copy per band side)
Z_CORE_LO = (411.29, 434.4)                          # the stack's core_lo planes: those layers are named "core" in build3d
grp = np.array([GRP.get(l, 4) for l in layer])
_zc = X[H].mean(1)[:, 2]
grp[(np.asarray(layer) == "core") & (np.asarray(part) == "stack") & (_zc > Z_CORE_LO[0]) & (_zc < Z_CORE_LO[1])] = GRP["core_lo"]
grp[np.isin(part, ["head_top", "pocket"])] = 1
grp[np.isin(part, ["downcomer", "volute", "L2"])] = 4
FACES = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])   # outward
key_of = lambda f: np.sort(f, 1)
allf = H[:, FACES].reshape(-1, 4)                                    # (6E,4) outward faces
fk = np.ascontiguousarray(key_of(allf)).view(np.dtype((np.void, 32))).ravel()
order = np.argsort(fk, kind="stable"); fks = fk[order]
same = np.r_[fks[1:] == fks[:-1], False]
pair_a = order[np.flatnonzero(same)]; pair_b = order[np.flatnonzero(same) + 1]
ha, hb = pair_a // 6, pair_b // 6
print("faces: %d interior pairs (%.0fs)" % (len(ha), time.time() - t0), flush=True)
cls = np.where(fluid, grp, -1)                                        # -1 solid
NOPIL = 9                                                              # rim fluid: its own group, never pillowed (user: no BL on the rim)
if os.environ.get("NO_BL_RIM", "1") == "1":
    _F = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sec", "fullsec.pkl"), "rb"))
    _own = np.asarray(_F["own"]); _k = np.flatnonzero(_own == 0)
    RIMQ = np.zeros(len(_own), bool)
    if "NOBL" in _F: RIMQ = np.asarray(_F["NOBL"], bool).copy()
    else: RIMQ[_k[[l[0] in ("gap", "rcell") or (l[0] == "junc" and isinstance(l[1], tuple) and l[1][0] == "T") for l in _F["LABr"]]]] = True
    _qid = np.asarray(pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "stack_raw.pkl"), "rb"))["qid"])
    assert (np.asarray(part[:len(_qid)]) == "stack").all() and (np.asarray(part) == "stack").sum() == len(_qid)
    rimhex = np.zeros(E, bool); rimhex[:len(_qid)] = RIMQ[_qid] & (np.asarray(layer[:len(_qid)]) != "L2c")   # the plenum cups under the floor stay lower head
    cls[rimhex & fluid] = NOPIL
    print("rim (gap / rim cells / terminal junctions): %d fluid hexes, no boundary layer" % (rimhex & fluid).sum(), flush=True)
PILG = lambda c: (c >= 1) & (c <= 4)                                   # the pillowed groups
LOCK = set()
FLIPF = os.environ.get("BL_FLIP", os.path.join(os.path.dirname(os.path.abspath(sys.argv[2])), "bl_flip.npy"))
if os.path.exists(FLIPF):
    _fl = np.load(FLIPF); cls[_fl[:, 0]] = _fl[:, 1]; LOCK.update(_fl[:, 0].tolist())   # the pinch fixes below may not undo them
    print("applied %d cell reassignments from %s (earlier passes)" % (len(_fl), FLIPF), flush=True)
# pinch edges: 4+ pillow faces on one edge (two fluid cells, or two groups, meeting only along it) -- no copy can follow
# both sides; reassign one hex around the edge (the change removing most pillow faces there, smallest hex on ties)
EKEY = lambda a, b_: np.minimum(a, b_) * (len(X) + 1) + np.maximum(a, b_)
FE = [(0, 1), (1, 2), (2, 3), (3, 0)]
vh_o = np.argsort(H.ravel(), kind="stable"); vh_s = np.searchsorted(H.ravel()[vh_o], np.arange(len(X) + 1))
hexes_at = lambda v: vh_o[vh_s[v]:vh_s[v + 1]] // 8
vol = np.abs(np.einsum("ij,ij->i", X[H[:, 1]] - X[H[:, 0]], np.cross(X[H[:, 3]] - X[H[:, 0]], X[H[:, 4]] - X[H[:, 0]])))
nflip = collections.Counter()
for it in range(int(os.environ.get("PINCH_ROUNDS", "8"))):
    pm = (cls[ha] != cls[hb]) & (PILG(cls[ha]) | PILG(cls[hb]))
    fn = allf[pair_a[pm]]
    ek = np.concatenate([EKEY(fn[:, a], fn[:, b_]) for a, b_ in FE])
    uk, cnt_e = np.unique(ek, return_counts=True)
    pin = uk[cnt_e >= 4]
    if not len(pin): break
    if it == 0: print("PINCH CHECK: %d pinch edges in the assembled materials (should be 0: a material-stage defect)" % len(pin), flush=True)
    if os.environ.get("BL_PINCH_STRICT") == "1":
        raise SystemExit("BL_PINCH_STRICT: %d pinch edges in the assembled materials -- fix the material stage, not here" % len(pin))
    for key in pin:
        u, v = int(key // (len(X) + 1)), int(key % (len(X) + 1))
        hs_ = np.intersect1d(hexes_at(u), hexes_at(v))
        def count(c):
            n = 0
            for i in range(len(hs_)):
                for j in range(i + 1, len(hs_)):
                    sh = np.intersect1d(H[hs_[i]], H[hs_[j]])
                    if len(sh) == 4 and c[i] != c[j] and (1 <= c[i] <= 4 or 1 <= c[j] <= 4): n += 1
            return n
        c0 = cls[hs_].copy(); best = (count(c0), 0.0, None, None)
        for i in range(len(hs_)):
            if hs_[i] in LOCK: continue
            for cv in set(c0.tolist()) - {c0[i]}:
                c1 = c0.copy(); c1[i] = cv; n1 = count(c1)
                if (n1, vol[hs_[i]]) < best[:2]: best = (n1, vol[hs_[i]], hs_[i], cv)
        if best[2] is not None:
            nflip[("fluid" if cls[best[2]] >= 0 else "solid") + "->" + ("fluid" if best[3] >= 0 else "solid")] += 1
            cls[best[2]] = best[3]
    print("pinch round %d: %d pinch edges (%.0fs)" % (it, len(pin), time.time() - t0), flush=True)
if nflip:
    fluid = cls >= 0; tags = np.where(fluid, "fluid", "solid"); grp = np.where(fluid, cls, grp)
    print("pinch edges resolved by reassigning hexes:", dict(nflip), flush=True)
    if os.environ.get("BL_PINCH_STRICT") == "1": raise SystemExit("BL_PINCH_STRICT: %d hexes would change material at pinch edges -- the materials must be pinch-free" % sum(nflip.values()))
pil = []                                                              # (fluid hex, its local face, other hex)
m_ab = PILG(cls[ha]) & (cls[ha] != cls[hb])
m_ba = PILG(cls[hb]) & (cls[ha] != cls[hb])
pil = np.r_[pair_a[m_ab], pair_b[m_ba]]                               # global face slots (hex*6+i) on the pillowed side
print("pillow faces: %d (fluid/solid %d, between groups %d) (%.0fs)" % (len(pil), ((cls[pil // 6] >= 0) & (cls[np.r_[hb[m_ab], ha[m_ba]]] < 0)).sum(),
      ((cls[np.r_[hb[m_ab], ha[m_ba]]] >= 0)).sum(), time.time() - t0), flush=True)
# boundary of the domain: faces seen once
cnt = np.bincount(np.searchsorted(np.unique(fk), fk))
bslot = np.flatnonzero(cnt[np.searchsorted(np.unique(fk), fk)] == 1)
bnode_n = np.zeros((len(X), 3))
bp = X[allf[bslot]]
bn = np.cross(bp[:, 2] - bp[:, 0], bp[:, 3] - bp[:, 1]); bn /= np.linalg.norm(bn, axis=1)[:, None]
for k in range(4): np.add.at(bnode_n, allf[bslot, k], bn)
onb = np.linalg.norm(bnode_n, axis=1) > 0
# vertex pinches: a node whose pillow faces (per group) admit no single copy direction -- reassign one hex around it
from scipy.optimize import linprog
nb_slot = -np.ones(6 * E, np.int64); nb_slot[pair_a] = hb; nb_slot[pair_b] = ha


def node_normals(v, ovr):
    out = collections.defaultdict(list)
    for h in hexes_at(v):
        ch = ovr.get(h, cls[h])
        if not 1 <= ch <= 4: continue
        for i in range(6):
            f = H[h, FACES[i]]
            if v not in f: continue
            o = nb_slot[h * 6 + i]
            if o < 0 or ovr.get(o, cls[o]) == ch: continue
            k = int(np.flatnonzero(f == v)[0]); p = X[f]                 # the face's own normal at this corner: what the
            n_ = np.cross(p[(k + 1) % 4] - p[k], p[(k - 1) % 4] - p[k]); out[ch].append(-n_ / np.linalg.norm(n_))   # LP places by
    return out


def has_dir(Nn, v):
    Nn = np.asarray(Nn); A_eq = b_eq = None
    if onb[v]:
        tb_ = bnode_n[v] / np.linalg.norm(bnode_n[v]); A_eq = np.r_[tb_, 0.0][None]; b_eq = [0.0]
    r_ = linprog(np.r_[0.0, 0.0, 0.0, -1.0], A_ub=np.c_[-Nn, np.ones(len(Nn))], b_ub=np.zeros(len(Nn)), A_eq=A_eq, b_eq=b_eq,
                 bounds=[(-1, 1)] * 3 + [(None, 1)], method="highs")
    return r_.status == 0 and r_.x[3] > TMIN


def all_ok(v, ovr):
    return all(has_dir(N_, v) for N_ in node_normals(v, ovr).values())


TMIN = float(os.environ.get("TMIN", "0.15"))         # a copy direction must clear every incident face by this cos
vflip = collections.Counter()
for it in range(int(os.environ.get("VPINCH_ROUNDS", "6"))):
    pm = (cls[ha] != cls[hb]) & (PILG(cls[ha]) | PILG(cls[hb]))
    sl_ = np.r_[pair_a[pm & PILG(cls[ha])], pair_b[pm & PILG(cls[hb])]]
    Fv = H[sl_ // 6][np.arange(len(sl_))[:, None], FACES[sl_ % 6]]
    pv = X[Fv]; nv = np.cross(pv[:, 2] - pv[:, 0], pv[:, 3] - pv[:, 1]); nv /= np.linalg.norm(nv, axis=1)[:, None]
    gk = cls[sl_ // 6]
    acc = {}
    for g_ in np.unique(gk):
        a_ = np.zeros((len(X), 3)); s_ = gk == g_
        for k in range(4): np.add.at(a_, Fv[s_, k], -nv[s_])
        a_ /= np.maximum(np.linalg.norm(a_, axis=1), 1e-12)[:, None]
        cm = np.full(len(X), np.inf)
        for k in range(4): np.minimum.at(cm, Fv[s_, k], (a_[Fv[s_, k]] * -nv[s_]).sum(1))
        acc[g_] = np.flatnonzero(cm < 0.2)
    cand = np.unique(np.concatenate(list(acc.values())))
    bad_v = [int(v) for v in cand if not all_ok(int(v), {})]
    print("vertex pinch round %d: %d candidates, %d nodes with no copy direction (%.0fs)" % (it, len(cand), len(bad_v), time.time() - t0), flush=True)
    if not bad_v: break
    for v in bad_v:
        if all_ok(v, {}): continue
        hs_ = hexes_at(v); vals = set(cls[hs_].tolist()) | {-1}; best = None
        for h in sorted((h for h in hs_ if h not in LOCK), key=lambda h: vol[h]):
            for cv in vals - {cls[h]}:
                if all_ok(v, {h: cv}) and all(all_ok(int(w), {h: cv}) for w in H[h] if w != v):
                    best = (h, cv); break
            if best: break
        if best is None:                                   # no single hex: a pair around the node
            import itertools
            hs2 = sorted((h for h in hs_ if h not in LOCK), key=lambda h: vol[h])
            for h1, h2 in itertools.combinations(hs2, 2):
                for c1 in vals - {cls[h1]}:
                    for c2 in vals - {cls[h2]}:
                        o_ = {h1: c1, h2: c2}
                        if all_ok(v, o_) and all(all_ok(int(w), o_) for w in np.unique(np.r_[H[h1], H[h2]]) if w != v):
                            best = (h1, c1, h2, c2); break
                    if best: break
                if best: break
            if best is None:                               # a saddle across a band interface: three cells round the node
                for h1, h2, h3 in itertools.combinations(hs2, 3):
                    for c1 in vals - {cls[h1]}:
                        for c2 in vals - {cls[h2]}:
                            for c3 in vals - {cls[h3]}:
                                o_ = {h1: c1, h2: c2, h3: c3}
                                if all_ok(v, o_) and all(all_ok(int(w), o_) for w in np.unique(np.r_[H[h1], H[h2], H[h3]]) if w != v):
                                    best = (h1, c1, h2, c2, h3, c3); break
                            if best: break
                        if best: break
                    if best: break
            def _nodir(w):                                 # no direction at all, read off the corner normals the layer
                global TMIN                                # itself is placed by (not just short of TMIN's margin)
                out_ = collections.defaultdict(list)
                for h in hexes_at(w):
                    ch = cls[h]
                    if not 1 <= ch <= 4: continue
                    for i in range(6):
                        f = H[h, FACES[i]]
                        if w not in f: continue
                        o = nb_slot[h * 6 + i]
                        if o < 0 or cls[o] == ch: continue
                        k = int(np.flatnonzero(f == w)[0]); p = X[f]
                        n_ = np.cross(p[(k + 1) % 4] - p[k], p[(k - 1) % 4] - p[k]); out_[ch].append(-n_ / np.linalg.norm(n_))
                t_ = TMIN; TMIN = 1e-3; r_ = not all(has_dir(N_, w) for N_ in out_.values()); TMIN = t_; return r_
            if best is None and it >= 2 and _nodir(v):    # a helical saddle: three cells, one beyond the node's own ring
                near = [int(h) for h in hs2]
                outer = sorted({int(h) for w in np.unique(H[list(hs_)]) for h in hexes_at(w)} - set(int(h) for h in hs_) - LOCK, key=lambda h: vol[h])
                flip = lambda h: -1 if cls[h] >= 1 else (4 if cls[h] == -1 else None)
                for h1, h2, h3 in itertools.combinations(near + outer, 3):
                    if h1 not in near: break
                    o_ = {h: flip(h) for h in (h1, h2, h3)}
                    if None in o_.values(): continue
                    if all_ok(v, o_) and all(all_ok(int(w), o_) for w in np.unique(np.r_[H[h1], H[h2], H[h3]]) if w != v):
                        best = (h1, o_[h1], h2, o_[h2], h3, o_[h3]); print("  helical saddle at %s: cells %s flipped" % (np.round(X[v], 1).tolist(), {h: int(o_[h]) for h in o_}), flush=True); break
            if best:
                for hh, cc in zip(best[0::2], best[1::2]):
                    vflip[("fluid" if cls[hh] >= 0 else "solid") + "->" + ("fluid" if cc >= 0 else "solid")] += 1; cls[hh] = cc
            continue
        if best:
            vflip[("fluid" if cls[best[0]] >= 0 else "solid") + "->" + ("fluid" if best[1] >= 0 else "solid")] += 1
            cls[best[0]] = best[1]
if vflip:
    fluid = cls >= 0; tags = np.where(fluid, "fluid", "solid"); grp = np.where(fluid, cls, grp)
    print("vertex pinches resolved by reassigning hexes:", dict(vflip), flush=True)
    if os.environ.get("BL_PINCH_STRICT") == "1": raise SystemExit("BL_PINCH_STRICT: %d hexes would change material at vertex pinches -- no copy direction there" % sum(vflip.values()))
    m_ab = PILG(cls[ha]) & (cls[ha] != cls[hb]); m_ba = PILG(cls[hb]) & (cls[ha] != cls[hb])
    pil = np.r_[pair_a[m_ab], pair_b[m_ba]]
# per group: copies, offsets, rewired fluid hexes, pillow hexes
newX = [X]; nxt = len(X); newH = []; split = {}; NODIR = []; ORIG = []; PFF = []; PFO = []
for g in range(1, 5):
    sl = pil[cls[pil // 6] == g]
    if not len(sl): continue
    hsel, fsel = sl // 6, sl % 6
    F = H[hsel[:, None], FACES[fsel]]                                 # outward from the fluid hex
    p = X[F]; nrm = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]); nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    nodes = np.unique(F)
    acc = np.zeros((len(X), 3))
    for k in range(4): np.add.at(acc, F[:, k], nrm)
    n_in = -acc[nodes]
    b = onb[nodes]                                                    # slide along the domain boundary
    if b.any():
        tb = bnode_n[nodes[b]] / np.linalg.norm(bnode_n[nodes[b]], axis=1)[:, None]
        n_in[b] -= (n_in[b] * tb).sum(1)[:, None] * tb
    n_in /= np.maximum(np.linalg.norm(n_in, axis=1), 1e-12)[:, None]
    # where the wall faces fold back on each other (one-cell solids / slots, channel ends) the averaged normal can see
    # a face edge-on or from behind: there, the direction that maximises the worst dot with every incident face normal
    li = -np.ones(len(X), np.int64); li[nodes] = np.arange(len(nodes))
    fn_ = np.repeat(np.arange(len(F)), 4); fv_ = li[F.ravel()]
    cn_ = np.cross(np.roll(p, -1, axis=1) - p, np.roll(p, 1, axis=1) - p)          # each face's own normal at each corner:
    cn_ = (cn_ / np.maximum(np.linalg.norm(cn_, axis=2, keepdims=True), 1e-300)).reshape(-1, 3)   # the pillow hex's corner Jacobian
    cmin = np.full(len(nodes), np.inf); np.minimum.at(cmin, fv_, -(n_in[fv_] * cn_).sum(1))
    low = np.flatnonzero(cmin < LPCOS)
    if len(low):
        from scipy.optimize import linprog
        o_ = np.argsort(fv_, kind="stable"); st_ = np.searchsorted(fv_[o_], np.arange(len(nodes) + 1))
        nfix = nnone = 0
        for i in low:
            Nn = -cn_[o_[st_[i]:st_[i + 1]]]
            A_eq = b_eq = None
            if b[i]:
                tb_ = bnode_n[nodes[i]] / np.linalg.norm(bnode_n[nodes[i]]); A_eq = np.r_[tb_, 0.0][None]; b_eq = [0.0]
            r_ = linprog(np.r_[0.0, 0.0, 0.0, -1.0], A_ub=np.c_[-Nn, np.ones(len(Nn))], b_ub=np.zeros(len(Nn)),
                         A_eq=A_eq, b_eq=b_eq, bounds=[(-1, 1)] * 3 + [(None, 1)], method="highs")
            if r_.status == 0 and r_.x[3] > 1e-3:
                dd = r_.x[:3] / np.linalg.norm(r_.x[:3])
                if (Nn @ dd).min() > cmin[i]:
                    n_in[i] = dd; nfix += 1
            else:
                nnone += 1; NODIR.append((g, int(nodes[i]), len(Nn)))
        print("  group %d: %d nodes see a wall face at cos < %.2f; %d re-aimed by LP, %d have no direction seeing all faces" % (
            g, len(low), LPCOS, nfix, nnone), flush=True)
    S = np.flatnonzero(cls == g)
    # shortest fluid edge at each node (of this group's hexes)
    emin = np.full(len(X), np.inf)
    EDG = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    for a, b_ in EDG:
        L = np.linalg.norm(X[H[S, a]] - X[H[S, b_]], axis=1)
        np.minimum.at(emin, H[S, a], L); np.minimum.at(emin, H[S, b_], L)
    dl = np.minimum(DELTA, FRAC * emin[nodes])
    cid = np.arange(nxt, nxt + len(nodes)); nxt += len(nodes)
    ORIG.append(nodes.copy())
    PFF.append(hsel); PFO.append(nb_slot[sl])
    newX.append(X[nodes] + dl[:, None] * n_in)
    mp = -np.ones(len(X) + 1, np.int64); mp[nodes] = cid
    rew = H[S]; r2 = mp[rew]; H[S] = np.where(r2 >= 0, r2, rew)
    newH.append(np.c_[F[:, ::-1], mp[F[:, ::-1]]])
    for a_, c_ in zip(nodes, cid): split.setdefault(int(a_), []).append(int(c_))
    print("group %d: %d fluid hexes, %d pillow faces, %d copies, thickness %.3f..%.3f mm (%.0fs)" % (
        g, len(S), len(sl), len(nodes), dl.min(), dl.max(), time.time() - t0), flush=True)
if os.environ.get("NODIR_DUMP"):
    nd_ = np.array([v for _, v, _ in NODIR], int); pickle.dump(dict(nodir=NODIR, X=X[nd_], H0=np.asarray(m.corners), fluid=fluid, grp=grp, layer=layer, part=part), open(os.environ["NODIR_DUMP"], "wb"))
    print("dumped %d no-direction nodes" % len(nd_)); sys.exit()
X2 = np.concatenate(newX); BLH = np.concatenate(newH); H2 = np.r_[H, BLH]
tags2 = np.r_[tags, np.full(len(BLH), "fluid")]
layer2 = np.r_[layer, np.full(len(BLH), "bl")]; part2 = np.r_[part, np.full(len(BLH), "bl")]
sj = hs.corner_metrics(X2, H2).sj.min(1)
print("with the layer: %d hexes (+%d), min sj %.4f, inverted %d, below 0.05: %d (%.0fs)" % (len(H2), len(BLH), sj.min(), (sj <= 0).sum(), (sj < 0.05).sum(), time.time() - t0), flush=True)
orig = np.r_[np.arange(len(X)), np.concatenate(ORIG)]                    # copy -> its wall node
for it in range(int(os.environ.get("BL_SHRINK", "8"))):                # thin the layer where it folds a cell: copies of
    _cp = np.flatnonzero((H2 >= len(X)).any(1)); _tw = np.zeros(len(H2), bool)     # the inverted hexes halve their offset --
    for _lo in range(0, len(_cp), 400000): _tw[_cp[_lo:_lo + 400000]] = twisted(X2, H2[_cp[_lo:_lo + 400000]])   # and a cell
    badh = np.flatnonzero((sj <= 0) | _tw)                             # the copies bow-tied (a rewired fluid hex's face)
    if not len(badh): break
    if _tw.any(): print("  twisted: %s" % [(int(h), np.round(X2[H2[h]].mean(0), 1).tolist(), str(layer2[h])) for h in np.flatnonzero(_tw)[:6]], flush=True)
    if it and len(badh) >= _nb_prev:                                   # halving stopped helping: undo it -- a copy thinned
        X2[_cv_prev] = _x_prev; sj = hs.corner_metrics(X2, H2).sj.min(1)   # towards nothing is a degenerate cell, not a fix
        print("shrink %d: no longer reducing (%d bad), last halving undone" % (it, len(badh)), flush=True); break
    _nb_prev = len(badh)
    cv = np.unique(H2[badh]); cv = cv[cv >= len(X)]
    _cv_prev = cv; _x_prev = X2[cv].copy()
    X2[cv] = X2[orig[cv]] + 0.5 * (X2[cv] - X2[orig[cv]])
    sj = hs.corner_metrics(X2, H2).sj.min(1)
    print("shrink %d: %d copies halved (%d twisted before) -> min sj %.4f, inverted %d, below 0.05: %d (%.0fs)" % (it, len(cv), _tw.sum(), sj.min(), (sj <= 0).sum(), (sj < 0.05).sum(), time.time() - t0), flush=True)
# local repair: copies of the bad hexes re-placed by the optimizer, on a 2-ring patch
copies = np.zeros(len(X2), bool); copies[len(X):] = True
wallv = np.zeros(len(X2), bool); wallv[np.unique(BLH[:, :4])] = True          # the solid-side face nodes stay put
inner_f = np.zeros(len(X2), bool); inner_f[np.unique(H2[:E][fluid])] = True    # nodes of the (rewired) fluid hexes
sol2 = tags2 == "solid"
WALL_DEG = float(os.environ.get("WALL_DEG", "30"))
def wall_constraints(near, sub_v, loc, fz_):
    """the fluid | solid walls inside a repair patch: a node on one smooth wall slides on it (the patch's wall faces as
    they are now, a triangle surface), a node where walls meet at an edge or corner is frozen; nothing leaves its wall."""
    Hl = loc[H2[near]]; F_ = Hl[:, FACES].reshape(-1, 4); sf = np.repeat(sol2[near], 6)
    k_ = np.sort(F_, 1); o_ = np.lexsort(k_.T[::-1]); k_, F_, sf = k_[o_], F_[o_], sf[o_]
    i_ = np.flatnonzero((k_[1:] == k_[:-1]).all(1) & (sf[1:] != sf[:-1]))
    WF = np.where(sf[i_][:, None], F_[i_], F_[i_ + 1])                 # each wall face as its solid hex sees it (outward)
    if not len(WF): return [hs.Frozen(fz_)], np.zeros(0, np.int64), None
    P_ = X2[sub_v]; n_ = np.cross(P_[WF[:, 2]] - P_[WF[:, 0]], P_[WF[:, 3]] - P_[WF[:, 1]]); n_ /= np.linalg.norm(n_, axis=1)[:, None]
    nv = collections.defaultdict(list)
    for f, q in enumerate(WF):
        for v in q: nv[int(v)].append(n_[f])
    smooth, edge = [], []
    ct = np.cos(np.radians(WALL_DEG))
    for v, ns in nv.items():
        ns = np.array(ns); (smooth if (ns @ ns.T).min() > ct else edge).append(v)
    S = hs.surface_from_trimesh(P_, np.r_[WF[:, [0, 1, 2]], WF[:, [0, 2, 3]]])
    fz2 = np.union1d(fz_, np.array(edge, np.int64)); sl = np.setdiff1d(np.array(smooth, np.int64), fz2)
    return [hs.Frozen(fz2)] + ([hs.OnSurface(sl, S)] if len(sl) else []), np.array(sorted(nv), np.int64), S
WALL_TOL = float(os.environ.get("WALL_TOL", "0.01"))
wall_off = 0.0
RINGS = int(os.environ.get("BL_RINGS", "3"))
REP_THR = float(os.environ.get("REP_THR", "0.0"))                          # repair the inverted hexes only
REP_ALL = os.environ.get("REP_ALL", "1") == "1"
prev_bad = 0
for rnd in range(int(os.environ.get("BL_ROUNDS", "4"))):
    bad = np.flatnonzero(sj <= REP_THR)
    if not len(bad): break
    near = bad
    if rnd and (sj <= REP_THR).sum() >= prev_bad: RINGS += 2                     # stuck: a wider patch
    prev_bad = (sj <= REP_THR).sum()
    for _ in range(RINGS):
        near = np.flatnonzero(np.isin(H2, np.unique(H2[near])).any(1))
    sub_v = np.unique(H2[near]); loc = -np.ones(len(X2), np.int64); loc[sub_v] = np.arange(len(sub_v))
    sm = HexMesh.from_corners(X2[sub_v], loc[H2[near]])
    fv = sub_v if REP_ALL else sub_v[(copies[sub_v] | inner_f[sub_v]) & ~wallv[sub_v]]   # REP_ALL: the wall may move too (patch rim frozen)
    Hl = loc[H2[near]]                                                       # the patch's own rim (cut faces): frozen;
    fk_ = np.sort(Hl[:, FACES].reshape(-1, 4), 1)                             # the domain boundary inside it: slides
    u_, ic_, cn_ = np.unique(fk_, axis=0, return_inverse=True, return_counts=True)
    rim_ = np.zeros(len(sub_v), bool); rim_[np.unique(u_[cn_ == 1])] = True
    cut_ = rim_ & ~onb[orig[sub_v]]
    fz_ = np.flatnonzero(~np.isin(np.arange(len(sub_v)), loc[fv]) | cut_)
    cons_, wv_, S_ = wall_constraints(near, sub_v, loc, fz_)
    res = hs.resolve(sm, cons_, boundary="slide" if REP_ALL else "frozen")
    sched = (hs.untangle_schedule() if (sj[near] <= 0).any() else []) + [("optimize", {"iters": 80, "samples": 3})]
    sm2, _ = hs.run_schedule(sm, res, sched)
    Xn = np.asarray(sm2.points); sj_new = hs.corner_metrics(Xn, loc[H2[near]]).sj.min(1)
    if sj_new.min() > sj[near].min() or (sj_new <= 0).sum() < (sj[near] <= 0).sum():
        ring_ = np.flatnonzero(np.isin(H2, sub_v).any(1)); tw0_ = twisted(X2, H2[ring_]); Xb_ = X2.copy()
        if len(wv_):                                         # the walls did not move off themselves
            mv_ = wv_[np.linalg.norm(Xn[wv_] - X2[sub_v][wv_], axis=1) > 0]
            if len(mv_): wall_off = max(wall_off, float(np.linalg.norm(S_.project(Xn[mv_]) - Xn[mv_], axis=1).max()))
        X2[sub_v] = Xn
        for _ in range(20):                                  # cells the patch twisted: their nodes go back, until none are
            nt_ = ring_[twisted(X2, H2[ring_]) & ~tw0_]
            if not len(nt_): break
            bk_ = np.unique(H2[nt_]); X2[bk_] = Xb_[bk_]
    sj = hs.corner_metrics(X2, H2).sj.min(1)
    print("repair %d: patch %d hexes, %d free nodes -> min sj %.4f, inverted %d, below 0.05: %d (%.0fs)" % (
        rnd, len(near), len(fv), sj.min(), (sj <= 0).sum(), (sj < 0.05).sum(), time.time() - t0), flush=True)
    print("  walls: %d wall nodes in the patch, largest distance of a moved one off its wall %.2e mm" % (len(wv_), wall_off), flush=True)
    if wall_off > WALL_TOL: raise SystemExit("BL repair moved a wall node %.3g mm off its wall (WALL_TOL %g)" % (wall_off, WALL_TOL))
if os.environ.get("BL_DUMP"):
    bad_ = np.flatnonzero(sj <= 0); cA = X2[H2[bad_]].mean(1)
    pickle.dump(dict(c=cA, sj=sj[bad_], layer=layer2[bad_], part=part2[bad_], isbl=bad_ >= E, ncopy=(H2[bad_] >= len(X)).sum(1),
                     hexX=X2[H2[bad_]], cls=np.r_[cls, np.full(len(BLH), -9)][bad_]), open(os.environ["BL_DUMP"], "wb"))
    print("dumped %d inverted" % len(bad_)); sys.exit()
def lattice_min(C, n=5, chunk=20000):
    """min scaled Jacobian of the trilinear map of each hex (C (K,8,3), corners in VTK order) on an n^3 GLL lattice."""
    out = np.empty(len(C)); P_ = C.reshape(-1, 3); Hc = np.arange(len(P_)).reshape(-1, 8)
    for lo in range(0, len(C), chunk):
        a, b, c = hs.lattice_vectors(P_, Hc[lo:lo + chunk], n)
        g = np.einsum("ekj,ekj->ek", np.cross(a, b), c)
        L = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2) * np.linalg.norm(c, axis=2)
        out[lo:lo + chunk] = (g / np.maximum(L, 1e-300)).min(1)
    return out
_bl_lat = np.full(len(BLH), np.inf)
_chk = np.flatnonzero(sj[E:] < 0.3)                                     # a hex reading >= 0.3 at its corners is not checked inside
_bl_lat[_chk] = lattice_min(X2[H2[E + _chk]], n=int(os.environ.get("BL_LAT", "12")))
print("layer hexes on the %d^3 lattice: min %.4f, at or below 0: %d" % (int(os.environ.get("BL_LAT", "12")), _bl_lat.min(), (_bl_lat <= 0).sum()), flush=True)
_bad = np.union1d(np.flatnonzero(sj[E:] <= 0), np.flatnonzero(_bl_lat <= 0)) + E; _bad = _bad - E
if len(_bad) and os.environ.get("BL_PINCH_STRICT") == "1":                                 # materials never change: the folds are left to untwist (geometry only)
    print("BL layer: %d layer hexes still inverted after repair -- left to untwist, no material change" % len(_bad), flush=True)
elif len(_bad):
    pff, pfo = np.concatenate(PFF)[_bad], np.concatenate(PFO)[_bad]
    new_ = np.unique(np.c_[pff[pfo >= 0], cls[pfo[pfo >= 0]]], axis=0)   # the thin fluid cell takes the other side's class
                                                                         # (moving the wall the other way recreates the sliver)
    old_ = np.load(FLIPF) if os.path.exists(FLIPF) else np.zeros((0, 2), np.int64)
    np.save(FLIPF, np.unique(np.r_[old_, new_], axis=0).astype(np.int64))
    print("BL_RETRY: %d layer hexes still inverted -> %d fluid cells behind them take the other side (%s)" % (len(_bad), len(new_), FLIPF), flush=True)
mesh = HexMesh.from_corners(X2, H2, Tags.from_dense(tags2))
# names back on the faces by their corner keys (the wall/interface faces kept their nodes, the solid side's)
qc = np.asarray(m.quad_mesh.corners); old_k = np.ascontiguousarray(np.sort(qc, 1)).view(np.dtype((np.void, 32))).ravel()
nq = np.asarray(mesh.quad_mesh.corners); new_k = np.ascontiguousarray(np.sort(nq, 1)).view(np.dtype((np.void, 32))).ravel()
o = np.argsort(old_k); pos = np.searchsorted(old_k[o], new_k); pos = np.minimum(pos, len(o) - 1)
hit = old_k[o][pos] == new_k
nd = np.full(len(nq), "", dtype=object); nd[hit] = fdense[o[pos[hit]]]
bfi = np.asarray(hexmesh.boundary_face_ids(mesh))
sol = tags2 == "solid"; HF = np.asarray(mesh.hexes); ns_ = np.zeros(len(nq), int); nf_ = np.zeros(len(nq), int)
for k in range(6): np.add.at(ns_, HF[:, k], sol); np.add.at(nf_, HF[:, k], ~sol)
nd[(ns_ == 1) & (nf_ == 1) & (nd == "")] = "interface"
nd[(ns_ + nf_ == 2) & ~((ns_ == 1) & (nf_ == 1))] = ""                # faces now inside one region lose their name
nd[bfi & (nd == "") & (nf_ == 1)] = "wall"
nd[bfi & (nd == "") & (ns_ == 1)] = "solid_wall"
for nm in ("inlet", "outlet", "wall", "solid_wall", "channel", "interface"):
    ids = np.where(nd == nm)[0]
    if len(ids): mesh = hexmesh.tag_faces(mesh, ids, nm)
print("faces:", collections.Counter(nd[nd != ""].tolist()).most_common(), flush=True)
print(hexmesh.topology_report(mesh), flush=True)
pickle.dump(dict(mesh=mesh, layer=layer2, part=part2, split=split, nX=len(X), stack_node=D["stack_node"]), open(sys.argv[2], "wb"))
print("done (%.0fs)" % (time.time() - t0))
