"""fullmat2 with the T-join closure replaced by an ILP making the walls simple curves (pinch-free by construction).\nFluid / solid per quad of fullsec, per band, decided per material region of the 2D section, never per quad.
A region is a set of quads connected across edges that are not feature lines in that band; feature lines are
  - rim + regular edges on a topo6 arrangement curve that is real in the band (real.pkl intervals, topo6 real_at rules),
  - template features: the stringer circle (ring | disk), the channel block outline (vstrip block + pillow | strip ends),
    the F2 tab spokes (tabf2 moved square nodes -> circle), the gap's r2 ring (row N_IN) and its wall loft lines,
  - every centre face boundary (cenmesh QF) and the centre block outline.
Each region takes one material: the area-weighted majority of the band's CAD section (comp/cadsectc_<z>.pkl) over the
region at both bounding levels.  1 fluid, 0 solid, -1 not meshed (a non-fluid region of gap quads outside r2).
  python fullmat3.py  -> fullmat3.pkl (fullsec2: the new rim, own 2) (REG: band -> (nq,) int, RID: band -> region id per quad), fullmat.log"""
import pickle, collections, sys, os, numpy as np
exec(open('topo6.py').read().rsplit('if __name__ == "__main__":', 1)[0])
C = "cadsectc_%s.pkl"
C0 = "cadsect_%s.pkl"
F = pickle.load(open("fullsec2.pkl", "rb")); Q, X, own = np.asarray(F["Q"]), F["X"], np.asarray(F["own"])
LAB = list(F["LAB"]); QFc = np.asarray(F["QFc"]); QFm = np.asarray(F["QFm"]); NR = int((own == 0).sum())
QF = np.r_[-np.ones(NR, int), QFc, 10 ** 6 + QFm]                 # the new rim (own 2): its own faces
keys = pickle.load(open("rimkeys.pkl", "rb")); NV = len(X[0]); key = [None] * NV
RIMN = F["rim_nodes"]
for v, i in RIMN.items(): key[i] = keys[v]
T6 = pickle.load(open("topo6.pkl", "rb")); _, VP0, VK0, E0, _, _ = build_ref(*T6["ref"])
TAB = pickle.load(open("tabf2.pkl", "rb")); TABV = {RIMN[v] for v in TAB["moved"] if v in RIMN}
N_IN = 3; TO_CAN = set(T6["loftw"])
BANDS = [("A", "404.94", 0, 1), ("B", "385.886", 1, 2), ("C", "367.63", 2, 3), ("D", "356.2", 3, 4), ("E", "349.056", 4, 5),
         ("F3", "346.99", 5, 6), ("F2", "341.44", 6, 7), ("F1", "335.88", 7, 8), ("F0", "334.29", 8, 8), ("F0b", "334.29b", 9, 9),
         ("H", "327.94", 9, 10), ("I", "320.69", 10, 11), ("J", "316.12", 11, 12), ("KN", "316.12", 12, 13),
         ("core_lo", "420", 0, 0), ("core", "1200", 0, 0), ("hi", "1950", 14, 14), ("U1a", "2013.5", 14, 14), ("U1b", "2030", 14, 14),
         ("U2", "2049.6", 14, 14)]
REALB = {"F0b": "F0", "U1a": "U", "U1b": "U", "U2": "U", "KN": "J", "core_lo": "core"}


def curves_of(k):
    if k is None: return set()
    if k[0] == "e": return {E0[k[1]][0]}
    if k[0] == "V": return {c for tag in VK0[k[1]] for c in tag[:2] if isinstance(c, tuple)}
    return set()


def real_band(kc, p, b, li):
    R_ = REAL.get(REALB.get(b, b))
    if R_ is None: return True
    if kc[0] in "xy":
        if b in ("core", "core_lo", "hi", "U", "U1a", "U1b", "U2") and np.hypot(*p) > R_IN: return False
        s = p[1] if kc[0] == "x" else p[0]
        return any(lo - 0.05 <= s <= hi + 0.05 for lo, hi in R_.get(kc, []))
    if kc[0] == "O":
        rad = RIMR[kc[1]][li]
        if rad is None: return True
        th = np.arctan2(p[1], p[0]); d = 0.05 / rad
        return any(it[0] - d <= th + sh <= it[1] + d for it in R_.get(("O", rad), []) for sh in (-2 * np.pi, 0, 2 * np.pi))
    return True


def ring_node(k):                                     # gap node -> the rimmesh key of the r1 ring node its loft line starts at
    if k is None: return None
    return keys[k[1]] if k[0] == "G" else k


def wall_line(k):
    k = ring_node(k)
    if k is None or k[0] != "V": return False
    return any(c in TO_CAN for tag in VK0[k[1]] for c in tag[:2] if isinstance(c, tuple))


BLK = {(l[2], l[3]) for l in LAB if l[0] == "cpil"}
# ---- regular tiles: v2 build3d lattice rules by label (cells / joints from the face's wall curve keys)
sys.path.insert(0, "../p3"); sys.path.insert(0, "../p1")
import rules
from geom import PITCH as PIT, CENTRAL, R_POST
_LAT = pickle.load(open("../p1/lattice.pkl", "rb")); CELLS = dict(_LAT["cells"]); GRV = dict(_LAT["groove"])
R_ = pickle.load(open("rimmesh_s.pkl", "rb")); INFO, RIMF = R_["INFO"], R_["RIM"]
SITES = set(map(tuple, rules.sites()))
jv = lambda i: (i + 0.5) * PIT
plate = lambda j: int(round((abs(j) - 25.4) / PIT)) % 2 == 0
R_W = 692.15
rim_out = lambda c, band: band != "A" and np.hypot(*c) * PIT - R_POST > R_W - 6.0
REALC = lambda c: CELLS.get(c) not in (None, "cut")
TALL = {(i, 0) for i in range(-13, 14) if abs(i) >= 3} | {(0, j) for j in range(-13, 14) if abs(j) >= 3}
TALL &= {c for c, t in CELLS.items() if t == "full" and c not in CENTRAL}


def wall_keys(f):
    return {E0[h[0]][0] for s in INFO[f]["sides"] for h in s if E0[h[0]][0][0] in "xy"}


def face_lat(f):
    ks = wall_keys(f); I = INFO[f]
    lo = lambda ax: [k[1] for k in ks if k[0] == ax and k[2] == 0]
    if I["kind"] == "stringer": return dict(cell=(lo("x")[0], lo("y")[0]))
    if I["kind"] == "junc": return dict(jx=lo("x")[0], jy=lo("y")[0])
    ax, i = I["wall"]; other = "y" if ax == "x" else "x"; a = [k[1] for k in ks if k[0] == other and k[2] == 0][0]
    cl, ch = ((i, a), (i + 1, a)) if ax == "x" else ((a, i), (a, i + 1))
    s0 = I["cls"][0][1]
    return dict(ax=ax, j=i, lo=cl, hi=ch, s0=s0)


def groove_full(d):
    sl, sh = (0, 2) if d["ax"] == "x" else (1, 3)
    return GRV.get((d["lo"], sl)) == "full" or GRV.get((d["hi"], sh)) == "full"


SLOT_X = {face_lat(f)["j"] for f, I in INFO.items() if f not in RIMF and I["kind"] == "strip" and I["wall"][0] == "x" and REALC(face_lat(f)["lo"]) and REALC(face_lat(f)["hi"])}
SLOT_Y = {face_lat(f)["j"] for f, I in INFO.items() if f not in RIMF and I["kind"] == "strip" and I["wall"][0] == "y" and REALC(face_lat(f)["lo"]) and REALC(face_lat(f)["hi"])}
FL = {f: face_lat(f) for f, I in INFO.items() if f not in RIMF}


def qface(l):
    if l[0] in ("vstrip", "cpil"): return l[2]
    if l[0] in ("ring", "disk", "junc", "rcell"): return l[1] if not isinstance(l[1], tuple) else l[1][1]
    return None


def reg_rule(l, band, K_=None):
    """fluid? for a regular-tile quad (v2 build3d lattice_rule / core / U rules, non-central)."""
    f = qface(l); d = FL[f]; kd = l[0]
    if band == "F2" and (TABB(l) or (kd == "ring" and K_ in TABQ)): return False
    if kd in ("ring", "disk"):
        c = d["cell"]; disc_site = kd == "disk" and c in SITES and not rim_out(c, band)
        if band == "A": return not (kd == "disk" and c in SITES)
        if band in ("B", "C", "D", "E"): return False
        if band in ("F3", "F2", "F1", "F0", "F0b"): return not disc_site
        if band == "H": return not disc_site
        if band in ("I", "J", "KN"): return True
        if band in ("core", "core_lo", "hi"): return False
        if band == "U1a": return not (c in TALL)
        if band == "U1b": return not (c in TALL)
        return True
    if kd == "junc":
        jx, jy = d["jx"], d["jy"]; pl, br = plate(jv(jx)), plate(jv(jy))
        if band == "A": return True
        if band == "B": return jx in SLOT_X
        if band in ("C", "D", "E"): return jy in SLOT_Y
        if band in ("F3", "F2", "F1", "F0", "F0b"): return not pl
        if band in ("H", "I", "J", "KN"): return not pl and not br
        if band in ("core", "core_lo", "hi"): return False
        if band in ("U1a", "U1b"): return JQ.get(K_) not in TALL
        return True
    ax, j = d["ax"], d["j"]; blk = in_block(l); chan = blk and groove_full(d)
    pl = ax == "x" and plate(jv(j)); br = ax == "y" and plate(jv(j))
    row = l[4]; own_c = (d["lo"] if (row < 2) == (d["s0"] == 0) else d["hi"])
    if band == "A": return True
    if band == "B": return ax == "x" and j in SLOT_X
    if band in ("C", "D", "E"): return ax == "y" and j in SLOT_Y
    if band in ("F3", "F2", "F1", "F0", "F0b"): return not pl
    if band in ("H", "I", "J", "KN"): return not pl and not br
    if band in ("core", "core_lo", "hi"): return chan
    if band in ("U1a", "U1b"): return not (own_c in TALL and not chan)
    return True
in_block = lambda l: l[0] == "cpil" or (l[0] == "vstrip" and (l[2], l[3]) in BLK)
em = collections.defaultdict(list)
for k, q in enumerate(Q):
    for a in range(4): em[(min(q[a], q[(a + 1) % 4]), max(q[a], q[(a + 1) % 4]))].append(k)
EDG = []
for (u, w), ks in em.items():
    if len(ks) != 2: continue
    qa, qb = ks; la, lb = LAB[qa], LAB[qb]
    kind, kc = "none", None
    if own[qa] or own[qb]:
        if own[qa] != own[qb] or QF[qa] != QF[qb]: kind = "always"
    elif {la[0], lb[0]} == {"ring", "disk"}: kind = "always"
    elif la[0] in ("cpil", "vstrip") and lb[0] in ("cpil", "vstrip") and in_block(la) != in_block(lb): kind = "always"
    elif la[0] == "ring" and lb[0] == "ring" and (u in TABV or w in TABV): kind = "always"
    elif la[0] == "gap" and lb[0] == "gap":
        if la[2] != lb[2]:
            if max(la[2], lb[2]) == N_IN: kind = "always"
        elif wall_line(key[u]) and ring_node(key[u]) == ring_node(key[w]): kind = "always"
    else:
        cs = curves_of(key[u]) & curves_of(key[w])
        if cs: kind, kc = "curve", sorted(cs)[0]
    EDG.append((qa, qb, kind, kc, u, w))
JQ = {}                                               # regular junction quad -> its quadrant cell (v2 owner_of)
_jq = collections.defaultdict(lambda: {"ring": [], "star": []})
for k, l in enumerate(LAB):
    if own[k] == 0 and l[0] == "junc" and not isinstance(l[1], tuple) and l[1] in FL: _jq[l[1]][l[2]].append(k)
for f, d_ in _jq.items():
    rq, sq = d_["ring"], d_["star"]
    if len(rq) != 16 or len(sq) != 8: continue
    cell = []
    for m in range(4):
        kk = key[Q[rq[4 * m]][0]]; cs = {c for tag in VK0[kk[1]] for c in tag[:2] if isinstance(c, tuple) and c[0] in "xy"}
        cx = [c[1] + c[2] for c in cs if c[0] == "x"][0]; cy = [c[1] + c[2] for c in cs if c[0] == "y"][0]; cell.append((cx, cy))
    for p in range(16): JQ[rq[p]] = cell[((p + 2) % 16) // 4]
    for m_ in range(8): JQ[sq[m_]] = cell[((2 * m_ + 1 + 1) % 16) // 4]
print("junction quadrants: %d junctions" % (len(JQ) // 24))
TABB = lambda l: l[0] in ("vstrip", "cpil") and in_block(l) and FL[qface(l)]["ax"] == "x" and not plate(jv(FL[qface(l)]["j"]))
TABQ = set()                                          # F2 key tabs: non-plate x-strip blocks + the stringer-ring quads on them
for qa, qb, kind, kc, u, w in EDG:
    for x_, y_ in ((qa, qb), (qb, qa)):
        if LAB[x_][0] == "ring" and qface(LAB[x_]) in FL and qface(LAB[y_]) in FL and TABB(LAB[y_]): TABQ.add(x_)
print("F2 tabs: %d ring quads" % len(TABQ))
print("interior edges %d: %s" % (len(EDG), dict(collections.Counter(e[2] for e in EDG))), flush=True)

s2 = open("bandcheck.py").read(); i_ = s2.index("def inside"); j_ = s2.index("    return cnt % 2 == 1", i_) + 25; exec(s2[i_:j_])


def qarea(x):
    p = x[Q]; return 0.5 * np.abs(np.sum(p[..., 0] * np.roll(p[..., 1], -1, 1) - np.roll(p[..., 0], -1, 1) * p[..., 1], 1))


def find(par, a):
    while par[a] != a: par[a] = par[par[a]]; a = par[a]
    return a


isgap_out = np.array([l[0] == "gap" and l[2] >= N_IN for l in LAB])
isgap = np.array([l[0] == "gap" for l in LAB])
gcol = np.array([l[2] if l[0] == "gap" else -1 for l in LAB])
GAP_FLUID = {"C": 5, "D": 2, "E": 2, "U1a": 5, "U1b": 5, "U2": 5}  # bands whose rim gap is open: its open columns (D, E narrower)
GAP_SOLID = {"A", "F0", "H", "I", "J", "KN", "core_lo", "core", "hi"}  # bands whose rim gap is shut; B, F3-F1 (support lugs) keep their walls
isreg = np.array([own[k] == 0 and LAB[k][0] != "gap" and qface(LAB[k]) not in RIMF for k in range(len(Q))])
CW = pickle.load(open("cenwalls.pkl", "rb")); CFAM = set(map(tuple, CW["FAM"])); CEN = {int(i): c for c, i in F["cen_nodes"].items()}
RIMNEW = pickle.load(open("rimmat_new.pkl", "rb"))["MAT"] if os.path.exists("rimmat_new.pkl") else None
RW = pickle.load(open("rimwalls.pkl", "rb")); RIM2 = {int(i): c for c, i in F["rim2_nodes"].items()}
NRIM = int((own == 0).sum()); NCEN = int((own == 1).sum())
RINGQ = {}
for k, l in enumerate(LAB):
    if own[k] == 0 and l[0] == "ring" and k not in TABQ: RINGQ.setdefault(l[1], k)
REG, RID, SRC, DEFECT = {}, {}, {}, {}; BAD = []; ODD = {}; WL = collections.defaultdict(list)
DOMB = {v for (u, w), ks in em.items() if len(ks) == 1 for v in (u, w)}
PATCHV = {b: {int(x) for k in CW["PATCH"][b] for x in Q[NRIM + k]} for b in CW["PATCH"]}
import scipy.sparse as sp
exec(open("centre_labels.py").read())
exec(open("tab_end_labels.py").read())
for _key, _m in TAB_END_LABELS.items(): CENTRE_LABELS[_key] = {**CENTRE_LABELS.get(_key, {}), **_m}
from scipy.sparse.csgraph import dijkstra
NV_ = len(X[0]); TJ = {}; PEN = float(os.environ.get("PEN", "1.0")); ILP_HOPS = int(os.environ.get("ILP_HOPS", "40")); ILP_T = float(os.environ.get("ILP_T", "300")); CONF = {}; TOG = collections.defaultdict(list)
for b, z, la_, lb_ in BANDS:
    Xm = 0.5 * (X[la_] + X[lb_]); cw = set(map(tuple, CW["WALL"][b])); rw = set(map(tuple, RW["WALL"][b])); patch = {NRIM + k for k in CW["PATCH"][b]}
    fixed = np.full(len(Q), -9)
    for k in np.flatnonzero(isreg):
        fixed[k] = CENTRE_LABELS.get((LAB[k][0], qface(LAB[k])), {}).get(b, 1 if reg_rule(LAB[k], b, k) else 0)
    for k in patch: fixed[k] = 0                                 # post tabs (cenpost): solid in F2
    if b in ("core_lo", "core", "hi"): fixed[own == 2] = 0           # user: no channel in the new rim through the core zone (channels end at the rim)
    if RIMNEW is not None: fixed[own == 2] = RIMNEW[b]               # the clean rim: every quad labelled from the rim table (rimmat_new.pkl)
    eu, ew, ewall, etog, eqa, eqb = [], [], [], [], [], []
    for qa, qb, kind, kc, u, w in EDG:
        tog = 1
        if fixed[qa] != -9 and fixed[qb] != -9: flip = int(fixed[qa] != fixed[qb]); tog = 0   # labels decide: never toggled
        else:
            cu, cw_ = CEN.get(u), CEN.get(w)
            ru, rw_ = RIM2.get(u), RIM2.get(w)
            if cu is not None and cw_ is not None and (min(cu, cw_), max(cu, cw_)) in cw and 2 not in (own[qa], own[qb]): flip = 1
            elif ru is not None and rw_ is not None and (min(ru, rw_), max(ru, rw_)) in rw and 1 not in (own[qa], own[qb]): flip = 1
            elif own[qa] != own[qb]:
                kr = qa if own[qa] == 0 else qb
                if LAB[kr][0] == "disk" and LAB[kr][1] in RINGQ:           # the stringer circle: the tile's own disk | ring labels
                    flip = int(fixed[kr] != (1 if reg_rule(LAB[RINGQ[LAB[kr][1]]], b, RINGQ[LAB[kr][1]]) else 0))
                else: flip = 0
            elif kind == "curve":
                p = 0.5 * (Xm[u] + Xm[w]); flip = int(real_band(kc, p, b, la_) or real_band(kc, p, b, lb_))
            elif kind == "always" and not (own[qa] or own[qb]):
                la, lb = LAB[qa], LAB[qb]
                flip = 0 if (la[0] == "gap" and lb[0] == "gap" and la[2] != lb[2]) else 1   # gap wall loft lines
            else: flip = 0
        eu.append(u); ew.append(w); ewall.append(flip); etog.append(tog); eqa.append(qa); eqb.append(qb)
    eu, ew, ewall, etog, eqa, eqb = map(np.asarray, (eu, ew, ewall, etog, eqa, eqb))
    deg = np.bincount(np.r_[eu[ewall == 1], ew[ewall == 1]], minlength=NV_)
    T = np.array([v for v in np.flatnonzero(deg % 2) if v not in DOMB])
    ODD[b] = sorted(T.tolist())
    # the wall set is made a union of simple curves (every node wall degree 0 or 2; 1 allowed on the domain boundary) by
    # the least change in wall length: no T (parity cannot close round it) and no X (parity then forces a checkerboard,
    # a pinch).  An ILP over the toggle-able edges near every defect node; label-fixed edges are constants.
    ewall0 = ewall.copy()
    for hops_ in (10, 25, 60):
        ewall[:] = ewall0; TOG[b] = []
        badv = np.array([v for v in np.flatnonzero(deg) if (deg[v] >= 3) or (deg[v] % 2 and v not in DOMB)], int)
        t = np.flatnonzero(etog); nbr = collections.defaultdict(list)
        for k in t: nbr[eu[k]].append(ew[k]); nbr[ew[k]].append(eu[k])
        hood = set(badv.tolist()); front = set(hood)
        for _ in range(hops_):
            front = {w for v in front for w in nbr[v]} - hood; hood |= front
        fe = np.array([k for k in t if eu[k] in hood and ew[k] in hood], int)
        nchg = 0; status = "none"
        if len(badv):
            L_ = np.hypot(*(Xm[eu[fe]] - Xm[ew[fe]]).T) + 1e-6
            cst = np.where(ewall[fe] == 1, -PEN * L_, L_)
            isfree = np.zeros(len(eu), bool); isfree[fe] = True
            fdeg = np.bincount(np.r_[eu[(ewall == 1) & ~isfree], ew[(ewall == 1) & ~isfree]], minlength=NV_)
            vs = np.unique(np.r_[eu[fe], ew[fe]]); vi = {v: i for i, v in enumerate(vs)}
            inner = [v for v in vs if v not in DOMB]; yi = {v: len(fe) + i for i, v in enumerate(inner)}
            nvar = len(fe) + len(inner)
            rows, cols, vals = [], [], []
            for j, k in enumerate(fe):
                for v in (eu[k], ew[k]): rows.append(vi[v]); cols.append(j); vals.append(1.0)
            for v in inner: rows.append(vi[v]); cols.append(yi[v]); vals.append(-2.0)
            A = sp.csr_matrix((vals, (rows, cols)), shape=(len(vs), nvar))
            lo = np.array([-fdeg[v] if v not in DOMB else -np.inf for v in vs], float)
            hi = np.array([-fdeg[v] if v not in DOMB else 2.0 - fdeg[v] for v in vs], float)
            from scipy.optimize import milp, LinearConstraint, Bounds
            from scipy.sparse.csgraph import connected_components as _ccg
            ncomp, lab = _ccg(sp.coo_matrix((np.ones(len(fe)), ([vi[v] for v in eu[fe]], [vi[v] for v in ew[fe]])), shape=(len(vs),) * 2), directed=False)
            xn = ewall[fe].copy(); sts = collections.Counter()
            vcomp = lab; ecomp = lab[[vi[v] for v in eu[fe]]]; ycomp = np.array([lab[vi[v]] for v in inner], int)
            Ac = A.tocsc()
            for c_ in range(ncomp):
                je = np.flatnonzero(ecomp == c_); jy = len(fe) + np.flatnonzero(ycomp == c_); rv = np.flatnonzero(vcomp == c_)
                cols_ = np.r_[je, jy]; Asub = Ac[:, cols_][rv]
                r_ = milp(np.r_[cst[je], np.zeros(len(jy))], constraints=[LinearConstraint(Asub, lo[rv], hi[rv])], integrality=np.ones(len(cols_)),
                          bounds=Bounds(0, 1), options=dict(time_limit=ILP_T, mip_rel_gap=1e-6))
                sts[r_.status] += 1
                if r_.x is not None: xn[je] = np.round(r_.x[:len(je)]).astype(int)
            status = dict(sts)
            ch = fe[xn != ewall[fe]]
            for k in ch: TOG[b].append((int(eu[k]), int(ew[k])))
            ewall[fe] = xn; nchg = len(ch)
        deg2 = np.bincount(np.r_[eu[ewall == 1], ew[ewall == 1]], minlength=NV_)
        if not any(deg2[v] >= 3 or (deg2[v] % 2 and v not in DOMB) for v in np.flatnonzero(deg2)): break
    deg2 = np.bincount(np.r_[eu[ewall == 1], ew[ewall == 1]], minlength=NV_)
    left = int(sum(1 for v in np.flatnonzero(deg2) if deg2[v] >= 3 or (deg2[v] % 2 and v not in DOMB)))
    closures = [(len(badv), len(fe), nchg, status, left)]
    print("band %-7s: %d defect nodes (T / X / dangling), ILP over %d edges -> %d edges changed (status %s), defects left %d"
          % (b, len(badv), len(fe), nchg, status, left), flush=True)
    TJ[b] = closures
    # 2-colouring from the labelled quads
    nb = collections.defaultdict(list)
    for k in range(len(eu)): nb[eqa[k]].append((eqb[k], ewall[k])); nb[eqb[k]].append((eqa[k], ewall[k]))
    rid = -np.ones(len(Q), int); par = np.zeros(len(Q), int); nr = 0; nodd = 0
    for k0 in np.flatnonzero(fixed == -9):                     # components of unlabelled quads, parity inside each
        if rid[k0] >= 0: continue
        rid[k0] = nr; st = [k0]
        while st:
            k = st.pop()
            for k2, fl in nb[k]:
                if fixed[k2] != -9: continue
                if rid[k2] < 0: rid[k2] = nr; par[k2] = par[k] ^ fl; st.append(k2)
                elif par[k2] != par[k] ^ fl: nodd += 1
        nr += 1
    vote = np.zeros((max(nr, 1), 2))                           # each labelled contact: the root value it implies, by edge length
    cont = []
    for k in range(len(eu)):
        qa, qb = eqa[k], eqb[k]
        for x_, y_ in ((qa, qb), (qb, qa)):
            if fixed[x_] == -9 and fixed[y_] != -9:
                r_ = fixed[y_] ^ ewall[k] ^ par[x_]; vote[rid[x_], r_] += np.hypot(*(Xm[eu[k]] - Xm[ew[k]])); cont.append((x_, y_, r_))
    root = np.where(vote.sum(1) > 0, vote.argmax(1), -1)
    nconf = 0
    for x_, y_, r_ in cont:
        if r_ != root[rid[x_]]: nconf += 1; BAD.append((b, "seed", int(x_), int(y_)))
    CONF[b] = [(r, vote[r].tolist()) for r in range(nr) if vote[r].min() > 0]
    val = fixed.copy()
    for k in np.flatnonzero(rid >= 0): val[k] = (root[rid[k]] ^ par[k]) if root[rid[k]] >= 0 else -9
    val[val == -9] = -1
    if b in GAP_FLUID:                                           # the graphite-to-can gap: one ring per band, open (its inner
        n_ = GAP_FLUID[b]; val[isgap & (gcol < n_)] = 1; val[isgap & (gcol >= n_)] = 0   # n columns) or shut
    if b in GAP_SOLID: val[isgap] = 0
    val[isgap_out & (val != 1)] = -1
    REG[b] = val; WL[b] = [(int(eu[k]), int(ew[k])) for k in np.flatnonzero(ewall)]
    print("band %-7s: odd wall ends %3d (centre %2d) -> closures %3d (to boundary %d, longest %.1f mm, unpaired %d); odd cycles %d, components %d (%d with disagreeing contacts), contacts disagreeing %d; fluid %6d solid %6d unmeshed %5d"
          % (b, len(T), sum(int(v) in CEN for v in T), len(closures), sum(c[4] for c in closures), max([c[2] for c in closures] or [0]), left, nodd, nr, len(CONF[b]), nconf,
             (val == 1).sum(), (val == 0).sum(), (val == -1).sum()), flush=True)
_c = np.asarray(F["own"]) == 1
REG["F2"][_c & (REG["F1"] == 0)] = 0
# sealed fluid: a fluid region with no path (in its band, or to the same quad in the band above / below) to the main
# domain has no inflow; it is solid
from scipy.sparse.csgraph import connected_components as _cc
_SEQ = ["KN", "J", "I", "H", "F0", "F1", "F2", "F3", "E", "D", "C", "B", "A", "core_lo", "core", "hi", "U1a", "U1b", "U2"]
_NQ = len(Q); _E = np.sort(np.concatenate([Q[:, [a, (a + 1) % 4]] for a in range(4)]), 1); _K = np.tile(np.arange(_NQ), 4)
_o = np.lexsort(_E.T[::-1]); _E, _K = _E[_o], _K[_o]; _i = np.flatnonzero((_E[1:] == _E[:-1]).all(1)); _a, _b = _K[_i], _K[_i + 1]
_r, _cl = [], []
for _n, _bn in enumerate(_SEQ):
    _f = REG[_bn] == 1; _m = _f[_a] & _f[_b]; _r.append(_n * _NQ + _a[_m]); _cl.append(_n * _NQ + _b[_m])
    if _n:
        _s = np.flatnonzero(_f & (REG[_SEQ[_n - 1]] == 1)); _r.append((_n - 1) * _NQ + _s); _cl.append(_n * _NQ + _s)
_r, _cl = np.concatenate(_r), np.concatenate(_cl)
_nc, _lab = _cc(sp.coo_matrix((np.ones(len(_r)), (_r, _cl)), shape=(len(_SEQ) * _NQ,) * 2), directed=False)
_allf = np.concatenate([_n * _NQ + np.flatnonzero(REG[_bn] == 1) for _n, _bn in enumerate(_SEQ)])
_main = collections.Counter(_lab[_allf]).most_common(1)[0][0]; SEALED = {}
for _n, _bn in enumerate(_SEQ):
    _k = np.flatnonzero((REG[_bn] == 1) & (_lab[_n * _NQ + np.arange(_NQ)] != _main))
    if len(_k): SEALED[_bn] = _k.tolist(); REG[_bn][_k] = 0
REG["F0b"] = REG["F0b"] if "F0b" not in SEALED else REG["F0b"]
print("sealed fluid made solid:", {b: len(k) for b, k in SEALED.items()} or "none")                             # F2 centre keeps F1's solid: its key notches are closed, only the tabs added
pickle.dump(dict(REG=REG, BAD=BAD, ODD=ODD, WL=dict(WL), TJ=TJ, CONF=CONF, TOG=dict(TOG), isreg=isreg), open("fullmat3.pkl", "wb"))
raise SystemExit
V = pickle.load(open("keep/fullmat_votes_new.pkl", "rb"))["REG"]
VB = {"U2": "U2"}
for b_, z_, li_ in (("core_lo", "420", 0), ("U1a", "2013.5", 14), ("U1b", "2030", 14)):
    f_ = C % z_ if os.path.exists(C % z_) else C0 % z_; L_ = pickle.load(open(f_, "rb")); c_ = X[li_][Q]; cn_ = c_.mean(1)
    S_ = np.concatenate([cn_[:, None]] + [(0.6 * cn_ + 0.4 * c_[:, i])[:, None] for i in range(4)], 1).reshape(-1, 2)
    V[b_] = (inside(S_, L_, 0).reshape(len(Q), 5).mean(1) > 0.5).astype(int)
for b in REG:
    vb = VB.get(b, b)
    if vb not in V: continue
    d = (REG[b] == 1) != (V[vb] == 1)
    print("vs per-quad votes, band %-7s: differ regular %5d, rim/gap %5d, centre %5d" % (b, (d & isreg).sum(), (d & ~isreg & (own == 0)).sum(), (d & (own == 1)).sum()))
