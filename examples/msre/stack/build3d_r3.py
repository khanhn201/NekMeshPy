"""The rim3 full section (rim3/fullsec.pkl: rim + regular + central 5x5 block, positions per level) as one hex stack,
fluid and solid, plus the lower-head section for l2/vloft and the z=2070 cap section for p5/head_top.
Bottom-up from the KN surface: the 13 bands on the full section (levels 13 -> 0, materials rim3/fullmat.pkl from the
compromised CAD sections), core_lo to the thimble caps (level 0), the core to Z_EDGE, hi (level 0 -> level 14 positions)
up to the pyramid tops F1, then U1a / U1b / U2 to Z_TOP (level 14).  Pillow loops are pillowed only in the bands their
label gives (rim3/bandcup.pkl), with a cup in the layer where one opens or closes.
Materials: rim3/fullmat (topological: walls, labels, closures); tube interiors (thimble / basket) unmeshed above the caps; non-fluid outside
the ring wall R_W unmeshed in the bands v2 had it so.  Heights of the stringer tops from cell coordinates (top head).
  python build3d_r3.py  -> stack_raw.pkl, head_sec.pkl, l2/l2sec.pkl, p1_section.pkl, stack.vtu"""
import os, sys, pickle, time, collections
import numpy as np
from scipy.spatial import cKDTree
t0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R3 = os.path.join(HERE, "..", "sec"); COMP = R3
MSRE = os.environ.get("MSRE_ROOT", os.path.join(REPO, "examples", "msre"))
sys.path[:0] = [os.path.join(MSRE, "p1"), os.path.join(MSRE, "p3")]
from geom import Z_CORE0, Z_PYR, Z_PYR_TALL, Z_SHOULDER, Z_POST, Z_EDGE, PITCH as P, H, R_OPEN, R_THIM, R_BASKET, CENTRAL
from bores import cap_z, CAP_Z1
N_CORE = int(os.environ.get("N_CORE", "27")); K_CAP = int(os.environ.get("K_CAP", "3")); N_HI = int(os.environ.get("N_HI", "2"))
U_REF = int(os.environ.get("U_REF", "1")); UNPIL = int(os.environ.get("UNPIL", "1"))
Z_TOP, R_W, R2, RC, R_CAN, R_VES = 2070.0, 692.15, 701.675, 704.85, 711.2, 738.4990768478899
R_MIDA = 0.5 * (R_CAN + R_VES)
import importlib.util as _ilu
_sp = _ilu.spec_from_file_location("l2head", os.path.join(HERE, "l2", "head.py")); HDL = _ilu.module_from_spec(_sp); _sp.loader.exec_module(HDL)
KN_CUPS = int(os.environ.get("KN_CUPS", "1"))                        # shed the KN pillows in the plenum under the floor
Z_CAP = float(os.environ.get("Z_CAP", "2070.0"))                     # top of the stack: above Z_TOP the U2 pillows are shed

LAT = pickle.load(open(os.path.join(MSRE, "p1", "lattice.pkl"), "rb"))
CELLS = dict(LAT["cells"])
TUBE = {c: (R_BASKET if CELLS[c] == "basket" else R_THIM) for c, t in CELLS.items() if t in ("thimble", "basket")}
TALL = {(i, 0) for i in range(-13, 14) if abs(i) >= 3} | {(0, j) for j in range(-13, 14) if abs(j) >= 3}
PYR = {c for c, t in CELLS.items() if t == "full" and c not in CENTRAL}
RIM_FLAT = {(12, 4), (-12, 4), (-6, -11), (0, -13), (4, 12), (11, -7), (-5, 12), (2, -13), (13, 2), (-13, 2), (7, -11), (-8, 10), (-7, 11), (-13, -1), (-13, -2), (6, 11), (-13, 1), (5, -12), (-11, 7), (8, -10), (-2, 13), (-1, 13), (1, -13), (5, 12), (-7, -11), (-4, -12), (11, 7), (13, -2), (13, -1), (10, 8), (6, -11), (12, -5), (0, 13), (13, 1), (-12, -4), (2, 13), (-13, 0), (-12, 5), (-11, -6), (-4, 12), (-11, 6), (12, -4), (12, 5), (-10, 8), (9, -9), (10, -8), (-6, 11), (11, -6), (-9, -9), (9, 9), (-8, -10), (8, 10), (13, 0), (7, 11), (11, 6), (-9, 9), (1, 13), (-12, -5), (-2, -13), (-1, -13), (4, -12), (-11, -7), (-10, -8), (-5, -12)}   # stringers cut by the new rim (no apex node / ridge edges there): flat top at the pyramid base (user)
PYR -= RIM_FLAT
TALL &= PYR

# ------------------------------------------------------------------ section, materials, cups ---------------------
F = pickle.load(open(os.path.join(R3, "fullsec.pkl"), "rb")); Q = np.asarray(F["Q"]).copy(); XL = F["X"]; NV = len(XL[0])
REG = {b: r.copy() for b, r in pickle.load(open(os.path.join(R3, "fullmat.pkl"), "rb"))["REG"].items()}
ar = lambda p: 0.5 * np.sum(p[:, :, 0] * np.roll(p[:, :, 1], -1, 1) - np.roll(p[:, :, 0], -1, 1) * p[:, :, 1], 1)
flip = ar(XL[0][Q]) < 0
Q[flip] = Q[flip][:, ::-1]
print("section %d quads, %d nodes (%d flipped to ccw) (%.0fs)" % (len(Q), NV, flip.sum(), time.time() - t0), flush=True)
s2 = open(os.path.join(COMP, "bandcheck.py")).read(); i_ = s2.index("def inside"); j_ = s2.index("    return cnt % 2 == 1", i_) + 25
exec(s2[i_:j_])


def vote(z, Xp, Qs=Q):
    """1 fluid / 0 non-fluid per quad from the CAD section at z: majority of the centroid and 4 inner points."""
    f = os.path.join(COMP, "cadsectc_%s.pkl" % z)
    f = f if os.path.exists(f) else os.path.join(COMP, "cadsect_%s.pkl" % z)
    L = pickle.load(open(f, "rb")); c = Xp[Qs]; cen = c.mean(1)
    S_ = np.concatenate([cen[:, None]] + [(0.6 * cen + 0.4 * c[:, i])[:, None] for i in range(4)], 1).reshape(-1, 2)
    return (inside(S_, L, 0).reshape(len(Qs), 5).mean(1) > 0.5).astype(int)


cen0 = XL[0][Q].mean(1); cen14 = XL[14][Q].mean(1)
tube_disk = np.asarray(F["TUBE_DISK"]).copy(); opening = np.zeros(len(Q), bool)        # rim3/tubesnap.py: flood fill inside the tube circle
for c, rt in TUBE.items():
    opening |= np.hypot(*(cen0 - np.array(c, float) * P).T) < R_OPEN
r0 = np.hypot(*cen0.T)
REG["core_lo"] = np.where(opening, 1, REG["core_lo"])                   # materials are rim3/fullmat's (walls + labels), no CAD vote
for b in ("core", "hi", "U1a", "U1b", "U2"): REG[b] = np.where(tube_disk, -1, REG[b])
chanq = (REG["core"] == 1) & (r0 < R2) & ~opening
print("materials: %s (%.0fs)" % ({b: int((r == 1).sum()) for b, r in REG.items()}, time.time() - t0), flush=True)

# ------------------------------------------------------------------ pinch fix on the fine layers ------------------
ekey = collections.defaultdict(list)
for k, q in enumerate(Q):
    for a in range(4): ekey[frozenset((q[a], q[(a + 1) % 4]))].append(k)
vq = collections.defaultdict(list)
for k, q in enumerate(Q):
    for v in q: vq[v].append(k)
NB = {k: [x for a in range(4) for x in ekey[frozenset((q[a], q[(a + 1) % 4]))] if x != k] for k, q in enumerate(Q)}
PROT = (np.asarray(F.get("CHAN_REGION", -np.ones(len(Q), int))) >= 0) | opening | tube_disk | (r0 > R2)   # never flipped in the core zones
KEEP = {"core_lo", "core", "hi", "U1a", "U1b", "U2"}


NSAD = [0]
BLG = {"A": 3, "B": 4, "C": 1, "D": 1, "E": 2, "F3": 3, "F2": 3, "F1": 3, "F0": 3, "H": 4, "I": 4, "J": 4, "KN": 4, "L2c": 4, "U3c": 1,
       "core_lo": 2, "core": 1, "hi": 1, "U1a": 1, "U1b": 1, "U2": 1}     # bl_pillow's GRP: a new group at every saddle plane
R_NOBL = 674.0
NOBLQ = np.asarray(F["NOBL"], bool) if "NOBL" in F else None          # the no-BL rim quads (rim3h rimnobl.py), else the radius
_d1 = XL[0][Q[:, 2]] - XL[0][Q[:, 0]]; _d2 = XL[0][Q[:, 3]] - XL[0][Q[:, 1]]
QAREA = 0.5 * np.abs(_d1[:, 0] * _d2[:, 1] - _d1[:, 1] * _d2[:, 0])


def pinch_fix(seq):
    """two fluid cells may not meet only along an edge (in a layer: around a node; across a plane: an edge).
    The more exposed cell turns solid; the core-zone layers (CAD-exact channels) are never flipped."""
    total = 0
    for it in range(30):
        flips = 0
        for nm, R in seq:
            Fl = R == 1
            for v, ks in vq.items():
                fk = [k for k in ks if Fl[k]]
                if len(fk) < 2: continue
                comp = {k: k for k in fk}
                def find(x):
                    while comp[x] != x: x = comp[x]
                    return x
                for k in fk:
                    for a in range(4):
                        e = frozenset((Q[k][a], Q[k][(a + 1) % 4]))
                        if v in e:
                            for k2 in ekey[e]:
                                if k2 != k and k2 in comp: comp[find(k2)] = find(k)
                if len({find(k) for k in fk}) > 1:
                    if NOBLQ is not None and NOBLQ[fk].all(): continue   # no-BL fluid only: nothing is pillowed there
                    cand = [k for k in fk if not (nm in KEEP and PROT[k])]
                    if not cand: continue
                    worst = min(cand, key=lambda k: sum(Fl[x] for x in NB[k]))
                    R[worst] = 0; Fl[worst] = False; flips += 1
        for L in range(len(seq) - 1):
            (n1, A), (n2, B) = seq[L], seq[L + 1]
            for e, ks in ekey.items():
                if len(ks) != 2: continue
                k1, k2 = ks
                for x, y in ((k1, k2), (k2, k1)):
                    if A[x] == 1 and B[y] == 1 and A[y] != 1 and B[x] != 1:
                        if NOBLQ is not None and NOBLQ[x] and NOBLQ[y]: continue
                        if n1 not in KEEP: A[x] = 0
                        elif n2 not in KEEP: B[y] = 0
                        else: continue
                        flips += 1
        for L in range(len(seq) - 1):                 # a saddle across a plane: round one node a cell turns solid->fluid going up
            (n1, A), (n2, B) = seq[L], seq[L + 1]      # and another fluid->solid -- the wall faces there face both up and down, so
            if BLG.get(n1, 0) != BLG.get(n2, 0): continue   # no boundary-layer copy can leave the node; the cheaper side is made monotone
            for v, ks in vq.items():                   # (only inside one BL pillow group; the rim carries no layer)
                if (NOBLQ[ks].any() if NOBLQ is not None else (r0[ks] > R_NOBL).any()): continue
                up = [k for k in ks if A[k] == 0 and B[k] == 1]; dn = [k for k in ks if A[k] == 1 and B[k] == 0]
                if not up or not dn: continue
                opts = []
                for S, R_, val, nm in ((dn, A, 0, n1), (dn, B, 1, n2), (up, A, 1, n1), (up, B, 0, n2)):
                    if nm in KEEP and any(PROT[k] for k in S): continue
                    opts.append((sum(QAREA[k] for k in S) * (1.0 if val == 0 else 1.5), id(R_), S, R_, val))
                if not opts: continue
                _, _, S, R_, val = min(opts, key=lambda o: o[0])
                for k in S: R_[k] = val
                flips += len(S); NSAD[0] += 1
        total += flips
        if not flips: break
    return total


BANDS_UP = ["KN", "J", "I", "H", "F0", "F1", "F2", "F3", "E", "D", "C", "B", "A"]
nfix = pinch_fix([(b, REG[b]) for b in BANDS_UP] + [("core_lo", REG["core_lo"])]) + pinch_fix([(b, REG[b]) for b in ("hi", "U1a", "U1b", "U2")])
print("pinch fix: %d cell flips, %d plane saddles made monotone (%.0fs)" % (nfix, NSAD[0], time.time() - t0), flush=True)
if os.environ.get("PINCH_STRICT") == "1" and (nfix or NSAD[0]):
    raise SystemExit("PINCH_STRICT: the materials are not pinch-free (%d flips, %d saddles) -- fix the material stage (rim3h fullmat3/matilp)" % (nfix, NSAD[0]))

# ------------------------------------------------------------------ lower-head annulus (RC -> vessel) -------------
bedge = [tuple(e) for e, ks in ekey.items() if len(ks) == 1]
nbr = collections.defaultdict(list)
for u, w in bedge: nbr[u].append(w); nbr[w].append(u)
LOOP = [bedge[0][0]]; prev_ = None
while True:
    nx = [w for w in nbr[LOOP[-1]] if w != prev_][0]
    if nx == LOOP[0]: break
    prev_ = LOOP[-1]; LOOP.append(nx)
assert len(LOOP) == len(bedge), (len(LOOP), len(bedge))
th_ = np.unwrap(np.arctan2(XL[0][LOOP, 1], XL[0][LOOP, 0]))
if th_[-1] < th_[0]: LOOP = LOOP[::-1]
TH0 = np.radians(float(os.environ.get("TH0", "-169.07")))             # p4/dc3's bore blocks must not straddle the column seam (v2's start)
_a = np.arctan2(XL[0][LOOP, 1], XL[0][LOOP, 0]); _i = int(np.argmin(np.abs((_a - TH0 + np.pi) % (2 * np.pi) - np.pi))); LOOP = LOOP[_i:] + LOOP[:_i]
RW_LOOP = LOOP; nw = len(RW_LOOP)
npl = nw % 3 if nw % 3 else 3
kt = (nw - npl) // 3
plan = [3] * kt
for i in range(npl): plan.insert(int((i + 0.5) * len(plan) / npl) + i, 1)
m_col = len(plan)
ext = {}
def nn(*k):
    if k not in ext: ext[k] = NV + len(ext)
    return ext[k]
ANN = []; j = 0
for t, w in enumerate(plan):
    b0, b1 = nn("ann", 1, t), nn("ann", 1, (t + 1) % m_col)
    a = [RW_LOOP[(j + i) % nw] for i in range(w + 1)]
    if w == 1: ANN.append([a[0], b0, b1, a[1]])
    else:
        m1, m2 = nn("tm", t, 1), nn("tm", t, 2)
        ANN += [[a[0], b0, m1, a[1]], [a[1], m1, m2, a[2]], [a[2], m2, b1, a[3]], [m1, b0, b1, m2]]
    j += w
for row in (1, 2):
    for t in range(m_col):
        k_ = (t + 1) % m_col
        ANN.append([nn("ann", row, t), nn("ann", row + 1, t), nn("ann", row + 1, k_), nn("ann", row, k_)])
ANN = np.array(ANN); NT = NV + len(ext)


def ann_xy(XLv):
    Y = np.zeros((NT, 2)); Y[:NV] = XLv
    th = np.unwrap(np.arctan2(XLv[RW_LOOP, 1], XLv[RW_LOOP, 0]))
    tb, j = [], 0
    for t, w in enumerate(plan):
        tb.append(th[j])
        if w == 3:
            for i_ in (1, 2): Y[ext[("tm", t, i_)]] = 0.5 * (RC + R_CAN) * np.array([np.cos(th[j + i_]), np.sin(th[j + i_])])
        j += w
    for (kk, row, t), i_ in [(k, v) for k, v in ext.items() if k[0] == "ann"]:
        r = {1: R_CAN, 2: R_MIDA, 3: R_VES}[row]
        Y[i_] = r * np.array([np.cos(tb[t]), np.sin(tb[t])])
    tmi = [v for k, v in ext.items() if k[0] == "tm"]
    nb = collections.defaultdict(set)
    for q in ANN:
        for a in range(4): nb[q[a]].add(q[(a + 1) % 4]); nb[q[(a + 1) % 4]].add(q[a])
    for _ in range(40):
        for i_ in tmi: Y[i_] = 0.5 * Y[i_] + 0.5 * Y[list(nb[i_])].mean(0)
    return Y


a_ = ann_xy(XL[13])
ANN[ar(a_[ANN]) < 0] = ANN[ar(a_[ANN]) < 0][:, ::-1]
print("lower-head annulus: %d RC nodes -> %d columns, %d quads" % (nw, m_col, len(ANN)), flush=True)
for _d in (HERE, os.path.join(HERE, "l2")):
    os.makedirs(_d, exist_ok=True); pickle.dump(dict(quads=[], keys=dict(ext), X_kn=a_), open(os.path.join(_d, "head_sec.pkl"), "wb"))

# ------------------------------------------------------------------ height fields (top head: by coordinates) ------
OFFS = [(1, 0), (0, 1), (-1, 0), (0, -1)]; DIRS = [np.array(o, float) for o in OFFS]
def owner_cells(p, tol=1e-6):
    out = []; base = np.floor(p[:2] / P + 0.5 - 1e-9).astype(int)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            c = (base[0] + di, base[1] + dj)
            if np.all(np.abs(p[:2] - np.array(c) * P) <= H + tol): out.append(c)
    return out
def pyr(p, c, z0): return z0 + H - np.abs(p[:2] - np.array(c) * P).max()
def thimble_outer(p):
    for c in TUBE:
        cc = np.array(c, float) * P; d = p - cc; r = np.linalg.norm(d)
        if r < R_OPEN + 1e-6:
            if r < 1e-9: return cc + np.array([R_OPEN, 0.0])
            u = d / r; return cc + max(H / np.abs(u).max(), R_OPEN) * u
    return p
def L1(p):
    p = thimble_outer(p); cs = owner_cells(p)
    for c in cs:
        if c in PYR: return pyr(p, c, Z_PYR)
    for c in cs:
        if c in CENTRAL:
            d = p - np.array(c) * P
            ds = [H - d @ n_ for n_, o in zip(DIRS, OFFS) if (c[0] + o[0], c[1] + o[1]) in PYR]
            return Z_PYR + min([Z_SHOULDER - Z_PYR] + ds)
    return Z_PYR
def L2(p):
    p = thimble_outer(p)
    for c in owner_cells(p):
        if c in TALL: return pyr(p, c, Z_PYR_TALL)
    return Z_PYR_TALL
XT = XL[14]
F1 = np.array([L1(p) for p in XT]); F2 = np.array([L2(p) for p in XT])
Z_BK = 434.43
ZC = np.full(NV, max(CAP_Z1, Z_BK))
for c, rt in TUBE.items():
    cc = np.array(c, float) * P; rr = np.hypot(*(XL[0] - cc).T); vs = np.flatnonzero(rr < rt + 1e-6)
    ZC[vs] = cap_z(rr[vs]) if CELLS[c] == "thimble" else Z_BK
gz = lambda r: np.clip(206.4985 + (r - 386.48) / 2.8637, 206.4985, 298.987)

# ------------------------------------------------------------------ circles (curve labels for order 2) -------------
CIRC = []
for c, t in CELLS.items():
    cc = np.array(c, float) * P
    for R_ in (12.7, 19.05, 15.24, 9.525): CIRC.append((cc, R_))
for c, rt in TUBE.items(): CIRC += [(np.array(c, float) * P, rt), (np.array(c, float) * P, R_OPEN)]
for cu in pickle.load(open(os.path.join(R3, "cenarr6.pkl"), "rb"))["CUR"]:
    if cu[0] == "A": CIRC.append((np.asarray(cu[1], float), float(cu[2])))
for m_, r_ in F.get("CHAN_ARCS", []): CIRC.append((np.asarray(m_, float), float(r_)))     # channel ends (rim3/chanpillow.py)
CIRC = list({(round(c[0], 6), round(c[1], 6), round(R_, 6)): (c, R_) for c, R_ in CIRC}.values())


def arcs_of(Qs, xy, ids):
    """(global u, global w, cx, cy, R) for every edge of Qs whose ends both sit on one circle (centred circles of the
    cells / tubes / centre arrangement, and every origin-centred radius carried by >= 24 nodes)."""
    E = np.unique(np.sort(np.concatenate([Qs[:, [a, (a + 1) % 4]] for a in range(4)]), 1), axis=0)
    out = []; tr = cKDTree(xy)
    r = np.hypot(*xy.T); rr, cnt = np.unique(np.round(r[r > 600], 5), return_counts=True)
    circ = CIRC + [(np.zeros(2), R_) for R_ in rr[cnt >= 24]]
    on = collections.defaultdict(list)
    for ci, (c, R_) in enumerate(circ):
        for v in tr.query_ball_point(c, R_ + 1e-4):
            if abs(np.hypot(*(xy[v] - c)) - R_) < 1e-5: on[v].append(ci)
    for u, w in E:
        if u not in on or w not in on: continue
        for ci in set(on[u]) & set(on[w]):
            c, R_ = circ[ci]
            if (xy[u] - c) @ (xy[w] - c) > 0: out.append((ids[u], ids[w], c[0], c[1], R_)); break
    return out


# ------------------------------------------------------------------ the stack ------------------------------------
PTS = []; NP = [0]; HEX, TAG, LNAME, QID = [], [], [], []; ARCS = []
def plane(xy, z, Qs=None, arcs=True):
    ids = np.arange(len(xy)) + NP[0]; NP[0] += len(xy)
    PTS.append(np.c_[xy, np.broadcast_to(z, (len(xy),))])
    if arcs and Qs is not None: ARCS.extend(arcs_of(Qs, xy, ids))
    return ids
def extrude(lo, hi, Qs, region, name, og):
    sel = np.flatnonzero(region >= 0)
    HEX.append(np.c_[lo[Qs[sel]], hi[Qs[sel]]]); TAG.append(region[sel] == 1); LNAME.append(np.full(len(sel), name, dtype=object)); QID.append(og[sel])
ALLQ = np.arange(len(Q))
ZLEV = dict(top=411.29, AB=398.586, BC=373.186, CD=362.0735, DE=350.326, EF=347.786, F3F2=346.1985, F2F1=336.6735,
            F1F0=335.086, F0H=333.4985, HI=322.386, IJ=318.9984, JK=313.236)
LVI = dict(top=0, AB=1, BC=2, CD=3, DE=4, EF=5, F3F2=6, F2F1=7, F1F0=8, F0H=9, HI=10, IJ=11, JK=12, KN=13)
LEVNAME = {"A": ("AB", "top"), "B": ("BC", "AB"), "C": ("CD", "BC"), "D": ("DE", "CD"), "E": ("EF", "DE"), "F3": ("F3F2", "EF"),
           "F2": ("F2F1", "F3F2"), "F1": ("F1F0", "F2F1"), "F0": ("F0H", "F1F0"), "H": ("HI", "F0H"), "I": ("IJ", "HI"),
           "J": ("JK", "IJ"), "KN": ("KN", "JK")}
NB_ = {"B": 2, "KN": 2}
_BL = pickle.load(open(os.path.join(R3, "bandcup.pkl"), "rb"))["loops"] if UNPIL else []
KN_ST = sorted({int(L_["stage"]) for L_ in _BL if "KN" in L_["bands"]}) if KN_CUPS else []
U2_ST = sorted({int(L_["stage"]) for L_ in _BL if "U2" in L_["bands"]}) if Z_CAP > Z_TOP else []
NU3C = len(U2_ST) + 1 if Z_CAP > Z_TOP else 0          # above Z_TOP: a plain layer, then one cup per stage of the U2 loops
REG["U3c"] = np.where(REG["U2"] < 0, -1, 1)              # the plenum: fluid, the tube disks still open
NL2C = len(KN_ST) + 1 if KN_ST else 0                   # a plain layer under the floor, then one cup per stage of the KN loops
REG["L2c"] = np.ones(len(Q), int)
def zcup(r, g): return HDL.s2(r) if g == 1.0 else HDL.s2_floor(r) - g * HDL.cup_depth(r)
_r13 = np.hypot(*XL[13].T)
if NL2C:                                                  # layer depth ~ how far its loops collapse (a cup rises ~ its collapse)
    _XSb = pickle.load(open(os.path.join(R3, "bandcup.pkl"), "rb"))["XS"]; _cd = collections.defaultdict(list)
    for L_ in _BL:
        if "KN" in L_["bands"]:
            _po, _pi = np.array(L_["pairs"]).T; _x = np.asarray(_XSb[L_["stage"] - 1][13]); _cd[int(L_["stage"])].append(np.median(np.hypot(*(_x[_po] - _x[_pi]).T)))
    _w = np.array([float(np.median(_cd[st])) for st in KN_ST[::-1]] + [float(os.environ.get("CUP_BUF", "3.0"))])  # bottom cup (last stage) .. top cup, buffer
    GCUP = np.r_[1.0, 1.0 - np.cumsum(_w) / _w.sum()]; GCUP[-1] = 0.0          # plane p: fraction of the cup depth below the floor
    print("plenum cups under the floor: stages %s, collapse %s mm -> depth fractions %s" % (KN_ST, np.round(_w[:-1][::-1], 2).tolist(), np.round(GCUP, 3).tolist()), flush=True)
LAYERS, PL = [], [((13, 13, -float(NL2C)), zcup(_r13, 1.0) if NL2C else gz(_r13), True)]   # layer j sits between planes j and j + 1; xy = (level a, level b, f)
def layer(lv, z, arcs, name, band, region): PL.append((lv, np.broadcast_to(z, (NV,)).astype(float), arcs)); LAYERS.append((name, band, region))
for k in range(1, NL2C + 1): layer((13, 13, float(k - NL2C)), zcup(_r13, GCUP[k]), True, "L2c", "L2c", REG["L2c"])
PFLOOR = NL2C
for b in BANDS_UP:
    lo_n, hi_n = LEVNAME[b]; la, lb = LVI[lo_n], LVI[hi_n]
    zlo = gz(np.hypot(*XL[la].T)) if lo_n == "KN" else np.full(NV, ZLEV[lo_n]); zhi = np.full(NV, ZLEV[hi_n])
    n = NB_.get(b, 1)
    for k in range(1, n + 1):
        f = k / n; layer((la, lb, f), (1 - f) * zlo + f * zhi, k == n, b, b, REG[b])
X0 = XL[0]
for k in range(1, K_CAP + 1):
    f = k / K_CAP; layer((0, 0, 0.0), (1 - f) * Z_CORE0 + f * ZC, True, "core", "core_lo", REG["core_lo"])
for k in range(1, N_CORE + 1):
    f = k / N_CORE; layer((0, 0, 0.0), (1 - f) * ZC + f * Z_EDGE, True, "core", "core", REG["core"])
ZF = {}                                                   # plane -> z of an xy: a node moved in the plane stays on the surface
F1f = lambda xy: np.array([L1(p) for p in xy]); F2f = lambda xy: np.array([L2(p) for p in xy])
for k in range(1, N_HI + 1):                              # hi: level 0 -> level 14 positions, Z_EDGE -> F1
    f = k / N_HI; layer((0, 14, f), (1 - f) * Z_EDGE + f * F1, k == N_HI, "core", "hi", REG["hi"])
    ZF[len(PL) - 1] = lambda xy, f=f: (1 - f) * Z_EDGE + f * F1f(xy)
for lo, hi, n, nm, zlo, zhi in ((F1, np.full(NV, Z_POST), 3 * U_REF, "U1a", F1f, lambda xy: np.full(len(xy), Z_POST)),
                                (np.full(NV, Z_POST), F2, 3 * U_REF, "U1b", lambda xy: np.full(len(xy), Z_POST), F2f),
                                (F2, np.full(NV, Z_TOP), 2 * U_REF, "U2", F2f, lambda xy: np.full(len(xy), Z_TOP))):
    for k in range(1, n + 1):
        f = k / n; layer((14, 14, 0.0), (1 - f) * lo + f * hi, True, nm, nm, REG[nm])
        ZF[len(PL) - 1] = lambda xy, f=f, zlo=zlo, zhi=zhi: (1 - f) * zlo(xy) + f * zhi(xy)
J_U3C = len(LAYERS)
for k in range(1, NU3C + 1): layer((14, 14, float(k)), np.full(NV, Z_TOP + (Z_CAP - Z_TOP) * k / NU3C), True, "U3c", "U3c", REG["U3c"])

# unpillow by label (rim3/bandcup.pkl): every pillow loop carries the bands it is pillowed in; a plane is pillowed when a
# layer on either side is, a layer whose two planes differ is the cup (cup3d.py).  Loops come in stages (each on the
# section the earlier ones left); unpillowed nodes take the 2D section's positions for that stage at the same levels.
BCP = pickle.load(open(os.path.join(R3, "bandcup.pkl"), "rb")); LOOPS = BCP["loops"] if UNPIL else []; XS = BCP["XS"]; RS = BCP["RS"]
NEED = np.array([[band in L["bands"] for L in LOOPS] for _, band, _ in LAYERS]).reshape(len(LAYERS), len(LOOPS))
if NL2C:                                                  # loop of stage rank k: cup in L2c layer NL2C-2-k, pillowed above it
    NEED[:NL2C] = False
    for l_, L_ in enumerate(LOOPS):
        if "KN" not in L_["bands"]: continue
        if np.hypot(*XL[13][sorted(L_["nodes"])].T).max() <= HDL.CUP_R1: NEED[NL2C - 1 - KN_ST.index(int(L_["stage"])):NL2C, l_] = True
        else: NEED[:NL2C, l_] = True                       # over the vanes: no room to cup, pillowed on into the lower head
    _sh = [l_ for l_, L_ in enumerate(LOOPS) if "KN" in L_["bands"] and not NEED[0, l_]]
    print("KN loops shed in the plenum cups: %s; pillowed on into the lower head: %d" % (dict(collections.Counter(LOOPS[l_]["kind"] for l_ in _sh)), sum("KN" in L_["bands"] for L_ in LOOPS) - len(_sh)), flush=True)
if NU3C:                                                  # loop of stage rank k: pillowed in the plain layer and k cups, then its cup
    NEED[J_U3C:] = False
    for l_, L_ in enumerate(LOOPS):
        if "U2" in L_["bands"]: NEED[J_U3C:J_U3C + 1 + U2_ST.index(int(L_["stage"])), l_] = True
COL = np.ones((len(PL), len(LOOPS)), bool); COL[:-1] &= ~NEED; COL[1:] &= ~NEED
LCELL = [np.array([k for k, _ in L["cells"]]) for L in LOOPS]
LPAIR = [np.array(L["pairs"]) for L in LOOPS]
LNODE = [np.unique(RS[L["stage"]][Q[np.r_[LCELL[l], L["S"]]]]) for l, L in enumerate(LOOPS)]
LST = np.array([L["stage"] for L in LOOPS], int)
def csj2(P_, Q_):
    p = P_[Q_]; out = []
    for a in range(4):
        u = p[:, (a + 1) % 4] - p[:, a]; w = p[:, a - 1] - p[:, a]
        out.append((u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-30))
    return np.min(out, 0)
MINSJ = [1.0]
xs_at = lambda st, la, lb, f: (1 - f) * XS[st][la] + f * XS[st][lb]


N_PRE = int(os.environ.get("N_PRE", "8"))
_own = collections.defaultdict(list)
for l_ in range(len(LOOPS)):
    for v in LNODE[l_]: _own[int(v)].append(l_)
NEST = []                                                     # earlier-stage loops whose nodes sit inside loop l
for l_ in range(len(LOOPS)):
    inner_ = set(LNODE[l_].tolist()) - set(LPAIR[l_][:, 0].tolist())
    NEST.append(np.array(sorted({m for v in inner_ for m in _own[v] if LST[m] < LST[l_]}), int))
_E4 = np.sort(np.concatenate([Q[:, [a_, (a_ + 1) % 4]] for a_ in range(4)]), 1); _K4 = np.tile(np.arange(len(Q)), 4)
_o4 = np.lexsort(_E4.T[::-1]); _E4, _K4 = _E4[_o4], _K4[_o4]; _i4 = np.flatnonzero((_E4[1:] == _E4[:-1]).all(1))
WALLN = {b_: set(np.unique(_E4[_i4[r_[_K4[_i4]] != r_[_K4[_i4 + 1]]]]).tolist()) for b_, r_ in REG.items()}   # a band's wall nodes
NOSPREAD = 0
PRE = np.zeros(COL.shape)                                     # a pillowed plane before a cup carries part of the collapse
for l in range(len(LOOPS)):
    for j in np.flatnonzero(COL[:-1, l] ^ COL[1:, l]):
        p0, step = (j, -1) if COL[j + 1, l] else (j + 1, 1)  # the pillowed plane next to the cup, walking away from it
        if len(NEST[l]) and not COL[p0, NEST[l]].all(): continue     # a still-pillowed loop inside: spreading would crush it
        run = [p0]; band = LAYERS[j + (-1 if step < 0 else 1)][1] if 0 <= j + (-1 if step < 0 else 1) < len(LAYERS) else None
        while len(run) < N_PRE:
            q = run[-1] + step; lay_ = min(q, run[-1]); nxt = min(q, q + step)   # layers before and beyond q
            ok = lambda L_, q_: 0 <= L_ < len(LAYERS) and 0 <= q_ < len(PL) and (LAYERS[L_][1] == band or PL[q_][0] == PL[p0][0])
            if not (0 <= q < len(PL)) or COL[q, l] or not ok(lay_, q): break   # same band, or planes on the same 2D section level
            if not ok(nxt, q + step): break                    # ... never the last such plane
            if len(NEST[l]) and not COL[q, NEST[l]].all(): break     # the run ends where a loop inside is still pillowed
            run.append(q)
        n = len(run)
        if n < 2: continue                                     # the band has no inner plane on that side: nothing to spread
        if band == "L2c": continue                             # the plenum cups are thin: each collapses in its own layer only
        (la_, lb_, f_) = PL[p0][0]; mvn = LNODE[l][np.hypot(*(xs_at(LST[l], la_, lb_, f_) - xs_at(0, la_, lb_, f_))[LNODE[l]].T) > 0.05]
        if band in WALLN and WALLN[band] & set(mvn.tolist()): NOSPREAD += 1; continue   # never bend the pillowed band's walls
        for k, q in enumerate(run): PRE[q, l] = max(PRE[q, l], (n - k) / (n + 1.0))


print("collapse spread over pillowed planes: %d (plane, loop) pairs; %d spreads refused (they would move a wall of the pillowed band)" % ((PRE > 0).sum(), NOSPREAD), flush=True)


def make_plane(p):
    """plane p: ids per fine node (an unpillowed loop's inner nodes share their outer node's id), positions."""
    (la, lb, f), z, arcs = PL[p]; xy = xs_at(0, la, lb, f); rep = np.arange(NV); alive = np.ones(len(Q), bool)
    for l in sorted(np.flatnonzero(PRE[p] > 0), key=lambda l: LST[l]):
        t = PRE[p, l]; xy[LNODE[l]] = (1 - t) * xy[LNODE[l]] + t * xs_at(LST[l], la, lb, f)[LNODE[l]]
    for l in sorted(np.flatnonzero(COL[p]), key=lambda l: LST[l]):
        xy[LNODE[l]] = xs_at(LST[l], la, lb, f)[LNODE[l]]; o, i = LPAIR[l].T; rep[i] = o; alive[LCELL[l]] = False
    for _ in range(8): rep = rep[rep]
    if p in ZF:
        mv = np.flatnonzero(np.any(xy != xs_at(0, la, lb, f), axis=1))
        if len(mv): z = np.array(z, float); z[mv] = ZF[p](xy[mv])
    if p <= PFLOOR: z = zcup(np.hypot(*xy.T), GCUP[p]) if NL2C else gz(np.hypot(*xy.T))   # the lower head computes s2 the same way
    z = np.asarray(z, float)[rep]
    ids = plane(xy, z, None, False)[rep]; Qa = rep[Q[alive]]; ext = None
    if NL2C and p <= PFLOOR:                              # the lower-head annulus continues through the cup layers
        Y = ann_xy(xy); ext = plane(Y[NV:], zcup(np.hypot(*Y[NV:].T), GCUP[p]), None, False)
        gid = np.r_[ids, ext]; ry = np.hypot(*Y.T)
        for a_ in range(4):
            u_, w_ = ANN[:, a_], ANN[:, (a_ + 1) % 4]
            for R_ in (RC, R_CAN, R_MIDA, R_VES):
                for i_ in np.flatnonzero((np.abs(ry[u_] - R_) < 1e-6) & (np.abs(ry[w_] - R_) < 1e-6)): ARCS.append((gid[u_[i_]], gid[w_[i_]], 0.0, 0.0, R_))
    if arcs: ARCS.extend(arcs_of(Qa, xy, ids))
    sj = csj2(xy, Qa); MINSJ[0] = min(MINSJ[0], sj.min())
    if (sj <= 0).any(): print("  plane %d: %d inverted quads (min sj %.3f)" % (p, (sj <= 0).sum(), sj.min()), flush=True)
    return dict(ids=ids, xy=xy, z=z, rep=rep, alive=alive, lv=(la, lb, f), p=p, ext=ext)


def build_layer(j, A, B):
    """hexes of layer j between planes A (below) and B (above); a loop collapsed on one plane only is a cup: the
    coarse prism, its enclosed cells pillowed on every face but the fine one."""
    name, _, R = LAYERS[j]; hx, og = [], []
    def add(lo4, hi4, k): hx.append(list(lo4) + list(hi4)); og.append(k)
    special = np.zeros(len(Q), bool)
    for l in np.flatnonzero(COL[j] & COL[j + 1]): special[LCELL[l]] = True
    for l in np.flatnonzero(COL[j] ^ COL[j + 1]):
        L = LOOPS[l]; S = np.asarray(L["S"]); special[LCELL[l]] = True; special[S] = True
        Cp, Fp = (B, A) if COL[j + 1, l] else (A, B); cbot = Cp is A; Rl = RS[L["stage"]]
        fin = np.unique(Rl[Q[S]]); finS = set(fin.tolist())
        xp = xs_at(LST[l] - 1, *Cp["lv"])                                     # the section with this loop pillowed
        tpre = PRE[Fp["p"], l]
        if tpre > 0: xp = (1 - tpre) * xp + tpre * xs_at(LST[l], *Cp["lv"])     # ... as far collapsed as the fine plane already is
        po, pi = LPAIR[l].T; tcol = np.median(np.hypot(*(xp[po] - xp[pi]).T))           # how far the loop collapses
        dz = np.abs(Fp["z"] - Cp["z"]); hb = np.median(dz[fin])
        cq = Rl[Q[np.r_[LCELL[l], S]]]; rel = float((dz[cq].max(1) - dz[cq].min(1)).max())   # within-cell relief (creases), not a smooth slope
        fr = float(np.clip((tcol + 2.0 * rel) / max(hb, 1e-9), 0.05, 0.4))
        n0_ = len(hx)
        dpo = Cp["xy"][po] - xp[po]                                           # how far collapsing re-placed the outer loop
        dmv = np.tile(dpo.mean(0), (NV, 1)); dmv[pi] = dpo                    # the pillowed inside carried along with it
        x0 = xp[fin] + dmv[fin]
        bxy = x0 + fr * (Fp["xy"][fin] - x0)                                  # cup slope ~45 deg: rise ~ the collapse distance
        bp = plane(bxy, Cp["z"][fin] + fr * (Fp["z"][fin] - Cp["z"][fin]), None, False); Bp = dict(zip(fin.tolist(), bp))
        for k in S:
            q = Rl[Q[k]]; c4 = Cp["ids"][q]; b4 = [Bp[v] for v in q]; f4 = Fp["ids"][q]
            if cbot: add(c4, b4, k); add(b4, f4, k)
            else: add(f4, b4, k); add(b4, c4, k)
        for k in LCELL[l]:
            q = Rl[Q[k]]; c4 = [Bp[v] if v in finS else Cp["ids"][v] for v in q]; f4 = Fp["ids"][q]
            if cbot: add(c4, f4, k)
            else: add(f4, c4, k)
        CUPLOG.append((j, l, n0_, len(hx), fr, tcol, tpre, hb, rel))
    if CUPLOG and CUPLOG[-1][0] == j and os.environ.get("CUPDIAG"):
        P_ = np.concatenate(PTS); H_ = np.array(hx, int).reshape(-1, 8)
        sj_ = corner_sj(P_, H_)
        for (j_, l_, a_, b_, fr_, tc_, tp_, hb_, rl_) in CUPLOG:
            if j_ != j or b_ <= a_: continue
            m_ = sj_[a_:b_].min()
            if m_ <= 0 and os.environ.get("CUPDIAG") == "2" and l_ in (308, 212):
                Sset = set(np.asarray(LOOPS[l_]["S"]).tolist())
                for h_ in np.flatnonzero(sj_[a_:b_] <= 0) + a_:
                    k_ = og[h_]; print("    hex %s quad %d (%s) %s sj %.3f" % ("S" if k_ in Sset else "LCELL", k_, LAB[k_] if "LAB" in globals() else "", "", sj_[h_]))
                    for c_ in range(8): print("      %d [%.3f, %.3f, %.3f]" % ((c_,) + tuple(P_[H_[h_, c_]])))
            if m_ <= 0: print("  cup layer %d %s loop %d %s stage %d: min sj %.3f (%d bad of %d) fr %.3f tcol %.2f tpre %.2f hb %.2f rel %.2f cup %s->%s" % (j, name, l_, LOOPS[l_]["kind"], LST[l_], m_, (sj_[a_:b_] <= 0).sum(), b_ - a_, fr_, tc_, tp_, hb_, rl_, "coarse-top" if COL[j + 1, l_] else "coarse-bot", LOOPS[l_].get("part")), flush=True)
    pl = np.flatnonzero(~special)
    hx = np.r_[np.c_[A["ids"][Q[pl]], B["ids"][Q[pl]]], np.array(hx, int).reshape(-1, 8)]; og = np.r_[pl, np.array(og, int)]
    rg = R[og]; sel = rg >= 0
    if os.environ.get("CUPDIAG") == "3" and name in ("U1b", "U2", "core"):
        P_ = np.concatenate(PTS); sjl = corner_sj(P_, hx[sel]); bad_ = np.flatnonzero(sjl < (0.0 if name == "U1b" else 0.05))
        if len(bad_): print("  layer %d %s (planes %d-%d): %d bad, min %.3f" % (j, name, A["p"], B["p"], len(bad_), sjl.min()), flush=True)
        for h_ in bad_[:2]:
            k_ = og[sel][h_]; vs = Q[k_]; ls = sorted({m for v in vs for m in _own[int(v)]})
            print("    quad %d sj %.3f special %s z %s" % (k_, sjl[h_], bool(special[k_]) if k_ < len(special) else "-", np.round(P_[hx[sel][h_], 2], 2).tolist()), flush=True)
            for m in ls: print("      loop %d %s st %d part %s: COL A/B %d/%d PRE A/B %.2f/%.2f" % (m, LOOPS[m]["kind"], LST[m], LOOPS[m].get("part"), COL[A["p"], m], COL[B["p"], m], PRE[A["p"], m], PRE[B["p"], m]), flush=True)
    HEX.append(hx[sel]); TAG.append(rg[sel] == 1); LNAME.append(np.full(sel.sum(), name, dtype=object)); QID.append(og[sel])
    if name == "L2c" and A["ext"] is not None:
        g4 = lambda P_: np.r_[P_["ids"], P_["ext"]][ANN]
        ha = np.c_[g4(A), g4(B)]; HEX.append(ha); TAG.append(np.ones(len(ha), bool)); LNAME.append(np.full(len(ha), name, dtype=object)); QID.append(np.zeros(len(ha), int))


CUPLOG = []
def corner_sj(P, H):
    out = np.full(len(H), np.inf); p = P[H]
    for c, (a, b, d) in enumerate([(1, 3, 4), (2, 0, 5), (3, 1, 6), (0, 2, 7), (7, 5, 0), (4, 6, 1), (5, 7, 2), (6, 4, 3)]):
        e = [p[:, k] - p[:, c] for k in (a, b, d)]; n = [np.linalg.norm(x, axis=1) for x in e]
        out = np.minimum(out, np.einsum("ij,ij->i", np.cross(e[0], e[1]), e[2]) / np.maximum(n[0] * n[1] * n[2], 1e-300))
    return out


PLN0 = A_ = make_plane(0)
for j in range(len(LAYERS)):
    B_ = make_plane(j + 1); build_layer(j, A_, B_); A_ = B_
PLNT = A_
if os.environ.get("CUPDIAG"): sys.exit(0)
WALL = collections.Counter()                                # check: is a loop's outline a material wall where it is (un)pillowed?
for j, (nm, band, R) in enumerate(LAYERS):
    if j and band == LAYERS[j - 1][1]: continue
    for l, L in enumerate(LOOPS):
        ins = np.r_[LCELL[l], L["S"]]; out = np.setdiff1d(np.unique([k for v in LPAIR[l][:, 0] for k in vq[v]]), ins)
        w = len(set((R[ins] == 1).tolist()) | set((R[out] == 1).tolist())) > 1
        WALL[(band, L["kind"], "pillowed" if NEED[j, l] else "unpillowed", "wall" if w else "no wall")] += 1
print("unpillow: %d plane-loop collapses, %d cups, min plane sj %.3f (%.0fs)" % (COL.sum(), (COL[1:] ^ COL[:-1]).sum(), MINSJ[0], time.time() - t0), flush=True)
for k_, v in sorted(WALL.items()): print("  %-8s %-4s %-10s %-7s %5d" % (k_ + (v,)))
PTS_ = np.concatenate(PTS); Hs = np.concatenate(HEX); tags = np.where(np.concatenate(TAG), "fluid", "solid")
lname = np.concatenate(LNAME).astype(str); qid = np.concatenate(QID)
chan_hex = np.flatnonzero(np.isin(lname, ["core", "U1a", "U1b"]) & chanq[qid] & (tags == "fluid"))
used = np.unique(Hs); loc = -np.ones(len(PTS_), int); loc[used] = np.arange(len(used))
PTS_ = PTS_[used]; Hs = loc[Hs]
ARCS = np.array([(loc[u], loc[w], cx, cy, R_) for u, w, cx, cy, R_ in ARCS if loc[u] >= 0 and loc[w] >= 0])
print("curve labels: %d stack edges on circles" % len(ARCS), flush=True)
print("stack: %d hexes (%d fluid, %d solid), %d points (%.0fs)" % (len(Hs), (tags == "fluid").sum(), (tags == "solid").sum(), len(PTS_), time.time() - t0), flush=True)
for nm in ["L2c"] + BANDS_UP + ["core", "U1a", "U1b", "U2", "U3c"]:
    m = lname == nm; print("  %-5s %8d hexes (%d fluid)" % (nm, m.sum(), (tags[m] == "fluid").sum()))
sys.path.insert(0, REPO)
from nekmeshpy.hexmesh import smoother as hs
cs = hs.corner_metrics(PTS_, Hs).sj.min(1)
print("corner sj: min %.4f, inverted %d, below 0.05: %d" % (cs.min(), (cs <= 0).sum(), (cs < 0.05).sum()), flush=True)
for nm in ["L2c"] + BANDS_UP + ["core", "U1a", "U1b", "U2", "U3c"]:
    m = lname == nm
    if m.any(): print("  %-5s min sj %.4f, inverted %d" % (nm, cs[m].min(), (cs[m] <= 0).sum()))
pickle.dump(dict(P=PTS_, H=Hs, tags=tags, layer=lname, qid=qid, chan_hex=chan_hex, arcs=ARCS), open(os.path.join(HERE, "stack_raw.pkl"), "wb"))
sys.path.insert(0, os.path.join(MSRE, "p1"))
from q2d import Sec
_QL = np.r_[PLN0["rep"][Q[PLN0["alive"]]], ANN]; _used = np.unique(_QL); _loc = -np.ones(NT, int); _loc[_used] = np.arange(len(_used))
a_ = ann_xy(PLN0["xy"])                                   # the lower head meshes on the stack's floor plane (unpillowed as labelled)
os.makedirs(os.path.join(HERE, "l2"), exist_ok=True)
pickle.dump(dict(Q=_loc[_QL], X=a_[_used], lab=["lat"] * len(_QL), ids=_used), open(os.path.join(HERE, "l2", "l2sec.pkl"), "wb"))
QT_ = PLNT["rep"][Q[PLNT["alive"]]]; kT = np.flatnonzero(PLNT["alive"]); uT = np.unique(QT_); lT = -np.ones(NV, int); lT[uT] = np.arange(len(uT))
S = Sec(); S.X = [tuple(p) for p in PLNT["xy"][uT]]; S.key = {}             # the top head on the stack's top plane
for k, q in zip(kT, QT_): S.quads.append(list(lT[q])); S.lab.append("th_hole" if tube_disk[k] else "gr")
for u, w, cx, cy, R_ in arcs_of(lT[QT_], PLNT["xy"][uT], np.arange(len(uT))):
    if any(abs(R_ - rt) < 1e-6 and np.hypot(cx - c[0] * P, cy - c[1] * P) < 1e-6 for c, rt in TUBE.items()): S.arc(u, w, np.array([cx, cy]), R_)
pickle.dump(S, open(os.path.join(HERE, "p1_section.pkl"), "wb"))
FT = {"solid": 0, "fluid": 1}
with open(os.path.join(HERE, "stack.vtu"), "w") as fh:
    fh.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1"><UnstructuredGrid><Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (len(PTS_), len(Hs)))
    fh.write('<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">\n'); np.savetxt(fh, PTS_, fmt="%.3f"); fh.write('</DataArray></Points>\n')
    fh.write('<Cells><DataArray type="Int64" Name="connectivity" format="ascii">\n'); np.savetxt(fh, Hs, fmt="%d"); fh.write('</DataArray>')
    fh.write('<DataArray type="Int64" Name="offsets" format="ascii">\n'); np.savetxt(fh, 8 * np.arange(1, len(Hs) + 1), fmt="%d"); fh.write('</DataArray>')
    fh.write('<DataArray type="UInt8" Name="types" format="ascii">\n'); np.savetxt(fh, np.full(len(Hs), 12), fmt="%d"); fh.write('</DataArray></Cells>\n')
    fh.write('<CellData><DataArray type="Int32" Name="fluid" format="ascii">\n'); np.savetxt(fh, (tags == "fluid").astype(int), fmt="%d")
    fh.write('</DataArray><DataArray type="Float32" Name="sj" format="ascii">\n'); np.savetxt(fh, cs, fmt="%.4f"); fh.write('</DataArray></CellData>\n')
    fh.write('</Piece></UnstructuredGrid></VTKFile>\n')
print("done (%.0fs)" % (time.time() - t0))
