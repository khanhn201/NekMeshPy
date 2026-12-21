"""Whole-core 2D section with the top-to-bottom topology (allway/topo.py), plus rim, thimbles and centrals.

Cells are p1's lattice (full / cut / thimble / basket).  Every full, thimble and basket cell is a "stringer"
(square -> ring -> circle -> pillow ring -> 8-kite star); every joint next to one is a 4-row strip; every
junction next to a strip is a 16-node square holding a pillow ring + 8-kite X.  The thimble site is the
same topology with moved lines: the tube is the cell's circle, the R_OPEN bite is the strip's neighbour-side
quarter line h1 (continued into the junction ring), and the strip's other lines bow out around the tube.
Cut cells are not built: the outline of what is built is lofted radially onto RG (two rows of graphite),
then one gap row to the can (RC).  Positions are analytic per level, then smoothed with the toolkit smoother.
  python core2d.py [level ...]      -> core2d.pkl (topology + smoothed positions of the levels asked)"""
import sys, pickle, collections, time
import numpy as np
sys.path.insert(0, "../p3")
sys.path.insert(0, "../p1")
import rules
from geom import PITCH as P, H, GR, GL, RG, RC, R_OPEN, R_THIM, R_BASKET, R_POST, CENTRAL, THIMBLES
from nekmeshpy.quadmesh.quadmesh import QuadMesh
from nekmeshpy.quadmesh.smoother import constrain as cn, smooth

LAT = pickle.load(open("../p1/lattice.pkl", "rb"))
CELLS = dict(LAT["cells"]); GROOVE = dict(LAT["groove"])
D4 = [(1, 0), (0, 1), (-1, 0), (0, -1)]
for (c, s), g in list(GROOVE.items()):                        # p1's fix: half grooves belong to the full cell
    if g == "half" and CELLS.get(c) != "full":
        nb = (c[0] + D4[s][0], c[1] + D4[s][1]); del GROOVE[(c, s)]; GROOVE[(nb, (s + 2) % 4)] = "half"
STR = {c for c, t in CELLS.items() if t in ("full", "thimble", "basket")}
TUBE = {c: (R_BASKET if CELLS[c] == "basket" else R_THIM) for c, t in CELLS.items() if t in ("thimble", "basket")}
W0, U, KB = GR, GL, GR / 2                                   # strip half width 5.08, groove straight half length
ARC = U + np.sqrt(W0 ** 2 - KB ** 2)
LEVELS = [("top", 411.29), ("AB", 398.586), ("BC", 373.186), ("CD", 362.0735), ("DE", 350.326), ("EF", 347.786),
          ("F3F2", 346.1985), ("F2F1", 336.6735), ("F1F0", 335.086), ("F0H", 333.4985), ("HI", 322.386),
          ("IJ", 318.9984), ("JK", 313.236), ("KN", None), ("LH", None)]
BANDS = ["A", "B", "C", "D", "E", "F3", "F2", "F1", "F0", "H", "I", "J", "KN", "LH"]
ZL = [z if z is not None else 206.4985 for _, z in LEVELS[:-1]] + [180.0]
jv = lambda i: (i + 0.5) * P                                  # joint coordinate of joint index i
plate = lambda j: int(round((abs(j) - 25.4) / P)) % 2 == 0


def bwall(band, xj, yj):
    V = rules.y_slot(xj) if band == "B" else (rules.plate_edges(xj) if band in ("F3", "F2", "F1", "F0", "H", "I", "J", "KN") and plate(xj) else None)
    Hh = rules.x_slot(yj) if band in ("C", "D", "E") else ((yj - rules.PLATE_HW, yj + rules.PLATE_HW) if band in ("H", "I", "J", "KN") and plate(yj) else None)
    return V, Hh


def filled(active, topval):
    n = len(LEVELS); val = list(active); val[0] = topval
    idx = [i for i in range(n) if val[i] is not None]
    for p, q in zip(idx[:-1], idx[1:]):
        if q - p < 2: continue
        s_ = max(range(p, q), key=lambda i: ZL[i] - ZL[i + 1])
        for i in range(p + 1, q): val[i] = val[p] if i <= s_ else val[q]
    for i in range(idx[-1] + 1, n): val[i] = val[idx[-1]]
    return val


def wall_table(axis):
    out = {}
    for i in range(-16, 16):
        j = jv(i); act = [None]
        for li in range(1, len(LEVELS)):
            bs = [BANDS[li - 1]] + ([BANDS[li]] if li < len(BANDS) else [])
            w = [bwall(b, j, j)[axis] for b in bs]
            act.append(next((x for x in w if x), None))
        out[i] = filled(act, (j - W0, j + W0))
    return out


VL, HL = wall_table(0), wall_table(1)

# ------------------------------------------------------------------ topology ------------------------------
key, Q, LAB = {}, [], []


def n(*k):
    if k not in key: key[k] = len(key)
    return key[k]


def addq(q, lab): Q.append(list(q)); LAB.append(lab)


def sq_loop(f):
    return [f(i, 0) for i in range(4)] + [f(4, i) for i in range(4)] + [f(4 - i, 4) for i in range(4)] + [f(0, 4 - i) for i in range(4)]


def pillow_star(loop, tag, lab):
    cp = [n(tag, "c", i) for i in range(16)]; c = n(tag, "o")
    for i in range(16): addq([loop[i], loop[(i + 1) % 16], cp[(i + 1) % 16], cp[i]], lab + ("ring",))
    for m in range(8): addq([c, cp[2 * m], cp[2 * m + 1], cp[(2 * m + 2) % 16]], lab + ("star",))


VS = {(i, j) for (i, j) in [(i, j) for i in range(-16, 16) for j in range(-16, 16)] if (i, j) in STR or (i + 1, j) in STR}  # x-joint i, row j
HS = {(j, i) for (i, j) in [(i, j) for i in range(-16, 16) for j in range(-16, 16)] if (i, j) in STR or (i, j + 1) in STR}  # y-joint j, col i
JN = set()
for (i, j) in VS: JN |= {(i, j - 1), (i, j)}
for (j, i) in HS: JN |= {(i - 1, j), (i, j)}
for (a, b) in sorted(JN):
    pillow_star(sq_loop(lambda s, t: n("J", a, s, b, t)), ("JX", a, b), ("junc", a, b))
for (i, j) in sorted(VS):
    col = lambda s: [n("J", i, s, j - 1, 4), n("V", i, s, j, -1), n("V", i, s, j, 0), n("V", i, s, j, 1), n("J", i, s, j, 0)]
    for s in range(4):
        c0, c1 = col(s), col(s + 1)
        for k in range(4): addq([c0[k], c1[k], c1[k + 1], c0[k + 1]], ("vstrip", i, j, k, s))
for (j, i) in sorted(HS):
    row = lambda s: [n("J", i - 1, 4, j, s), n("H", j, s, i, -1), n("H", j, s, i, 0), n("H", j, s, i, 1), n("J", i, 0, j, s)]
    for s in range(4):
        r0, r1 = row(s), row(s + 1)
        for k in range(4): addq([r0[k], r0[k + 1], r1[k + 1], r1[k]], ("hstrip", j, i, k, s))
SQ = {}
for (i, j) in sorted(STR):
    sq = [n("J", i - 1, 4, j - 1, 4), n("H", j - 1, 4, i, -1), n("H", j - 1, 4, i, 0), n("H", j - 1, 4, i, 1), n("J", i, 0, j - 1, 4),
          n("V", i, 0, j, -1), n("V", i, 0, j, 0), n("V", i, 0, j, 1), n("J", i, 0, j, 0),
          n("H", j, 0, i, 1), n("H", j, 0, i, 0), n("H", j, 0, i, -1), n("J", i - 1, 4, j, 0),
          n("V", i - 1, 4, j, 1), n("V", i - 1, 4, j, 0), n("V", i - 1, 4, j, -1)]
    SQ[(i, j)] = sq
    ci = [n("C", i, j, k) for k in range(16)]
    kind = "tube" if (i, j) in TUBE else ("central" if (i, j) in CENTRAL else "str")
    for k in range(16): addq([sq[k], sq[(k + 1) % 16], ci[(k + 1) % 16], ci[k]], ("ring", i, j, kind))
    pillow_star(ci, ("SX", i, j), ("disk", i, j, kind))
NB = len(key)


def outline():
    ec = collections.Counter(frozenset((q[a], q[(a + 1) % 4])) for q in Q for a in range(4))
    nxt = {}
    for q in Q:
        for a in range(4):
            u, w = q[a], q[(a + 1) % 4]
            if ec[frozenset((u, w))] == 1: nxt[u] = w
    start = next(iter(nxt)); loop = [start]
    while nxt[loop[-1]] != start: loop.append(nxt[loop[-1]])
    return loop


LOOP = outline()
R_W = rules.R_RING                                          # 692.15: the bottom zone's ring wall
for t in range(len(LOOP)):                                  # rim: strip to R_W, ring row to RG, gap row to RC
    u, w = LOOP[t], LOOP[(t + 1) % len(LOOP)]
    addq([u, w, n("Rw", w), n("Rw", u)], ("rim", "strip")); addq([n("Rw", u), n("Rw", w), n("Rg", w), n("Rg", u)], ("rim", "ring"))
    addq([n("Rg", u), n("Rg", w), n("Rc", w), n("Rc", u)], ("rim", "gap"))
Q = np.array(Q); NV = len(key)
INV = {v: k for k, v in key.items()}


# ------------------------------------------------------------------ positions -----------------------------
def _unused(i, j, s_dir):
    """is the strip on x-joint i (s_dir 'V') / y-joint j ('H') next to a tube cell?  returns (tube cell, sign)"""
    return None


def bite_depth(u): return np.sqrt(max(R_OPEN ** 2 - u ** 2, 0.0)) - H


def tube_depth(u, rt): return np.sqrt(max(rt ** 2 - u ** 2, 0.0)) - H


def strip_profile(li, tab, jidx, row, axis):
    """across positions of the 5 lines of a strip segment at along-coordinate t in {-1,0,1}.
    Returns f(s, t) -> coordinate across (absolute), honouring thimble bites at the core levels."""
    j = jv(jidx); lo, hi = tab[jidx][li]
    base = lambda s: [lo, 0.5 * (lo + j), j, 0.5 * (j + hi), hi][s]
    cells = [(jidx, row), (jidx + 1, row)] if axis == 0 else [(row, jidx), (row, jidx + 1)]
    tube = [c for c in cells if c in TUBE]
    if li != 0 or not tube:
        return lambda s, t: base(s)
    c = tube[0]; sg = 1.0 if c == cells[0] else -1.0           # +1: tube on the low side, depth grows to +
    rt = TUBE[c]

    def f(s, t):
        u = abs(t) * U
        arc = bite_depth(u); tub = tube_depth(u, rt)
        prof = {3: arc, 4: max(W0, arc + 2.0)}
        base_ = max(-W0, tub)
        prof[0], prof[1], prof[2] = (base_ + (arc - base_) * f_ for f_ in (0.25, 0.5, 0.75))
        d = prof[s] if sg > 0 else prof[4 - s]
        return j + sg * d if sg > 0 else j - prof[4 - s]
    return f


TFROZEN = set()
SQZ = {}                                                     # level -> nodes the rim squeeze moved off their lines
BITE_TAIL = False     # the bite's last 0.8 mm inside the junction (E on the axis) makes slivers; end it on the junction side


def tube_strips(c):
    """the 4 strips around tube cell c: (kind, joint, row, side line on the neighbour side, sign, neighbour)."""
    i, j = c
    return [("V", i, j, 3, +1, (i + 1, j)), ("V", i - 1, j, 1, -1, (i - 1, j)),
            ("H", j, i, 3, +1, (i, j + 1)), ("H", j - 1, i, 1, -1, (i, j - 1))]


def bite_end_keys(kind, jt, row, s):
    """the two junction-side nodes ending a strip's line s (keys)."""
    if kind == "V": return [("J", jt, s, row - 1, 4), ("J", jt, s, row, 0)]
    return [("J", row - 1, 4, jt, s), ("J", row, 0, jt, s)]


def tube_corner_keys(c):
    """the tube-side corner node of each of the 4 junctions around tube cell c."""
    i, j = c
    return [("J", i, 0, j, 0), ("J", i - 1, 4, j, 0), ("J", i - 1, 4, j - 1, 4), ("J", i, 0, j - 1, 4)]


def thimble_junctions(X):
    """bite continued to the junction sides: the end nodes of each tube strip's neighbour-side quarter line go
    onto R_OPEN (keeping their along-strip coordinate); a junction corner closer to the tube than its radius + 1
    (the basket) is pushed out radially."""
    for c in TUBE:
        cc = np.array(c, float) * P
        for kind, jt, row, s, sg, nbc in tube_strips(c):
            if nbc not in STR: continue
            ax = 0 if kind == "V" else 1
            for k in bite_end_keys(kind, jt, row, s):
                v = key[k]; u = X[v, 1 - ax] - cc[1 - ax]
                X[v, ax] = cc[ax] + sg * (H + bite_depth(abs(u))); TFROZEN.add(v)
        for k in tube_corner_keys(c):
            v = key[k]; dv = X[v] - cc
            if np.hypot(*dv) < TUBE[c] + 1.0:
                X[v] = cc + dv / np.hypot(*dv) * (TUBE[c] + 1.2); TFROZEN.add(v)


NEAR_TUBE = set()
for _c in TUBE:
    NEAR_TUBE |= set(SQ[_c])
    for _kind, _jt, _row, _s, _sg, _nb in tube_strips(_c):
        NEAR_TUBE |= {v for k, v in key.items() if k[0] == _kind and k[1] == _jt and k[3] == _row}
    for (_a, _b) in [(_c[0] - 1, _c[1] - 1), (_c[0], _c[1] - 1), (_c[0], _c[1]), (_c[0] - 1, _c[1])]:
        NEAR_TUBE |= {key[("J", _a, p_, _b, q_)] for p_ in range(5) for q_ in range(5) if ("J", _a, p_, _b, q_) in key}
ADJ_TUBE = {(c[0] + d[0], c[1] + d[1]) for c in TUBE for d in D4} | set(TUBE)


def positions(li):
    top = li == 0
    X = np.zeros((NV, 2))
    uu = (lambda s: [U, ARC, U + W0, ARC, U][s]) if top else (lambda s: U)
    tstrip = lambda c1, c2: c1 in TUBE or c2 in TUBE
    for v in range(NB):
        k = INV[v]
        if k[0] == "J":
            _, a, s, b, t = k
            X[v] = (jv(a) if s == 2 else VL[a][li][0] if s == 0 else VL[a][li][1] if s == 4 else
                    0.5 * (VL[a][li][0] + jv(a)) if s == 1 else 0.5 * (jv(a) + VL[a][li][1]),
                    jv(b) if t == 2 else HL[b][li][0] if t == 0 else HL[b][li][1] if t == 4 else
                    0.5 * (HL[b][li][0] + jv(b)) if t == 1 else 0.5 * (jv(b) + HL[b][li][1]))
        elif k[0] == "V":
            _, i, s, j, t = k
            f = strip_profile(li, VL, i, j, 0)
            if top and (i, j) in TUBE and s == 3 or top and (i + 1, j) in TUBE and s == 1: TFROZEN.add(v)
            X[v] = f(s, t), j * P + t * (U if tstrip((i, j), (i + 1, j)) else uu(s))
        elif k[0] == "H":
            _, j, s, i, t = k
            f = strip_profile(li, HL, j, i, 1)
            if top and (i, j) in TUBE and s == 3 or top and (i, j + 1) in TUBE and s == 1: TFROZEN.add(v)
            X[v] = i * P + t * (U if tstrip((i, j), (i, j + 1)) else uu(s)), f(s, t)
    if top: thimble_junctions(X)
    r0, r1 = R_W - 18.0, R_W - 2.0                            # squeeze what pokes past the ring wall (strip / junction nodes)
    sqz = np.array([INV[v][0] in ("J", "V", "H") for v in range(NB)])
    rr = np.hypot(*X[:NB].T); m = sqz & (rr > r0)
    X[:NB][m] *= ((r0 + (r1 - r0) * np.tanh((rr[m] - r0) / (r1 - r0))) / rr[m])[:, None]
    SQZ[li] = set(np.flatnonzero(m).tolist())
    for (i, j), sq in SQ.items():
        c = np.array([i, j], float) * P
        R = (TUBE.get((i, j)) if li == 0 else None) or ((R_POST if (i, j) in CENTRAL else 19.05) if li <= 1 else (12.7 if (i, j) not in CENTRAL else 9.525))
        dmin = min(np.hypot(*(X[v] - c)) for v in sq)
        if (i, j) in ADJ_TUBE and ((i, j) not in TUBE or li > 0):   # a thimble-bitten side: keep the circle inside it
            R = min(R, 0.85 * dmin)
        elif (i, j) not in TUBE or li > 0:                          # a squeezed rim cell: at least 1 mm of ring left
            R = min(R, dmin - 1.0)
        for k, v in enumerate(sq):
            d = X[v] - c; d /= np.hypot(*d)
            X[key[("C", i, j, k)]] = c + R * d
            X[key[(("SX", i, j), "c", k)]] = c + R * (0.42 if k % 2 == 0 else 0.62) * d
        X[key[(("SX", i, j), "o")]] = c
    def squeeze(p):
        r = np.hypot(*p)
        return p if r <= r0 else p * (r0 + (r1 - r0) * np.tanh((r - r0) / (r1 - r0))) / r
    for (a, b) in JN:
        loop = sq_loop(lambda s, t: key[("J", a, s, b, t)])
        o = squeeze(np.array([jv(a), jv(b)]))
        for k, v in enumerate(loop):
            X[key[(("JX", a, b), "c", k)]] = o + (0.42 if k % 2 == 0 else 0.62) * (X[v] - o)
        X[key[(("JX", a, b), "o")]] = o
    for u in LOOP:
        r = np.hypot(*X[u]); d = X[u] / r
        X[key[("Rg", u)]] = RG * d; X[key[("Rc", u)]] = RC * d; X[key[("Rw", u)]] = R_W * d
    return X


X0 = positions(0)
ar = lambda p: 0.5 * np.sum(p[:, :, 0] * np.roll(p[:, :, 1], -1, 1) - np.roll(p[:, :, 0], -1, 1) * p[:, :, 1], 1)
flip = ar(X0[Q]) < 0; Q[flip] = Q[flip][:, ::-1]


def sj(X):
    p = X[Q]; m = np.ones(len(Q))
    for a in range(4):
        e1 = p[:, (a + 1) % 4] - p[:, a]; e2 = p[:, (a - 1) % 4] - p[:, a]
        m = np.minimum(m, (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / (np.hypot(*e1.T) * np.hypot(*e2.T)))
    return m


# ------------------------------------------------------------------ smoothing -----------------------------
def constraints(li, X, loc=None, fixed=()):
    top = li == 0
    loc = np.arange(NV) if loc is None else loc
    fixed = set(fixed)
    frozen, lines, circ = set(), collections.defaultdict(set), collections.defaultdict(set)
    for v in range(NV):
        k = INV[v]
        if k[0] == "J":
            _, a, s, b, t = k
            if v in SQZ.get(li, ()): pass                    # moved by the rim squeeze: free
            elif not (top and v in NEAR_TUBE): frozen.add(v)
            else: lines[("x", a, s)].add(v)
        elif k[0] in ("V", "H"):
            _, jt, s, _, t = k
            if v in SQZ.get(li, ()): pass
            elif top and v not in NEAR_TUBE: frozen.add(v)
            elif top: pass
            else: lines[("x" if k[0] == "V" else "y", jt, s)].add(v)
        elif k[0] == "C":
            _, i, j, _ = k
            circ[(i, j)].add(v)
        elif k[0] in ("Rg", "Rc", "Rw"):
            circ[k[0]].add(v)
        elif len(k) == 2 and k[1] == "o":
            frozen.add(v)
        elif top and len(k) == 3 and k[1] == "c":                # ridge / valley copies stay on their diagonals / axes
            tag, _, idx = k
            o = np.array([jv(tag[1]), jv(tag[2])]) if tag[0] == "JX" else np.array(tag[1:], float) * P
            d = X[v] - o
            if idx % 2 == 0: lines[("ray", tag, idx)].add(v)
    if top: frozen |= TFROZEN
    frozen |= fixed
    sel = lambda ids: np.array(sorted(i for i in (loc[v] for v in ids if v not in fixed) if i >= 0), dtype=np.int64)
    self_ = lambda ids: np.array(sorted(i for i in (loc[v] for v in ids) if i >= 0), dtype=np.int64)
    cons = [cn.Frozen(self_(frozen))] if self_(frozen).size else []
    for (kind, *rest), gids in lines.items():
        ids = sel(gids)
        if not ids.size: continue
        g0 = min(gids)
        if kind == "x": cons.append(cn.OnCurve(ids, cn.line(np.array([X[g0, 0], 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))))
        elif kind == "y": cons.append(cn.OnCurve(ids, cn.line(np.array([0.0, X[g0, 1], 0.0]), np.array([1.0, 0.0, 0.0]))))
        else:
            tag, idx = rest
            o = np.array([jv(tag[1]), jv(tag[2])]) if tag[0] == "JX" else np.array(tag[1:], float) * P
            d = X[g0] - o
            cons.append(cn.OnCurve(ids, cn.line(np.array([o[0], o[1], 0.0]), np.array([d[0], d[1], 0.0]) / np.hypot(*d))))
    for kk, gids in circ.items():
        ids = sel(gids)
        if not ids.size: continue
        if kk in ("Rg", "Rc", "Rw"):
            cons.append(cn.Frozen(ids))
        else:
            c = np.array(kk, float) * P; r = np.hypot(*(X[min(gids)] - c))
            cons.append(cn.OnCurve(ids, cn.circle(np.array([c[0], c[1], 0.0]), r)))
    return cons


def curves(li, X):
    """section edges lying on a circle at level li, from the keys alone: (u, v, cx, cy, R).  R is read off the
    placed nodes (they sit on the circle by construction)."""
    out = []
    def add(chain, c):
        r = np.hypot(*(X[chain[0]] - c))
        for u, w in zip(chain[:-1], chain[1:]): out.append((u, w, c[0], c[1], r))
    for (i, j) in SQ:
        ring = [key[("C", i, j, k)] for k in range(16)]
        add(ring + ring[:1], np.array([i, j], float) * P)
    for nm in ("Rw", "Rg", "Rc"):
        ring = [key[(nm, u)] for u in LOOP]
        add(ring + ring[:1], np.zeros(2))
    if li == 0:
        for kind, S_ in (("V", VS), ("H", HS)):
            for (jt, row) in S_:
                cells = [(jt, row), (jt + 1, row)] if kind == "V" else [(row, jt), (row, jt + 1)]
                tube = [c for c in cells if c in TUBE]
                if tube:                                              # the bite: the neighbour-side quarter line on R_OPEN
                    c = tube[0]
                    for knd, jt2, row2, s_, sg, nbc in tube_strips(c):
                        if knd == kind and jt2 == jt and row2 == row and nbc in STR:
                            e0, e1 = bite_end_keys(kind, jt, row, s_)
                            chain = [key[e0]] + [key[(kind, jt, s_, row, t)] for t in (-1, 0, 1)] + [key[e1]]
                            add(chain, np.array(c, float) * P)
                    continue
                jc = jv(jt)
                for t in (-1, 1):                                    # stadium cap of the channel
                    chain = [key[(kind, jt, s_, row, t)] for s_ in range(5)]
                    c = np.array([jc, row * P + t * U]) if kind == "V" else np.array([row * P + t * U, jc])
                    add(chain, c)
    return out


def smooth_level(li, X):
    qm = QuadMesh.from_corners(np.c_[X, np.zeros(NV)], Q)
    res = cn.resolve(qm, constraints(li, X))
    s0 = sj(X)
    pre = smooth.untangle_schedule() if s0.min() <= 0 else []
    out, _ = smooth.run_schedule(qm, res, pre + smooth.user_schedule(outer=8), normals=np.tile([0.0, 0.0, 1.0], (len(Q), 1)))
    Y = np.asarray(out.points)[:, :2]
    return Y, s0, sj(Y)


if __name__ == "__main__":
    want = sys.argv[1:] or [L[0] for L in LEVELS]
    print("section: %d quads, %d nodes, %d stringer cells, outline %d nodes" % (len(Q), NV, len(STR), len(LOOP)), flush=True)
    print(collections.Counter(l[0] if l[0] != "ring" else "ring:" + l[3] for l in LAB))
    POS, RAW = {}, {}
    for li, (name, _) in enumerate(LEVELS):
        if name not in want: continue
        t0 = time.time(); X = positions(li); RAW[name] = X
        Y, s0, s1 = smooth_level(li, X); POS[name] = Y
        print("level %-5s raw min sj %.3f (%d folded) -> smoothed min %.3f mean %.3f folded %d  %.0fs"
              % (name, s0.min(), (s0 <= 0).sum(), s1.min(), s1.mean(), (s1 <= 0).sum(), time.time() - t0), flush=True)
    out = "core2d.pkl" if len(want) != 1 else "core2d_%s.pkl" % want[0]
    pickle.dump(dict(Q=Q, LAB=LAB, KEY=key, POS=POS, RAW=RAW, LEVELS=LEVELS, BANDS=BANDS, TUBE=TUBE), open(out, "wb"))
