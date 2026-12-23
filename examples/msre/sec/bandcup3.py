"""Pillow loops of the full section and the bands each is pillowed in (its label); the 3D stack (r3/build3d_r3.py)
pillows a level when a band on either side of it is labelled and puts the cup in the band whose two levels differ.
Loops come off in stages, each on the section the stage before left (as rim3/cupstages.py):
  1  channel pillows ('cpil'), pin pillows ('disk', .., 'ring'), junction pillows ('junc', .., 'ring'; not the rim's
     terminal junctions, whose collapse folds)
  2  stringer rings ('ring')
  3  strip wall rows (row 0 + row 3 of a strip closed through its junctions); a loop may share only outer nodes
Label: a lookup table by part (TABLE, regular tiles; the rim's loops: the bands where fullmat's materials put them on
the fluid side of a wall):
  chan  core_lo, core, hi (the block is the channel)          pin, ring  A, F3, F2, F1, F0, H (the pin is a wall); ring also
                                                                where a slot / plate runs along a side of its cell
  junc  B on an x slot, C D E on a y slot (a fluid crossing),  row  B on an x slot strip, C D E on a y slot strip,
        + the plate bands of a plate through it                     + the plate bands on a plate strip,
        core_lo core hi around a channel, U1a U1b around a channel next to a tall stringer (fluid strip, solid rings)
Wall rows through a rim terminal junction stay pillowed.  A loop that holds an earlier-stage loop inside it is also
pillowed wherever that one is and one band beyond (never collapsed over a pillowed loop; the cups never share a layer).
Unpillowing merges each inner node onto its outer one, the enclosed interior following harmonically; poor enclosures
are smoothed (toolkit smoother) with the outer nodes shared between loops held.
  SUB=i,j python bandcup.py: only the 7x7 stringer block from cell (i, j)
  python bandcup.py -> bandgeo.pkl (loops + positions, cached), bandcup.pkl (loops [dict(kind, stage, bands, cells
                       [(k, p)], S, pairs, inner, W)], LEVEL, STACK, XS {stage: {level: xy}}, RS {stage: merge map}),
                       bandcup.png"""
import pickle, collections, sys, io, contextlib, numpy as np
sys.path.insert(0, "../../..")
from nekmeshpy.quadmesh.quadmesh import QuadMesh
from nekmeshpy.quadmesh.smoother import constrain as qcn, smooth as qsm
REG = pickle.load(open("fullmat3.pkl", "rb"))["REG"]
F = pickle.load(open("fullsec2.pkl", "rb")); Q = np.asarray(F["Q"]); own = F["own"]; XL = F["X"]; NV = len(XL[0])
_ie = collections.defaultdict(set)                    # tiling | rim interface: edges with an own-2 quad on one side and another on the other
for _k, _q in enumerate(Q):
    for _a in range(4): _ie[frozenset((_q[_a], _q[(_a + 1) % 4]))].add(int(np.asarray(own)[_k] == 2))
RIMB = np.zeros(NV, bool); RIMBN = collections.defaultdict(list)
for _e, _o in _ie.items():
    if _o == {0, 1}:
        _u, _w = tuple(_e); RIMB[_u] = RIMB[_w] = True; RIMBN[_u].append(_w); RIMBN[_w].append(_u)
IF_DMAX = float(__import__("os").environ.get("IF_DMAX", 5.0))
RIMA = np.zeros(NV, bool); RIMA[np.unique(Q[np.asarray(own) == 2])] = True; RIMV = RIMA.copy(); RIMV[np.unique(Q[np.asarray(own) != 2])] = False   # rim nodes / rim-interior nodes
LAB = list(F["LAB"]) if "LAB" in F else list(F["LABr"]) + [("cen",)] * int(own.sum())
src = open("cup3d.py").read()
exec(src[src.index("def chords"):src.index("def enclosed")])
src = open("cupstages.py").read(); exec(src[src.index("def nm(l):"):src.index("def push(")])
fc = open("fullcup.py").read(); exec(fc[fc.index("def adjacency"):fc.index("STEPS =")])
STACK = ["KN", "J", "I", "H", "F0", "F1", "F2", "F3", "E", "D", "C", "B", "A", "core_lo", "core", "hi", "U1a", "U1b", "U2"]
LEVEL = {0: ("core_lo", "A"), 1: ("A", "B"), 2: ("B", "C"), 3: ("C", "D"), 4: ("D", "E"), 5: ("E", "F3"), 6: ("F3", "F2"),
         7: ("F2", "F1"), 8: ("F1", "F0"), 9: ("F0", "H"), 10: ("H", "I"), 11: ("I", "J"), 12: ("J", "KN"), 13: ("KN",),
         14: ("hi", "U1a")}                           # bands either side of each section level (13: the lower-head floor)
PILLOW = {"chan": {"core_lo", "core", "hi"}, "pin": {"A", "F3", "F2", "F1", "F0", "H"}}
PLATE = {"x": {"F3", "F2", "F1", "F0", "H", "I", "J", "KN"}, "y": {"H", "I", "J", "KN"}}   # support plates on the even joints (sec2d bwall)
KIND1 = {"cpil": "chan", "disk:ring": "pin", "junc:ring": "junc"}
ROWSIG = {"junc:ring", "junc:star", "row0", "row3", "rcell"}
STAGE_SEL = [lambda s: len(s) == 1 and next(iter(s)) in KIND1, lambda s: s == {"ring"}, lambda s: {"row0", "row3"} <= s <= ROWSIG]
nbr = lambda bs: bs | {STACK[i + d] for i, b in enumerate(STACK) if b in bs for d in (-1, 1) if 0 <= i + d < len(STACK)}


def find_loops(Qs, cells_list):
    """per closed chord: enclosed cells, (outer, inner) pairs, harmonic weights of the enclosed interior nodes."""
    globals()["ADJ"] = adjacency(Qs); out = []
    for cells in cells_list:
        cs = sorted({k for k, _ in cells}); S = sorted(enclosed(Qs, cs, CAP=400)); fin = {v for k in S for v in Qs[k]}
        pairs = set()
        for k, p in cells:
            q = Qs[k]
            for a in (p, p + 2):
                u, w = q[a], q[(a + 1) % 4]
                assert (u in fin) != (w in fin), (k, p)
                pairs.add((w, u) if u in fin else (u, w))
        pairs = sorted(pairs); assert S and len({i for _, i in pairs}) == len(pairs)
        bi = {i: n for n, (_, i) in enumerate(pairs)}; inn = sorted(fin - set(bi)); ii = {v: n for n, v in enumerate(inn)}
        A = np.zeros((len(inn), len(inn))); B = np.zeros((len(inn), len(pairs)))
        for k in S:
            q = Qs[k]
            for a in range(4):
                u = q[a]
                if u not in ii: continue
                for w in (q[(a + 1) % 4], q[a - 1]):
                    A[ii[u], ii[u]] += 1
                    if w in ii: A[ii[u], ii[w]] -= 1
                    else: B[ii[u], bi[w]] += 1
        out.append(dict(cells=cells, S=S, pairs=pairs, inner=inn, W=np.linalg.solve(A, B) if inn else np.zeros((0, len(pairs)))))
    return out


def polar_fill(xy, i, o, inner):
    """apex disc: the enclosed nodes scale about the disc centre, from the inner loop i (along each ray) to the outer
    loop o's inscribed radius, so the O-grid keeps its shape; the layer next to the loop takes the circle -> square."""
    c = xy[i].mean(0); ai = np.arctan2(*(xy[i] - c).T[::-1]); srt = np.argsort(ai); ai = ai[srt]; Pi = xy[i][srt] - c
    rho_o = np.hypot(*(xy[o] - c).T).min()

    def ray(P, A, a):
        j = (np.searchsorted(A, a) - 1) % len(A); p, q = P[j], P[(j + 1) % len(A)]
        dn = np.array([np.cos(a), np.sin(a)]); return np.linalg.solve(np.array([dn, p - q]).T, p)[0]
    out = []
    for v in inner:
        d = xy[v] - c; r = np.hypot(*d)
        out.append(xy[v] if r < 1e-9 else c + d * rho_o / ray(Pi, ai, np.arctan2(d[1], d[0])))
    return np.array(out)


def unpillowed_xy(xy, Qs, Ls, hold, line_y=None):
    """positions on section Qs with the loops Ls (section-local cells / S) unpillowed; hold: nodes never moved;
    line_y {node: y}: template rows that stay on their straight line y (the F2 tab rows of tabf2), sliding along it."""
    line_y = line_y or {}
    xy = xy.copy(); vq_ = collections.defaultdict(list); nfix = 0; rp = np.arange(NV)
    for k, q in enumerate(Qs):
        for v in q: vq_[v].append(k)
    for L in Ls:
        o, i = np.array(L["pairs"]).T; d = xy[o] - xy[i]
        if len(L["inner"]) and L["part"][0] in ("disk", "ring"): xy[L["inner"]] = polar_fill(xy, i, o, L["inner"])
        elif len(L["inner"]): xy[L["inner"]] += L["W"] @ d
        xy[i] = xy[o]; rp[i] = o
    for v, y in line_y.items(): xy[v, 1] = y
    patch = set()                                     # every poor enclosure + the cells around its outer nodes, one smoother run
    for L in Ls:
        if csj(xy, rp[Qs[L["S"]]]).min() >= 0.15: continue
        lc = {k for k, _ in L["cells"]}; nfix += 1
        patch |= set(L["S"]) | {k for o, _ in L["pairs"] for k in vq_[o] if k not in lc}
    if patch:
        patch = sorted(patch); Qp = rp[Qs[patch]]; used = np.unique(Qp); loc = -np.ones(NV, int); loc[used] = np.arange(len(used))
        em_ = collections.Counter(frozenset(e) for q in Qp for e in zip(q, np.roll(q, -1)))
        fz = {loc[v] for e, c in em_.items() if c == 1 for v in e} | {loc[v] for v in used if v in hold or RIMV[v]}   # the rim has no pillows: its nodes never move
        fz = sorted(fz)
        qm = QuadMesh.from_corners(np.c_[xy[used], np.zeros(len(used))], loc[Qp])
        cons = [qcn.Frozen(np.array(fz))]; rows = collections.defaultdict(list); fzs = set(fz)
        for v in used:
            if v in line_y and loc[v] not in fzs: rows[round(line_y[v], 6)].append(loc[v])
        for y, ids in rows.items():
            cons.append(qcn.OnCurve(np.array(ids, dtype=np.int64), qcn.line(np.array([0.0, y, 0.0]), np.array([1.0, 0.0, 0.0])), slide=True))
        res = qcn.resolve(qm, cons, boundary="frozen")
        out, _ = qsm.run_schedule(qm, res, qsm.untangle_schedule() + qsm.user_schedule(outer=8), normals=np.tile([0.0, 0.0, 1.0], (len(Qp), 1)))
        x1 = np.asarray(out.points)[:, :2]
        ib = np.array([loc[v] for v in used if RIMB[v] and loc[v] not in fzs], dtype=np.int64)
        if len(ib):                                   # tiling | rim interface nodes: at most IF_DMAX from where they were, then the rest re-smoothed
            dv = x1[ib] - xy[used][ib]; ln = np.hypot(*dv.T); sc = np.minimum(1.0, IF_DMAX / np.maximum(ln, 1e-30))
            x1[ib] = xy[used][ib] + dv * sc[:, None]
            if (ln > IF_DMAX).any():
                qm2 = QuadMesh.from_corners(np.c_[x1, np.zeros(len(used))], loc[Qp]); fz2 = np.array(sorted(set(fz) | set(ib.tolist())), dtype=np.int64)
                cons2 = [qcn.Frozen(fz2)] + cons[1:]
                res2 = qcn.resolve(qm2, cons2, boundary="frozen")
                out2, _ = qsm.run_schedule(qm2, res2, qsm.untangle_schedule() + qsm.user_schedule(outer=8), normals=np.tile([0.0, 0.0, 1.0], (len(Qp), 1)))
                x1 = np.asarray(out2.points)[:, :2]
        xy[used] = x1
    for L in Ls: xy[[i for _, i in L["pairs"]]] = xy[[o for o, _ in L["pairs"]]]
    return xy, nfix


def wall_pairs(L, Qs, ks):
    """(loop cell, its neighbour across a non-crossed edge) as full-section quads (ks: section quad -> full-section quad)."""
    em_ = EM[0]; pr = []
    for k, p in L["cells"]:
        q = Qs[k]
        for a in (p + 1, p + 3):
            e = frozenset((q[a % 4], q[(a + 1) % 4])); nb = [x for x in em_[e] if x != k]
            if nb: pr.append((ks[k], ks[nb[0]]))
    return np.array(pr)


def wall_bands(pr):
    """bands where a wall runs along the loop, on either side: a loop cell across a non-crossed edge from a cell of the
    other material (collapsing the loop would take the wall off its line)."""
    return {b for b in STACK if ((REG[b][pr[:, 0]] >= 0) & (REG[b][pr[:, 1]] >= 0) & (REG[b][pr[:, 0]] != REG[b][pr[:, 1]])).any()}


import os
_s = open("fullmat2.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(_s[:_s.index('s2 = open("bandcheck.py")')])
src = open("cupstages.py").read(); exec(src[src.index("def nm(l):"):src.index("def push(")])   # fullmat reuses the name nm
SUB = os.environ.get("SUB")                         # "i,j": only the 7x7 stringer block from cell (i, j) (regular tiles)
TAG = "_sub" if SUB else "3"
if SUB:
    i0, j0 = map(int, SUB.split(",")); inb = lambda c: i0 <= c[0] < i0 + 7 and j0 <= c[1] < j0 + 7
    def in_block_q(l):
        f = qface(l)
        if f is None or f not in FL: return False
        d = FL[f]
        if "cell" in d: return inb(d["cell"])
        if "jx" in d: return all(inb((d["jx"] + a, d["jy"] + b)) for a in (0, 1) for b in (0, 1))
        return inb(d["lo"]) and inb(d["hi"])
    SUBQ = np.array([k for k, l in enumerate(LAB) if own[k] == 0 and in_block_q(l)])
else: SUBQ = np.arange(len(Q))
print("section: %d quads" % len(SUBQ), flush=True)
if SUB: np.save("/tmp/claude-1000/s/699646619119/scratchpad/subq.npy", SUBQ)
if os.path.exists("bandgeo%s.pkl" % TAG) and os.path.getmtime("bandgeo%s.pkl" % TAG) > os.path.getmtime("fullsec2.pkl") and not SUB:
    G = pickle.load(open("bandgeo%s.pkl" % TAG, "rb")); loops, XS, NST = G["loops"], G["XS"], G["NST"]; GEO = False
else: GEO = True
EM = [None]
# ---- the stages
loops = [] if GEO else loops; Qs, ks, R = Q[SUBQ].copy(), SUBQ.copy(), np.arange(NV); stage = 0; SECT = {0: (Qs, ks, R)}
for si, sel in enumerate(STAGE_SEL if GEO else []):
    LABs = [LAB[k] for k in ks]
    cand = find_loops(Qs, [cells for closed, cells in chords(Qs) if closed and sel({nm(LABs[k]) for k, _ in cells})
                           and not (si == 0 and LABs[cells[0][0]][0] == "junc" and isinstance(LABs[cells[0][0]][1], tuple))
                           and not (si == 2 and any(LABs[k][0] == "junc" and isinstance(LABs[k][1], tuple) for k, _ in cells))])   # rows through a rim terminal junction stay pillowed everywhere: not loops
    while cand:                                       # passes: loops may share only nodes that are outer in all of them
        role = collections.defaultdict(set)
        for n_, L in enumerate(cand):
            for v in {v for k in [k for k, _ in L["cells"]] + L["S"] for v in Qs[k]}: role[v].add(n_)
        outer = [{o for o, _ in L["pairs"]} for L in cand]
        take, used = [], set()
        for n_, L in enumerate(cand):
            vs = {v for k in [k for k, _ in L["cells"]] + L["S"] for v in Qs[k]}
            if any(v in used and (v not in outer[n_] or any(v not in outer[m] for m in role[v] if m in take)) for v in vs): continue
            take.append(n_); used |= vs
        stage += 1; pick = [cand[n_] for n_ in take]; cand = [L for n_, L in enumerate(cand) if n_ not in take]
        EM[0] = collections.defaultdict(list)
        for k, q in enumerate(Qs):
            for a in range(4): EM[0][frozenset((q[a], q[(a + 1) % 4]))].append(k)
        hold = {v for v, ms in collections.Counter(o for n_ in take for o in outer[n_]).items() if ms > 1}
        for L in pick:
            l0 = LABs[L["cells"][0][0]]; s_ = {nm(LABs[k]) for k, _ in L["cells"]}
            if si == 2: l0 = [LABs[k] for k, _ in L["cells"] if LABs[k][0] == "vstrip"][0]
            kind = KIND1[next(iter(s_))] if si == 0 else ("ring" if si == 1 else "row")
            L.update(kind=kind, stage=stage, R=R.copy(), Sloc=L["S"], cloc=L["cells"],
                     wpr=wall_pairs(L, Qs, ks), part=l0, out=sorted({o for o, _ in L["pairs"]}),
                     cells=[(int(ks[k]), p) for k, p in L["cells"]], S=[int(ks[k]) for k in L["S"]], hold=hold)
            L["nodes"] = set(np.unique(R[Q[[k for k, _ in L["cells"]] + L["S"]]]).tolist())
        loops += pick
        dead = {k for L in pick for k, _ in L["cloc"]}; rp = np.arange(NV)
        for L in pick:
            for o, i in L["pairs"]: rp[i] = o
        kp = np.array([k for k in range(len(Qs)) if k not in dead]); Qs = rp[Qs[kp]]; ks = ks[kp]; R = rp[R]
        SECT[stage] = (Qs, ks, R)
        print("stage %d (%s): %d loops %s -> %d quads" % (stage, ["pillows", "stringer rings", "wall rows"][si], len(pick),
              dict(collections.Counter(L["kind"] for L in pick)), len(Qs)), flush=True)
NST = stage if GEO else NST
# ---- positions per stage and level
_tab = pickle.load(open("tabf2.pkl", "rb")); _rimn = F["rim_nodes"]
TABV = [_rimn[v] for v in np.flatnonzero(np.asarray(_tab["moved"])) if v in _rimn]   # tabf2 rows (sectpin puts them on at levels 6, 7)
TABY = {lv: {v: float(XL[lv][v, 1]) for v in TABV} for lv in (4, 5, 6, 7, 8, 9)}
XS = {0: {lv: XL[lv].copy() for lv in XL}} if GEO else XS
for st in range(1, NST + 1 if GEO else 1):
    Qp_ = SECT[st - 1][0]; Ls = [L for L in loops if L["stage"] == st]; XS[st] = {}; msg = []
    for lv in sorted(XL):
        XS[st][lv], nf = unpillowed_xy(XS[st - 1][lv], Qp_, [dict(L, cells=L["cloc"], S=L["Sloc"]) for L in Ls], Ls[0]["hold"], TABY.get(lv))
        sj = csj(XS[st][lv], SECT[st][0]); msg.append("%d:%d/%.2f%s" % (lv, (sj <= 0).sum(), sj.min(), "(%d sm)" % nf if nf else ""))
    print("stage %d positions, level:inverted/min sj  %s" % (st, "  ".join(msg)), flush=True)
if GEO:
    for L in loops: del L["Sloc"], L["cloc"], L["hold"]
    pickle.dump(dict(loops=loops, XS=XS, NST=NST), open("bandgeo%s.pkl" % TAG, "wb"))
# ---- labels: the bands each loop is pillowed in, by its part


def strip_bands(f):
    """wall rows of a regular strip: pillowed where the strip is fluid between solid stringer rings."""
    d = FL[f]; ax, j = d["ax"], d["j"]; b = set()
    if ax == "x" and j in SLOT_X: b |= {"B"}
    if ax == "y" and j in SLOT_Y: b |= {"C", "D", "E"}
    if groove_full(d): b |= PILLOW["chan"]
    if groove_full(d) and (d["lo"] in TALL or d["hi"] in TALL): b |= {"U1a", "U1b"}
    if plate(jv(j)): b |= PLATE[ax]
    return b
def ring_bands(f):
    """a stringer ring: the pin bands, + the bands where a slot or a plate runs along one of the cell's four sides."""
    cx, cy = FL[f]["cell"]; b = set(PILLOW["pin"])
    if {cx - 1, cx} & SLOT_X: b |= {"B"}
    if {cy - 1, cy} & SLOT_Y: b |= {"C", "D", "E"}
    if any(plate(jv(j)) for j in (cx - 1, cx)): b |= PLATE["x"]
    if any(plate(jv(j)) for j in (cy - 1, cy)): b |= PLATE["y"]
    return b


TABLE = {"chan": lambda f: PILLOW["chan"], "pin": lambda f: PILLOW["pin"], "ring": ring_bands,
         "junc": lambda f: ({"B"} if FL[f]["jx"] in SLOT_X else set()) | ({"C", "D", "E"} if FL[f]["jy"] in SLOT_Y else set())
                           | (PLATE["x"] if plate(jv(FL[f]["jx"])) else set()) | (PLATE["y"] if plate(jv(FL[f]["jy"])) else set()),
         "row": strip_bands}
for L in loops:
    L["walls"] = wall_bands(L["wpr"])
    p = L["part"]; f = p[2] if p[0] in ("cpil", "vstrip") else p[1]
    L["face"] = f; L["rim"] = f not in FL
    L["bands"] = set(L["walls"]) if L["rim"] else set(TABLE[L["kind"]](f))
    if L["kind"] == "row" and any(LAB[k][0] == "junc" and isinstance(LAB[k][1], tuple) for k, _ in L["cells"]):
        L["bands"] = set(STACK); L["through_T"] = True            # through a rim terminal junction (which keeps its pillow)
# a loop whose inside (not just its outer nodes) holds an earlier-stage loop is pillowed wherever that one is and one
# band beyond: it is never collapsed over a pillowed loop, and the two cups never share a layer
inside = [set(np.unique(L["R"][Q[[k for k, _ in L["cells"]] + L["S"]]]).tolist()) - set(L["out"]) for L in loops]
nodes_of = [set(np.unique(L["R"][Q[[k for k, _ in L["cells"]] + L["S"]]]).tolist()) for L in loops]
own_ = collections.defaultdict(list)
for n_, L in enumerate(loops):
    for v in nodes_of[n_]: own_[v].append(n_)
raw = [set(L["bands"]) for L in loops]


def close_inside():
    for n_ in sorted(range(len(loops)), key=lambda n_: loops[n_]["stage"]):
        L = loops[n_]
        for m in {m for v in inside[n_] for m in own_[v]}:
            if loops[m]["stage"] < L["stage"]: L["bands"] |= nbr(loops[m]["bands"])


BLV = {"KN": (13, 12), "J": (12, 11), "I": (11, 10), "H": (10, 9), "F0": (9, 8), "F1": (8, 7), "F2": (7, 6), "F3": (6, 5), "E": (5, 4),
       "D": (4, 3), "C": (3, 2), "B": (2, 1), "A": (1, 0), "core_lo": (0, 0), "core": (0, 0), "hi": (0, 14), "U1a": (14, 14),
       "U1b": (14, 14), "U2": (14, 14)}
_RSt = {L["stage"]: L["R"] for L in loops}
_LN = [np.unique(_RSt[L["stage"]][Q[[k for k, _ in L["cells"]] + L["S"]]]) for L in loops]
_ord = sorted(range(len(loops)), key=lambda l: loops[l]["stage"])


def wall_moves(b):
    """loops collapsed in b whose collapse moves a node of one of b's walls (the wall leaves its line)."""
    la, lb = BLV[b]; xy0 = 0.5 * (XL[la] + XL[lb]); xy = xy0.copy(); rep = np.arange(NV); alive = np.ones(len(Q), bool); col = []
    for l in _ord:
        L = loops[l]
        if b in L["bands"]: continue
        st = L["stage"]; xy[_LN[l]] = 0.5 * (XS[st][la] + XS[st][lb])[_LN[l]]; o, i = np.array(L["pairs"]).T; rep[i] = o
        alive[[k for k, _ in L["cells"]]] = False; col.append(l)
    for _ in range(8): rep = rep[rep]
    r = REG[b]; ka = np.flatnonzero(alive); Qb = rep[Q[ka]]                 # a not-meshed hole's outline (tube disk, -1) is a wall too
    E = np.sort(np.concatenate([Qb[:, [a, (a + 1) % 4]] for a in range(4)]), 1); K = np.tile(ka, 4)
    o = np.lexsort(E.T[::-1]); E, K = E[o], K[o]; i = np.flatnonzero((E[1:] == E[:-1]).all(1))
    w = i[r[K[i]] != r[K[i + 1]]]; wn = np.unique(E[w])
    mv = set(wn[np.hypot(*(xy[wn] - xy0[wn]).T) > 0.05].tolist())
    return [l for l in col if mv & set(_LN[l].tolist())], len(mv)


close_inside()
for it in range(6):
    hit = {}
    for b in STACK:
        ls, nm_ = wall_moves(b)
        if ls: hit[b] = (ls, nm_)
    print("wall check pass %d: %s" % (it, " ".join("%s:%d loops/%d nodes" % (b, len(v[0]), v[1]) for b, v in hit.items()) or "no wall moved by a collapse"), flush=True)
    if not hit: break
    for b, (ls, _) in hit.items():
        for l in ls: loops[l]["bands"].add(b); raw[l].add(b)
    close_inside()
nslope = 0
for L in loops:                                       # hi | U1a is the sloped stringer-top surface (pyramids, shoulders): a cup there
    if L["kind"] != "chan" and "hi" in L["bands"] and "U1a" not in L["bands"]: L["bands"].add("U1a"); nslope += 1   # folds -- carry it
                                                     # to the flat Z_POST plane (channel pillows end at their own groove tops)
close_inside()
print("loops carried off the sloped hi|U1a surface: %d" % nslope, flush=True)
THIN = {"E", "F3", "F1", "F0", "I", "J"}               # bands under 6 mm: a cup never sits in one
RUNS = []
for i, b in enumerate(STACK):
    if b in THIN and (i == 0 or STACK[i - 1] not in THIN): RUNS.append([b])
    elif b in THIN: RUNS[-1].append(b)
def thin_runs():
    """a loop pillowed next to a run of thin bands is pillowed through the whole run (its cup lands in a thick band)."""
    n = 0
    for L in loops:
        for run in RUNS:
            i0, i1 = STACK.index(run[0]), STACK.index(run[-1])
            nb_ = {STACK[i] for i in (i0 - 1, i1 + 1) if 0 <= i < len(STACK)}
            if nb_ & L["bands"] and not set(run) <= L["bands"]: L["bands"] |= set(run); n += 1
    return n
for it in range(10):
    n_ = thin_runs(); close_inside()
    print("thin-band runs pass %d: %d loops extended" % (it, n_), flush=True)
    if not n_: break
BT = pickle.load(open("band_thick.pkl", "rb")) if os.path.exists("band_thick.pkl") else {}   # stack band thickness per quad (r3 stack_raw)
def local_thin():
    """a cup never sits in a band under 6 mm at the loop's own cells (the dome thins U1a/U1b locally): pillowed through it."""
    n = 0
    for L in loops:
        ks = np.array([k for k, _ in L["cells"]])
        for i, b in enumerate(STACK):
            if b in L["bands"] or b not in BT: continue
            nb_ = {STACK[j] for j in (i - 1, i + 1) if 0 <= j < len(STACK)}
            if nb_ & L["bands"] and BT[b][ks].min() < 6.0: L["bands"].add(b); n += 1
    return n
for it in range(10):
    n_ = local_thin(); close_inside()
    print("local thin-band pass %d: %d loop bands added" % (it, n_), flush=True)
    if not n_: break
from pinch3d import pinches
_NOBL = np.asarray(pickle.load(open("rimnobl.pkl", "rb"))["NOBL"], bool)
for it in range(10):                  # a cup never sits where its wedge pinches two cells along an edge: pillowed through that band
    out_, _, _ = pinches(Q, REG, loops, _NOBL); add_ = {c for o in out_ for c in o["cups"]}
    print("cup pinch pass %d: %d pinch edges in the stack (%d with no cup), %d loop bands added" % (it, len(out_), sum(not o["cups"] for o in out_), len(add_)), flush=True)
    if not add_: break
    for l_, b_ in add_: loops[l_]["bands"].add(b_)
    close_inside()
if out_: raise SystemExit("bandcup: %d pinch edges no cup move removes -- a material-stage defect" % len(out_))
ab = lambda bs: " ".join(b for b in STACK if b in bs) or "-"
for kd in ("chan", "pin", "junc", "ring", "row"):
    for rim in (False, True):
        sub = [(r, L) for r, L in zip(raw, loops) if L["kind"] == kd and L["rim"] == rim]
        if not sub: continue
        print("%-4s %-7s %4d | label: %s | + closure: %s" % (kd, "rim" if rim else "regular", len(sub),
              "; ".join("[%s] x%d" % (ab(k), v) for k, v in collections.Counter(frozenset(r) for r, _ in sub).most_common(3)),
              "; ".join("[%s] x%d" % (ab(k), v) for k, v in collections.Counter(frozenset(L["bands"]) for _, L in sub).most_common(3))))
RS = {}
for L in loops:
    L["bands"] = set(L["bands"]); RS.setdefault(L["stage"], L["R"])
for L in loops: L.pop("R", None)
pickle.dump(dict(loops=loops, LEVEL=LEVEL, STACK=STACK, PILLOW=PILLOW, XS=XS, NST=NST, RS=RS), open("bandcup%s.pkl" % TAG, "wb"))
for lv in sorted(LEVEL):
    pass
LABELS = None

# ---- per level: what the section is at that level
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
COLS = {"chan": "#984ea3", "pin": "#fdae6b", "junc": "#4daf4a", "ring": "#377eb8", "row": "#e41a1c"}


def level_section(lv):
    on = [L for L in loops if not set(LEVEL[lv]) & L["bands"]]; xy = XL[lv].copy(); rp = np.arange(NV); dead = set()
    for st in range(1, NST + 1):
        for L in on:
            if L["stage"] != st: continue
            dead |= {k for k, _ in L["cells"]}; nd = np.unique(RS[L["stage"]][Q[[k for k, _ in L["cells"]] + L["S"]]]); xy[nd] = XS[st][lv][nd]
            for o, i in L["pairs"]: rp[i] = o
    for _ in range(6): rp = rp[rp]
    kk = np.array([k for k in SUBQ if k not in dead]); return kk, rp[Q[kk]], xy
cpt = XL[0][Q[SUBQ]].reshape(-1, 2).mean(0) if SUB else np.array([-228.6, -101.6]); HW = 190 if SUB else 60
fig, axs = plt.subplots(3, 5, figsize=(30, 18)); kof = {k: L["kind"] for L in loops for k, _ in L["cells"]}
for ax, lv in zip(axs.ravel(), sorted(LEVEL)):
    kk, QQ, xy = level_section(lv); sj = csj(xy, QQ)
    ax.add_collection(PolyCollection(xy[QQ], facecolors=["k" if s <= 0 else COLS.get(kof.get(k), "0.9") for s, k in zip(sj, kk)], edgecolors="k", linewidths=0.35))
    ax.set_xlim(cpt[0] - HW, cpt[0] + HW); ax.set_ylim(cpt[1] - HW, cpt[1] + HW); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("level %d (%s): %d quads, inverted %d (min sj %.3f)" % (lv, "|".join(LEVEL[lv]), len(QQ), (sj <= 0).sum(), sj.min()), fontsize=12)
fig.suptitle("pillowed loops: purple channel, orange pin, green junction, blue stringer ring, red wall rows (black: inverted)", fontsize=16)
fig.savefig("bandcup%s.png" % TAG, dpi=50, bbox_inches="tight")
