"""Rim topology with two morphing rim curves (r1, r2) + the can, one morphing cell circle per rim site (two only
where both a pin and a post are real at one level), walls straight to the rim curve they need.
Levels 0..13 = sec2d levels, 14 = hi (stringer tops), 15 = REF (the reference geometry that fixes the topology).
  python topo6.py   -> per-level conflict check against REF, census, topo3.pkl"""
import sys, pickle, collections, itertools
import numpy as np
exec(open("arr.py").read().split('if __name__ == "__main__":')[0])
REAL = pickle.load(open("real.pkl", "rb"))
LN = [n for n, _ in LEVELS[:14]] + ["hi", "REF"]
NLV = 16
BANDS_AT = {0: ["core", "A"], 1: ["A", "B"], 2: ["B", "C"], 3: ["C", "D"], 4: ["D", "E"], 5: ["E", "F3"], 6: ["F3", "F2"],
            7: ["F2", "F1"], 8: ["F1", "F0"], 9: ["F0", "H"], 10: ["H", "I"], 11: ["I", "J"], 12: ["J"], 13: [], 14: ["hi", "U"], 15: []}
R1 = [692.15, 692.15] + [685.8] * 5 + [692.15] * 7 + [676.275, None]   # 685.8 real at C..E; kept through level 6 (F3 has no use for either) so the change sits in the thick F2 band
R2 = [701.675, 701.675, 701.675] + [692.15] * 4 + [698.5] * 7 + [701.675, None]   # 692.15 through level 6, change in F2
WX = list(range(14)) + [0, None]; WY = list(range(14)) + [0, None]
RIMR = {"r1": R1, "r2": R2, "RC": [RC] * NLV}
CC = {}                                         # cell-circle curve -> radius per level


def set_ref(wx, wy, rl, cl):
    WX[15], WY[15] = wx, wy; R1[15], R2[15] = R1[rl], R2[rl]
    for k in CC: CC[k][15] = CC[k][cl]


# ---- cell circles
for c in []:                                     # rim circles removed: each takes its surroundings' material
    radii = [sorted({round(it[2], 2) for b in BANDS_AT[li] for it in REAL.get(b, {}).get(("post", c), [])}) for li in range(15)]
    if any(len(r) > 1 for r in radii):
        CC[("pin", c)] = [19.05] * NLV; CC[("post", c)] = [12.7] * NLV
    else:
        known = [(li, r[0]) for li, r in enumerate(radii) if r]
        CC[("cc", c)] = [min(known, key=lambda t: abs(t[0] - li))[1] if known else 12.7 for li in range(15)] + [None]


def real_at(k, p, li):
    if li >= 15: return False
    for b in BANDS_AT[li]:
        R_ = REAL.get(b, {})
        if k[0] in "xy":
            if b in ("core", "hi", "U") and np.hypot(*p) > R_IN: continue          # rim channels are solid
            iv = R_.get(k, []); s = p[1] if k[0] == "x" else p[0]
            if any(lo - 0.05 <= s <= hi + 0.05 for lo, hi in iv): return True
            continue
        if k[0] == "O": rad, cen, key = RIMR[k[1]][li], np.zeros(2), ("O", RIMR[k[1]][li])
        else: rad, cen, key = CC[k][li], np.array(k[1], float) * P, ("post", k[1])
        iv = [it for it in R_.get(key, []) if k[0] == "O" or abs(it[2] - rad) < 0.05]
        th = np.arctan2(*(p - cen)[::-1]); d = 0.05 / rad
        for it in iv:
            for sh in (-2 * np.pi, 0, 2 * np.pi):
                if it[0] - d <= th + sh <= it[1] + d: return True
    return False


# ---- walls: keep out to max(regular tiles, furthest real point); end on the smallest rim curve that covers it everywhere
def wall_pos(k, li): return (VL if k[0] == "x" else HL)[k[1]][WX[li] if k[0] == "x" else WY[li]][k[2]]


ENDS = {}
for i in JR:
    for sd in (0, 1):
        for ax in "xy":
            k = (ax, i, sd)
            need = {}                                 # level -> (most negative, most positive) along-coordinate that must exist
            for li in range(15):
                c = wall_pos(k, li); tile = np.sqrt(max(R_IN ** 2 - c ** 2, 0.0)) if abs(c) < R_IN else None
                lo_, hi_ = (-tile, tile) if tile is not None else (None, None)
                for b in BANDS_AT[li]:
                    if b in ("core", "hi", "U"): continue
                    for a_, b_ in REAL.get(b, {}).get(k, []):
                        lo_ = a_ if lo_ is None else min(lo_, a_); hi_ = b_ if hi_ is None else max(hi_, b_)
                need[li] = (c, lo_, hi_)
            if all(v[1] is None for v in need.values()): continue
            def target(sign):
                for nm in ("r1", "r2", "RC"):
                    ok = True
                    for li, (c, lo_, hi_) in need.items():
                        e = hi_ if sign > 0 else lo_
                        if e is None: continue
                        if np.hypot(c, e) > RIMR[nm][li] + 0.05 or abs(c) >= RIMR[nm][li]: ok = False; break
                    if ok: return nm
                return None
            ENDS[k] = (target(-1), target(1))
LOFTW = {k for k, e in ENDS.items() if e != ("r1", "r1")}          # real past r1 somewhere: carried by the loft as a wall-direction line
for k in ENDS: ENDS[k] = ("r1", "r1")                              # every wall ends on r1; r1 -> r2 -> can is a loft
CURVES = {}
for k, (tl, th) in ENDS.items():
    def f(li, k=k, tl=tl, th=th):
        c = wall_pos(k, li); lo = -np.sqrt(RIMR[tl][li] ** 2 - c ** 2); hi = np.sqrt(RIMR[th][li] ** 2 - c ** 2)
        return ("seg", np.array([c, lo]), np.array([c, hi])) if k[0] == "x" else ("seg", np.array([lo, c]), np.array([hi, c]))
    CURVES[k] = f
for nm in ["r1"]:
    CURVES[("O", nm)] = (lambda nm: lambda li: ("arc", np.zeros(2), RIMR[nm][li], 0.0, 2 * np.pi))(nm)
for k in CC:
    CURVES[k] = (lambda k: lambda li: ("arc", np.array(k[1], float) * P, CC[k][li], 0.0, 2 * np.pi))(k)
resolve = lambda g, k=None: g
for i in list(VL):                               # index 15 of the wall tables is the reference level
    VL[i] = list(VL[i][:15]) + [None]; HL[i] = list(HL[i][:15]) + [None]


def build_ref(wx, wy, rl, cl):
    set_ref(wx, wy, rl, cl)
    for i in VL: VL[i][15] = VL[i][wx]; HL[i][15] = HL[i][wy]
    return build(15)


def uniq(seq):
    out = []
    for v in seq:
        if v not in out: out.append(v)
    return out


def orders(li):
    G, VP, VK, E, faces, loops = build(li) if li < 15 else build(15)
    on = collections.defaultdict(list)
    for (k, t0, t1, v0, v1) in E: on[k] += [(t0, v0), (t1, v1)]
    vkey = {v: frozenset(VK[v]) for v in VP}
    od = {k: uniq([vkey[v] for t, v in sorted(set(lst))]) for k, lst in on.items()}
    cof = {vkey[v]: {c for tag in VK[v] for c in tag[:2]} for v in VP}
    real = {vkey[v]: sum(real_at(c, VP[v], li) for c in cof[vkey[v]]) >= 2 for v in VP}
    return dict(order=od, real=real, pt={vkey[v]: VP[v] for v in VP}, loops=loops)


def closed(k): return k[0] in ("O", "pin", "post", "cc")


def same_order(a, b, cyc):
    if len(a) < 3 and not (not cyc and len(a) == 2): return True
    if not cyc: return a == b or a == b[::-1]
    i = b.index(a[0]); r = b[i:] + b[:i]
    return r == a or [b[i]] + b[:i][::-1] + b[i + 1:][::-1] == a


def broken_vs(L, bo):
    out = []
    for l in L:
        for k, seq in L[l]["order"].items():
            rs = uniq([v for v in seq if L[l]["real"].get(v)])
            bs = uniq([v for v in bo.get(k, []) if v in set(rs)])
            if len(bs) != len(rs): out.append((l, k, "missing", [v for v in rs if v not in bs][:2]))
            elif not same_order(rs, bs, closed(k)): out.append((l, k, "order", None))
    return out


if __name__ == "__main__":
    print("walls kept %d; ends %s; cell circles: %d single, %d pin+post sites" % (
        len(ENDS), dict(collections.Counter(ENDS.values())), sum(1 for k in CC if k[0] == "cc"), sum(1 for k in CC if k[0] == "pin")), flush=True)
    L = {li: orders(li) for li in range(15)}
    for li in L: print("level %-4s real vertices %d of %d" % (LN[li], sum(L[li]["real"].values()), len(L[li]["real"])), flush=True)
    best = None
    for wx, wy, rl, cl in itertools.product([0, 2, 4, 9], [0, 2, 4, 9], [2, 4, 9, 0, 14], [0, 2, 9]):
        R = orders_ref = None
        set_ref(wx, wy, rl, cl)
        for i in VL: VL[i][15] = VL[i][wx]; HL[i][15] = HL[i][wy]
        try: R = orders(15)
        except RuntimeError as e: continue
        b = broken_vs(L, R["order"])
        if best is None or len(b) < len(best[0]): best = (b, (wx, wy, rl, cl))
        if not b: break
    b, ref = best
    print("best reference: walls x from %s, y from %s, rims from %s, cell circles from %s: %d broken" % (LN[ref[0]], LN[ref[1]], LN[ref[2]], LN[ref[3]], len(b)))
    for x in b[:8]: print("   ", LN[x[0]], x[1], x[2], x[3])
    G, VP, VK, E, faces, loops = build_ref(*ref)
    polys = [face_poly(G, E, c) for c in faces]; ar_ = np.array([area(p) for p in polys])
    inner = [f for f in range(len(faces)) if ar_[f] > 0]
    rim = [f for f in inner if any(E[h[0]][0][0] not in "xy" for h in faces[f]) or np.hypot(*polys[f].T).max() > R_IN]
    cn = {f: corners(G, E, VP, faces[f]) for f in rim}
    ang = sorted(a for c in cn.values() for _, a in c)
    per = {f: np.sum(np.hypot(*np.diff(np.vstack([polys[f], polys[f][:1]]), axis=0).T)) for f in rim}
    wid = {f: 2 * ar_[f] / per[f] for f in rim}
    print("REF: faces %d, rim pieces %d, isolated loops %d; corners %s" % (len(inner), len(rim), len(loops), dict(sorted(collections.Counter(len(c) for c in cn.values()).items()))))
    print("corner angles: min %.1f, <20: %d, <30: %d" % (ang[0], sum(a < 20 for a in ang), sum(a < 30 for a in ang)))
    print("thinnest:", ["%.3f@(%.0f,%.0f)" % (wid[f], *polys[f].mean(0)) for f in sorted(rim, key=wid.get)[:8]])
    pickle.dump(dict(ref=ref, loftw=LOFTW, VP=VP, VK=VK, E=E, faces=faces, loops=loops, rim=rim, corners=cn, polys=polys, inner=inner), open("topo6.pkl", "wb"))
