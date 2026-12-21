"""Exact planar arrangement of the rim features, every level: wall lines (strip edges, straight to the can),
origin circles, rim post circles, rim channel ends.  Faces = regular tiles + rim pieces.
  python arr.py  -> arr.pkl (per level: vertices, edges, faces) + census"""
import sys, os, pickle, collections, time
import numpy as np
V2 = "."
sys.path.insert(0, "../../..")
_cwd = os.getcwd(); os.chdir(V2)
exec(open(V2 + "/sec2d.py").read().split("if __name__")[0])
os.chdir(_cwd)
SITES = set(map(tuple, rules.sites()))
CIRC = [676.275, 685.8, 692.15, 701.675]
R_IN = 674.0                                   # tiles wholly inside this stay regular tiles (no rim circle reaches in)
NL = len(LEVELS)

# ------------------------------------------------------------------ curves -------------------------------
# each curve: id -> function(li) -> ("seg", p0, p1) | ("arc", c, R, a0, a1)  (a0 < a1, ccw; full circle a1 = a0 + 2pi)
CURVES = {}
JR = range(-14, 14)
for i in JR:
    for sd in (0, 1):
        CURVES[("x", i, sd)] = (lambda i, sd: lambda li: ("line", 0, VL[i][li][sd]))(i, sd)
        CURVES[("y", i, sd)] = (lambda i, sd: lambda li: ("line", 1, HL[i][li][sd]))(i, sd)
for R in CIRC + [RC]:
    CURVES[("O", R)] = (lambda R: lambda li: ("arc", np.zeros(2), R, 0.0, 2 * np.pi))(R)
cell_far = lambda c: np.hypot(abs(c[0]) * P + 0.5 * P, abs(c[1]) * P + 0.5 * P)
RIMCELL = {(i, j) for i in range(-15, 16) for j in range(-15, 16) if cell_far((i, j)) > R_IN and np.hypot(i, j) * P - 0.75 * P < RC}
for c in sorted(SITES & RIMCELL):                # pin (band A) and post (B..H) are two curves, both at every level
    CURVES[("pin", c)] = (lambda c: lambda li: ("arc", np.array(c, float) * P, 19.05, 0.0, 2 * np.pi))(c)
    CURVES[("post", c)] = (lambda c: lambda li: ("arc", np.array(c, float) * P, 12.7, 0.0, 2 * np.pi))(c)
D4_ = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def arc3(a, m, b):
    """the circular arc from a through m to b (the channel end: a semicircle where the walls sit at +-W0)."""
    A_ = np.array([[2 * (m - a)[0], 2 * (m - a)[1]], [2 * (b - a)[0], 2 * (b - a)[1]]])
    c = np.linalg.solve(A_, [m @ m - a @ a, b @ b - a @ a]); R = np.hypot(*(a - c))
    ta, tm, tb = (np.arctan2(*(p - c)[::-1]) for p in (a, m, b))
    s0 = ta; d_b = (tb - s0) % (2 * np.pi); d_m = (tm - s0) % (2 * np.pi)
    if d_m < d_b: return ("arc", c, R, s0, s0 + d_b)                     # ccw a -> m -> b
    return ("arc", c, R, tb, tb + (ta - tb) % (2 * np.pi))
def has_groove(c, s): return (c, s) in GROOVE
# rim channels are solid: no channel ends in rim tiles


TRIM = {}                                       # wall -> (lo, hi) along-coordinate extent kept


def resolve(g, k=None):
    """lines become segments clipped to the can circle (and to TRIM)."""
    if g[0] != "line": return g
    _, ax, c = g
    if abs(c) >= RC: return None
    h = np.sqrt(RC ** 2 - c ** 2); lo, hi = -h, h
    if k in TRIM: lo, hi = max(lo, TRIM[k][0]), min(hi, TRIM[k][1])
    return ("seg", np.array([c, lo]), np.array([c, hi])) if ax == 0 else ("seg", np.array([lo, c]), np.array([hi, c]))


TOL = 1e-7


def on_arc(g, a):
    _, c, R, a0, a1 = g
    if a1 - a0 >= 2 * np.pi - 1e-12: return (a - a0) % (2 * np.pi)
    t = (a - a0) % (2 * np.pi)
    if t > a1 - a0 + 1e-9:
        if t > 2 * np.pi - 1e-9: return 0.0
        return None
    return t


def inter(g1, g2):
    """[(point, param1, param2, branch)]"""
    out = []
    if g1[0] == "seg" and g2[0] == "seg":
        p, r = g1[1], g1[2] - g1[1]; q, s = g2[1], g2[2] - g2[1]
        den = r[0] * s[1] - r[1] * s[0]
        if abs(den) < 1e-12: return out
        t = ((q - p)[0] * s[1] - (q - p)[1] * s[0]) / den; u = ((q - p)[0] * r[1] - (q - p)[1] * r[0]) / den
        if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9: out.append((p + t * r, t, u, 0))
        return out
    if g1[0] == "arc" and g2[0] == "seg":
        return [(pt, b, a, -br) for pt, a, b, br in inter(g2, g1)]
    if g1[0] == "seg" and g2[0] == "arc":
        p, d = g1[1], g1[2] - g1[1]; _, c, R, a0, a1 = g2
        L = np.hypot(*d); u = d / L; w = p - c
        bq = w @ u; cq = w @ w - R * R; disc = bq * bq - cq
        if disc < -TOL * R * R: return out
        sq = np.sqrt(max(disc, 0.0))
        roots = [(-bq - sq, -1), (-bq + sq, 1)] if sq > 1e-6 else [(-bq, 0)]
        for s_, br in roots:
            t = s_ / L
            if not (-1e-9 <= t <= 1 + 1e-9): continue
            pt = p + s_ * u; a = np.arctan2(*(pt - c)[::-1]); ta = on_arc(g2, a)
            if ta is None: continue
            out.append((pt, t, ta, br))
        return out
    _, c1, R1, _, _ = g1; _, c2, R2, _, _ = g2
    d = c2 - c1; D = np.hypot(*d)
    if D < 1e-12 or D > R1 + R2 + 1e-9 or D < abs(R1 - R2) - 1e-9: return out
    a = (R1 * R1 - R2 * R2 + D * D) / (2 * D); h = np.sqrt(max(R1 * R1 - a * a, 0.0))
    m = c1 + a * d / D; n_ = np.array([-d[1], d[0]]) / D
    for sg in ((-1, 1) if h > 1e-6 else (0,)):
        pt = m + sg * h * n_
        t1 = on_arc(g1, np.arctan2(*(pt - c1)[::-1])); t2 = on_arc(g2, np.arctan2(*(pt - c2)[::-1]))
        if t1 is None or t2 is None: continue
        out.append((pt, t1, t2, sg))
    return out


def bbox(g):
    if g[0] == "seg": return np.minimum(g[1], g[2]), np.maximum(g[1], g[2])
    return g[1] - g[2], g[1] + g[2]


def point_at(g, t):
    if g[0] == "seg": return g[1] + t * (g[2] - g[1])
    _, c, R, a0, a1 = g
    return c + R * np.array([np.cos(a0 + t), np.sin(a0 + t)])


def plen(g):
    return np.hypot(*(g[2] - g[1])) if g[0] == "seg" else g[2] * 1.0          # length per unit param


def build(li):
    G = {k: resolve(f(li), k) for k, f in CURVES.items()}
    G = {k: g for k, g in G.items() if g is not None}
    ks = list(G); B = {k: bbox(G[k]) for k in ks}
    lo = np.array([B[k][0] for k in ks]); hi = np.array([B[k][1] for k in ks])
    pts = {}                                    # curve -> [(param, vkey)]
    VP = {}; VK = {}                            # vertex id -> point ; id -> key set
    grid = {}
    def vid(pt, tag):
        h = tuple(np.round(pt / 1e-5).astype(int))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                v = grid.get((h[0] + dx, h[1] + dy))
                if v is not None and np.hypot(*(VP[v] - pt)) < 2e-5:
                    VK[v].add(tag); return v
        v = len(VP); VP[v] = pt; VK[v] = {tag}; grid[h] = v; return v
    for a in range(len(ks)):
        ov = np.flatnonzero((lo[a + 1:] <= hi[a] + 1e-6).all(1) & (hi[a + 1:] >= lo[a] - 1e-6).all(1)) + a + 1
        for b in ov:
            k1, k2 = ks[a], ks[b]
            for pt, t1, t2, br in inter(G[k1], G[k2]):
                v = vid(pt, (k1, k2, br) if repr(k1) < repr(k2) else (k2, k1, -br))
                pts.setdefault(k1, []).append((t1, v)); pts.setdefault(k2, []).append((t2, v))
    # finite curves' own end points (segments, partial arcs) must be vertices
    for k, g in G.items():
        ends = [0.0, 1.0] if g[0] == "seg" else ([] if g[4] - g[3] >= 2 * np.pi - 1e-12 else [0.0, g[4] - g[3]])
        have = {round(t, 9) for t, _ in pts.get(k, [])}
        for t in ends:
            if not any(abs(t - h) < 2e-5 for h in have):
                raise RuntimeError("dangling end of %s at level %d" % (k, li))
    # edges along each curve
    E = []                                      # (curve, t0, t1, v0, v1)
    loops = []
    for k, g in G.items():
        L = sorted(set((round(t, 10), v) for t, v in pts.get(k, [])))
        uniq = []
        for t, v in L:
            if not uniq or uniq[-1][1] != v: uniq.append((t, v))
        closed = g[0] == "arc" and g[4] - g[3] >= 2 * np.pi - 1e-12
        if closed and len(uniq) == 0: loops.append(k); continue
        if closed:
            if len(uniq) > 1 and uniq[0][1] == uniq[-1][1]: uniq = uniq[:-1]
            for m in range(len(uniq)):
                t0, v0 = uniq[m]; t1, v1 = uniq[(m + 1) % len(uniq)]
                if m == len(uniq) - 1: t1 += 2 * np.pi
                E.append((k, t0, t1, v0, v1))
        else:
            for m in range(len(uniq) - 1):
                E.append((k, uniq[m][0], uniq[m + 1][0], uniq[m][1], uniq[m + 1][1]))
    # half-edges, ccw order at each vertex
    out = collections.defaultdict(list)
    for e, (k, t0, t1, v0, v1) in enumerate(E):
        g = G[k]; ln = abs(t1 - t0) * plen(g); eps = min(0.01 * ln, 0.002) / plen(g)
        d0 = point_at(g, t0 + eps) - VP[v0]; d1 = point_at(g, t1 - eps) - VP[v1]
        out[v0].append((np.arctan2(d0[1], d0[0]), e, 0)); out[v1].append((np.arctan2(d1[1], d1[0]), e, 1))
    for v in out: out[v].sort()
    pos = {(e, s): (v, m) for v, lst in out.items() for m, (_, e, s) in enumerate(lst)}
    def dest(e, s): return E[e][4] if s == 0 else E[e][3]
    seen = set(); faces = []
    for e in range(len(E)):
        for s in (0, 1):
            if (e, s) in seen: continue
            cyc = []; h = (e, s)
            while h not in seen:
                seen.add(h); cyc.append(h)
                v = dest(*h); _, m = pos[(h[0], 1 - h[1])]; lst = out[v]
                _, e2, s2 = lst[(m - 1) % len(lst)]; h = (e2, s2)
            faces.append(cyc)
    return G, VP, VK, E, faces, loops


def sample(G, E, h, n=24):
    k, t0, t1, v0, v1 = E[h[0]]
    ts = np.linspace(t0, t1, n) if G[k][0] == "arc" else np.array([t0, t1])
    if h[1] == 1: ts = ts[::-1]
    return np.array([point_at(G[k], t) for t in ts])


def face_poly(G, E, cyc):
    return np.concatenate([sample(G, E, h)[:-1] for h in cyc])


def area(p): return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])


def corners(G, E, VP, cyc):
    """interior angle (deg) at every vertex of the cycle where the boundary turns (curve change, not smooth)."""
    out = []
    for a in range(len(cyc)):
        h0, h1 = cyc[a - 1], cyc[a]
        p0 = sample(G, E, h0, 200); p1 = sample(G, E, h1, 200)
        din = p0[-1] - p0[-2]; dout = p1[1] - p1[0]
        ang = np.degrees(np.arctan2(din[0] * dout[1] - din[1] * dout[0], din @ dout))   # turn left +
        interior = 180.0 - ang
        if E[h0[0]][0] != E[h1[0]][0] and abs(interior - 180.0) > 2.0: out.append((a, interior))
    return out


if __name__ == "__main__":
    t0 = time.time(); RES = {}
    for li in range(NL - 1):
        G, VP, VK, E, faces, loops = build(li)
        polys = [face_poly(G, E, c) for c in faces]; ar_ = np.array([area(p) for p in polys])
        inner = [f for f in range(len(faces)) if ar_[f] > 0]
        rim = []
        for f in inner:
            ks = {E[h[0]][0] for h in faces[f]}
            if any(k[0] != "x" and k[0] != "y" for k in ks) or np.hypot(*polys[f].T).max() > R_IN: rim.append(f)
        cn = {f: corners(G, E, VP, faces[f]) for f in rim}
        hist = collections.Counter(len(c) for c in cn.values())
        amin = min((a for c in cn.values() for _, a in c), default=None)
        # smallest piece: area and inscribed-ish width (area / half perimeter)
        per = {f: np.sum(np.hypot(*np.diff(np.vstack([polys[f], polys[f][:1]]), axis=0).T)) for f in rim}
        wid = {f: 2 * ar_[f] / per[f] for f in rim}
        fw = sorted(rim, key=lambda f: wid[f])[:5]
        print("level %-4s: %d vertices, %d edges, %d faces (%d rim pieces, %d isolated loops) corners %s, min corner %.1f deg, "
              "thinnest %s (%.1fs)" % (LEVELS[li][0], len(VP), len(E), len(inner), len(rim), len(loops), dict(sorted(hist.items())),
                                       amin, ["%.3f@(%.0f,%.0f)" % (wid[f], *polys[f].mean(0)) for f in fw], time.time() - t0), flush=True)
        sig = {}
        for f in rim:
            vk = [frozenset(VK[E[h[0]][3] if h[1] == 0 else E[h[0]][4]]) for h in faces[f]]
            sig[f] = frozenset(vk)
        RES[li] = dict(G=G, VP=VP, VK=VK, E=E, faces=faces, loops=loops, rim=rim, corners=cn, polys=polys, sig=sig)
    base = set(RES[0]["sig"].values())
    for li in RES:
        s = set(RES[li]["sig"].values())
        print("level %-4s vs top: %d rim faces only here, %d only at top" % (LEVELS[li][0], len(s - base), len(base - s)))
    pickle.dump({li: {k: v for k, v in R_.items() if k != "G"} for li, R_ in RES.items()}, open("arr.pkl", "wb"))
