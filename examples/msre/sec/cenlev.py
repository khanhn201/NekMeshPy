"""Per-level geometry of the central REF mesh (cenmesh.pkl).

At level li only BANDS_AT[li]'s curves are real: an REF edge whose family has a piece over it in one of those bands
goes onto that piece's true curve (vertices onto the crossing of their real curves, edge nodes by REF arclength), the
block boundary takes the regular tiling's wall map, everything else is smoothed with the toolkit smoother.
  python cenlev.py  -> cenlev.pkl, cenlev.png"""
import pickle, sys, collections, time, os, numpy as np
sys.path.insert(0, "../../..")
from nekmeshpy.quadmesh.quadmesh import QuadMesh
from nekmeshpy.quadmesh.smoother import constrain as cn, smooth
exec(open("topo6.py").read().rsplit('if __name__ == "__main__":', 1)[0])
WB, PIT, TAU = 121.92, 50.8, 2 * np.pi
BAT = {li: list(b) for li, b in BANDS_AT.items()}
BAT[9] = ["F0b", "H"]; BAT[14] = ["hi", "U"]; BAT[13] = ["J"]          # band KN continues J down to its bottom
M = pickle.load(open("cenmesh.pkl", "rb"))
Q, P, P0, EDG, ENODES, CUR, CURF = np.asarray(M["Q"]), np.asarray(M["P"]), np.asarray(M["P0"]), M["EDG"], M["ENODES"], M["CUR"], M["CURF"]
G = pickle.load(open("cenmerge.pkl", "rb")); FAMS, PCS = G["FAMS"], G["PCS"]
NV = len(P)
ec = collections.Counter(tuple(sorted((q[a], q[(a + 1) % 4]))) for q in Q for a in range(4))
BND = sorted({v for e, n in ec.items() if n == 1 for v in e}); BNDS = set(BND)
from scipy.spatial import cKDTree
_R = np.asarray(pickle.load(open("rimmesh_s.pkl", "rb"))["P"], float); _d, BMAP = cKDTree(_R).query(P[BND]); assert _d.max() < 1e-6


def wallmap(li):
    def knots(T):
        xs, ys = [-800.0], [-800.0]
        for i in sorted(T):
            j = (i + 0.5) * PIT
            if abs(j) > 300: continue
            lo, hi = T[i][li] if T[i][li] is not None else (j - 5.08, j + 5.08)
            xs += [j - 5.08, j, j + 5.08]; ys += [lo, j, hi]
        return np.array(xs + [800.0]), np.array(ys + [800.0])
    kx, ky = knots(VL), knots(HL)
    return lambda X: np.c_[np.interp(X[:, 0], *kx), np.interp(X[:, 1], *ky)]


# ---- true curves: ("x", v) / ("y", v) / ("c", cx, cy, r) / ("p", polyline)
def piece_curve(m):
    b, k, v, p = PCS[m]
    if k == "x": return ("x", float(v))
    if k == "y": return ("y", float(v))
    if k == "c": return ("c", float(v[0]), float(v[1]), float(v[2]))
    return ("p", p)


def covers(m, q, tol=0.3):
    b, k, v, p = PCS[m]
    if k == "x": return p[:, 1].min() - tol <= q[1] <= p[:, 1].max() + tol and abs(q[0] - v) < 8
    if k == "y": return p[:, 0].min() - tol <= q[0] <= p[:, 0].max() + tol and abs(q[1] - v) < 8
    if k == "c":
        c = np.array(v[:2]); r = v[2]
        if abs(np.hypot(*(q - c)) - r) > 8: return False
        a = np.arctan2(*(p - c).T[::-1]); aq = np.arctan2(*(q - c)[::-1])
        d = np.abs((a - aq + np.pi) % TAU - np.pi)
        return d.min() * r < 0.6 or (np.hypot(*(p[0] - p[-1])) < 0.3)
    return np.hypot(*(p - q).T).min() < 4


def proj(cv, q):
    if cv[0] == "x": return np.array([cv[1], q[1]])
    if cv[0] == "y": return np.array([q[0], cv[1]])
    if cv[0] == "c":
        c = np.array(cv[1:3]); d = q - c; return c + cv[3] * d / max(np.hypot(*d), 1e-12)
    p = cv[1]; seg = p[1:] - p[:-1]; t = np.clip(((q - p[:-1]) * seg).sum(1) / np.maximum((seg ** 2).sum(1), 1e-30), 0, 1)
    z = p[:-1] + t[:, None] * seg; return z[np.argmin(np.hypot(*(z - q).T))]


def meet(c1, c2, q):
    """crossing of two true curves nearest q (alternating projection when no closed form)"""
    x = q.copy()
    for _ in range(200):
        y = proj(c2, proj(c1, x))
        if np.hypot(*(y - x)) < 1e-10: break
        x = y
    if np.hypot(*(proj(c1, x) - x)) > 1e-4:
        if {c1[0], c2[0]} == {"x", "y"}: return np.array([c1[1] if c1[0] == "x" else c2[1], c1[1] if c1[0] == "y" else c2[1]])
        a, b = (c1, c2) if c1[0] in "xy" else (c2, c1)
        if a[0] in "xy" and b[0] == "c":
            ax_ = 0 if a[0] == "x" else 1; c = np.array(b[1:3]); h = a[1] - c[ax_]
            if abs(h) <= b[3]:
                s = np.sqrt(b[3] ** 2 - h ** 2); cands = []
                for sg in (1, -1):
                    z = c.copy(); z[ax_] = a[1]; z[1 - ax_] += sg * s; cands.append(z)
                return min(cands, key=lambda z: np.hypot(*(z - q)))
        if c1[0] == "c" and c2[0] == "c":
            a_, b_ = np.array(c1[1:3]), np.array(c2[1:3]); d = np.hypot(*(b_ - a_))
            if abs(c1[3] - c2[3]) <= d <= c1[3] + c2[3] and d > 0:
                l = (c1[3] ** 2 - c2[3] ** 2 + d * d) / (2 * d); h = np.sqrt(max(c1[3] ** 2 - l * l, 0)); u = (b_ - a_) / d
                m = a_ + l * u; n = np.array([-u[1], u[0]])
                return min((m + h * n, m - h * n), key=lambda z: np.hypot(*(z - q)))
        return None
    return x


def along(cv, a, b, fr, ref):
    """points on true curve cv between a and b at fractions fr (arcs turn the way the REF path does)"""
    if cv[0] == "c":
        c = np.array(cv[1:3]); ra = np.unwrap(np.arctan2(*(ref - c).T[::-1])); span = ra[-1] - ra[0]
        t0 = np.arctan2(*(a - c)[::-1]); t1 = np.arctan2(*(b - c)[::-1]); dt = span + ((t1 - t0 - span + np.pi) % TAU - np.pi)
        t = t0 + fr * dt; return c + cv[3] * np.c_[np.cos(t), np.sin(t)]
    z = a + fr[:, None] * (b - a)
    return np.array([proj(cv, q) for q in z]) if cv[0] == "p" else z


POST = pickle.load(open("cenpost.pkl", "rb")); POST_LEVELS = (6, 7); NPOST = collections.defaultdict(int)   # F3|F2, F2|F1: band F2's two levels


def level(li):
    NSTEP[li] = 0; NEND[li] = 0
    bands = BAT[li]; pyr = "U" in bands
    ecv = {}                                   # edge -> true curve at this level
    for ei, e in enumerate(EDG):
        ids = ENODES[ei]; q = P0[ids[len(ids) // 2]] if len(ids) > 2 else 0.5 * (P0[ids[0]] + P0[ids[-1]])
        fams = [f for f in CURF[e[2]] if f >= 0]
        hit = [m for f in fams for m in FAMS[f] if PCS[m][0] in bands and covers(m, q)]
        if pyr and any(f in (-3, -4) for f in CURF[e[2]]):
            cv = CUR[e[2]]; ecv[ei] = ("x", cv[1][0]) if cv[0] == "L" and abs(cv[2][0]) < 1e-9 else ("y", cv[1][1]) if cv[0] == "L" and abs(cv[2][1]) < 1e-9 else \
                ("c", cv[1][0], cv[1][1], cv[2]) if cv[0] == "A" else ("p", np.array([cv[1] + t * cv[2] for t in np.linspace(cv[3], cv[4], 50)]))
            continue
        if not hit: continue
        cvs = {}
        for m in hit:
            c = piece_curve(m); key = c[:1] + tuple(np.round(c[1:], 3)) if c[0] != "p" else ("p", m)
            cvs[key] = c
        ecv[ei] = min(cvs.values(), key=lambda c: np.hypot(*(proj(c, q) - q)))
        if len(cvs) > 1: CONF[li].append((ei, len(cvs)))
    circ = {c[1:]: c for c in ecv.values() if c[0] == "c" and c[3] > 6}
    for ei, c in list(ecv.items()):                 # compromise: a wall dipping < THIN_IN into a real cylinder ends at the cylinder
        if c[0] not in "xy": continue
        ids = ENODES[ei]; hitc = False
        for q in P0[ids]:
            qq = np.array([c[1], q[1]]) if c[0] == "x" else np.array([q[0], c[1]])
            for cc in circ.values():
                d = cc[3] - np.hypot(qq[0] - cc[1], qq[1] - cc[2]); off = abs(c[1] - (cc[1] if c[0] == "x" else cc[2]))
                if 0.05 < d and cc[3] - off < THIN_IN: hitc = True
        if hitc: ecv.pop(ei); THIN[li].add(ei)
    thinv = {ENODES[ei][k] for ei in THIN[li] for k in (0, -1)}
    X = P.copy(); W = wallmap(li)(P[BND]) if os.environ.get("WALLMAP") else np.load("sectlev_%d.npz" % li)["X"][BMAP]; fixed = {v: W[k].copy() for k, v in enumerate(BND)}
    vcv = collections.defaultdict(list); vedge = {}
    for ei, c in ecv.items():
        ids = ENODES[ei]; vcv[ids[0]].append(c); vcv[ids[-1]].append(c)
        vedge[ids[0]] = P0[ids[1]] - P0[ids[0]]; vedge[ids[-1]] = P0[ids[-2]] - P0[ids[-1]]
    clash = []
    for v, cs in vcv.items():
        uniq = {(c[0],) + tuple(np.round(c[1:], 3)) if c[0] != "p" else ("p", id(c[1])): c for c in cs}
        cs = list(uniq.values()); q = P0[v]
        if len(cs) == 1 and v not in fixed and len(vcv[v]) == 1 and cs[0][0] in "xy" and v in thinv:     # the real wall ends here: at its true end
            z = proj(cs[0], q); e_end = wall_end(li, cs[0], z, vedge[v])
            if e_end is not None: z = e_end; NEND[li] += 1
        elif len(cs) == 1: z = proj(cs[0], q)
        else:
            z = None; ws = []
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    w = meet(cs[i], cs[j], q)
                    if w is not None and np.hypot(*(w - q)) < 8.0: ws.append(w)
                    if w is not None and (z is None or np.hypot(*(w - q)) < np.hypot(*(z - q))): z = w
            if z is None: z = proj(cs[0], q)
            elif len(ws) > 1 and np.ptp(np.array(ws), axis=0).max() > 0.05:          # a wall step at a shared curve: halfway along it
                for c in cs:
                    if all(np.hypot(*(proj(c, w) - w)) < 1e-3 for w in ws): z = proj(c, np.mean(ws, 0)); NSTEP[li] += 1; break
            for c in cs:
                if np.hypot(*(proj(c, z) - z)) > 0.05: clash.append((v, q.round(2), np.hypot(*(proj(c, z) - z))))
        if v in fixed:
            if np.hypot(*(fixed[v] - z)) > 0.05: clash.append((v, q.round(2), np.hypot(*(fixed[v] - z))))
            continue
        fixed[v] = z
    for ei, c in ecv.items():
        ids = ENODES[ei]
        if len(ids) <= 2: continue
        a, b = fixed[ids[0]], fixed[ids[-1]]
        L = np.r_[0, np.cumsum(np.hypot(*np.diff(P0[ids], axis=0).T))]; fr = L / L[-1]
        for v, z in zip(ids[1:-1], along(c, a, b, fr[1:-1], P0[ids])):
            if v not in fixed: fixed[v] = z
            if c[0] != "p" and v not in BNDS: SLIDE[li][v] = c
    if li in POST_LEVELS:                             # post tabs (cenpost.py): 2x3 patch -> rectangle, tab lines run on to its side
        for po in POST["posts"]:
            c0, c1 = po["chains"]; sd, ln = po["side"], po["line"]
            xl = np.mean([fixed[v][0] if v in fixed else P0[v][0] for v in ln]); xe = 0.5 * (fixed[c0[0]][0] + fixed[c1[0]][0])
            s_ = (P0[sd][:, 0].mean() - P0[ln][:, 0].mean()) / (0.5 * (P0[c0[0]][0] + P0[c1[0]][0]) - P0[ln][:, 0].mean())
            xs = xl + s_ * (xe - xl)
            for ch in (c0, c1):
                e = ch[0]; y = fixed[e][1]; tc = ch[:-1]
                L = np.r_[0, np.cumsum(np.hypot(*np.diff(P0[tc], axis=0).T))]; fr = L / L[-1]
                for v, f_ in zip(tc[1:], fr[1:]):
                    fixed[v] = np.array([(1 - f_) * fixed[e][0] + f_ * xs, y]); SLIDE[li].pop(v, None)
            y0, y1 = fixed[sd[0]][1], fixed[sd[-1]][1]
            L = np.r_[0, np.cumsum(np.hypot(*np.diff(P0[sd], axis=0).T))]; fr = L / L[-1]
            for v, f_ in zip(sd[1:-1], fr[1:-1]):
                fixed[v] = np.array([xs, (1 - f_) * y0 + f_ * y1]); SLIDE[li].pop(v, None)
            NPOST[li] += 1
    X = harmonic(fixed)
    return X, fixed, clash, len(ecv)


def wall_end(li, cv, z, inward, reach=3.0):
    """the end of the real wall cv at level li beyond z (away from its edge direction `inward`), if within reach"""
    ax = 1 if cv[0] == "x" else 0; sgn = -np.sign(inward[ax]) or 1.0
    iv = sorted((PCS[m][3][:, ax].min(), PCS[m][3][:, ax].max()) for m in range(len(PCS))
                if PCS[m][0] in BAT[li] and PCS[m][1] == cv[0] and abs(float(PCS[m][2]) - cv[1]) < 1e-3)
    lo, hi = None, None
    for a, b in iv:                                  # the run of pieces holding z
        if lo is None:
            if a - 0.3 <= z[ax] <= b + 0.3: lo, hi = a, b
        elif a <= hi + 0.3: hi = max(hi, b)
    if lo is None: return None
    for a, b in iv:
        if b >= lo - 0.3 and a < lo: lo = a
    end = hi if sgn > 0 else lo
    if 0.05 < sgn * (end - z[ax]) <= reach: w = z.copy(); w[ax] = end; return w
    return None


def harmonic(fixed, base=None):
    """REF + the displacement field harmonic in the free nodes (edge weights 1/REF length), fixed nodes at their targets"""
    import scipy.sparse as sp, scipy.sparse.linalg as spl
    E_ = np.array(sorted({tuple(sorted((q[a], q[(a + 1) % 4]))) for q in Q for a in range(4)}))
    w = 1.0 / np.maximum(np.hypot(*(P[E_[:, 0]] - P[E_[:, 1]]).T), 1e-3)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[E_[:, 0], E_[:, 1]], np.r_[E_[:, 1], E_[:, 0]])), shape=(NV, NV)).tocsr()
    Lp = sp.diags(np.asarray(W.sum(1)).ravel()) - W
    fx = np.array(sorted(fixed)); isf = np.zeros(NV, bool); isf[fx] = True; fr = np.flatnonzero(~isf & (np.asarray(W.sum(1)).ravel() > 0))
    B0 = P if base is None else base
    d = np.zeros((NV, 2)); d[fx] = np.array([fixed[v] for v in fx]) - B0[fx]
    A_ = Lp[fr][:, fr].tocsc(); B_ = -Lp[fr][:, fx] @ d[fx]
    d[fr] = np.c_[spl.spsolve(A_, B_[:, 0]), spl.spsolve(A_, B_[:, 1])]
    return B0 + d


def csj(X, Q_):
    p = X[Q_]; m = np.ones(len(Q_))
    for a in range(4):
        e1 = p[:, (a + 1) % 4] - p[:, a]; e2 = p[:, a - 1] - p[:, a]
        m = np.minimum(m, (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / np.maximum(np.hypot(*e1.T) * np.hypot(*e2.T), 1e-30))
    return m


CONF = collections.defaultdict(list)
NSTEP = collections.Counter(); NEND = collections.Counter()
THIN = collections.defaultdict(set); THIN_IN = 1.6
SLIDE = collections.defaultdict(dict); SLIDE_ON = int(os.environ.get('SLIDE', 1))
def smooth_level(X, fixed, slide=None):
    used = np.unique(Q); s0 = csj(X, Q)
    loc = -np.ones(NV, int); loc[used] = np.arange(len(used))
    qm = QuadMesh.from_corners(np.c_[X[used], np.zeros(len(used))], loc[Q])
    slide = slide if SLIDE_ON and slide else {}
    fz = np.array(sorted(loc[v] for v in fixed if loc[v] >= 0 and v not in slide), dtype=np.int64)
    groups = collections.defaultdict(list)
    for v, c in slide.items():
        if loc[v] >= 0: groups[(c[0],) + tuple(np.round(c[1:], 6))].append(loc[v])
    cons = [cn.Frozen(fz)]
    for k, ids in groups.items():
        if k[0] == "x": cv = cn.line(np.array([k[1], 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
        elif k[0] == "y": cv = cn.line(np.array([0.0, k[1], 0.0]), np.array([1.0, 0.0, 0.0]))
        else: cv = cn.circle(np.array([k[1], k[2], 0.0]), k[3])
        cons.append(cn.OnCurve(np.array(sorted(ids), dtype=np.int64), cv, slide=True))
    res = cn.resolve(qm, cons, boundary="frozen")
    sched = (smooth.untangle_schedule() if s0.min() <= 0 else []) + smooth.user_schedule(outer=8)
    out, _ = smooth.run_schedule(qm, res, sched, normals=np.tile([0.0, 0.0, 1.0], (len(Q), 1)))
    X = X.copy(); X[used] = np.asarray(out.points)[:, :2]
    return X, s0, used[fz]


if __name__ == "__main__":
    LVO = {}
    used = np.unique(Q)
    LIS = [int(a) for a in sys.argv[1:]] or [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    FX = {}
    for li in LIS:
        t0 = time.time()
        X, fixed, clash, ne = level(li); FX[li] = fixed
        X, s0, fz = smooth_level(X, fixed, SLIDE[li]); s1 = csj(X, Q)
        LVO[li] = dict(X=X, sj=s1, fixed=fz, clash=clash)
        print("level %2d %-5s bands %-9s: %4d edges real, %4d nodes fixed, clashes %d (max %.2f), conflicts %d, steps %d, thin-wall edges freed %d, wall ends %d; sj %.3f -> %.3f, inverted %d, <0.2 %d  (%.0fs)"
              % (li, LN[li], "|".join(BAT[li]), ne, len(fixed), len(clash), max([c[2] for c in clash] or [0]), len(CONF[li]), NSTEP[li], len(THIN[li]), NEND[li],
                 s0.min(), s1.min(), (s1 <= 0).sum(), (s1 < 0.2).sum(), time.time() - t0), flush=True)
    for li in LIS:                                   # a failed level restarts from a clean level's solution
        if LVO[li]["sj"].min() > 0: continue
        if os.environ.get("BASEPKL"):
            B_ = pickle.load(open(os.environ["BASEPKL"], "rb"))["LV"]
            for nb in (li, li + 1, li - 1):
                if nb not in B_ or B_[nb]["sj"].min() <= 0: continue
                fixed = FX[li]; X = harmonic(fixed, base=B_[nb]["X"]); X, _, fz = smooth_level(X, fixed, SLIDE[li]); s1 = csj(X, Q)
                print("  level %2d restarted from BASEPKL level %2d: sj %.3f, inverted %d" % (li, nb, s1.min(), (s1 <= 0).sum()), flush=True)
                if s1.min() > LVO[li]["sj"].min(): LVO[li].update(X=X, sj=s1, fixed=fz)
                if s1.min() > 0: break
            if LVO[li]["sj"].min() > 0: continue
        for nb in sorted((l for l in LIS if LVO[l]["sj"].min() > 0), key=lambda l: (abs(l - li) if li != 14 else (0 if l in (0, 1) else 20 - l)))[:4]:
            fixed = FX[li]; X = harmonic(fixed, base=LVO[nb]["X"]); X, _, fz = smooth_level(X, fixed, SLIDE[li]); s1 = csj(X, Q)
            print("  level %2d restarted from level %2d: sj %.3f, inverted %d" % (li, nb, s1.min(), (s1 <= 0).sum()), flush=True)
            if s1.min() > LVO[li]["sj"].min(): LVO[li].update(X=X, sj=s1, fixed=fz)
            if s1.min() > 0: break
    pickle.dump(dict(Q=Q, LV=LVO, BAT=BAT, LN=LN), open("cenlev.pkl", "wb"))
