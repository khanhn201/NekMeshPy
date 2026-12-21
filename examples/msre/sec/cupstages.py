"""cup sequence on the rim section (rimmesh_s.pkl), one quadrant of the rim zone: collapse, smooth, plot every stage."""
import pickle, collections, sys, time, numpy as np
sys.path.insert(0, "../../..")
from nekmeshpy.quadmesh.quadmesh import QuadMesh
from nekmeshpy.quadmesh.smoother import constrain as cn, smooth
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
t0 = time.time(); RC = 704.85
MODE = sys.argv[1] if len(sys.argv) > 1 else "rail"; OUTK = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ALPHAS = [float(a) for a in (sys.argv[2] if len(sys.argv) > 2 else "1,1,1").split(",")]; ALPHA = ALPHAS[0]
OUT = "cupstages_%s" % MODE + ("" if ALPHAS == [1, 1, 1] else "_a" + "_".join("%g" % a for a in ALPHAS)) + ("_k%d" % OUTK if OUTK else "")
D = pickle.load(open("rimmesh_s.pkl", "rb")); Q, P, LAB = D["Q"], D["P"], D["LAB"]
keys = pickle.load(open("rimkeys.pkl", "rb")); RIM = D["RIM"]
Q0, X0, L0 = Q, P.copy(), list(LAB)
onc0 = np.array([k[0] in ("V", "e") for k in keys])
free0 = np.array([k[0] in ("S", "TJ", "J", "F", "M", "sp", "ctr") and k[1] in RIM for k in keys])
src = open("cup3d.py").read()
exec(src[src.index("def chords"):src.index("def smooth2d")])
def nm(l):
    if l[0] in ("junc", "disk"): return l[0] + ":" + l[-1]
    if l[0] == "vstrip": return "row%d" % l[4]
    return l[0]
def csj(P_, Q_):
    p = P_[Q_]; out = []
    for a in range(4):
        u = p[:, (a + 1) % 4] - p[:, a]; w = p[:, a - 1] - p[:, a]
        out.append((u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1), 1e-30))
    return np.min(out, 0)
def smooth2(Qs, Xs, free):
    sub = np.where(free[Qs].any(1))[0]
    used = np.unique(Qs[sub]); loc = -np.ones(len(Xs), int); loc[used] = np.arange(len(used))
    qm = QuadMesh.from_corners(np.c_[Xs[used], np.zeros(len(used))], loc[Qs[sub]])
    res = cn.resolve(qm, [cn.Frozen(np.where(~free[used])[0])], boundary="frozen")
    out, _ = smooth.run_schedule(qm, res, smooth.untangle_schedule() + smooth.user_schedule(outer=6), normals=np.tile([0.0, 0.0, 1.0], (len(sub), 1)))
    X = Xs.copy(); X[used] = np.asarray(out.points)[:, :2]; return X
def push(Q, X, pick):
    """parametric collapse placement: each sheet's outer side stays put, the region it encloses is stretched onto it
    by mean-value coordinates of the inner-side displacement (inner node -> its outer partner)."""
    ring = {k for cells in pick for k, _ in cells}; lid = {k: i for i, cells in enumerate(pick) for k, _ in cells}
    em = collections.defaultdict(list)
    for k, q in enumerate(Q):
        for a in range(4): em[(min(q[a], q[(a + 1) % 4]), max(q[a], q[(a + 1) % 4]))].append(k)
    par = list(range(len(Q)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    bnd = set()
    for ks in em.values():
        if len(ks) == 1: bnd.add(ks[0])
        elif len(ks) == 2 and ks[0] not in ring and ks[1] not in ring: par[f(ks[0])] = f(ks[1])
    hit = {f(k) for k in bnd if k not in ring}
    comp = collections.defaultdict(set); owner = {}
    for k in range(len(Q)):
        if k in ring or f(k) in hit: continue
        comp[f(k)].add(k)
    Xn = X.copy(); disp = {}; outer = {}; pairs = []
    inner = {}                                        # loop -> inner vertex set
    for c, cs in comp.items():
        ls = {lid[x] for k in cs for a in range(4) for x in em[(min(Q[k][a], Q[k][(a + 1) % 4]), max(Q[k][a], Q[k][(a + 1) % 4]))] if x in lid}
        assert len(ls) == 1, "region bounded by %d sheets" % len(ls)
        owner[c] = ls.pop(); inner.setdefault(owner[c], set()).update(v for k in cs for v in Q[k])
    for i, cells in enumerate(pick):
        ins = inner.get(i, set())
        for k, p in cells:
            q = Q[k]
            for a in (p, p + 2):
                u, w = q[a], q[(a + 1) % 4]
                if (u in ins) == (w in ins): raise RuntimeError("sheet %d: crossed edge without a side" % i)
                vi, vo = (u, w) if u in ins else (w, u)
                al = 1.0 if abs(np.hypot(*X[vo]) - RC) < 1e-6 else ALPHA
                disp[vi] = al * (X[vo] - X[vi]); outer[vo] = X[vi] + disp[vi]; pairs.append((vi, vo))
    for c, cs in comp.items():
        vs = sorted({v for k in cs for v in Q[k]}); onb = [v for v in vs if v in disp]; mid = np.array([v for v in vs if v not in disp], int)
        for v in onb: Xn[v] = X[v] + disp[v]
        if not len(mid): continue
        ed = np.array([(Q[k][a], Q[k][(a + 1) % 4]) for k in cs for a in range(4)
                       if any(x in ring for x in em[(min(Q[k][a], Q[k][(a + 1) % 4]), max(Q[k][a], Q[k][(a + 1) % 4]))])])
        x = X[mid][:, None, :]; A = X[ed[:, 0]][None] - x; B = X[ed[:, 1]][None] - x
        ra = np.linalg.norm(A, axis=2); rb = np.linalg.norm(B, axis=2)
        al = np.arctan2(A[..., 0] * B[..., 1] - A[..., 1] * B[..., 0], (A * B).sum(2)); t = np.tan(al / 2)
        DA = np.array([disp[v] for v in ed[:, 0]]); DB = np.array([disp[v] for v in ed[:, 1]])
        wa = t / ra; wb = t / rb
        Xn[mid] = X[mid] + ((wa[..., None] * DA[None] + wb[..., None] * DB[None]).sum(1) / (wa + wb).sum(1)[:, None])
    for v, p in outer.items(): Xn[v] = p
    if OUTK and any(np.linalg.norm(p - X[v]) > 1e-12 for v, p in outer.items()):   # spread the outer side's move outward
        vq = collections.defaultdict(list); nb = collections.defaultdict(set)
        for k, q in enumerate(Q):
            for a in range(4): vq[q[a]].append(k); nb[q[a]].add(q[(a + 1) % 4]); nb[q[(a + 1) % 4]].add(q[a])
        bn = {v for e, ks in em.items() if len(ks) == 1 for v in e}
        acc = collections.defaultdict(list); sheet = set(disp) | set(outer)
        for vi, w0 in pairs:
            if True:
                d0 = outer[w0] - X[w0]; prev, cur = vi, w0
                for j in range(1, OUTK + 1):
                    if len(vq[cur]) != 4 or cur in bn: break
                    side = {w for k in vq[cur] if prev in Q[k] for w in Q[k]}
                    o = [w for w in nb[cur] if w not in side]
                    if len(o) != 1 or o[0] in sheet or o[0] in bn or abs(np.hypot(*X[o[0]]) - RC) < 1e-6: break
                    acc[o[0]].append(d0 * (1 - j / (OUTK + 1))); prev, cur = cur, o[0]
        for v, ds in acc.items(): Xn[v] = X[v] + np.mean(ds, 0)
    return Xn
def push_chain(Q, X, pick):
    """parametric collapse placement along edge lines: an inner sheet node moves onto its outer partner; every node on
    the straight edge line running inward from it (continuing the crossing edge through valence-4 nodes) moves by the
    displacement interpolated linearly in arc length between the line's two ends, so it keeps its fraction of the
    line (a star at 0.42/0.62 of the circle stays at 0.42/0.62 of the square).  Line ends that are not sheet nodes,
    and nodes on no line, take the mean of their neighbours; one sparse solve."""
    import scipy.sparse as sp_, scipy.sparse.linalg as spl
    ring = {k for cells in pick for k, _ in cells}
    em = collections.defaultdict(list); vq = collections.defaultdict(list)
    for k, q in enumerate(Q):
        for a in range(4): em[(min(q[a], q[(a + 1) % 4]), max(q[a], q[(a + 1) % 4]))].append(k); vq[q[a]].append(k)
    nbr = collections.defaultdict(set)
    for (a, b) in em: nbr[a].add(b); nbr[b].add(a)
    bnode = {v for e, ks in em.items() if len(ks) == 1 for v in e}
    disp, cross = {}, []
    lid = {k: i for i, cells in enumerate(pick) for k, _ in cells}
    # inner side: the side away from the boundary-connected part, as in push()
    par = list(range(len(Q)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for ks in em.values():
        if len(ks) == 2 and ks[0] not in ring and ks[1] not in ring: par[f(ks[0])] = f(ks[1])
    hit = {f(ks[0]) for ks in em.values() if len(ks) == 1 and ks[0] not in ring}
    encl = {k for k in range(len(Q)) if k not in ring and f(k) not in hit}
    ins = {v for k in encl for v in Q[k]}
    for cells in pick:
        for k, p in cells:
            q = Q[k]
            for a in (p, p + 2):
                u, w = q[a], q[(a + 1) % 4]
                vi, vo = (u, w) if u in ins else (w, u)
                disp[vi] = X[vo] - X[vi]; cross.append((vo, vi))
    def opposite(u, v):                       # neighbour of v across from u, if v is a regular interior node
        if len(vq[v]) != 4 or v in bnode: return None
        side = {w for k in vq[v] if u in Q[k] for w in Q[k]}
        o = [w for w in nbr[v] if w not in side]
        return o[0] if len(o) == 1 else None
    free = sorted(v for v in ins if v not in disp and v not in bnode)
    idx = {v: i for i, v in enumerate(free)}
    eqs = collections.defaultdict(list)       # v -> list of (t, s, e)
    for vo, s0 in cross:
        ch = [s0]; prev, cur = vo, s0
        while True:
            nx = opposite(prev, cur)
            if nx is None or nx not in ins or nx in ch: break
            ch.append(nx); prev, cur = cur, nx
            if nx in disp or len(vq[nx]) != 4: break
        if len(ch) < 3: continue
        L = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X[ch], axis=0), axis=1))]
        for j in range(1, len(ch) - 1):
            if ch[j] in idx: eqs[ch[j]].append((L[j] / L[-1], s0, ch[-1]))
    n = len(free); A = sp_.lil_matrix((n, n)); bx = np.zeros((n, 2))
    def add(i, v, c):
        if v in idx: A[i, idx[v]] -= c
        elif v in disp: bx[i] += c * disp[v]
    for v, i in idx.items():
        A[i, i] = 1.0
        if eqs[v]:
            c = 1.0 / len(eqs[v])
            for t, s0, e in eqs[v]: add(i, s0, c * (1 - t)); add(i, e, c * t)
        else:
            nb = list(nbr[v]); c = 1.0 / len(nb)
            for w in nb: add(i, w, c)
    Xn = X.copy()
    for v, d in disp.items(): Xn[v] = X[v] + d
    if n:
        lu = spl.splu(A.tocsc()); D_ = np.c_[lu.solve(bx[:, 0]), lu.solve(bx[:, 1])]
        Xn[free] = X[free] + D_
    return Xn
def kink(Q, X, fixed, beta=0.3, tau=0.02):
    """parametric kink: a node at a flat (or reflex) quad corner steps out of that corner along its bisector,
    by beta x the corner's mean edge length; one closed-form step, nothing iterated."""
    p = X[Q]; mv = np.zeros_like(X); n = np.zeros(len(X))
    for a in range(4):
        u = p[:, (a + 1) % 4] - p[:, a]; w = p[:, a - 1] - p[:, a]
        lu = np.linalg.norm(u, axis=1); lw = np.linalg.norm(w, axis=1)
        sj = (u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]) / np.maximum(lu * lw, 1e-30)
        bad = np.where(sj < tau)[0]
        if not len(bad): continue
        b = u[bad] / lu[bad, None] + w[bad] / lw[bad, None]            # inward bisector (zero at exactly 180 deg)
        perp = np.c_[-(u[bad, 1] / lu[bad]), u[bad, 0] / lu[bad]]       # left normal of the outgoing edge = into the quad
        cross = u[bad, 0] * w[bad, 1] - u[bad, 1] * w[bad, 0]
        d = np.where((np.linalg.norm(b, axis=1) > 1e-6)[:, None] & (cross > 0)[:, None], b, perp)
        d /= np.linalg.norm(d, axis=1)[:, None]
        np.add.at(mv, Q[bad, a], -beta * 0.5 * (lu[bad] + lw[bad])[:, None] * d); np.add.at(n, Q[bad, a], 1)
    m = (n > 0) & ~fixed
    lmin = np.full(len(X), np.inf)
    for a in range(4):
        l = np.linalg.norm(X[Q[:, (a + 1) % 4]] - X[Q[:, a]], axis=1)
        np.minimum.at(lmin, Q[:, a], l); np.minimum.at(lmin, Q[:, (a + 1) % 4], l)
    d = mv[m] / n[m, None]; dn = np.linalg.norm(d, axis=1); cap = beta * lmin[m]
    step = d * (np.minimum(dn, cap) / np.maximum(dn, 1e-30))[:, None]
    inc = collections.defaultdict(list)
    for k, q in enumerate(Q):
        for v in q: inc[v].append(k)
    X = X.copy(); left = 0
    for v, dv in zip(np.where(m)[0], step):                  # guarded: halve until every quad at v is valid
        ks = np.array(inc[v]); x0 = X[v].copy(); s0 = csj(X, Q[ks]).min()
        for h in (1, 0.5, 0.25, 0.125):
            X[v] = x0 + h * dv
            if csj(X, Q[ks]).min() > max(s0, 0.02): break
        else: X[v] = x0; left += 1
    kink.left = left; return X
piece = lambda l: l[2] if l[0] in ("vstrip", "cpil") else (l[1][1] if isinstance(l[1], tuple) else l[1])
STEPS = [("junction + pin pillows", [{"junc:ring"}, {"disk:ring"}]),
         ("stringer ring", [{"ring"}]),
         ("strip wall rows", [{"junc:ring", "junc:star", "row0", "row3"}, {"junc:star", "row0", "row3"},
                              {"junc:star", "row0", "row3", "rcell"}])]          # rows through a circle-clipped strip corner
stages = [("full", Q0, X0, L0)]
Qc, Xc, Lc = Q0, X0, L0; onc, free = onc0, free0
for (name, sigs), ALPHA in zip(STEPS, ALPHAS):
    n_pass = 0
    while True:
        def match(sg):
            if name == "strip wall rows": return {"row0", "row3"} <= sg <= {"junc:ring", "junc:star", "row0", "row3", "rcell"}
            return sg in sigs
        lps = [cells for closed, cells in chords(Qc) if closed and match({nm(Lc[k]) for k, _ in cells})]
        if not lps: break
        pick, usedc, usedv = [], set(), set()
        for cells in lps:
            cs = {k for k, _ in cells}; vs = {v for k in cs for v in Qc[k]}
            if cs & usedc or vs & usedv: continue
            pick.append(cells); usedc |= cs; usedv |= vs
        if MODE == "push": Xc = push(Qc, Xc, pick)
        if MODE == "chain": Xc = push_chain(Qc, Xc, pick)
        Xold = Xc
        Qc, Xc, keep, vmap = collapse(Qc, Xc, pick); Lc = [Lc[k] for k in keep]; n_pass += 1
        nn = len(Xc); on2 = np.zeros(nn, bool); fr2 = np.ones(nn, bool); acc = collections.defaultdict(list)
        for v in range(len(vmap)):
            w = vmap[v]
            if w < 0: continue
            on2[w] |= onc[v]; fr2[w] &= free[v]
            if onc[v]: acc[w].append(Xold[v])
        if MODE == "rail":
            for w, ps in acc.items(): Xc[w] = np.mean(ps, 0)
        onc, free = on2, fr2 & ~on2
        if MODE not in ("none", "push", "chain"): Xc = smooth2(Qc, Xc, free)
        if MODE in ("push", "chain"):
            onrc = np.abs(np.hypot(*Xc.T) - RC) < 1e-6
            Xc = kink(Qc, Xc, onrc); print("   kink: %d flat nodes could not step" % kink.left)
        sj = csj(Xc, Qc); rim = np.array([piece(l) in RIM for l in Lc])
        print("%-24s pass %d: %4d loops -> %5d quads | regular: inverted %d, min sj %.3f | rim: inverted %d, min sj %.3f (%.0fs)" % (
            name, n_pass, len(pick), len(Qc), (sj[~rim] <= 0).sum(), sj[~rim].min(), (sj[rim] <= 0).sum(), sj[rim].min(), time.time() - t0), flush=True)
        stages.append(("-%s (%d)" % (name, n_pass), Qc, Xc, Lc))
pickle.dump(stages, open(OUT + ".pkl", "wb"))
CC_ = {"vstrip": "#9ecae1", "junc": "#fdae6b", "ring": "0.88", "disk": "0.78", "rcell": "#c7e9c0"}
fig, axs = plt.subplots(2, len(stages), figsize=(7 * len(stages), 14))
for col, (nm_, Qs, Xs, Ls) in enumerate(stages):
    sj = csj(Xs, Qs)
    for row, (x0, x1, y0, y1) in enumerate([(330, 710, 330, 710), (440, 560, 400, 520)]):
        ax = axs[row, col]
        ax.add_collection(PolyCollection(Xs[Qs], facecolors=[("r" if s <= 0 else CC_.get(l[0], "w")) for s, l in zip(sj, Ls)], edgecolors="k", linewidths=0.25 if row == 0 else 0.5))
        t_ = np.linspace(0, np.pi / 2, 500); ax.plot(RC * np.cos(t_), RC * np.sin(t_), "k-", lw=0.8)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        if row == 0: ax.set_title("%s\n%d quads, inverted %d" % (nm_, len(Qs), (sj <= 0).sum()), fontsize=12)
fig.savefig(OUT + ".png", dpi=45, bbox_inches="tight")
print("done (%.0fs)" % (time.time() - t0))
