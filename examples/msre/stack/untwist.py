"""a twisted cell (a face whose corner turns disagree with its mean normal) is not valid: its interior nodes, and a ring
round them if needed, are moved to maximise the worst of twist margin and corner scaled Jacobian over every cell they touch"""
import sys, os, pickle, time, numpy as np
from scipy.optimize import minimize
from nekmeshpy import hexmesh
from nekmeshpy.hexmesh import smoother as hs
t0 = time.time()
FPT = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
D = pickle.load(open(sys.argv[1], "rb")); m = D["mesh"]
X = np.asarray(m.points, float).copy(); H = np.asarray(m.corners)
def margin(P, hx):                                  # per cell: min over faces/corners of cos(corner normal, face mean normal)
    q = P[hx[:, FPT]]; n = np.cross(np.roll(q, -1, axis=2) - q, np.roll(q, 1, axis=2) - q); nm = n.mean(2, keepdims=True)
    c = (n * nm).sum(3) / np.maximum(np.linalg.norm(n, axis=3) * np.linalg.norm(nm, axis=3), 1e-300)
    return c.min((1, 2))
NB = np.array([[1, 3, 4], [2, 0, 5], [3, 1, 6], [0, 2, 7], [7, 5, 0], [4, 6, 1], [5, 7, 2], [6, 4, 3]])
def ratio(P, hx):                                   # smallest corner determinant over the largest: a collapsing edge reads ~0
    Q_ = P[hx]; e = Q_[:, NB] - Q_[:, :, None]; d = np.einsum("nci,nci->nc", e[:, :, 0], np.cross(e[:, :, 1], e[:, :, 2]))
    return d.min(1) / np.abs(d).max(1)
_g = np.linspace(0.0, 1.0, 6); _U, _V, _W = [a.ravel() for a in np.meshgrid(_g, _g, _g, indexing="ij")]
_C = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], float)
def _dN(c, U, V, W):                                # d/du, d/dv, d/dw of the trilinear corner weights, (8, 3, npts)
    fu = np.where(c[:, None, 0] == 1, U, 1 - U); fv = np.where(c[:, None, 1] == 1, V, 1 - V); fw = np.where(c[:, None, 2] == 1, W, 1 - W)
    su = np.where(c[:, 0] == 1, 1.0, -1.0)[:, None]; sv = np.where(c[:, 1] == 1, 1.0, -1.0)[:, None]; sw = np.where(c[:, 2] == 1, 1.0, -1.0)[:, None]
    return np.stack([su * fv * fw, fu * sv * fw, fu * fv * sw], 1)
_DN = _dN(_C, _U, _V, _W)
def lattice(P, hx):                                 # the trilinear map's det J on a 6^3 lattice (what jac_cert reads): min / max |.|
    J = np.einsum("cdp,nci->nidp", _DN, P[hx]); d = np.linalg.det(np.moveaxis(J, (1, 2), (-2, -1)))
    return d.min(1) / np.abs(d).max(1)
def cell_q(P, hx): return np.minimum(np.minimum(np.minimum(margin(P, hx), hs.corner_metrics(P, hx).sj.min(1)), 5.0 * ratio(P, hx)), 5.0 * lattice(P, hx))
import multiprocessing as _mp
_CH = 100000
def _scan(lo):                                      # one chunk: twist margin, corner sj, trilinear lattice det
    hx = H[lo:lo + _CH]
    return margin(X, hx), hs.corner_metrics(X, hx).sj.min(1), lattice(X, hx)
def scan_all():
    with _mp.get_context("fork").Pool(int(__import__("os").environ.get("NPROC", "32"))) as p_:
        R_ = p_.map(_scan, range(0, len(H), _CH), chunksize=1)
    return [np.concatenate([r[i] for r in R_]) for i in range(3)]
mg, sj_, la_ = scan_all()
tw = np.flatnonzero((mg <= 0) | (sj_ <= 0) | (la_ <= 0)).tolist()
print("twisted or inverted cells: %d %s (%.0fs)" % (len(tw), tw[:10], time.time() - t0), flush=True)
if not tw: pickle.dump(D, open(sys.argv[2], "wb")); sys.exit(0)
bnode = np.zeros(len(X), bool); bf = hexmesh.boundary_faces(m) if hasattr(hexmesh, "boundary_faces") else None
FF = H[:, FPT].reshape(-1, 4); k_ = np.sort(FF, 1); kv = np.ascontiguousarray(k_).view(np.dtype((np.void, k_.dtype.itemsize * 4))).ravel()
u_, cnt = np.unique(kv, return_counts=True); once = np.isin(kv, u_[cnt == 1]); bnode[np.unique(FF[once])] = True
_sf = np.repeat(np.asarray(m.element_tags.to_dense()) == "solid", 6); _o = np.argsort(kv, kind="stable"); _kv = kv[_o]
_i = np.flatnonzero((_kv[1:] == _kv[:-1]) & (_sf[_o][1:] != _sf[_o][:-1]))
bnode[np.unique(FF[_o[_i]])] = True                   # the fluid | solid walls stay where they are too
vo = np.argsort(H.ravel(), kind="stable"); vs_ = np.searchsorted(H.ravel()[vo], np.arange(len(X) + 1))
def cells_at(vs): return np.unique(np.concatenate([vo[vs_[v]:vs_[v + 1]] // 8 for v in vs]))
def solve(cs, Xc):
    """twisted cells cs solved together: their interior nodes, then rings round them, until every touched cell is positive."""
    for ring in range(4):
        free = set(int(v) for c in cs for v in H[c] if not bnode[v])
        for _ in range(ring): free |= set(int(v) for v in np.unique(H[cells_at(sorted(free))]) if not bnode[v])
        free = np.array(sorted(free))
        if not len(free): break
        cl = cells_at(free); ln = np.unique(H[cl]); loc = np.searchsorted(ln, H[cl]); fi = np.searchsorted(ln, free)
        XL = Xc[ln].copy(); x0 = Xc[free].ravel().copy(); scale = np.median(np.linalg.norm(Xc[H[cl, 0]] - Xc[H[cl, 6]], axis=1))
        def place(z):
            P = XL.copy(); P[fi] = x0.reshape(-1, 3) + scale * z.reshape(-1, 3); return P
        K_ = 40.0
        def f(z):
            qv = cell_q(place(z), loc); return np.log(np.exp(-K_ * qv).sum()) / K_
        # gradient from local differences: moving free node i changes only the cells around it, so one batched
        # cell_q over every (free node, incident cell) pair per axis gives the whole gradient
        inc = [(j, c) for j in range(len(fi)) for c in np.flatnonzero((loc == fi[j]).any(1))]
        IJ = np.array([p[0] for p in inc]); IC = np.array([p[1] for p in inc]); IK = (loc[IC] == fi[IJ][:, None])
        EPS = 1e-6
        def fg(z):
            P = place(z); qv = cell_q(P, loc); m_ = qv.min(); w = np.exp(-K_ * (qv - m_)); S = w.sum()
            g = np.zeros(len(fi) * 3)
            for d in range(3):
                Pc = P[loc[IC]].copy(); Pc[IK, d] += EPS * scale
                qn = cell_q(Pc.reshape(-1, 3), np.arange(len(IC) * 8).reshape(-1, 8))
                dS = np.zeros(len(fi)); np.add.at(dS, IJ, np.exp(-K_ * (qn - m_)) - w[IC])
                g[np.arange(len(fi)) * 3 + d] = np.log1p(dS / S) / K_ / EPS
            return np.log(S) / K_ - m_, g          # = log(sum exp(-K q)) / K, the smooth max of -q
        q0 = cell_q(XL, loc).min(); _t = time.time(); how = "lbfgs"
        _dd = os.environ.get("UT_DUMP") or ("utdump" if os.path.isdir("utdump") else "")
        if _dd:
            pickle.dump(dict(cs=list(cs), XL=XL, loc=loc, fi=fi, x0=x0, scale=scale, free=free), open(os.path.join(_dd, "g%d_r%d.pkl" % (cs[0], ring)), "wb"))
            if os.environ.get("UT_DUMPONLY"): return None, None, None, "dumped"
        r = minimize(fg, np.zeros_like(x0), jac=True, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=6000))
        PL = place(r.x); q1 = cell_q(PL, loc).min()
        how = "lbfgs %d it" % r.nit
        if q1 <= 0.0 and len(free) <= 60:                 # a small stubborn patch: the derivative-free search as before
            r = minimize(f, r.x, method="Powell", options=dict(maxiter=20000, xtol=1e-4, ftol=1e-7))
            PL = place(r.x); q1 = cell_q(PL, loc).min(); how += " + powell %d fev" % r.nfev
        msg = "  cells %s ring %d: %d free nodes, %d cells, min(twist, sj) %.4f -> %.4f [%s, %.0fs]" % (list(cs), ring, len(free), len(cl), q0, q1, how, time.time() - _t)
        if q1 > 0.0: return free, PL[fi], cl, msg
    return None, None, None, msg


def groups(cells):
    """twisted cells within two node rings of each other are one problem (their patches would overlap)."""
    cells = [c for c in cells if cell_q(X, H[[c]])[0] <= 0]; par = {c: c for c in cells}
    def fd(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    near = {c: set(cells_at(np.unique(H[cells_at(H[c])])).tolist()) for c in cells}
    for a in cells:
        for b in cells:
            if a < b and b in near[a]: par[fd(a)] = fd(b)
    g = collections.defaultdict(list)
    for c in cells: g[fd(c)].append(c)
    return list(g.values())


import collections, os, multiprocessing as mp
G = groups(tw); NPROC = min(int(os.environ.get("NPROC", "32")), max(len(G), 1))
print("%d groups of twisted cells, %d workers" % (len(G), NPROC), flush=True)
def _run(i): return solve(G[i], X)
with mp.get_context("fork").Pool(NPROC) as pool: RES = pool.map(_run, range(len(G)), chunksize=1)
left = []
for cs, (free, Pf, cl, msg) in zip(G, RES):
    if free is not None:
        old = X[free].copy(); X[free] = Pf
        if cell_q(X, H[cl]).min() > 0: print(msg + " (%.0fs)" % (time.time() - t0), flush=True); continue
        X[free] = old
    free, Pf, cl, msg = solve(cs, X)                                  # failed, or overlapped a group applied before it: serially
    print(msg + " [serial] (%.0fs)" % (time.time() - t0), flush=True)
    if free is not None: X[free] = Pf
    else: left.extend(cs)
m.points[:] = X
mg, sj, la = scan_all(); print("lattice-folded cells after: %d (min %.2e)" % ((la <= 0).sum(), la.min()), flush=True)
print("after: twisted %d, corner sj min %.4f, inverted %d; unresolved %s (%.0fs)" % ((mg <= 0).sum(), sj.min(), (sj <= 0).sum(), left, time.time() - t0), flush=True)
pickle.dump(D, open(sys.argv[2], "wb"))
