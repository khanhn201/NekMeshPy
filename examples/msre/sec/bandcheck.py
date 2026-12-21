"""every band's section quads vs the CAD section at the band's mid height: quads wholly fluid in the CAD but solid /
unmeshed in the mesh, and the reverse.  BUILD=<build3d.py path>"""
import os, sys, pickle, collections, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
V2 = "."
os.environ["RAWPOS"] = "1"
src = open(os.environ.get("BUILD", V2 + "/build3d.py")).read()
src = src[:src.index("core_lo = np.where")]
__file__ = V2 + "/build3d.py"; os.chdir(V2)
exec(src)
KP = np.load(V2 + "/comp/work/kpos.npz") if os.path.exists(V2 + "/comp/work/kpos.npz") else {nm: POS[nm] for nm, _ in LEVELS}
ZM = {"A": 404.94, "B": 385.886, "C": 367.63, "D": 356.2, "E": 349.056, "F3": 346.99, "F2": 341.44, "F1": 335.88,
      "F0": 334.29, "H": 327.94, "I": 320.69, "J": 316.12}
LV = {"A": ("AB", "top"), "B": ("BC", "AB"), "C": ("CD", "BC"), "D": ("DE", "CD"), "E": ("EF", "DE"), "F3": ("F3F2", "EF"),
      "F2": ("F2F1", "F3F2"), "F1": ("F1F0", "F2F1"), "F0": ("F0H", "F1F0"), "H": ("HI", "F0H"), "I": ("IJ", "HI"), "J": ("JK", "IJ")}


def inside(P, segs, axis=0):
    """even-odd crossings of the ray from each point in +axis."""
    o = 1 - axis
    E = np.concatenate([np.stack([s[:-1], s[1:]], 1) for s in segs])
    a, b = E[:, 0], E[:, 1]
    lo = np.minimum(a[:, o], b[:, o]); hi = np.maximum(a[:, o], b[:, o])
    cnt = np.zeros(len(P), int); W = 2.0
    pb = np.floor(P[:, o] / W).astype(int)
    eb0 = np.floor(lo / W).astype(int); eb1 = np.floor(hi / W).astype(int)
    byb = collections.defaultdict(list)
    for e in range(len(E)):
        for bb in range(eb0[e], eb1[e] + 1): byb[bb].append(e)
    for bb in np.unique(pb):
        ip = np.where(pb == bb)[0]; ie = np.array(byb.get(bb, []), int)
        if len(ie) == 0: continue
        p = P[ip]; A_, B_ = a[ie], b[ie]
        c1 = (A_[None, :, o] > p[:, None, o]) != (B_[None, :, o] > p[:, None, o])
        t = (p[:, None, o] - A_[None, :, o]) / np.where(B_[:, o] == A_[:, o], 1, B_[:, o] - A_[:, o])[None]
        xi = A_[None, :, axis] + t * (B_[None, :, axis] - A_[None, :, axis])
        cnt[ip] = (c1 & (xi > p[:, None, axis])).sum(1)
    return cnt % 2 == 1


bands = sys.argv[1].split(",") if len(sys.argv) > 1 else list(ZM)
fig, axs = plt.subplots(len(bands), 1, figsize=(14, 14 * len(bands)), squeeze=False)
for bi, b in enumerate(bands):
    X = 0.5 * (KP[LV[b][0]] + KP[LV[b][1]])
    R = band_region(b)
    C = X[Qa]; cen = C.mean(1)
    S = np.concatenate([cen[:, None]] + [(0.5 * cen + 0.5 * C[:, i])[:, None] for i in range(4)], 1).reshape(-1, 2)
    segs = pickle.load(open(V2 + "/comp/cadplane_%s.pkl" % ("%g" % ZM[b] if ZM[b] != 385.886 else "385.886"), "rb"))
    fx = inside(S, segs, 0); fy = inside(S, segs, 1)
    amb = (fx != fy).reshape(-1, 5).any(1)
    fr = fx.reshape(-1, 5).mean(1)
    cad_f = (fr == 1) & ~amb; cad_s = (fr == 0) & ~amb
    m_f = R == 1
    bad_s = cad_f & ~m_f; bad_f = cad_s & m_f
    cat = lambda k: LAB[k][0] if LAB[k][0] != "rim" else "rim_" + LAB[k][1]
    print("band %s: CAD-fluid/mesh-not %d, CAD-solid/mesh-fluid %d, ambiguous %d" % (b, bad_s.sum(), bad_f.sum(), amb.sum()))
    print("   mesh too solid:", collections.Counter(cat(k) for k in np.where(bad_s)[0]).most_common())
    print("   mesh too fluid:", collections.Counter(cat(k) for k in np.where(bad_f)[0]).most_common())
    ax = axs[bi, 0]
    from matplotlib.collections import PolyCollection
    col = np.where(m_f[:, None], [[0.78, 0.86, 0.95]], np.where((R == 0)[:, None], [[0.6, 0.6, 0.6]], [[1, 1, 1]]))
    col[bad_s] = [1, 0.6, 0]; col[bad_f] = [0.8, 0, 0.8]
    ax.add_collection(PolyCollection(C, facecolors=col, edgecolors="none"))
    for s in segs: ax.plot(s[:, 0], s[:, 1], "r-", lw=0.3)
    ax.set_xlim(-740, 740); ax.set_ylim(-740, 740); ax.set_aspect("equal")
    ax.set_title("band %s (z %.1f): orange = CAD fluid / mesh solid, magenta = CAD solid / mesh fluid" % (b, ZM[b]))
    np.save("work/bad_%s.npy" % b, np.c_[bad_s, bad_f])
fig.savefig(V2 + "/comp/bandcheck_%s.png" % "_".join(bands), dpi=60, bbox_inches="tight")
