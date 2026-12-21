"""2D checks before a 3D run (seconds, not hours): what the stack would only show at bl / build time.
  - material pinches per band (bl_pillow's pillow-face count, and fluid alternation round a node), and across
    consecutive bands (horizontal pinch edges);
  - cups in thin bands (bandcup loops whose collapse sits in a band under 6 mm at their cells, band_thick.pkl);
  - inverted section quads on any level.
  python preflight.py [fullsec2.pkl fullmat2.pkl bandcup2.pkl rimnobl.pkl]   exit 1 on any defect"""
import pickle, sys, os, collections, numpy as np
fs, fm, bc, nb = (sys.argv[1:5] + ["fullsec2.pkl", "fullmat2.pkl", "bandcup2.pkl", "rimnobl.pkl"][len(sys.argv) - 1:])[:4]
F = pickle.load(open(fs, "rb")); Q = np.asarray(F["Q"]); REG = pickle.load(open(fm, "rb"))["REG"]
NOBL = pickle.load(open(nb, "rb"))["NOBL"] if os.path.exists(nb) else np.zeros(len(Q), bool)
SEQ = ["KN", "J", "I", "H", "F0", "F1", "F2", "F3", "E", "D", "C", "B", "A", "core_lo", "core", "hi", "U1a", "U1b", "U2"]
bad = 0
for li, x in F["X"].items():
    p = x[Q]; s = []
    for a in range(4):
        u = p[:, (a + 1) % 4] - p[:, a]; w = p[:, a - 1] - p[:, a]; s.append(u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0])
    n = int((np.min(s, 0) <= 0).sum())
    if n: print("level %s: %d inverted quads" % (li, n)); bad += n
vq = collections.defaultdict(list)
for k, q in enumerate(Q):
    for a in range(4): vq[q[a]].append((k, a))
FAN = {}
for v, ka in vq.items():
    nxt = {}
    for k, a in ka:
        q = Q[k]; nxt[q[(a + 1) % 4]] = (k, q[a - 1])
    st = set(nxt) - {w for _, w in nxt.values()}; cur = next(iter(st)) if st else next(iter(nxt)); out = []
    while cur in nxt and len(out) < len(nxt):
        k, cur = nxt[cur]; out.append(k)
    FAN[v] = (np.array(out), bool(st))
cls = lambda R: np.where(R == 1, np.where(NOBL, 9, 1), -1)
for b in SEQ:
    c = cls(REG[b]); n = 0
    for v, (ks, op) in FAN.items():
        s = c[ks]
        if (s > 0).sum() < 2: continue
        t = (s != np.roll(s, -1)) & ((s == 1) | (np.roll(s, -1) == 1)); f = s > 0; u = f != np.roll(f, -1)
        cnt = max(int(t[:-1].sum()), int(u[:-1].sum()) + 2 * int(f[0] and f[-1] and u[:-1].any())) if op else max(int(t.sum()), int(u.sum()))
        n += cnt >= 4
    if n: print("band %-7s: %d vertical pinch nodes" % (b, n)); bad += n
ek = collections.defaultdict(list)
for k, q in enumerate(Q):
    for a in range(4): ek[frozenset((q[a], q[(a + 1) % 4]))].append(k)
E2 = np.array([ks for ks in ek.values() if len(ks) == 2])
for lo, hi in zip(SEQ[:-1], SEQ[1:]):
    A, B = REG[lo] == 1, REG[hi] == 1; x, y = E2[:, 0], E2[:, 1]
    pil = ~(NOBL[x] & NOBL[y])                         # no-BL fluid on both sides: nothing is pillowed across the contact
    n = int(((A[x] & B[y] & ~A[y] & ~B[x]) & pil).sum() + ((A[y] & B[x] & ~A[x] & ~B[y]) & pil).sum())
    if n: print("bands %s|%s: %d horizontal pinch edges" % (lo, hi, n)); bad += n
if os.path.exists(bc) and os.path.exists("band_thick.pkl"):
    L = pickle.load(open(bc, "rb"))["loops"]; BT = pickle.load(open("band_thick.pkl", "rb")); n = 0
    for l in L:
        ks = np.array([k for k, _ in l["cells"]])
        for i, b in enumerate(SEQ):
            if b in l["bands"] or b not in BT: continue
            if {SEQ[j] for j in (i - 1, i + 1) if 0 <= j < len(SEQ)} & set(l["bands"]) and BT[b][ks].min() < 6.0: n += 1
    if n: print("cups in bands under 6 mm: %d" % n); bad += n
if os.path.exists(bc):                                 # the stack itself, cups as wedges (pinch3d): what bl_pillow will see
    from pinch3d import pinches
    _nb = np.asarray(pickle.load(open(sys.argv[4], "rb"))["NOBL"], bool) if len(sys.argv) > 4 else np.zeros(len(Q), bool)
    out_, nn_, _ = pinches(Q, REG, pickle.load(open(bc, "rb"))["loops"], _nb)
    if out_ or nn_: print("stack model: %d pinch edges, %d non-manifold faces" % (len(out_), nn_)); bad += len(out_) + nn_
    from noisland import islands
    from pinch3d import StackModel
    si_, fi_ = islands(StackModel(Q, F["X"], REG, pickle.load(open(bc, "rb"))["loops"], _nb))
    if si_ or fi_: print("stack model: %d solid islands, %d sealed fluid pockets" % (len(si_), len(fi_))); bad += len(si_) + len(fi_)
    from pinch3d import vertex_pinches
    vp_ = vertex_pinches(Q, F["X"], REG, pickle.load(open(bc, "rb"))["loops"], _nb)
    if vp_: print("stack model: %d nodes with no BL copy direction" % len(vp_)); bad += len(vp_)
print("preflight: %s" % ("clean" if not bad else "%d defects" % bad))
sys.exit(1 if bad else 0)
