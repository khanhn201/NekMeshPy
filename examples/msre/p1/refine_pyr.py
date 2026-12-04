"""Split the pyramid-face quads of section.pkl once along every dual chord that stays inside
the stringer-top graphite ("gr" quads, the outer RG strip excluded): no edge of a channel,
gap, bore or post quad is touched, so the channel zone and everything below are unchanged."""
import pickle, collections, sys
import numpy as np
from geom import RG

IN = sys.argv[1] if len(sys.argv) > 1 else "section.pkl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "section.pkl"
S = pickle.load(open(IN, "rb"))
X = np.array(S.X)
Q = np.array(S.quads)
lab = np.array(S.lab)
on_rg = np.abs(np.hypot(*X.T) - RG) < 1e-6
R = (lab == "gr") & ~on_rg[Q].any(1)

e2q = collections.defaultdict(list)
for qi, q in enumerate(Q):
    for a in range(4):
        e2q[frozenset((q[a], q[(a + 1) % 4]))].append((qi, a))

seen = set()
split = np.zeros((len(Q), 2), bool)          # split[q, d]: edges d, d+2 are cut
n_ok = n_bad = 0
for qi in np.where(R)[0]:
    for d in (0, 1):
        q = Q[qi]
        e0 = frozenset((q[d], q[(d + 1) % 4]))
        if e0 in seen:
            continue
        edges, quads, ok, stack = {e0}, [], True, [e0]
        while stack:
            e = stack.pop()
            if len(e2q[e]) != 2 or tuple(sorted(e)) in S.cur:
                ok = False
            for qj, a in e2q[e]:
                if not R[qj]:
                    ok = False
                    continue
                quads.append((qj, a % 2))
                qq = Q[qj]
                f = frozenset((qq[(a + 2) % 4], qq[(a + 3) % 4]))
                if f not in edges:
                    edges.add(f)
                    stack.append(f)
        seen |= edges
        if ok:
            n_ok += 1
            for qj, dd in quads:
                split[qj, dd] = True
        else:
            n_bad += 1
print("chords split %d, blocked %d" % (n_ok, n_bad))

mid = {}


def M(a, b):
    k = (min(a, b), max(a, b))
    if k not in mid:
        mid[k] = S.P(0.5 * (np.array(S.X[a]) + np.array(S.X[b])))
    return mid[k]


quads, labs = [], []
for qi, (q, l) in enumerate(zip(Q.tolist(), lab)):
    s0, s1 = split[qi]
    c0, c1, c2, c3 = q
    if s0 and s1:
        m01, m12, m23, m30 = M(c0, c1), M(c1, c2), M(c2, c3), M(c3, c0)
        cc = S.P(0.25 * (np.array(S.X[m01]) + S.X[m12] + S.X[m23] + S.X[m30]))
        new = [(c0, m01, cc, m30), (m01, c1, m12, cc), (cc, m12, c2, m23), (m30, cc, m23, c3)]
    elif s0:
        m01, m23 = M(c0, c1), M(c2, c3)
        new = [(c0, m01, m23, c3), (m01, c1, c2, m23)]
    elif s1:
        m12, m30 = M(c1, c2), M(c3, c0)
        new = [(c0, c1, m12, m30), (m30, m12, c2, c3)]
    else:
        new = [tuple(q)]
    quads += new
    labs += [l] * len(new)
S.quads, S.lab = [list(q) for q in quads], labs
print("quads %d -> %d (gr %d -> %d)" % (len(Q), len(quads), (lab == "gr").sum(), labs.count("gr")))
pickle.dump(S, open(OUT, "wb"))
