"""build3d's three pinch tests on the section materials, read-only, with the location and whether any BL (pillowed)
fluid is involved: node contact within a band, edge contact across a plane, saddle across a plane inside one BL group.
  python b3check.py fullsec2.pkl fullmat3.pkl rimnobl.pkl"""
import sys, pickle, collections, numpy as np
from pinch3d import BLG
F = pickle.load(open(sys.argv[1], "rb")); Q = np.asarray(F["Q"]); REG = pickle.load(open(sys.argv[2], "rb"))["REG"]
NB = np.asarray(pickle.load(open(sys.argv[3], "rb"))["NOBL"], bool); X = np.asarray(F["X"][1])[:, :2]
ekey = collections.defaultdict(list); vq = collections.defaultdict(list)
for k, q in enumerate(Q):
    for a in range(4): ekey[frozenset((q[a], q[(a + 1) % 4]))].append(k)
    for v in q: vq[v].append(k)
out = collections.Counter(); where = collections.defaultdict(list)
def note(kind, band, ks, pt):
    bl = not NB[list(ks)].all(); out[(kind, band, "BL" if bl else "no-BL only")] += 1
    if bl: where[(kind, band)].append(tuple(np.round(pt, 1)))
SEQS = [["KN", "J", "I", "H", "F0", "F1", "F2", "F3", "E", "D", "C", "B", "A", "core_lo"], ["hi", "U1a", "U1b", "U2"]]
for seq in SEQS:
    for b in seq:
        Fl = np.asarray(REG[b]) == 1
        for v, ks in vq.items():
            fk = [k for k in ks if Fl[k]]
            if len(fk) < 2: continue
            comp = {k: k for k in fk}
            def find(x):
                while comp[x] != x: x = comp[x]
                return x
            for k in fk:
                for a in range(4):
                    e = frozenset((Q[k][a], Q[k][(a + 1) % 4]))
                    if v in e:
                        for k2 in ekey[e]:
                            if k2 != k and k2 in comp: comp[find(k2)] = find(k)
            if len({find(k) for k in fk}) > 1: note("node contact in band", b, fk, X[v])
    for n1, n2 in zip(seq[:-1], seq[1:]):
        A, B = np.asarray(REG[n1]), np.asarray(REG[n2])
        for e, ks in ekey.items():
            if len(ks) != 2: continue
            for x, y in (ks, ks[::-1]):
                if A[x] == 1 and B[y] == 1 and A[y] != 1 and B[x] != 1: note("edge contact across plane", n1 + "|" + n2, (x, y), X[list(e)].mean(0))
        if BLG.get(n1, 0) != BLG.get(n2, 0): continue
        for v, ks in vq.items():
            if NB[ks].any(): continue
            up = [k for k in ks if A[k] == 0 and B[k] == 1]; dn = [k for k in ks if A[k] == 1 and B[k] == 0]
            if up and dn: note("saddle across plane (one BL group)", n1 + "|" + n2, ks, X[v])
for k, n in sorted(out.items()): print("%-38s %-10s %-11s %d" % (k + (n,)))
for k, w in where.items(): print(k, w[:8], "..." if len(w) > 8 else "")
