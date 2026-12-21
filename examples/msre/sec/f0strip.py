"""F0 octagon flats coincide with the H plate edges (same CAD line), so F0 channel fluid and H fluid touch along an edge.
Rule: the F0 solid steps one cell (the plate's 1 mm frame strip) into the channel at each flat: F0 quads on the channel
side of every F0|H horizontal pinch edge, extended along the flat to the strip's ends, become solid.
  python f0strip.py fullsec2.pkl fullmat3.pkl   (rewrites fullmat3.pkl)"""
import sys, pickle, collections, numpy as np
F = pickle.load(open(sys.argv[1], "rb")); Q = np.asarray(F["Q"]); D = pickle.load(open(sys.argv[2], "rb")); R = D["REG"]
ek = collections.defaultdict(list)
for k, q in enumerate(Q):
    for a in range(4): ek[frozenset((q[a], q[(a + 1) % 4]))].append(k)
E2 = np.array([ks for ks in ek.values() if len(ks) == 2])
A, B = np.asarray(R["H"]) == 1, np.asarray(R["F0"]) == 1; x, y = E2[:, 0], E2[:, 1]
m1 = A[x] & B[y] & ~A[y] & ~B[x]; m2 = A[y] & B[x] & ~A[x] & ~B[y]
seed = set(y[m1].tolist()) | set(x[m2].tolist())
strip = set(seed); grow = True
while grow:                                            # along the flat: F0-fluid, H-solid quads sharing a long side with the strip
    grow = False
    for k in list(strip):
        for a in range(4):
            for j in ek[frozenset((Q[k][a], Q[k][(a + 1) % 4]))]:
                if j not in strip and B[j] and not A[j] and any(A[i] and not B[i] for b_ in range(4) for i in ek[frozenset((Q[j][b_], Q[j][(b_ + 1) % 4]))] if i != j):
                    strip.add(j); grow = True
R["F0"] = np.asarray(R["F0"]).copy(); R["F0"][list(strip)] = 0
print("F0|H pinch edges %d -> F0 quads made solid: %d" % (int(m1.sum() + m2.sum()), len(strip)))
pickle.dump(D, open(sys.argv[2], "wb"))
