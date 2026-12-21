"""One fluid region and one solid region in the stack: a solid piece not attached to the main graphite body turns fluid,
a fluid pocket sealed off from the rest (not reaching the stack's top or bottom, where the heads continue it) turns
solid.  Connectivity through faces on pinch3d.StackModel (cups as wedges).
usage: python noisland.py fullsec2.pkl fullmat3.pkl bandcup3.pkl rimnobl.pkl  -> rewrites fullmat3.pkl"""
import sys, pickle, collections
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from pinch3d import StackModel


def regions(M):
    FH = np.repeat(np.arange(len(M.G)), 6); nb = M.nbr; ok = nb >= 0
    out = {}
    for name, msk in (("fluid", M.MAT), ("solid", ~M.MAT)):
        e = ok & msk[FH] & msk[np.maximum(nb, 0)]
        A = sp.csr_matrix((np.ones(e.sum()), (FH[e], nb[e])), shape=(len(M.G),) * 2)
        _, lab = connected_components(A, directed=False); lab = np.where(msk, lab, -1)
        cnt = np.bincount(lab[msk]); out[name] = (lab, cnt)
    return out


def islands(M):
    R = regions(M); top = M.HJ == M.HJ.max(); bot = M.HJ == 0
    lab, cnt = R["solid"]; main = cnt.argmax()
    solid_isl = [np.flatnonzero(lab == c) for c in np.flatnonzero(cnt) if c != main]
    lab, cnt = R["fluid"]; main = cnt.argmax()
    fluid_isl = [np.flatnonzero(lab == c) for c in np.flatnonzero(cnt) if c != main and not ((lab == c) & (top | bot)).any()]
    return solid_isl, fluid_isl


if __name__ == "__main__":
    F = pickle.load(open(sys.argv[1], "rb")); D = pickle.load(open(sys.argv[2], "rb")); REG = D["REG"]
    loops = pickle.load(open(sys.argv[3], "rb"))["loops"]; nobl = pickle.load(open(sys.argv[4], "rb"))["NOBL"]
    M = StackModel(F["Q"], F["X"], REG, loops, nobl)
    si, fi = islands(M)
    print("solid islands: %d %s | sealed fluid pockets: %d %s" % (len(si), [len(h) for h in si], len(fi), [len(h) for h in fi]))
    ch = collections.Counter()
    for hs, val in [(h, 1) for h in si] + [(h, 0) for h in fi]:
        for h in hs:
            b = str(M.HB[h]); k = int(M.HK[h])
            if REG[b][k] != val: REG[b][k] = val; ch[(b, "fluid" if val else "solid")] += 1
    print("quads changed:", dict(ch))
    if ch: pickle.dump(D, open(sys.argv[2], "wb"))
