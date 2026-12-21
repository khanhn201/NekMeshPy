"""Unpillow sequence (cups) on the full section for the core zone: cupstages' rail collapse on fullsec at level-0
positions, the centre block untouched (its quads carry no loop label).  A loop is collapsed only if every cell it
crosses and every cell it encloses is solid in the core band (fullmat REG["core"]), so the channels and the gap keep
all their rows.  Every pass is one cup layer in 3D.
  python fullcup.py -> fullcup.pkl (stages [(Q, X, orig)], cuts [(vmap, keep, S, pick)]), fullcup.png, fullcup.vtu"""
import pickle, collections, sys, time, numpy as np
sys.path.insert(0, "../../..")
from nekmeshpy.quadmesh.quadmesh import QuadMesh
from nekmeshpy.quadmesh.smoother import constrain as cn, smooth
t0 = time.time(); RC = 704.85
F = pickle.load(open("fullsec.pkl", "rb")); Q0 = np.asarray(F["Q"]); X0 = F["X"][0].copy(); own = F["own"]
LAB = list(F["LAB"]) if "LAB" in F else list(F["LABr"]) + [("cen",)] * int(own.sum())
REGc = pickle.load(open("fullmat.pkl", "rb"))["REG"]["core"]
R = pickle.load(open("rimmesh_s.pkl", "rb")); RIM = R["RIM"]; keys = pickle.load(open("rimkeys.pkl", "rb"))
NV = len(X0); key = [("cen",)] * NV
for v, i in F["rim_nodes"].items(): key[i] = keys[v]
onc0 = np.array([k[0] in ("V", "e") for k in key])
free0 = np.array([k[0] in ("S", "TJ", "J", "F", "M", "sp", "ctr") and len(k) > 1 and k[1] in RIM for k in key])
src = open("cup3d.py").read()
exec(src[src.index("def chords"):src.index("def smooth2d")])
src = open("cupstages.py").read()
exec(src[src.index("def nm(l):"):src.index("def push(")])


def adjacency(Q):
    em = collections.defaultdict(list)
    for k, q in enumerate(Q):
        for a in range(4): em[frozenset((q[a], q[(a + 1) % 4]))].append(k)
    nb = collections.defaultdict(set)
    for ks in em.values():
        if len(ks) == 2: nb[ks[0]].add(ks[1]); nb[ks[1]].add(ks[0])
    return nb, {k for ks in em.values() if len(ks) == 1 for k in ks}


def enclosed(Q, ring_cells, CAP=3000):
    """cells on the bounded side of a closed ring of cells; a flood past CAP cells counts as the outside."""
    nb, bnd = ADJ
    ring = set(ring_cells); starts = {x for k in ring for x in nb[k] if x not in ring}; seen = set()
    for s0 in starts:
        if s0 in seen: continue
        comp, st, hit = {s0}, [s0], False
        while st and not hit:
            x = st.pop(); hit |= x in bnd or len(comp) > CAP
            for y in nb[x]:
                if y not in ring and y not in comp: comp.add(y); st.append(y)
        seen |= comp
        if not hit: return comp
    return set()
STEPS = [("pin + channel pillows", [{"disk:ring"}, {"cpil"}])]   # junction / stringer-ring collapses leave 3 collinear kite corners
Qc, Xc, Lc, orig = Q0, X0, LAB, np.arange(len(Q0)); onc, free = onc0, free0
stages = [(Qc, Xc.copy(), orig)]; cuts = []
for name, sigs in STEPS:
    n_pass = 0
    while True:
        def match(sg):
            if sigs is None: return {"row0", "row3"} <= sg <= {"junc:ring", "junc:star", "row0", "row3", "rcell"}
            return sg in sigs
        lps = [cells for closed, cells in chords(Qc) if closed and match({nm(Lc[k]) for k, _ in cells})]; ADJ = adjacency(Qc)
        pick, usedc, usedv, wet = [], set(), set(), 0
        for cells in lps:
            cs = {k for k, _ in cells}; vs = {v for k in cs for v in Qc[k]}
            if cs & usedc or vs & usedv: continue
            en = enclosed(Qc, list(cs))
            if (REGc[orig[list(cs | en)]] != 0).any(): wet += 1; continue
            pick.append(cells); usedc |= cs; usedv |= vs
        if not pick: break
        Xold = Xc; Qo = Qc; ADJo = ADJ
        Qc, Xc, keep, vmap = collapse(Qc, Xc, pick); Lc = [Lc[k] for k in keep]; n_pass += 1
        newk = -np.ones(len(Qo), int); newk[keep] = np.arange(len(keep))
        S = set()
        ADJ = ADJo
        for cells in pick: S |= {int(newk[k]) for k in enclosed(Qo, [k for k, _ in cells])}
        S.discard(-1)
        nn = len(Xc); on2 = np.zeros(nn, bool); fr2 = np.ones(nn, bool); acc = collections.defaultdict(list)
        for v in range(len(vmap)):
            w = vmap[v]
            if w < 0: continue
            on2[w] |= onc[v]; fr2[w] &= free[v]
            if onc[v]: acc[w].append(Xold[v])
        for w, ps in acc.items(): Xc[w] = np.mean(ps, 0)
        onc, free = on2, fr2 & ~on2
        Xc = smooth2(Qc, Xc, free)
        orig = orig[keep]
        sj = csj(Xc, Qc)
        print("%-24s pass %d: %4d loops (%d skipped: not solid in the core) -> %5d quads, enclosed %d | inverted %d, min sj %.3f (%.0fs)" % (
            name, n_pass, len(pick), wet, len(Qc), len(S), (sj <= 0).sum(), sj.min(), time.time() - t0), flush=True)
        stages.append((Qc, Xc.copy(), orig)); cuts.append((vmap, keep, S, pick))
pickle.dump(dict(stages=stages, cuts=cuts), open("fullcup.pkl", "wb"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
fig, axs = plt.subplots(2, len(stages), figsize=(7 * len(stages), 14))
for col, (Qs, Xs, og) in enumerate(stages):
    sj = csj(Xs, Qs); rg = REGc[og]
    for row, (x0, x1, y0, y1) in enumerate([(330, 710, 330, 710), (60, 260, 60, 260)]):
        ax = axs[row, col]
        ax.add_collection(PolyCollection(Xs[Qs], facecolors=np.where(sj <= 0, "r", np.where(rg == 1, "#6baed6", "0.75")), edgecolors="k", linewidths=0.3))
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
        if row == 0: ax.set_title("stage %d: %d quads, inverted %d (core band: fluid blue)" % (col, len(Qs), (sj <= 0).sum()), fontsize=12)
fig.savefig("fullcup.png", dpi=45, bbox_inches="tight")
Qs, Xs, og = stages[-1]
with open("fullcup.vtu", "w") as fh:
    fh.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" version="0.1"><UnstructuredGrid><Piece NumberOfPoints="%d" NumberOfCells="%d">\n' % (len(Xs), len(Qs)))
    fh.write('<Points><DataArray type="Float32" NumberOfComponents="3" format="ascii">%s</DataArray></Points>\n' % " ".join("%.4f %.4f 0" % tuple(p) for p in Xs))
    fh.write('<Cells><DataArray type="Int64" Name="connectivity" format="ascii">%s</DataArray>' % " ".join(map(str, Qs.ravel())))
    fh.write('<DataArray type="Int64" Name="offsets" format="ascii">%s</DataArray>' % " ".join(str(4 * (k + 1)) for k in range(len(Qs))))
    fh.write('<DataArray type="UInt8" Name="types" format="ascii">%s</DataArray></Cells>\n' % " ".join(["9"] * len(Qs)))
    fh.write('<CellData><DataArray type="Float32" Name="sj" format="ascii">%s</DataArray><DataArray type="Int32" Name="core_fluid" format="ascii">%s</DataArray></CellData>\n'
             % (" ".join("%.4f" % s for s in csj(Xs, Qs)), " ".join(str(int(r)) for r in REGc[og])))
    fh.write('</Piece></UnstructuredGrid></VTKFile>\n')
print("done (%.0fs)" % (time.time() - t0))
