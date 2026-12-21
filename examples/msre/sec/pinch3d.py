"""Pinch edges of the 3D stack, combinatorially: every band as min(layers, 2) layers of hexes over the section, a loop's
cells collapsed (its pairs merged) on every plane where no adjacent layer is pillowed in it -- so a cup is the layer whose
two planes differ, a wedge, exactly as build3d_r3 builds it.  An edge with 4+ pillow faces (bl_pillow's classes: solid,
the fluid BL groups, the no-BL rim) is a pinch; each is reported with the cup (loop, band) whose wedge touches it.
usage: python pinch3d.py fullsec2.pkl fullmat3.pkl bandcup3.pkl rimnobl.pkl"""
import sys, pickle, collections
import numpy as np

BANDS_UP = ["KN", "J", "I", "H", "F0", "F1", "F2", "F3", "E", "D", "C", "B", "A"]
NLAY = dict({b: 1 for b in BANDS_UP}, B=2, KN=2, core_lo=2, core=2, hi=2, U1a=2, U1b=2, U2=2)
SEQ = BANDS_UP + ["core_lo", "core", "hi", "U1a", "U1b", "U2"]
BLG = {"A": 3, "B": 4, "C": 1, "D": 1, "E": 2, "F3": 3, "F2": 3, "F1": 3, "F0": 3, "core_lo": 2, "core": 1, "hi": 1, "U1a": 1, "U1b": 1, "U2": 1}
NOPIL = 9
_SIDES = [(0, 1), (1, 2), (2, 3), (3, 0)]


def pinches(Q, REG, loops, nobl):
    Q = np.asarray(Q); NQ = len(Q); NV = int(Q.max()) + 1
    LAY = [b for b in SEQ for _ in range(NLAY[b])]; NL = len(LAY)
    need = np.array([[b in L["bands"] for L in loops] for b in LAY], bool).reshape(NL, len(loops))
    col = np.ones((NL + 1, len(loops)), bool); col[:-1] &= ~need; col[1:] &= ~need
    pairs = [np.asarray(L["pairs"], np.int64).reshape(-1, 2) for L in loops]
    cells = [np.array([k for k, _ in L["cells"]], np.int64) for L in loops]
    rep = np.empty((NL + 1, NV), np.int64)
    for p in range(NL + 1):
        r = np.arange(NV)
        for l in np.flatnonzero(col[p]): r[pairs[l][:, 1]] = pairs[l][:, 0]
        for _ in range(12): r = r[r]
        rep[p] = r
    cup_of = {}                                           # (layer, quad) -> loop whose cup this wedge is
    for l in range(len(loops)):
        for j in np.flatnonzero(col[:-1, l] != col[1:, l]):
            for k in cells[l]: cup_of[(int(j), int(k))] = l
    HB, HT, HJ, HK, HC = [], [], [], [], []
    for j, b in enumerate(LAY):
        R = np.asarray(REG[b]); k = np.flatnonzero(R >= 0)
        bot = rep[j][Q[k]] + j * NV; top = rep[j + 1][Q[k]] + (j + 1) * NV
        nb = np.array([len(set(x)) for x in bot]); nt = np.array([len(set(x)) for x in top])
        keep = (nb >= 3) | (nt >= 3)
        c = np.where(R[k] == 1, np.where(nobl[k], NOPIL, BLG.get(b, 4)), -1)
        HB.append(bot[keep]); HT.append(top[keep]); HJ.append(np.full(keep.sum(), j)); HK.append(k[keep]); HC.append(c[keep])
    HB = np.concatenate(HB); HT = np.concatenate(HT); HJ = np.concatenate(HJ); HK = np.concatenate(HK); HC = np.concatenate(HC)
    NH = len(HB)
    faces = [HB, HT] + [np.stack([HB[:, a], HB[:, c_], HT[:, c_], HT[:, a]], 1) for a, c_ in _SIDES]
    F = np.concatenate(faces); FH = np.tile(np.arange(NH), 6)
    Fs = np.sort(F, 1); dup = np.c_[np.zeros(len(Fs), bool), Fs[:, 1:] == Fs[:, :-1]]
    ok = (~dup).sum(1) >= 3
    key = np.where(dup, -1, Fs); key.sort(1); key = key[ok]; Fo = F[ok]; FH = FH[ok]
    kv = np.ascontiguousarray(key).view(np.dtype((np.void, 32))).ravel()
    o = np.argsort(kv, kind="stable"); kv = kv[o]
    s = np.flatnonzero(kv[1:] == kv[:-1])
    nm = np.zeros(len(kv), int); np.add.at(nm, s, 1); np.add.at(nm, s + 1, 1)
    n_nonman = int((np.bincount(np.searchsorted(np.unique(kv), kv)) > 2).sum())
    fa, fb = o[s], o[s + 1]; ha, hb = FH[fa], FH[fb]
    ca, cb = HC[ha], HC[hb]
    pil = (ca != cb) & (((ca >= 1) & (ca <= 4)) | ((cb >= 1) & (cb <= 4)))
    Fp = Fo[fa[pil]]
    E = np.concatenate([Fp[:, [a, c_]] for a, c_ in _SIDES]); E = E[E[:, 0] != E[:, 1]]; E.sort(1)
    ue, cnt = np.unique(E, axis=0, return_counts=True)
    pin = ue[cnt >= 4]
    # hexes around each pinch edge, and the cups among them
    vh = collections.defaultdict(list)
    allv = np.c_[HB, HT]
    pv = set(pin.ravel().tolist())
    for h in np.flatnonzero(np.isin(allv, list(pv)).any(1)):
        for v in set(allv[h].tolist()) & pv: vh[v].append(h)
    out = []
    for u, v in pin:
        hs = sorted(set(vh[u]) & set(vh[v]))
        cups = sorted({(cup_of[(int(HJ[h]), int(HK[h]))], LAY[HJ[h]]) for h in hs if (int(HJ[h]), int(HK[h])) in cup_of})
        if not cups:                                      # a loop collapsed flat on this plane (no wedge left to see) whose nodes merge onto the edge
            p = int(u) // NV; ends = {int(u) % NV, int(v) % NV}
            for l in np.flatnonzero(col[p]):
                if ends & set(rep[p][pairs[l].ravel()].tolist()):
                    cups += [(int(l), LAY[j]) for j in (p - 1, p) if 0 <= j < NL and LAY[j] not in loops[l]["bands"]]
            cups = sorted(set(cups))
        out.append(dict(edge=(int(u), int(v)), plane=(int(u) // NV, int(v) // NV), nodes=(int(u) % NV, int(v) % NV),
                        hexes=[(LAY[HJ[h]], int(HK[h]), int(HC[h])) for h in hs], cups=cups))
    return out, n_nonman, NH


LVI = dict(top=0, AB=1, BC=2, CD=3, DE=4, EF=5, F3F2=6, F2F1=7, F1F0=8, F0H=9, HI=10, IJ=11, JK=12, KN=13)
LEVNAME = {"A": ("AB", "top"), "B": ("BC", "AB"), "C": ("CD", "BC"), "D": ("DE", "CD"), "E": ("EF", "DE"), "F3": ("F3F2", "EF"),
           "F2": ("F2F1", "F3F2"), "F1": ("F1F0", "F2F1"), "F0": ("F0H", "F1F0"), "H": ("HI", "F0H"), "I": ("IJ", "HI"),
           "J": ("JK", "IJ"), "KN": ("KN", "JK")}
BLEV = dict({b: (LVI[lo], LVI[hi]) for b, (lo, hi) in LEVNAME.items()}, core_lo=(0, 0), core=(0, 0), hi=(0, 14), U1a=(14, 14), U1b=(14, 14), U2=(14, 14))
BZ = dict(KN=(206.5, 313.24), J=(313.24, 319.0), I=(319.0, 322.39), H=(322.39, 333.5), F0=(333.5, 335.09), F1=(335.09, 336.67),
          F2=(336.67, 346.2), F3=(346.2, 347.79), E=(347.79, 350.33), D=(350.33, 362.07), C=(362.07, 373.19), B=(373.19, 398.59),
          A=(398.59, 411.29), core_lo=(411.29, 434.4), core=(434.4, 1900.0), hi=(1900.0, 2000.0), U1a=(2000.0, 2030.0),
          U1b=(2030.0, 2042.0), U2=(2042.0, 2060.0))                      # the stack's band planes (r3 stack_raw, regular quads)
FACES8 = np.array([(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])


class StackModel:
    """the stack as hexes over the section (min(layers, 2) per band, cups as wedges, x/y from each plane's section level,
    z from the band planes); classes as bl_pillow: -1 solid, 1..4 the fluid BL group, 9 the no-BL rim."""
    def __init__(self, Q, XL, REG, loops, nobl):
        Q = np.asarray(Q); NV = int(Q.max()) + 1; self.NV = NV
        LAY = [b for b in SEQ for _ in range(NLAY[b])]; NL = len(LAY); self.LAY = LAY
        need = np.array([[b in L["bands"] for L in loops] for b in LAY], bool).reshape(NL, len(loops))
        col = np.ones((NL + 1, len(loops)), bool); col[:-1] &= ~need; col[1:] &= ~need
        pairs = [np.asarray(L["pairs"], np.int64).reshape(-1, 2) for L in loops]
        rep = np.empty((NL + 1, NV), np.int64)
        for p in range(NL + 1):
            r = np.arange(NV)
            for l in np.flatnonzero(col[p]): r[pairs[l][:, 1]] = pairs[l][:, 0]
            for _ in range(12): r = r[r]
            rep[p] = r
        PX = np.zeros((NL + 1, NV, 3)); sub = collections.Counter()
        for j, b in enumerate(LAY):
            sub[b] += 1; f = sub[b] / NLAY[b]; la, lb = BLEV[b]
            PX[j + 1, :, :2] = (1 - f) * np.asarray(XL[la])[:, :2] + f * np.asarray(XL[lb])[:, :2]
            PX[j + 1, :, 2] = (1 - f) * BZ[b][0] + f * BZ[b][1]
            if j == 0: PX[0, :, :2] = np.asarray(XL[la])[:, :2]; PX[0, :, 2] = BZ[b][0]
        G, HJ, HK, MAT = [], [], [], []
        for j, b in enumerate(LAY):
            R = np.asarray(REG[b]); k = np.flatnonzero(R >= 0)
            bot = rep[j][Q[k]] + j * NV; top = rep[j + 1][Q[k]] + (j + 1) * NV
            nb = np.array([len(set(x)) for x in bot]); nt = np.array([len(set(x)) for x in top]); keep = (nb >= 3) | (nt >= 3)
            G.append(np.c_[bot, top][keep]); HJ.append(np.full(keep.sum(), j)); HK.append(k[keep]); MAT.append(R[k][keep] == 1)
        self.G = np.concatenate(G); self.HJ = np.concatenate(HJ); self.HK = np.concatenate(HK); self.MAT = np.concatenate(MAT)
        self.HB = np.array([b for b in LAY])[self.HJ]; self.BLGH = np.array([BLG.get(b, 4) for b in LAY])[self.HJ]
        self.nobl = np.asarray(nobl, bool).copy(); NH = len(self.G); self.XYZ = PX.reshape(-1, 3)
        F = self.G[:, FACES8].reshape(-1, 4); FH = np.repeat(np.arange(NH), 6)
        Fs = np.sort(F, 1); dup = np.c_[np.zeros(len(Fs), bool), Fs[:, 1:] == Fs[:, :-1]]
        ok = (~dup).sum(1) >= 3
        key = np.where(dup, -1, Fs); key.sort(1)
        kv = np.ascontiguousarray(key).view(np.dtype((np.void, 32))).ravel()
        o = np.argsort(kv, kind="stable"); kvs = kv[o]
        s = np.flatnonzero((kvs[1:] == kvs[:-1]) & ok[o[1:]])
        nbr = -np.ones(len(F), np.int64); nbr[o[s]] = FH[o[s + 1]]; nbr[o[s + 1]] = FH[o[s]]
        single = ok.copy(); single[o[s]] = False; single[o[s + 1]] = False
        p = self.XYZ[F]; q = np.roll(p, -1, axis=1)
        Nf = np.stack([((p[:, :, 1] - q[:, :, 1]) * (p[:, :, 2] + q[:, :, 2])).sum(1), ((p[:, :, 2] - q[:, :, 2]) * (p[:, :, 0] + q[:, :, 0])).sum(1),
                       ((p[:, :, 0] - q[:, :, 0]) * (p[:, :, 1] + q[:, :, 1])).sum(1)], 1)
        Nf /= np.maximum(np.linalg.norm(Nf, axis=1), 1e-30)[:, None]
        bn = np.zeros((len(self.XYZ), 3))
        for c in range(4): np.add.at(bn, F[single, c], Nf[single])
        self.F, self.ok, self.nbr, self.Nf, self.bn = F, ok, nbr, Nf, bn
        self.onb = np.linalg.norm(bn, axis=1) > 1e-9
        o2 = np.argsort(self.G.ravel(), kind="stable"); self._vo = o2; self._vs = np.searchsorted(self.G.ravel()[o2], np.arange(len(self.XYZ) + 1))
        self.byq = collections.defaultdict(list)
        for h, k in enumerate(self.HK): self.byq[int(k)].append(h)

    def cls(self, h, mat=None, nobl=None):
        m = self.MAT[h] if mat is None else mat[h]; nb = self.nobl[self.HK[h]] if nobl is None else nobl[self.HK[h]]
        return np.where(m, np.where(nb, NOPIL, self.BLGH[h]), -1)

    def hexes_at(self, v): return np.unique(self._vo[self._vs[v]:self._vs[v + 1]] // 8)

    def node_t(self, v, cl):
        """min over pillowed groups of the best copy margin at node v (cl: class per hex, a callable h -> class array)."""
        from scipy.optimize import linprog
        hs = self.hexes_at(v); ch = cl(hs); rows = collections.defaultdict(list)
        for h, c in zip(hs, ch):
            if not 1 <= c <= 4: continue
            for i in range(6):
                sl = h * 6 + i
                if not self.ok[sl] or v not in self.F[sl]: continue
                n = self.nbr[sl]
                if n < 0 or cl(np.array([n]))[0] == c: continue
                rows[int(c)].append(-self.Nf[sl])
        t = 1.0
        for g, Nn in rows.items():
            Nn = np.unique(np.round(np.asarray(Nn), 12), axis=0)
            if len(Nn) < 2 or (Nn @ (Nn.sum(0) / max(np.linalg.norm(Nn.sum(0)), 1e-30))).min() >= 0.2: continue
            A_eq = b_eq = None
            if self.onb[v]: A_eq = np.r_[self.bn[v] / np.linalg.norm(self.bn[v]), 0.0][None]; b_eq = [0.0]
            r_ = linprog(np.r_[0.0, 0.0, 0.0, -1.0], A_ub=np.c_[-Nn, np.ones(len(Nn))], b_ub=np.zeros(len(Nn)), A_eq=A_eq, b_eq=b_eq,
                         bounds=[(-1, 1)] * 3 + [(None, 1)], method="highs")
            t = min(t, r_.x[3] if r_.status == 0 else -1.0)
        return t

    def tmin_at(self, v, cl, tmin=0.15, tmin_rim=0.25):
        """the margin a node must clear: stricter where no-BL fluid touches it (the 3D rim reads worse than the section,
        and the no-BL boundary moves there at no cost)"""
        return tmin_rim if (cl(self.hexes_at(v)) == NOPIL).any() else tmin

    def bad_nodes(self, tmin=0.15, tmin_rim=0.25):
        cl = lambda hs: self.cls(hs)
        C = self.cls(np.arange(len(self.G))); FHc = np.repeat(C, 6); nc = np.where(self.nbr >= 0, C[np.maximum(self.nbr, 0)], -99)
        pil = self.ok & (self.nbr >= 0) & (FHc >= 1) & (FHc <= 4) & (FHc != nc)
        cand = np.unique(self.F[pil].ravel())
        return [int(v) for v in cand if self.node_t(int(v), cl) <= self.tmin_at(int(v), cl, tmin, tmin_rim)]


def vertex_pinches(Q, XL, REG, loops, nobl, tmin=0.15):
    M = StackModel(Q, XL, REG, loops, nobl); bad = M.bad_nodes(tmin)
    return [dict(node=(v // M.NV, v % M.NV), x=M.XYZ[v].tolist(), hexes=[(M.HB[h], int(M.HK[h]), int(M.cls(np.array([h]))[0])) for h in M.hexes_at(v)])
            for v in bad]


if __name__ == "__main__":
    F = pickle.load(open(sys.argv[1], "rb")); REG = pickle.load(open(sys.argv[2], "rb"))["REG"]
    loops = pickle.load(open(sys.argv[3], "rb"))["loops"]
    nobl = np.asarray(pickle.load(open(sys.argv[4], "rb"))["NOBL"], bool)
    out, nn, nh = pinches(F["Q"], REG, loops, nobl)
    print("stack model: %d hexes, %d non-manifold faces, %d pinch edges" % (nh, nn, len(out)))
    print("  by band of the cup:", collections.Counter(b for o in out for _, b in o["cups"]))
    print("  without a cup:", sum(1 for o in out if not o["cups"]))
    for o in out[:6]: print("  ", o)
    vp = vertex_pinches(F["Q"], F["X"], REG, loops, nobl)
    print("vertex pinches (no copy direction): %d" % len(vp))
    print("  by bands:", collections.Counter(tuple(sorted({h[0] for h in o["hexes"]})) for o in vp).most_common(12))
    pickle.dump(vp, open("vpinch_model.pkl", "wb"))
    sys.exit(1 if out or vp else 0)
