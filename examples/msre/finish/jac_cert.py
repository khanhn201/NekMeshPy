"""Exact element validity: det J > 0 everywhere in each hex, not only at sampled points.

usage: jac_cert.py MESH NAME     MESH a .pkl HexMesh or a .re2 (read the way Nek reads it)
       env NMAX (7), DENSE (24)
  -> NAME_jac.npz (per-hex readings), NAME_bad.vtu (every hex not proved valid, if any)

Two maps per hex:
  corner  the trilinear hex through the 8 corners: what .re2 writes for a linear mesh, and the geometry of
          nekRS's N=1 multigrid level for any mesh
  curved  the stored order-p block (order 2: what Nek rebuilds from the 'm' midpoints), when order > 1;
          every level N >= p interpolates it exactly
Each is read at the GLL lattice of every level N=1..NMAX (where nekRS evaluates it), and certified:
det J is a polynomial of degree 3p-1 per direction, and in the Bernstein basis every coefficient > 0
proves det J > 0 everywhere. A hex the bound does not prove is sampled on a DENSE^3 lattice, to tell a
real fold from a loose bound."""
import os, sys, pickle, time
from math import comb
import numpy as np
from nekmeshpy import hexmesh
from nekmeshpy.core.fields import gll_nodes, lagrange_matrix, lagrange_derivative_matrix
from nekmeshpy.core.interp import corner_indices
from nekmeshpy.core.parallel import chunk_map

NMAX = int(os.environ.get("NMAX", 7))
DENSE = int(os.environ.get("DENSE", 24))
PER = 4096


def detj(blk, p, pts):
    """det J of the order-p tensor blocks (E,(p+1)^3,3), axes (k,j,i), at the tensor product of the
    1D points pts in [0,1] (gll_nodes' interval); (E, m^3) in the same axis order."""
    g = gll_nodes(p); L = lagrange_matrix(g, pts); D = lagrange_derivative_matrix(g, pts)
    r = p + 1; b = blk.reshape(len(blk), r, r, r, 3)
    xu = np.einsum("ai,bj,ck,ekjid->ecbad", D, L, L, b, optimize=True)
    xv = np.einsum("ai,bj,ck,ekjid->ecbad", L, D, L, b, optimize=True)
    xw = np.einsum("ai,bj,ck,ekjid->ecbad", L, L, D, b, optimize=True)
    return np.sum(np.cross(xu, xv) * xw, axis=-1).reshape(len(blk), -1)


def bernstein_inv(q):
    s = np.linspace(0, 1, q + 1)
    C = np.array([[comb(q, b) * sa ** b * (1 - sa) ** (q - b) for b in range(q + 1)] for sa in s])
    return np.linalg.inv(C)


def _chunk(st, lo, hi):
    blk, p = st["blk"][lo:hi], st["p"]
    levels = [n for n in range(1, NMAX + 1) if n >= p or p == 1]
    ratio = np.empty((hi - lo, len(levels)))
    big = np.full(hi - lo, -np.inf)
    for c, n in enumerate(levels):
        d = detj(blk, p, gll_nodes(n))
        ratio[:, c] = d.min(1); big = np.maximum(big, np.abs(d).max(1))
    q = 3 * p - 1; m = q + 1
    v = detj(blk, p, np.linspace(0, 1, m)).reshape(-1, m, m, m)
    Ci = st["Ci"]
    coef = np.einsum("ck,bj,ai,ekji->ecba", Ci, Ci, Ci, v, optimize=True).reshape(len(blk), -1)
    big = np.maximum(big, np.abs(v).reshape(len(blk), -1).max(1))
    lb = coef.min(1)
    dense = np.full(hi - lo, np.nan)
    un = np.where(lb <= 0)[0]
    for i in range(0, len(un), 64):
        u = un[i:i + 64]
        dense[u] = detj(blk[u], p, np.linspace(0, 1, DENSE)).min(1)
    return ratio / big[:, None], lb / big, dense / big


def check(blk, p, label, cen, etag):
    t0 = time.time()
    levels = [n for n in range(1, NMAX + 1) if n >= p or p == 1]
    parts = chunk_map(_chunk, len(blk), PER, dict(blk=blk, p=p, Ci=bernstein_inv(3 * p - 1)))
    ratio = np.concatenate([a for a, _, _ in parts]); lb = np.concatenate([b for _, b, _ in parts])
    dense = np.concatenate([c for _, _, c in parts])
    print("\n%s map (order %d), %d hexes (%.0fs)" % (label, p, len(blk), time.time() - t0))
    print("  level N : " + " ".join("%9d" % n for n in levels))
    print("  inverted: " + " ".join("%9d" % (ratio[:, c] <= 0).sum() for c in range(len(levels))))
    print("  min     : " + " ".join("%+9.2e" % ratio[:, c].min() for c in range(len(levels))))
    cert = lb > 0
    fold = np.nan_to_num(dense, nan=1.0) <= 0
    anyl = (ratio <= 0).any(1)
    print("  certified valid everywhere: %d of %d; not proved: %d (folded on the %d^3 lattice: %d, "
          "inverted at some level: %d)" % (cert.sum(), len(blk), (~cert).sum(), DENSE, fold.sum(), anyl.sum()))
    bad = np.where(~cert)[0]
    order_ = bad[np.argsort(np.nan_to_num(dense[bad], nan=1.0))]
    for e in order_[:25]:
        x, y, z = cen[e]
        print("   #%-8d %-6s r %6.1f th %6.1f z %7.1f  bound %+.2e  dense %+.2e  levels %s" % (
            e, etag[e] if etag is not None else "", np.hypot(x, y), np.degrees(np.arctan2(y, x)), z,
            lb[e], dense[e], " ".join("%+.1e" % v for v in ratio[e])))
    return ratio, lb, dense, bad


_NEK_EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
                       [0, 4], [1, 5], [2, 6], [3, 7]])


def read_re2(path):
    """corners (E,8,3) in Nek order, the order-2 tensor block Nek builds from the 'm' midpoints (faces
    and interior by Gordon-Hall from the edges), or None without curves, and nelgv."""
    with open(path, "rb") as f:
        hdr = f.read(80).decode("ascii").split()
        E, nelv = int(hdr[1]), int(hdr[3])
        f.read(4)
        el = np.fromfile(f, "<f8", E * 25).reshape(E, 25)
        nc = int(np.fromfile(f, "<f8", 1)[0])
        cr = np.fromfile(f, "<f8", nc * 8).reshape(nc, 8) if nc else np.zeros((0, 8))
    C = np.stack([el[:, 1:9], el[:, 9:17], el[:, 17:25]], axis=2)
    del el
    if not nc:
        return C, None, nelv
    ci = corner_indices(2, 3)
    ijk = np.stack([ci % 3, (ci // 3) % 3, ci // 9], axis=1)
    mid = (ijk[_NEK_EDGES[:, 0]] + ijk[_NEK_EDGES[:, 1]]) // 2
    mid_idx = mid[:, 0] + 3 * mid[:, 1] + 9 * mid[:, 2]
    blk = np.zeros((E, 27, 3))
    blk[:, ci] = C
    blk[:, mid_idx] = 0.5 * (C[:, _NEK_EDGES[:, 0]] + C[:, _NEK_EDGES[:, 1]])
    e = cr[:, 0].astype(np.int64) - 1; k = cr[:, 1].astype(np.int64) - 1
    blk[e, mid_idx[k]] = cr[:, 2:5]
    lat = np.array([(i, j, k_) for k_ in range(3) for j in range(3) for i in range(3)])
    n1 = (lat == 1).sum(1)
    for fc in np.where(n1 == 2)[0]:
        ax = int(np.where(lat[fc] != 1)[0][0]); on = lat[:, ax] == lat[fc][ax]
        blk[:, fc] = 0.5 * blk[:, on & (n1 == 1)].sum(1) - 0.25 * blk[:, on & (n1 == 0)].sum(1)
    blk[:, 13] = 0.5 * blk[:, n1 == 2].sum(1) - 0.25 * blk[:, n1 == 1].sum(1) + 0.125 * blk[:, n1 == 0].sum(1)
    print("%s: %d hexes (nelgv %d), %d 'm' curved edges" % (path, E, nelv, nc))
    return C, blk, nelv


def main_re2(path, name):
    C, blk, nelv = read_re2(path)
    cen = C.mean(1)
    etag = np.where(np.arange(len(C)) < nelv, "fluid", "solid")
    out = {}
    cb = np.empty((len(C), 8, 3)); cb[:, corner_indices(1, 3), :] = C
    r, lb, dn, bad = check(cb, 1, "corner (trilinear)", cen, etag)
    out.update(corner_levels=r, corner_bound=lb, corner_dense=dn)
    badall = set(bad.tolist())
    if blk is not None:
        r, lb, dn, bad = check(blk, 2, "curved (Nek's, from the 'm' midpoints)", cen, etag)
        out.update(curved_levels=r, curved_bound=lb, curved_dense=dn)
        badall |= set(bad.tolist())
    np.savez(name + "_jac.npz", **out)
    if badall:
        ids = np.array(sorted(badall))
        from nekmeshpy import HexMesh
        from nekmeshpy.io.writer import to_vtu
        bm = HexMesh.from_corners(C[ids].reshape(-1, 3), np.arange(8 * len(ids)).reshape(-1, 8))
        to_vtu(bm, name + "_bad.vtu")
        np.save(name + "_bad_ids.npy", ids)
        print("\n%d hexes not proved valid -> %s_bad.vtu (corners only; ids in %s_bad_ids.npy)" % (len(ids), name, name))


def main():
    if sys.argv[1].endswith(".re2"):
        return main_re2(sys.argv[1], sys.argv[2])
    m = pickle.load(open(sys.argv[1], "rb")); name = sys.argv[2]
    X = np.asarray(m.points, float); H = np.asarray(m.corners)
    cen = X[H].mean(1)
    etag = m.element_tags.to_dense() if len(m.element_tags) else None
    print("%s: %d hexes, order %d" % (sys.argv[1], m.n_hexes, m.order))
    out = {}
    cb = np.empty((m.n_hexes, 8, 3)); cb[:, corner_indices(1, 3), :] = X[H]
    r, lb, dn, bad = check(cb, 1, "corner (trilinear)", cen, etag)
    out.update(corner_levels=r, corner_bound=lb, corner_dense=dn)
    badall = set(bad.tolist())
    if m.order > 1:
        r, lb, dn, bad = check(np.asarray(hexmesh.element_blocks(m)), m.order, "curved", cen, etag)
        out.update(curved_levels=r, curved_bound=lb, curved_dense=dn)
        badall |= set(bad.tolist())
    np.savez(name + "_jac.npz", **out)
    if badall:
        ids = np.array(sorted(badall))
        from nekmeshpy.io.writer import to_vtu
        to_vtu(hexmesh.select(m, ids), name + "_bad.vtu")
        print("\n%d hexes not proved valid -> %s_bad.vtu" % (len(ids), name))


def overlap_report(path="msre_r3_o2.pkl"):
    """hexmesh.report on the order-2 mesh the .re2 came from: overlap pairs, topology, twist, N=7 scan."""
    if not os.path.exists(path):
        print("overlap report: %s not found -- NOT CHECKED" % path, flush=True)
        return
    t0 = time.time()
    m = pickle.load(open(path, "rb"))
    m = m["mesh"] if isinstance(m, dict) else m
    rep = hexmesh.report(m)
    print("\n" + rep, flush=True)
    bad = [l for l in rep.splitlines() if l.split(":")[0].strip() in ("overlapping", "pinch edges", "open edges", "hanging points", "improper")
           and not l.split(":")[1].strip().startswith("0")]
    print("overlap report: %s (%.0fs)" % ("CLEAN" if not bad else "DEFECTS " + "; ".join(bad), time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
    if os.environ.get("NO_OVERLAP_REPORT") != "1":
        overlap_report()
