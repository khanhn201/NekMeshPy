"""Hex smoother kernels: the corner shape metric, its objective and analytic gradient, the
element-shrink Laplace, the optimizer, and the schedules that string them together.

Every quantity is read off the 3x3 corner Jacobian ``J = [a b c]`` of a hex corner -- ``a``,
``b``, ``c`` the three edge vectors leaving it, ordered right-handed (the order
:func:`nekmeshpy.hexmesh.quality.corner_scaled_jacobian` uses), so ``det J > 0`` on a valid
corner.  With ``A = |a|^2``, ``B = |b|^2``, ``C = |c|^2`` and ``g = det J = (a x b) . c``:

Signed scaled Jacobian::

    s = g / (|a| |b| |c|)  in [-1, 1],  1 only for three orthogonal edges

Shape metric (Knupp's mean-ratio shape measure ``eta = |J|_F^2 / (3 det J^(2/3))`` to the power
``d = 3``)::

    phi = eta^3 = ((A + B + C) / 3)^3 / g^2 = K / s^2,   K = ((A + B + C) / 3)^3 / (A B C) >= 1

``phi >= 1`` with equality only for a *cube* corner: ``K = 1`` needs three equal edges (AM-GM)
and ``s^2 = 1`` three orthogonal ones.  It is the exact continuation of the quad metric, which
is ``eta^2 = (A + B)^2 / (4 |a x b|^2) = K / s^2`` at ``d = 2``: invariant to scale, rotation and
translation, a ``1/s^2`` wall at a zero Jacobian, and orientation-blind -- so inversion is the
same separate, signed penalty ``kappa * max(0, eps - s)``, and the barrier-free
``phi_d = K c / s_d^2`` (``s_d = (s + sqrt(s^2 + 4 delta^2)) / 2``, ``c = s_d(1)^2``) carries over
unchanged, as do :data:`KAPPA`, :data:`EPS` and :data:`DELTA`.  The condition-number form
``|J|_F^2 |J^-1|_F^2 / 9`` would also score 1 only at a cube, but its gradient needs the adjugate
and it no longer reduces to the quad metric; ``eta^3`` keeps the two smoothers one family.

The objective is the **sum** over hexes of the corner mean (``1/8``) of
``w (phi - 1) + kappa max(0, eps - s)``; a vertex's gradient involves only its incident hexes.

The native stages are linear: they read corners, never high-order nodes.  A curved mesh given to
:func:`run_schedule` has them run on its straight-sided shadow
(:func:`nekmeshpy.hexmesh.smoother.highorder.linearize`) and the curved nodes follow the vertices
(:func:`~nekmeshpy.hexmesh.smoother.highorder.carry`); the ``tmop`` stage runs on the curved mesh itself.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from ..._typing import BoolArray, FloatArray, IntArray, PointArray
from ...core.smoother import descent, metric
from ...core.smoother import quality as _quality
from ...core.smoother.metric import DELTA, EPS, KAPPA, CornerMetrics
from ...core.smoother.quality import ShapeStats
from ...core.smoother.schedule import (
    Method,
    Registry,
    Schedule,
    StageLog,
    run_carried,
    suggest_schedule,
    untangle_schedule,
    user_schedule,
)
from ...quadmesh.smoother import smooth as _qs
from ..hexmesh import HexMesh
from ..query import boundary_face_ids, element_blocks
from . import highorder
from .constrain import (
    FROZEN,
    TANGENT,
    Resolved,
    constrain_direction,
    snap,
    vertex_length,
)

__all__ = ["KAPPA", "EPS", "DELTA", "CornerMetrics", "corner_vectors", "lattice_vectors", "corner_metrics", "objective",
           "gradient", "with_points", "Quality", "quality", "failing_elements", "StageLog", "laplace",
           "optimize", "Method", "register_method", "methods", "run_schedule", "user_schedule",
           "untangle_schedule", "suggest_schedule", "ShapeStats", "shape_stats", "hex_neighbours",
           "size_ratios", "Schedule", "tmop"]

#: Corner ``k`` -> ``[k, a-end, b-end, c-end]``: the three edge neighbours of each Nek-order hex
#: corner, ordered so ``(a x b) . c > 0`` on a valid hex (``hexmesh.quality``'s own table).
_CN = np.array([[0, 1, 3, 4], [1, 2, 0, 5], [2, 3, 1, 6], [3, 0, 2, 7],
                [4, 7, 5, 0], [5, 4, 6, 1], [6, 5, 7, 2], [7, 6, 4, 3]], dtype=np.int64)

#: The 12 hex edges as Nek-order corner pairs.
_EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
                   [0, 4], [1, 5], [2, 6], [3, 7]], dtype=np.int64)


def corner_vectors(points: PointArray, hexes: IntArray) -> tuple[PointArray, PointArray, PointArray]:
    """``(a, b, c)``, each ``(E, 8, 3)``: the three right-handed edge vectors at every hex corner."""
    P = np.asarray(points, float)
    H = np.asarray(hexes, dtype=np.int64)
    X = P[H[:, _CN.ravel()]].reshape(H.shape[0], 8, 4, 3)
    o = X[:, :, 0]
    return X[:, :, 1] - o, X[:, :, 2] - o, X[:, :, 3] - o


def _lattice_weights(n: int) -> FloatArray:
    """``(S, 3, 8)``: the ``u``, ``v``, ``w`` derivatives of the 8 trilinear shape functions (Nek corner order) at
    the ``n**3`` GLL lattice points of the unit cube.  At a corner the three tangents are exactly the corner's
    edge vectors ``(a, b, c)``, so ``n = 2`` reads the corner metric again."""
    from ...core.fields import gll_nodes
    g = gll_nodes(n - 1)
    bits = np.stack([_RS > 0, _SS > 0, _TS > 0], axis=1)                       # (8, 3)
    U = np.array([(u, v, w) for w in g for v in g for u in g])                  # (S, 3)
    f = np.where(bits[None], U[:, None, :], 1.0 - U[:, None, :])               # (S, 8, 3)
    df = np.where(bits, 1.0, -1.0)                                              # (8, 3)
    W = np.empty((len(U), 3, 8))
    for k in range(3):
        o = [j for j in range(3) if j != k]
        W[:, k] = df[None, :, k] * f[:, :, o[0]] * f[:, :, o[1]]
    return W


def lattice_vectors(points: PointArray, hexes: IntArray, n: int) -> tuple[PointArray, PointArray, PointArray]:
    """``(a, b, c)``, each ``(E, n**3, 3)``: the trilinear map's three tangents at the ``n**3`` GLL lattice points of
    every hex -- :func:`corner_vectors` read *inside* the element too.  The corner metric cannot see a hex that is
    fine at its 8 corners and nearly folded between them (a twisted face); this reading can."""
    W = _lattice_weights(n)
    X = np.asarray(points, float)[np.asarray(hexes, dtype=np.int64)]
    T = np.einsum("skc,ecd->eskd", W, X)
    return T[:, :, 0], T[:, :, 1], T[:, :, 2]


def _frames(points: PointArray, hexes: IntArray, samples: int) -> tuple[PointArray, PointArray, PointArray]:
    return corner_vectors(points, hexes) if samples < 2 else lattice_vectors(points, hexes, samples)


def corner_metrics(points: PointArray, hexes: IntArray, *, delta: float = 0.0) -> CornerMetrics:
    """``phi`` and the signed scaled Jacobian at every corner of every hex.  ``delta > 0`` returns
    the barrier-free ``phi_d = K c / s_d^2`` the optimizer descends on; the default is the exact
    metric the report prints."""
    return metric.corner_metrics(corner_vectors(points, hexes), delta=delta)


def objective(points: PointArray, hexes: IntArray, *, kappa: float = KAPPA, eps: float = EPS,
              delta: float = 0.0, weights: FloatArray | None = None, samples: int = 0) -> float:
    """``F = sum_e (1/8) sum_c [ w_e (phi - 1) + kappa max(0, eps - s) ]`` -- ``0`` only for an
    all-cube, all-positive mesh.  ``weights`` ``(E,)`` scale the *shape* term per hex (default 1;
    ``0`` makes a hex's shape irrelevant while the inversion penalty still protects it).  Divide
    by the hex count for the mean the report shows.  ``samples >= 2`` reads every term at the ``samples**3``
    lattice points of :func:`lattice_vectors` instead of the corners (still a mean per hex)."""
    m = metric.corner_metrics(_frames(points, hexes, samples), delta=delta)
    scale = 1.0 if samples < 2 else 8.0 / samples ** 3
    return scale * metric.objective_value(m, 3, kappa=kappa, eps=eps, weights=weights)


def gradient(points: PointArray, hexes: IntArray, *, kappa: float = KAPPA, eps: float = EPS,
             delta: float = 0.0, weights: FloatArray | None = None, samples: int = 0) -> PointArray:
    """Analytic ``dF/dx`` ``(P, 3)`` (the maths is in :mod:`nekmeshpy.core.smoother.metric`).  A corner's
    vertex receives ``-(da + db + dc)`` and the three edge ends ``da``, ``db``, ``dc``; with ``samples >= 2`` each
    lattice tangent's gradient goes back to the 8 corners through the shape-function derivatives."""
    if samples >= 2:
        a, b, c = lattice_vectors(points, hexes, samples)
        gs = metric.corner_gradient((a, b, c), kappa=kappa, eps=eps, delta=delta, weights=weights)
        G = np.stack(gs, axis=2) * (8.0 / samples ** 3)                         # (E, S, 3, 3)
        dX = np.einsum("skc,eskd->ecd", _lattice_weights(samples), G)
        return metric.scatter(np.asarray(points).shape[0], np.asarray(hexes, dtype=np.int64), dX)
    a, b, c = corner_vectors(points, hexes)
    gs = metric.corner_gradient((a, b, c), kappa=kappa, eps=eps, delta=delta, weights=weights)
    H = np.asarray(hexes, dtype=np.int64)
    return metric.assemble_gradient(np.asarray(points).shape[0], H[:, _CN[:, 0]],
                                    [H[:, _CN[:, j + 1]] for j in range(3)], gs)


def _require_linear(mesh: HexMesh) -> None:
    """Refuse a curved mesh, naming the routes: the native stage functions are linear."""
    if mesh.order != 1:
        raise ValueError("the native hex smoother moves vertices only and works on linear meshes; got "
                         "an order-%d mesh -- smooth its straight-sided shadow (smoother.linearize(mesh)), or "
                         "give it to run_schedule / a SmoothSession, which carry the curved nodes along"
                         % mesh.order)


def with_points(mesh: HexMesh, points: PointArray) -> HexMesh:
    """A **new** linear mesh with the shared corners moved to ``points`` ``(P, 3)``; connectivity,
    element tags and face tags ride through verbatim and ``mesh`` is untouched."""
    _require_linear(mesh)
    pts = np.asarray(points, dtype=float)
    if pts.shape != mesh.points.shape:
        raise ValueError("with_points: expected %s points, got %s" % (mesh.points.shape, pts.shape))
    return HexMesh(_qs.with_points(mesh.quad_mesh, pts), mesh.hexes, mesh.orient, None,
                   mesh.element_tags)


class Quality(NamedTuple):
    """One honest reading of a linear hex mesh.  Per-hex values are the *worst corner* of each
    hex (``sj`` its minimum, ``phi`` its maximum); the ``q`` fields are the values below which the
    worst 1%, 5% and 10% of hexes fall."""

    n_hexes: int
    n_inverted: int            # hexes with a corner whose signed scaled Jacobian is <= 0
    sj_min: float
    sj_mean: float
    sj_median: float
    sj_q01: float
    sj_q05: float
    sj_q10: float
    phi_mean: float
    phi_max: float
    objective_mean: float      # F / n_hexes, the sum objective's mean

    def __str__(self) -> str:
        return ("%d hexes: %d inverted | scaled J min %.4f mean %.4f median %.4f "
                "worst 1%%/5%%/10%% %.4f/%.4f/%.4f | phi mean %.4f max %.3e | F/hex %.4f"
                % (self.n_hexes, self.n_inverted, self.sj_min, self.sj_mean, self.sj_median,
                   self.sj_q01, self.sj_q05, self.sj_q10, self.phi_mean, self.phi_max,
                   self.objective_mean))


def quality(points: PointArray, hexes: IntArray, *, kappa: float = KAPPA, eps: float = EPS) -> Quality:
    """:class:`Quality` of the linear hex mesh ``(points, hexes)`` (corner readings)."""
    m = corner_metrics(points, hexes)
    return Quality(*_quality.reduce_corners(m, metric.objective_value(m, 3, kappa=kappa, eps=eps)))


def failing_elements(points: PointArray, hexes: IntArray, *, sj_target: float = EPS,
                     short_edge: float = 0.1) -> BoolArray:
    """``(E,)`` hexes the local stages should work on: a corner with signed scaled Jacobian below
    ``sj_target``, or an edge shorter than ``short_edge`` times the median edge."""
    return _quality.failing_mask(corner_metrics(points, hexes), _edge_lengths(points, hexes),
                                 sj_target=sj_target, short_edge=short_edge)


def _edge_lengths(points: PointArray, hexes: IntArray) -> FloatArray:
    """``(E, 12)`` edge lengths of every hex."""
    X = np.asarray(points, float)[np.asarray(hexes, dtype=np.int64)]
    return np.asarray(np.linalg.norm(X[:, _EDGES[:, 0]] - X[:, _EDGES[:, 1]], axis=2))


# Reference coordinates of the 8 Nek-order corners.  Local face f (0-based) is
# 0: s=-1, 1: r=+1, 2: s=+1, 3: r=-1, 4: t=-1, 5: t=+1 (HexMesh.FACE_POINTS).
_RS = np.array([-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0])
_SS = np.array([-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0])
_TS = np.array([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0])


def _shrunk_corners(P: PointArray, hexes: IntArray, bnd: BoolArray, w: float) -> PointArray:
    """Every hex's eight corners re-evaluated from its own trilinear map at ``+-w`` in each
    reference axis -- the element shrinks toward its centre -- except that an axis whose side is a
    boundary face keeps that side at ``+-1``, so a boundary corner is not pulled off the boundary:
    it only shrinks within it (the 3-D form of the quad rule)."""
    lo_hi = [(np.where(bnd[:, i_lo], -1.0, -w), np.where(bnd[:, i_hi], 1.0, w))
             for i_lo, i_hi in ((3, 1), (0, 2), (4, 5))]
    ref = [np.where(R[None, :] < 0, lo[:, None], hi[:, None]) for R, (lo, hi) in zip((_RS, _SS, _TS), lo_hi)]
    wt = 0.125 * ((1.0 + ref[0][:, :, None] * _RS[None, None, :])
                  * (1.0 + ref[1][:, :, None] * _SS[None, None, :])
                  * (1.0 + ref[2][:, :, None] * _TS[None, None, :]))
    return np.asarray(np.einsum("eij,ejk->eik", wt, P[hexes]))


def _elements_mask(mesh: HexMesh, elements: BoolArray | None, who: str) -> BoolArray | None:
    if elements is None:
        return None
    sel = np.asarray(elements, bool)
    if sel.shape != (mesh.n_hexes,):
        raise ValueError("%s: elements must be a (%d,) mask" % (who, mesh.n_hexes))
    return sel


def laplace(mesh: HexMesh, resolved: Resolved, *, passes: int = 3, w: float = 0.97,
            elements: BoolArray | None = None, max_sj_drop: float = 0.05, kappa: float = KAPPA,
            eps: float = EPS) -> tuple[HexMesh, StageLog]:
    """Element-shrink Laplace smoothing, the quad scheme in 3-D.

    Each pass shrinks every hex toward its own centre by ``w`` in its logical coordinates
    (``0.97`` conservative; ``1`` is a no-op), keeping a boundary face's side unshrunk across its
    own normal so boundary vertices only slide *within* the boundary, then averages each shared
    vertex over its incident hexes' shrunk corners and snaps constrained vertices back onto their
    targets with a weight ramping ``i/passes -> 1``.  ``elements`` (an ``(E,)`` mask) restricts the
    update to the vertices of those hexes, the *local* variant.

    A ``FREE`` boundary vertex (``resolve(..., boundary="free")``) takes the proposed move as is, which shrinks a
    convex boundary.  A ``TANGENT`` one (``boundary="tangent"``) keeps only the part of its move in its boundary
    patch's tangent plane (a face vertex) or along the circle through it and its two chain neighbours (an edge
    vertex); corners are frozen by ``resolve``.

    A pass is accepted only if it creates no new inverted hex and does not lower the minimum
    scaled Jacobian by more than ``max_sj_drop``; the first refused pass rolls back to the last
    accepted iterate and stops the stage, saying why.  Returns a **new** mesh and the
    :class:`StageLog`; ``mesh`` is untouched.  Linear meshes only."""
    if not 0.0 < w <= 1.0:
        raise ValueError("laplace: w must be in (0, 1], got %r" % (w,))
    if passes < 1:
        raise ValueError("laplace: passes must be >= 1, got %r" % (passes,))
    _require_linear(mesh)
    hexes = mesh.corners
    P0 = np.asarray(mesh.points, float)
    bnd = boundary_face_ids(mesh)[mesh.hexes]
    mult: FloatArray = np.bincount(hexes.ravel(), minlength=mesh.n_points).astype(float)
    sel = _elements_mask(mesh, elements, "laplace")
    method = "laplace" if sel is None else "laplace_local"
    before = quality(P0, hexes, kappa=kappa, eps=eps)
    free: BoolArray | None = None
    if sel is not None:
        if not sel.any():
            return mesh, StageLog(method, passes, 0, "no_elements", "no hex selected", before, before, ())
        free = np.zeros(mesh.n_points, bool)
        free[hexes[sel].ravel()] = True
    tangent = resolved.kind == TANGENT
    P = P0.copy()
    cur = before
    history: list[tuple[int, int, float, float]] = []
    stopped, reason, done = "completed", "all %d passes accepted" % passes, 0
    for i in range(1, passes + 1):
        sh = _shrunk_corners(P, hexes, bnd, w)
        avg = metric.scatter(mesh.n_points, hexes, sh) / mult[:, None]
        if free is not None:
            avg[~free] = P[~free]
        if tangent.any():                    # a TANGENT vertex keeps only its tangential move
            avg[tangent] = P[tangent] + constrain_direction(avg - P, P, resolved)[tangent]
        cand = snap(avg, resolved, weight=i / passes)
        got = quality(cand, hexes, kappa=kappa, eps=eps)
        if got.n_inverted > cur.n_inverted or got.sj_min < cur.sj_min - max_sj_drop:
            stopped = "rolled_back"
            reason = ("pass %d refused: inverted %d -> %d, min scaled J %.4f -> %.4f "
                      "(allowed drop %.3g)" % (i, cur.n_inverted, got.n_inverted, cur.sj_min,
                                               got.sj_min, max_sj_drop))
            break
        P, cur, done = cand, got, i
        history.append((i, cur.n_inverted, cur.sj_min, cur.objective_mean))
    if done < passes:
        # a rolled-back stage ends on a partial-weight snap: finish it, geometry comes first
        P = snap(P, resolved, 1.0)
        cur = quality(P, hexes, kappa=kappa, eps=eps)
        ref = history[-1][1] if history else before.n_inverted
        if cur.n_inverted > ref:
            reason += "; the closing full snap added inverted hexes (%d)" % cur.n_inverted
    return with_points(mesh, P), StageLog(method, passes, done, stopped, reason, before, cur,
                                          tuple(history))


def _eval(P: PointArray, hexes: IntArray, kappa: float, eps: float, delta: float,
          weights: FloatArray | None, samples: int = 0) -> tuple[float, int]:
    """``(F, n_inverted)`` over the given hexes in one pass over the corner (or lattice) metrics."""
    m = metric.corner_metrics(_frames(P, hexes, samples), delta=delta)
    f, n = metric.evaluate(m, 3, kappa=kappa, eps=eps, weights=weights)
    return (f if samples < 2 else f * 8.0 / samples ** 3), n


def optimize(mesh: HexMesh, resolved: Resolved, *, iters: int = 20, elements: BoolArray | None = None,
             alpha_max: float = 1.0, restart: str = "halve", kappa: float = KAPPA, eps: float = EPS,
             delta: float = DELTA, tol_step: float = 1e-4, tol_rel: float = 1e-6,
             weights: FloatArray | None = None, samples: int = 0) -> tuple[HexMesh, StageLog]:
    """Shape optimizer: nonlinear conjugate gradient on :func:`objective` (Fletcher-Reeves), with
    the mesh's constraints enforced **every step** -- the quad optimizer on the hex metric.

    Everything is measured in the local edge length ``l_v`` (shortest incident hex edge, frozen at
    stage start): the search direction is normalised so its largest move is one ``l_v``, and the
    line-search variable ``alpha`` is that move in edge lengths, capped at ``alpha_max``.  Each
    step projects the analytic gradient with the targets' own normals/tangents
    (:func:`~nekmeshpy.hexmesh.smoother.constrain.constrain_direction`), forms the CG direction and
    line-searches ``F(snap(x + alpha l s))`` -- the objective after the snap.  A trial that adds an
    inverted hex is never accepted, and the stage is refused if it ends with more inverted hexes
    than it began with.  The descent runs on the barrier-free metric (``delta``; ``0`` is the exact
    one, which cannot untangle); the log reports the exact metric.

    Stops on ``iters``, a step below ``tol_step`` edge lengths, a relative drop of ``F`` below
    ``tol_rel``, or a mean excess below ``1e-10``.  ``restart="halve"`` halves ``beta`` on every
    second iteration, ``"none"`` is plain Fletcher-Reeves.  ``elements`` restricts the work to the
    vertices of those hexes and the hexes touching them.  ``weights`` ``(E,)`` scale each hex's
    shape term.  ``samples >= 2`` optimises the metric on the ``samples**3`` GLL lattice inside each hex
    (:func:`lattice_vectors`) instead of its corners -- the reading that sees a twisted face -- and a trial that
    inverts any lattice point is refused.  Returns a **new** mesh and the :class:`StageLog`.  Linear meshes only."""
    if iters < 1:
        raise ValueError("optimize: iters must be >= 1, got %r" % (iters,))
    if restart not in ("halve", "none"):
        raise ValueError("optimize: restart must be 'halve' or 'none', got %r" % (restart,))
    _require_linear(mesh)
    hexes = mesh.corners
    P0 = np.asarray(mesh.points, float)
    sel = _elements_mask(mesh, elements, "optimize")
    method = "optimize" if sel is None else "optimize_local"
    before = quality(P0, hexes, kappa=kappa, eps=eps)
    use = np.ones(hexes.shape[0], bool)
    movable = resolved.kind != FROZEN
    if sel is not None:
        if not sel.any():
            return mesh, StageLog(method, iters, 0, "no_elements", "no hex selected", before, before, ())
        vmask: BoolArray = np.zeros(mesh.n_points, bool)
        vmask[hexes[sel].ravel()] = True
        movable = movable & vmask
        use = vmask[hexes].any(axis=1)
    hs = hexes[use]
    ws = None if weights is None else np.asarray(weights, float)[use]
    ell = vertex_length(P0, hexes)[:, None]
    P = snap(P0, resolved, 1.0) if sel is None else P0.copy()
    res = descent.minimize(
        P, evaluate=lambda Q: _eval(Q, hs, kappa, eps, delta, ws, samples),
        gradient=lambda X: gradient(X, hs, kappa=kappa, eps=eps, delta=delta, weights=ws, samples=samples),
        project=lambda d, X: constrain_direction(d, X, resolved), snap=lambda X: snap(X, resolved, 1.0),
        summary=lambda X: _quality.history_row(quality(X, hexes, kappa=kappa, eps=eps)),
        ell=ell, movable=movable, tangent=resolved.kind == TANGENT, n_used=max(int(use.sum()), 1),
        iters=iters, alpha_max=alpha_max, restart=restart, tol_step=tol_step, tol_rel=tol_rel)
    P, stopped, reason, done, history = res.P, res.stopped, res.reason, res.done, res.history
    P = snap(P, resolved, 1.0)
    after = quality(P, hexes, kappa=kappa, eps=eps)
    worse = after.n_inverted > before.n_inverted
    if samples >= 2:
        worse |= _eval(P, hs, kappa, eps, 0.0, None, samples)[1] > _eval(P0, hs, kappa, eps, 0.0, None, samples)[1]
    if worse:
        return mesh, StageLog(method, iters, 0, "rolled_back",
                              "ended with %d inverted hexes vs %d at the start; stage refused"
                              % (after.n_inverted, before.n_inverted), before, before, ())
    return with_points(mesh, P), StageLog(method, iters, done, stopped, reason, before, after,
                                          tuple(history))


def tmop(mesh: HexMesh, resolved: Resolved, *, designed: Any = None, **knobs: Any) -> tuple[HexMesh, StageLog]:
    """The MFEM / TMOP stage (``("tmop", {...})`` in a schedule), a thin wrapper over
    :func:`nekmeshpy.core.smoother.mfem.tmop`: ``resolved`` is mapped to essential components (frozen: all;
    axis-aligned planes and lines: slide in them; anything curved: held), the element tags are the attributes --
    ``designed`` names the tags (or an ``(E,)`` mask) of elements that keep their own shape, e.g. a boundary
    layer -- and ``knobs`` are its ``target`` / ``metric`` / ``solver`` / ``iters`` / ... .  Needs PyMFEM,
    imported only when this runs.  Returns a **new** mesh and the :class:`StageLog`; ``mesh`` is untouched.

    A **curved** mesh is optimised as a curved mesh: every node is a degree of freedom
    (:func:`nekmeshpy.core.smoother.mfem.tmop_blocks`), the nodes on a held vertex's edges and faces are held with it,
    and the mesh comes back at the same order with its connectivity, tags and conformality intact."""
    from ...core.smoother import mfem as _mfem

    hexes = mesh.corners
    P0 = np.asarray(mesh.points, float)
    attr, dmask = _mfem.regions(mesh.element_tags.to_dense(), designed)
    if mesh.order > 1:
        B, log = _mfem.tmop_blocks(element_blocks(mesh), hexes, resolved, order=mesh.order, attributes=attr,
                                   designed=dmask, **knobs)
        return highorder.with_blocks(mesh, B), log
    P, log = _mfem.tmop(P0, hexes, resolved, attributes=attr, designed=dmask,
                        quality=lambda X: quality(X, hexes, kappa=KAPPA, eps=EPS), **knobs)
    return with_points(mesh, P), log


# -- schedules and the method registry -------------------------------------------------------
#: The stage names :func:`run_schedule` knows; :func:`register_method` adds one.
REGISTRY = Registry()
_METHODS = REGISTRY.entries
for _name, _fn, _local, _w in (("laplace", laplace, False, False), ("laplace_local", laplace, True, False),
                               ("optimize", optimize, False, True), ("optimize_local", optimize, True, True)):
    REGISTRY.register(_name, _fn, local=_local, weights=_w)
REGISTRY.register("tmop", tmop)               # needs PyMFEM, imported when the stage runs
#: The stages that run on a curved mesh as it is; every other stage is linear and runs on the shadow.
CURVED_STAGES = frozenset({"tmop"})


def register_method(name: str, fn: Callable[..., tuple[HexMesh, StageLog]], *, local: bool = False,
                    weights: bool = False, replace: bool = False) -> None:
    """Make ``fn`` available to :func:`run_schedule` as the stage ``name`` -- the hook another
    backend plugs in by.  ``fn(mesh, resolved, **knobs)`` must return a **new** mesh and a
    :class:`StageLog`, leave ``mesh`` untouched and honour ``resolved``.  An existing name is
    refused unless ``replace=True``."""
    REGISTRY.register(name, fn, local=local, weights=weights, replace=replace)


def methods() -> list[str]:
    """The stage names :func:`run_schedule` knows, sorted."""
    return REGISTRY.names()


def run_schedule(mesh: HexMesh, resolved: Resolved, schedule: Schedule, *, sj_target: float = EPS,
                 weights: FloatArray | None = None,
                 record: bool = False) -> tuple[HexMesh, list[StageLog]]:
    """Run the stages in order, each on the previous stage's result.  A stage is any name in the
    registry (:func:`methods`; :func:`register_method` adds one); *local* stages pick their hexes
    with :func:`failing_elements` at the moment they run.  Returns the final mesh and one
    :class:`StageLog` per stage; ``mesh`` is untouched.  ``record=True`` keeps a copy of the vertex
    positions after every stage in ``StageLog.points``.  A curved mesh keeps its order: ``tmop`` stages run on it,
    the linear stages run on its straight-sided shadow and carry the curved nodes along
    (:func:`nekmeshpy.core.smoother.schedule.run_carried`)."""
    def failing(m: HexMesh) -> BoolArray:
        return failing_elements(m.points, m.corners, sj_target=sj_target)

    if mesh.order > 1:
        return run_carried(REGISTRY, mesh, resolved, schedule, curved=CURVED_STAGES, linearize=highorder.linearize,
                           carry=highorder.carry, failing=failing, weights=weights, record=record)
    return REGISTRY.run(mesh, resolved, schedule, failing=failing, weights=weights, record=record)


# -- shape readings ---------------------------------------------------------------------------
def hex_neighbours(hexes: IntArray) -> IntArray:
    """``(M, 2)`` pairs of hexes that share a face."""
    H = np.asarray(hexes, dtype=np.int64)
    key = np.sort(H[:, HexMesh.FACE_POINTS].reshape(-1, 4), axis=1)
    order = np.lexsort(key.T[::-1])
    ks = key[order]
    same = (ks[1:] == ks[:-1]).all(axis=1)
    return np.stack([order[:-1][same] // 6, order[1:][same] // 6], axis=1).astype(np.int64)


def size_ratios(points: PointArray, hexes: IntArray) -> FloatArray:
    """``(M,)`` larger-over-smaller size ratio (``|mean corner det J|^(1/3)``) for every pair of face-sharing
    hexes."""
    a, b, c = corner_vectors(points, hexes)
    vol = np.abs(np.einsum("ekj,ekj->ek", np.cross(a, b), c).mean(axis=1))
    size = np.cbrt(np.maximum(vol, 1e-300))
    return _quality.pair_ratios(size, hex_neighbours(hexes))


def shape_stats(points: PointArray, hexes: IntArray) -> ShapeStats:
    """:class:`ShapeStats` of the linear hex mesh ``(points, hexes)``."""
    a, b, c = corner_vectors(points, hexes)
    ang = np.stack([_quality.corner_angles(u, v) for u, v in ((a, b), (b, c), (c, a))])
    return _quality.shape_stats(_edge_lengths(points, hexes), ang, size_ratios(points, hexes))
