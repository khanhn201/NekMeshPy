"""The hex smoother read on a lattice inside each hex (``samples=``), not only at its 8 corners."""

import numpy as np
import pytest
from hexblocks import block, block_arrays

from nekmeshpy.hexmesh.smoother import constrain as cn
from nekmeshpy.hexmesh.smoother import smooth


def _fd(P, H, h=1e-6, **kw):
    g = np.zeros_like(P)
    for i in range(P.shape[0]):
        for k in range(3):
            a, b = P.copy(), P.copy()
            a[i, k] += h
            b[i, k] -= h
            g[i, k] = (smooth.objective(a, H, **kw) - smooth.objective(b, H, **kw)) / (2 * h)
    return g


def test_two_samples_is_the_corner_metric():
    P, H = block_arrays(3, jitter=0.3, seed=4)
    a, b, c = smooth.lattice_vectors(P, H, 2)
    A, B, C = smooth.corner_vectors(P, H)
    lat = np.sort(np.einsum("ekj,ekj->ek", np.cross(a, b), c), axis=1)
    cor = np.sort(np.einsum("ekj,ekj->ek", np.cross(A, B), C), axis=1)
    np.testing.assert_allclose(lat, cor, rtol=1e-12, atol=1e-14)
    assert smooth.objective(P, H, samples=2) == pytest.approx(smooth.objective(P, H), rel=1e-12)
    np.testing.assert_allclose(smooth.gradient(P, H, samples=2), smooth.gradient(P, H), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("delta", [0.0, 0.05])
def test_lattice_gradient_matches_finite_differences(delta):
    P, H = block_arrays(2, jitter=0.25, seed=3)
    g = smooth.gradient(P, H, samples=3, delta=delta)
    np.testing.assert_allclose(g, _fd(P, H, samples=3, delta=delta), rtol=1e-5, atol=1e-6)


def _twisted():
    """A 2x2x2 block whose centre node is pushed down toward a corner: every hex reads fine at its own
    corners, but those around the push nearly fold between them."""
    m = block(2)
    P = np.asarray(m.points, float).copy()
    c = np.argmin(np.linalg.norm(P - 0.5, axis=1))
    P[c] += [0.3, 0.3, -0.35]
    return smooth.with_points(m, P)


def _lattice_min(P, H, n=5):
    a, b, c = smooth.lattice_vectors(P, H, n)
    g = np.einsum("ekj,ekj->ek", np.cross(a, b), c)
    L = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2) * np.linalg.norm(c, axis=2)
    return float((g / L).min())


def test_the_lattice_optimizer_lifts_the_interior_reading():
    m = _twisted()
    r = cn.resolve(m, [])
    H = m.corners
    before = _lattice_min(m.points, H)
    out, log = smooth.optimize(m, r, iters=30, samples=3)
    after = _lattice_min(out.points, H)
    assert after > before + 0.1
    assert log.after.n_inverted == 0
    fro = r.kind == cn.FROZEN
    np.testing.assert_array_equal(out.points[fro], m.points[fro])
