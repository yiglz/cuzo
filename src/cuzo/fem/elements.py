"""Lagrange triangles of order 1 and 2 (straight-sided), all elements at once (vectorised).

P1: for a triangle with vertices (x_i, y_i) and signed doubled area 2A, the barycentric
coordinates λ_i have constant gradients ∇λ_i = (y_j − y_k, x_k − x_j) / (2A) for (i, j, k)
cyclic, and K_e,ij = κ |A| ∇λ_i·∇λ_j.

P2: shape functions λ_i(2λ_i − 1) at the vertices and 4 λ_j λ_k at the midpoint of the
edge opposite vertex i (local order: v0, v1, v2, m12, m20, m01). Their gradients are
linear, so for constant κ the integrand of K_e is quadratic and the 3-point edge-midpoint
rule (weights A/3, exact to degree 2) integrates it exactly.

Sources: P. P. Silvester, R. L. Ferrari, *Finite Elements for Electrical Engineers*, 3rd ed., Cambridge
Univ. Press, 1996 (first- and second-order triangular elements); J.-M. Jin, *The Finite Element Method in
Electromagnetics*, 3rd ed., Wiley, 2014 (2D triangles).
"""

import numpy as np

from cuzo.errors import MeshError


def p1_gradients(nodes: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (gradients (m, 3, 2), areas (m,)) of the P1 shape functions."""
    p = nodes[triangles]  # (m, 3, 2)
    x, y = p[..., 0], p[..., 1]
    two_a = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    if not np.all(np.isfinite(two_a)) or np.any(two_a == 0):
        raise MeshError("element", "degenerate or non-finite triangle")
    j, k = [1, 2, 0], [2, 0, 1]
    grads = np.empty(p.shape)
    grads[..., 0] = (y[:, j] - y[:, k]) / two_a[:, None]
    grads[..., 1] = (x[:, k] - x[:, j]) / two_a[:, None]
    return grads, 0.5 * np.abs(two_a)


def p1_stiffness(nodes: np.ndarray, triangles: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """Element matrices K_e = κ_e |A_e| G_e G_eᵀ, shape (m, 3, 3); ``kappa`` is per element."""
    grads, area = p1_gradients(nodes, triangles)
    return (kappa * area)[:, None, None] * np.einsum("eid,ejd->eij", grads, grads)


def p2_dshape(lam: np.ndarray) -> np.ndarray:
    """∂φ_a/∂λ_k of the six P2 shape functions at barycentric point ``lam`` (3,): shape (6, 3)."""
    d = np.zeros((6, 3))
    for i in range(3):
        d[i, i] = 4 * lam[i] - 1
        j, k = (i + 1) % 3, (i + 2) % 3
        d[3 + i, j] = 4 * lam[k]
        d[3 + i, k] = 4 * lam[j]
    return d


def p2_shape(lam: np.ndarray) -> np.ndarray:
    """Values of the six P2 shape functions at barycentric point ``lam`` (3,): shape (6,)."""
    v = np.empty(6)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        v[i] = lam[i] * (2 * lam[i] - 1)
        v[3 + i] = 4 * lam[j] * lam[k]
    return v


# Edge-midpoint rule: points (0, ½, ½), (½, 0, ½), (½, ½, 0), weights 1/3 (× area).
_MID_POINTS = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
_MID_DSHAPE = np.stack([p2_dshape(q) for q in _MID_POINTS])  # (3, 6, 3)


def p2_gradients_at(dlam: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """P2 shape-function gradients (m, 6, 2) at barycentric point ``lam``, from ∇λ (m, 3, 2)."""
    return np.einsum("ak,ekd->ead", p2_dshape(lam), dlam)


def p2_stiffness_geometry(nodes: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(Σ_q ∇φ_a·∇φ_b over the three edge midpoints (m, 6, 6), areas (m,)): the κ-free part of
    `p2_stiffness`, reusable for every κ on the same mesh."""
    dlam, area = p1_gradients(nodes, triangles)
    g = np.einsum("qak,ekd->eqad", _MID_DSHAPE, dlam)  # (m, 3 points, 6, 2)
    return np.einsum("eqad,eqbd->eab", g, g), area


def p2_stiffness(nodes: np.ndarray, triangles: np.ndarray, kappa: np.ndarray,
                 geometry: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """P2 element matrices (m, 6, 6) on straight-sided triangles; ``triangles`` holds the vertices.
    ``geometry`` from `p2_stiffness_geometry` on the same mesh, or computed here."""
    gg, area = p2_stiffness_geometry(nodes, triangles) if geometry is None else geometry
    return (kappa * area / 3.0)[:, None, None] * gg
