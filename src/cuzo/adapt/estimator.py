"""A posteriori error indicators per element, in energy units: η_e² ≈ ∫_e κ |∇(φ − φ_h)|².

By the Galerkin error identity, the capacitance error of a unit-potential solution is the
squared energy-norm error, so Σ_e η_e² estimates C_h − C. The residual estimator carries an
unknown constant; a safety factor calibrated by measurement scales it.

- ``residual_indicators``: residual-based (R. Verfürth, A Review of A Posteriori Error Estimation and Adaptive
  Mesh-Refinement Techniques, Wiley–Teubner, 1996; R. Verfürth, Adaptive Finite Element Methods, lecture notes,
  Ruhr-Univ. Bochum, 2018/19, § II.1.9, unweighted form; κ-weighted (robust) form for piecewise-constant κ:
  C. Bernardi, R. Verfürth, "Adaptive finite element methods for elliptic equations with non-smooth coefficients",
  Numer. Math. 85(4) (2000) 579–608, Sect. 2; M. Petzoldt, "A posteriori error estimators for elliptic equations with
  discontinuous coefficients", Adv. Comput. Math. 16 (2002) 47–75):
  η_K² = h_K² ‖κ Δφ_h‖²_K / κ_K + ½ Σ_interior E h_E ‖[κ ∂_n φ_h]‖²_E / κ_E
  + Σ_Neumann E h_E ‖κ ∂_n φ_h‖²_E / κ_K, no term on Dirichlet edges. h_K is the longest
  edge of K. κ_E is taken as the larger κ of the two sides.

``geometry_indicators`` covers what the residual estimator does not see: the
straight element edges that approximate a circular conductor or outer boundary. At fixed
conductor potentials, moving a conductor surface by δn into the field region changes the
stored energy by δW = ∫ ½ ε E² δn ds per unit length, the work of the electrostatic
pressure ½ ε E² on conductor surfaces: (δW)_V = −(δW)_Q = +∫ ½ ε E² δn ds (L. D. Landau, E. M. Lifshitz,
L. P. Pitaevskii, Electrodynamics of Continuous Media, 2nd ed., Pergamon, 1984, § 2 "The energy of the electrostatic
field of conductors" (p. 18) and § 5 "The forces on a conductor" (p. 44); J. D. Jackson, Classical Electrodynamics,
3rd ed., Wiley, 1999, ch. 1 for vacuum, § 4.7 (p. 165) for dielectrics). With W = ½ C V² and V = 1 this gives the
shape-derivative relation δC = ∫ ε |E_n|² δn ds. Valid for smooth boundaries; used on circle edges only,
never at zero-thickness strip edges (E² ∝ 1/r is not integrable there).
Here δn(s) is the distance from the chord to the true arc, δn(s) = √(r² − (s − L/2)²) −
√(r² − L²/4) for an edge of length L on a circle of radius r, and E_n² = |∇φ_h|² (the
tangential derivative vanishes on a Dirichlet edge). The magnitude per edge is returned;
the sign (the inscribed polygon shrinks a hole conductor and the outer ground alike) is
not used, because the value enters ``est_error`` as a bound, not as a correction.
"""

from dataclasses import dataclass

import numpy as np

from cuzo.fem.elements import p1_gradients
from cuzo.fem.quadrature import GAUSS2_S, GAUSS2_W, GAUSS3_S, GAUSS3_W
from cuzo.fem.space import Space, edge_keys, mesh_edges
from cuzo.mesh.base import Mesh



def _dshape_batch(lam: np.ndarray) -> np.ndarray:
    """∂φ_a/∂λ_k of the P2 functions at barycentric points lam (..., 3): shape (..., 6, 3)."""
    d = np.zeros(lam.shape[:-1] + (6, 3))
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        d[..., i, i] = 4 * lam[..., i] - 1
        d[..., 3 + i, j] = 4 * lam[..., k]
        d[..., 3 + i, k] = 4 * lam[..., j]
    return d


def gradients_at(space: Space, phi: np.ndarray, dlam: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """∇φ_h at barycentric points; ``lam`` is (q, 3) for all elements or (m, q, 3) per element."""
    u = phi[space.elements]  # (m, k)
    if space.order == 1:
        g = np.einsum("ek,ekd->ed", u, dlam)
        q = lam.shape[-2]
        return np.repeat(g[:, None, :], q, axis=1)
    d = _dshape_batch(lam)
    if lam.ndim == 2:
        return np.einsum("qak,ekd,ea->eqd", d, dlam, u)
    return np.einsum("eqak,ekd,ea->eqd", d, dlam, u)


@dataclass(frozen=True)
class ResidualGeometry:
    """The parts of ``residual_indicators`` that depend only on the mesh and the space, not on φ or κ.

    Computed once per adaptive level and reused for every problem (εr and εr = 1) and every mode:
    the same arrays enter the same operations, so the indicators are
    bit-identical to computing them in each call.
    """

    dlam: np.ndarray
    area: np.ndarray
    h_k: np.ndarray
    lap_v: np.ndarray | None  # P2 only
    lap_m: np.ndarray | None
    elem: np.ndarray
    sub_elements: np.ndarray  # space.elements[elem]
    dlam_e: np.ndarray  # dlam[elem]
    dshape_e: np.ndarray | None  # _dshape_batch(lam), P2 only
    lam: np.ndarray
    length: np.ndarray
    normal: np.ndarray
    r1: np.ndarray
    ra: np.ndarray
    rb: np.ndarray


def residual_geometry(space: Space, mesh: Mesh) -> ResidualGeometry:
    nodes = space.nodes[: space.n_vertices]
    tris = space.vertices
    dlam, area = p1_gradients(nodes, tris)
    m = len(tris)
    p = nodes[tris]
    h_k = np.max(np.linalg.norm(p[:, [1, 2, 0]] - p[:, [2, 0, 1]], axis=2), axis=1)
    lap_v = lap_m = None
    if space.order == 2:
        lap_v = 4 * (dlam**2).sum(axis=2)  # Δ[λ_i(2λ_i − 1)] = 4|∇λ_i|²
        j, k = [1, 2, 0], [2, 0, 1]
        lap_m = 8 * (dlam[:, j] * dlam[:, k]).sum(axis=2)  # Δ[4 λ_j λ_k] = 8 ∇λ_j·∇λ_k
    edges, element_edges = mesh_edges(tris) if space.order == 1 else (space.edges, space.element_edges)
    n = space.n_vertices
    dir_keys = np.concatenate([edge_keys(e, n) for e in mesh.dirichlet_edges.values()]) if mesh.dirichlet_edges else np.zeros(0, np.int64)
    is_dir = np.isin(edge_keys(edges, n), dir_keys)
    # Every (element, local edge) entry: the edge opposite local vertex i.
    elem = np.repeat(np.arange(m), 3)
    loc = np.tile(np.arange(3), m)
    eid = element_edges.ravel()
    a, b = edges[eid, 0], edges[eid, 1]  # global endpoints, a < b
    j, k = (loc + 1) % 3, (loc + 2) % 3
    tj = tris[elem, j]
    lam = np.zeros((len(elem), 2, 3))
    for q, s in enumerate(GAUSS2_S):  # point at a + s (b − a)
        lam[np.arange(len(elem)), q, j] = np.where(tj == a, 1 - s, s)
        lam[np.arange(len(elem)), q, k] = np.where(tj == a, s, 1 - s)
    t = nodes[b] - nodes[a]
    length = np.linalg.norm(t, axis=1)
    normal = np.stack([t[:, 1], -t[:, 0]], axis=1) / length[:, None]
    order = np.argsort(eid, kind="stable")
    eid_s = eid[order]
    count = np.bincount(eid, minlength=len(edges))
    first = np.searchsorted(eid_s, np.arange(len(edges)))
    one = np.flatnonzero((count == 1) & ~is_dir)  # Neumann boundary edges
    two = np.flatnonzero((count == 2) & ~is_dir)  # interior edges (not embedded strips)
    return ResidualGeometry(dlam=dlam, area=area, h_k=h_k, lap_v=lap_v, lap_m=lap_m, elem=elem,
                            sub_elements=space.elements[elem], dlam_e=dlam[elem],
                            dshape_e=_dshape_batch(lam) if space.order == 2 else None, lam=lam,
                            length=length, normal=normal, r1=order[first[one]], ra=order[first[two]],
                            rb=order[first[two] + 1])


def residual_indicators(space: Space, phi: np.ndarray, kappa: np.ndarray, mesh: Mesh,
                        geo: ResidualGeometry | None = None) -> np.ndarray:
    """η_K² per element (formula in the module docstring); ``geo`` from `residual_geometry`, or built here."""
    g = residual_geometry(space, mesh) if geo is None else geo
    m = len(space.vertices)
    eta2 = np.zeros(m)
    if space.order == 2:  # interior residual κ Δφ_h, constant per element
        u = phi[space.elements]
        lap = (u[:, :3] * g.lap_v).sum(axis=1) + (u[:, 3:] * g.lap_m).sum(axis=1)
        eta2 += g.h_k**2 * (kappa * lap) ** 2 * g.area / kappa
    elem = g.elem
    ue = phi[g.sub_elements]
    if space.order == 1:
        grad = np.repeat(np.einsum("ek,ekd->ed", ue, g.dlam_e)[:, None, :], g.lam.shape[-2], axis=1)
    else:
        grad = np.einsum("eqak,ekd,ea->eqd", g.dshape_e, g.dlam_e, ue)  # (E, 2, 2), as gradients_at
    flux = kappa[elem][:, None] * np.einsum("eqd,ed->eq", grad, g.normal)  # κ ∂_n φ_h at the Gauss points
    length, r1, ra, rb = g.length, g.r1, g.ra, g.rb
    eta2 += np.bincount(elem[r1], weights=length[r1] ** 2 * ((flux[r1] ** 2) @ GAUSS2_W) / kappa[elem[r1]], minlength=m)
    jump2 = ((flux[ra] - flux[rb]) ** 2) @ GAUSS2_W
    kap_e = np.maximum(kappa[elem[ra]], kappa[elem[rb]])
    term = 0.5 * length[ra] ** 2 * jump2 / kap_e  # h_E · ‖J‖²_E with ‖J‖²_E = |E| Σ w J²
    eta2 += np.bincount(elem[ra], weights=term, minlength=m) + np.bincount(elem[rb], weights=term, minlength=m)
    return eta2


def geometry_indicators(space: Space, phi: np.ndarray, kappa: np.ndarray, mesh: Mesh) -> np.ndarray:
    """Per-element |δC| from the straight edges on circles (see the module docstring)."""
    m = len(space.vertices)
    if len(mesh.circle_edges) == 0:
        return np.zeros(m)
    nodes = space.nodes[: space.n_vertices]
    tris = space.vertices
    dlam, _ = p1_gradients(nodes, tris)
    n = space.n_vertices
    local_keys = edge_keys(tris[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), n)
    order = np.argsort(local_keys)
    hit = order[np.searchsorted(local_keys[order], edge_keys(mesh.circle_edges, n))]
    elem, loc = hit // 3, hit % 3
    a, b = mesh.circle_edges[:, 0], mesh.circle_edges[:, 1]
    j, k = (loc + 1) % 3, (loc + 2) % 3
    tj = tris[elem, j]
    rows = np.arange(len(elem))
    lam = np.zeros((len(elem), len(GAUSS3_S), 3))
    for q, s in enumerate(GAUSS3_S):  # point at a + s (b − a)
        lam[rows, q, j] = np.where(tj == a, 1 - s, s)
        lam[rows, q, k] = np.where(tj == a, s, 1 - s)
    sub = Space(space.order, space.nodes, space.elements[elem], space.dirichlet, tris[elem], n)
    g2 = (gradients_at(sub, phi, dlam[elem], lam) ** 2).sum(axis=2)  # (E, q)
    length = np.linalg.norm(nodes[b] - nodes[a], axis=1)
    r = np.array([mesh.circles[c][2] for c in mesh.circle_index])
    s = GAUSS3_S[None, :] * length[:, None]
    dn = np.sqrt(r[:, None] ** 2 - (s - length[:, None] / 2) ** 2) - np.sqrt(r**2 - length**2 / 4)[:, None]
    per_edge = kappa[elem] * length * ((g2 * dn) @ GAUSS3_W)
    return np.bincount(elem, weights=np.abs(per_edge), minlength=m)
