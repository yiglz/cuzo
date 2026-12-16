"""Lagrange function spaces on a triangle mesh: degrees of freedom and Dirichlet sets.

Order 1: the mesh vertices. Order 2: vertices plus one node per edge, at the edge's
midpoint (straight-sided elements). A Dirichlet edge's midpoint
takes that edge's net potential.
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from cuzo.errors import MeshError
from cuzo.fem.assembly import assemble
from cuzo.fem.elements import p1_stiffness, p2_stiffness
from cuzo.mesh.base import Mesh

_LOCAL_EDGES = np.array([[1, 2], [2, 0], [0, 1]])  # edge opposite vertex i


@dataclass(frozen=True)
class Space:
    order: int
    nodes: np.ndarray  # (n_dofs, 2) DOF positions
    elements: np.ndarray  # (m, 3) for P1, (m, 6) for P2
    dirichlet: dict[int, np.ndarray]  # net -> DOF indices
    vertices: np.ndarray  # (m, 3) vertex indices (geometry)
    n_vertices: int  # the first n_vertices DOFs are the mesh vertices
    edges: np.ndarray | None = None  # P2: (n_edges, 2) vertex pairs, sorted
    element_edges: np.ndarray | None = None  # P2: (m, 3) edge index opposite each vertex


def edge_keys(pairs: np.ndarray, n: int) -> np.ndarray:
    """Integer key of each undirected vertex pair."""
    lo, hi = np.minimum(pairs[:, 0], pairs[:, 1]), np.maximum(pairs[:, 0], pairs[:, 1])
    return lo.astype(np.int64) * n + hi


def mesh_edges(triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unique edges (sorted vertex pairs, ordered by key) and the (m, 3) edge index opposite each vertex."""
    n = int(triangles.max()) + 1
    local = triangles[:, _LOCAL_EDGES].reshape(-1, 2)
    _, first, inverse = np.unique(edge_keys(local, n), return_index=True, return_inverse=True)
    return np.sort(local[first], axis=1), inverse.reshape(-1, 3)


def function_space(mesh: Mesh, order: int) -> Space:
    if order == 1:
        return Space(1, mesh.nodes, mesh.triangles, mesh.dirichlet, mesh.triangles, len(mesh.nodes))
    if order != 2:
        raise ValueError(f"unsupported element order {order}")
    n = len(mesh.nodes)
    edges, element_edges = mesh_edges(mesh.triangles)
    uniq = edge_keys(edges, n)
    mid = 0.5 * (mesh.nodes[edges[:, 0]] + mesh.nodes[edges[:, 1]])
    dirichlet = {}
    for net, e in mesh.dirichlet_edges.items():
        k = edge_keys(e, n)
        idx = np.searchsorted(uniq, k)
        if not ((idx < len(uniq)) & (uniq[np.minimum(idx, len(uniq) - 1)] == k)).all():
            raise MeshError("space", f"a Dirichlet edge of net {net} is not a mesh edge")
        dirichlet[net] = np.unique(np.concatenate([np.unique(e), n + idx]))
    return Space(
        order=2,
        nodes=np.vstack([mesh.nodes, mid]),
        elements=np.hstack([mesh.triangles, n + element_edges]),
        dirichlet=dirichlet,
        vertices=mesh.triangles,
        n_vertices=n,
        edges=edges,
        element_edges=element_edges,
    )


def stiffness_matrix(space: Space, kappa: np.ndarray, geometry: tuple[np.ndarray, np.ndarray] | None = None) -> sp.csc_matrix:
    """Global matrix of ∫ κ ∇u·∇v with κ constant per element. ``geometry``: the P2 element geometry
    from `p2_stiffness_geometry` on this space's mesh, reused for several κ (ignored for P1)."""
    nodes = space.nodes[: space.n_vertices]
    if space.order == 1:
        ke = p1_stiffness(nodes, space.vertices, kappa)
    else:
        ke = p2_stiffness(nodes, space.vertices, kappa, geometry)
    return assemble(len(space.nodes), space.elements, ke)
