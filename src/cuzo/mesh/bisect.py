"""Newest-vertex bisection (NVB) of a triangle mesh: refinement by nested meshes.

Convention: triangle (v0, v1, v2) has refinement edge (v1, v2), opposite its newest vertex
v0. Bisecting it at the midpoint p of (v1, v2) gives the children (p, v0, v1) and
(p, v2, v0), whose refinement edges are the parent's other two edges. A first refinement
of a mesh that is not yet ordered puts each triangle's longest edge at (v1, v2).
Conformity closure: an element with any marked edge also marks its refinement edge,
repeated until nothing changes; then elements are bisected until no element's
refinement edge is marked. Sources: W. F. Mitchell, "A comparison of adaptive refinement
techniques for elliptic problems", ACM Trans. Math. Softw. 15(4) (1989) 326-347 (a comparison
that includes newest-node bisection); R. Stevenson, "The completion of locally refined
simplicial partitions created by bisection", Math. Comp. 77(261) (2008) 227-241 (completion);
P. Binev, W. Dahmen, R. DeVore, "Adaptive finite element methods with convergence rates",
Numer. Math. 97 (2004) 219-268 (closure complexity in 2D).

A new node on an edge of a circle (``Mesh.circle_edges``) is moved onto the circle, so
that refinement reduces the polygonal approximation of curved conductors. This changes
the domain, so the monotone decrease of C under refinement is not strictly guaranteed on
curved boundaries.
"""

import numpy as np

from cuzo.errors import MeshError
from cuzo.errors import MeshError
from cuzo.mesh.base import Mesh, check_dirichlet


_SHIFT = 31  # edge key = min·2³¹ + max: unique for any node index, old or new


def _keys(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.minimum(a, b).astype(np.int64) << _SHIFT) + np.maximum(a, b)


def _longest_edge_first(nodes: np.ndarray, tri: np.ndarray) -> np.ndarray:
    p = nodes[tri]
    opposite = np.linalg.norm(p[:, [1, 2, 0]] - p[:, [2, 0, 1]], axis=2)  # length of the edge opposite vertex i
    shift = np.argmax(opposite, axis=1)
    idx = (np.arange(3)[None, :] + shift[:, None]) % 3
    return np.take_along_axis(tri, idx, axis=1)


def _signed_area2(nodes: np.ndarray, tri: np.ndarray) -> np.ndarray:
    p = nodes[tri]
    return (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])


def bisect(mesh: Mesh, marked: np.ndarray) -> Mesh:
    """Refine the elements where ``marked`` (bool, per triangle) is true, plus the closure."""
    n = len(mesh.nodes)
    tri = mesh.triangles if mesh.nvb_ordered else _longest_edge_first(mesh.nodes, mesh.triangles)
    all_keys = np.stack([_keys(tri[:, 1], tri[:, 2]), _keys(tri[:, 2], tri[:, 0]), _keys(tri[:, 0], tri[:, 1])], axis=1)
    ref_key = all_keys[:, 0]
    medges = np.unique(ref_key[marked])
    while True:  # closure
        has = np.isin(all_keys, medges).any(axis=1)
        extra = np.setdiff1d(ref_key[has], medges)
        if extra.size == 0:
            break
        medges = np.union1d(medges, extra)
    if medges.size == 0:
        return mesh

    a, b = medges >> _SHIFT, medges & ((1 << _SHIFT) - 1)
    new_xy = 0.5 * (mesh.nodes[a] + mesh.nodes[b])
    if len(mesh.circle_edges):
        ckeys = _keys(mesh.circle_edges[:, 0], mesh.circle_edges[:, 1])
        on_circle = np.isin(medges, ckeys)
        if on_circle.any():
            order = np.argsort(ckeys)
            which = mesh.circle_index[order][np.searchsorted(ckeys[order], medges[on_circle])]
            centre = np.array([mesh.circles[k][:2] for k in which])
            radius = np.array([mesh.circles[k][2] for k in which])
            d = new_xy[on_circle] - centre
            new_xy[on_circle] = centre + d * (radius / np.linalg.norm(d, axis=1))[:, None]
    nodes = np.vstack([mesh.nodes, new_xy])

    # Children keep their parent's orientation; carry it to detect inversion by projection.
    cur, reg, sgn = tri, mesh.region, np.sign(_signed_area2(mesh.nodes, tri))
    while True:
        rk = _keys(cur[:, 1], cur[:, 2])
        hit = np.isin(rk, medges)
        if not hit.any():
            break
        p = n + np.searchsorted(medges, rk[hit])
        v0, v1, v2 = cur[hit, 0], cur[hit, 1], cur[hit, 2]
        cur = np.vstack([cur[~hit], np.column_stack([p, v0, v1]), np.column_stack([p, v2, v0])])
        reg = np.concatenate([reg[~hit], reg[hit], reg[hit]])
        sgn = np.concatenate([sgn[~hit], sgn[hit], sgn[hit]])
    if (np.sign(_signed_area2(nodes, cur)) != sgn).any() or (sgn == 0).any():
        raise MeshError("bisect", "a refined element is degenerate or inverted (curved boundary projection)")

    def split(e: np.ndarray) -> np.ndarray:
        if len(e) == 0:
            return e
        k = _keys(e[:, 0], e[:, 1])
        cut = np.isin(k, medges)
        p = n + np.searchsorted(medges, k[cut])
        return np.vstack([e[~cut], np.column_stack([e[cut, 0], p]), np.column_stack([p, e[cut, 1]])])

    def split_index(e: np.ndarray, index: np.ndarray) -> np.ndarray:
        if len(e) == 0:
            return index
        cut = np.isin(_keys(e[:, 0], e[:, 1]), medges)
        return np.concatenate([index[~cut], index[cut], index[cut]])

    out = Mesh(
        nodes=nodes,
        triangles=cur,
        region=reg,
        dirichlet_edges={net: split(e) for net, e in mesh.dirichlet_edges.items()},
        length_scale=mesh.length_scale,
        side_edges={s: split(e) for s, e in mesh.side_edges.items()},
        circles=mesh.circles,
        circle_edges=split(mesh.circle_edges),
        circle_index=split_index(mesh.circle_edges, mesh.circle_index),
        nvb_ordered=True,
    )
    try:
        check_dirichlet(out)
    except ValueError as exc:  # the project's error type, as in gmsh_backend.py
        raise MeshError("bisect", str(exc)) from exc
    return out
