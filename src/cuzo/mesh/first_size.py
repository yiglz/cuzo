"""How many nodes the first mesh of a cross-section has at least, from the geometry alone: gmsh reports a mesh's size only
once it is made, and a layer much thinner than the section is wide takes it minutes and gigabytes.

The size function gives a gap between two parallel faces at the distance d the size c·d, and lets it grow with the slope g
beyond them (`MeshSettings.lfs_*`). A triangulation of a region with element size e(x) has T = (4/√3)·∫dA/e² triangles of
the ideal shape and N = (T + B)/2 + 1 nodes, B of them on the boundary (Euler). Over a strip of the length ℓ along a gap:
- between its faces:  ℓ·d·(2/√3)/(c·d)², and ℓ/(2c·d) more for each face that is a conductor or the domain's edge;
- beyond an open face, to the next conductor at the distance D:  ℓ·(2/√3)/g·(1/(c·d) − 1/(c·d + g·D)), times `GRADED`,
  since gmsh's triangles in a graded zone are smaller than the size asked for.
Every further feature makes the mesh finer. Where this sum over the strips' thinnest gaps is above 1500, the first mesh of 54
cross-sections, drawn ones and thin-layer cases, had 96 % to 335 % of it (below 100 % once, on a pair 10 nm apart), so
`SURE` of it is a lower bound.
"""

from __future__ import annotations

import math
from typing import NamedTuple

from cuzo.mesh.base import Dirichlet, Disk, MeshSettings, Polygon, Problem2D, Rect, Segment

SURE = 0.9
GRADED = 1.3  # measured: first meshes have at least this many times the ideal count in a graded zone


class FirstMesh(NamedTuple):
    nodes: float  # at least
    gap: float  # m, the distance of the two faces that need them
    length: float  # m, over which such gaps extend


def _box(shape) -> tuple[float, float, float, float]:
    if isinstance(shape, Segment):
        return shape.x0, shape.y, shape.x1, shape.y
    if isinstance(shape, Polygon):
        xs, ys = zip(*shape.points)
        return min(xs), min(ys), max(xs), max(ys)
    return shape.x0, shape.y0, shape.x1, shape.y1


def _across(shape, at: float, axis: int) -> tuple[float, float] | None:
    """The interval of ``shape`` on the line x = at (axis 0) or y = at (axis 1), None where it does not cross it."""
    b = _box(shape)
    if not b[axis] < at < b[axis + 2]:
        return None
    if not isinstance(shape, Polygon):
        return b[1 - axis], b[3 - axis]
    cut = []
    for p, q in zip(shape.points, shape.points[1:] + shape.points[:1]):
        if (p[axis] > at) != (q[axis] > at):
            cut.append(p[1 - axis] + (at - p[axis]) / (q[axis] - p[axis]) * (q[1 - axis] - p[1 - axis]))
    return (min(cut), max(cut)) if len(cut) > 1 else None


def _strip(p: Problem2D, st: MeshSettings, at: float, axis: int, tol: float) -> tuple[float, float]:
    """(nodes per length, the gap) of the thinnest gap on the line at ``at``."""
    metal = sorted(i for i in (_across(c.shape, at, axis) for c in p.conductors) if i is not None)
    over = [i for i in (_across(d.shape, at, axis) for d in p.dielectrics if d.overlay) if i is not None]
    base = [(i, d.thin_gap) for i, d in ((_across(d.shape, at, axis), d) for d in p.dielectrics if not d.overlay) if i]
    if not base:
        return 0.0, math.inf
    lo, hi = min(i[0] for i, _ in base), max(i[1] for i, _ in base)
    faces = {lo, hi, *(y for i in metal for y in i), *(y for i in over for y in i)}
    faces |= {y for i, _ in base for y in i if not any(a < y < b for a, b in over)}
    faces = sorted(faces)
    best = (0.0, math.inf)
    for a, b in zip(faces, faces[1:]):
        d, mid = b - a, 0.5 * (a + b)
        if d <= tol or any(m0 < mid < m1 for m0, m1 in metal):
            continue
        thin = any(o0 < mid < o1 for o0, o1 in over) or any(i[0] < mid < i[1] and t for i, t in base)
        e = (st.lfs_gap_thin if thin else st.lfs_gap) * d * st.size_factor
        if e >= st.h_max * st.size_factor:
            continue
        n = 2.0 / math.sqrt(3.0) * d / e ** 2
        up = min((m0 for m0, m1 in metal if m0 >= b), default=hi) - b
        down = a - max((m1 for m0, m1 in metal if m1 <= a), default=lo)
        for depth in (up, down):
            if depth <= tol:
                n += 0.5 / e
            else:
                n += GRADED * 2.0 / math.sqrt(3.0) / st.lfs_slope * (1.0 / e - 1.0 / (e + st.lfs_slope * depth))
        best = max(best, (n, d))
    return best


def first_mesh_nodes(p: Problem2D, st: MeshSettings) -> FirstMesh:
    """The bound of the module docstring; nothing for a domain with circles or without the local sizes."""
    shapes = [*(d.shape for d in p.dielectrics), *(c.shape for c in p.conductors)]
    if st.lfs_vertex <= 0 or any(isinstance(s, Disk) for s in shapes):
        return FirstMesh(0.0, math.inf, 0.0)
    boxes = [_box(s) for s in shapes]
    best = FirstMesh(0.0, math.inf, 0.0)
    for axis in (0, 1):
        cuts = sorted({v for b in boxes for v in (b[axis], b[axis + 2])} | {
            q[axis] for s in shapes if isinstance(s, Polygon) for q in s.points})
        tol = 1e-9 * (cuts[-1] - cuts[0])
        strips = [(b - a, *_strip(p, st, 0.5 * (a + b), axis, tol)) for a, b in zip(cuts, cuts[1:]) if b - a > tol]
        total = sum(l * n for l, n, _ in strips)
        if total > best.nodes:
            gap = max(strips, key=lambda v: v[0] * v[1])[2]
            best = FirstMesh(total, gap, sum(l for l, _, d in strips if d <= 2.0 * gap))
    return best._replace(nodes=SURE * best.nodes)
