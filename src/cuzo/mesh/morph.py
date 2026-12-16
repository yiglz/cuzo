"""Mesh morphing: move the vertices of a refined mesh to a new geometry (the warm start of a synthesis search).

The cross-sections are made of axis-parallel slabs and rectangles, so a change of w, s, t, h or h_top only
moves vertical and horizontal lines of the geometry. The move is a piecewise-linear map in x and one in y whose
breakpoints are those lines (``geometry.builder.morph_breakpoints``): every vertex keeps its position relative
to the two breakpoints around it, so the topology, the region of every triangle and every boundary edge stay as
they are, and Z_h becomes a smooth function of the geometry. A change of εr alone moves
no vertex (the region boundaries are breakpoints themselves).

Trapezoids: a sloped trace side runs
from a bottom corner to a top corner, so its breakpoint depends on y inside the trace band [y_b, y_t]: each x
breakpoint has a bottom position (``x``) and a top position (``x_top``), x_k(y) = x_b,k + σ·(x_t,k − x_b,k),
σ = (y − y_b)/(y_t − y_b) clipped to [0, 1]. A vertex keeps its position relative to the two breakpoints around it
at its own σ (taken in the old geometry); y is mapped as before. Without a top row the map is the one above, by the
same code (bit-identical).

Checks:
- a move larger than ``MAX_MOVE`` = ±20 % (the largest relative change of any interval between neighbouring
  breakpoints) is not morphed;
- no triangle may flip its orientation or fall to zero area (``orientation_flips``; the
  angle check uses edge lengths only, so an inverted triangle would pass it);
- the moved mesh must pass the initial-mesh angle check (``mesh.base.check_quality``, ≥ 20°).
In each case the caller's ``remesh`` builds a fresh mesh instead, and the reason is logged. No gmsh here.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from cuzo.mesh.base import Mesh, Polygon, Rect, Segment, check_quality

logger = logging.getLogger(__name__)

MAX_MOVE = 0.2  # the largest of ±5, ±10, ±20 % at which no moved tuning-case mesh failed the angle check


@dataclass(frozen=True)
class Breakpoints:
    """Increasing x and y positions (m) of the geometry's vertical and horizontal lines. A trapezoid adds the top
    row ``x_top`` (the x breakpoints at the trace top, y = y[band[1]]; ``x`` is then the row at the trace bottom,
    y = y[band[0]]) and ``band``, the indices in ``y`` of the trace bottom and top."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    x_top: tuple[float, ...] | None = None
    band: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        rows = [("x", self.x), ("y", self.y)] + ([("x_top", self.x_top)] if self.x_top is not None else [])
        for name, v in rows:
            if len(v) < 2 or any(b <= a for a, b in zip(v, v[1:])):
                raise ValueError(f"breakpoints {name} must be strictly increasing, got {v}")
        if (self.x_top is None) != (self.band is None):
            raise ValueError("x_top and band go together")
        if self.x_top is not None:
            if len(self.x_top) != len(self.x):
                raise ValueError("x and x_top differ in number")
            lo, hi = self.band
            if not 0 <= lo < hi < len(self.y):
                raise ValueError(f"band {self.band} is not a pair of increasing indices into y")


def relative_move(old: Breakpoints, new: Breakpoints) -> float:
    """Largest |new / old − 1| over the intervals between neighbouring breakpoints, in x and y."""
    if len(old.x) != len(new.x) or len(old.y) != len(new.y) or (old.x_top is None) != (new.x_top is None):
        raise ValueError("old and new breakpoints differ in number")
    pairs = [(old.x, new.x), (old.y, new.y)] + ([(old.x_top, new.x_top)] if old.x_top is not None else [])
    ratios = [np.diff(np.array(n)) / np.diff(np.array(o)) for o, n in pairs]
    return float(max(np.max(np.abs(r - 1.0)) for r in ratios))


def _axis(u: np.ndarray, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Piecewise-linear map of dimensionless coordinates; unchanged where old and new breakpoints are equal."""
    if np.array_equal(old, new):
        return u  # exact identity: no rounding through the map
    return np.interp(u, old, new)


def move(mesh: Mesh, old: Breakpoints, new: Breakpoints, length_scale_old: float, length_scale_new: float) -> Mesh:
    """``mesh`` (dimensionless coordinates, scaled by ``length_scale_old``) with its vertices moved from the ``old``
    to the ``new`` breakpoints, in the coordinates of ``length_scale_new``. No check."""
    ox, oy = np.array(old.x) / length_scale_old, np.array(old.y) / length_scale_old
    nx, ny = np.array(new.x) / length_scale_new, np.array(new.y) / length_scale_new
    if old.x_top is None and new.x_top is None:  # rectangles: separable map (unchanged, bit-identical)
        if np.array_equal(ox, nx) and np.array_equal(oy, ny):
            return mesh  # zero move: the same mesh, bit for bit
        nodes = np.column_stack([_axis(mesh.nodes[:, 0], ox, nx), _axis(mesh.nodes[:, 1], oy, ny)])
        return replace(mesh, nodes=nodes, length_scale=length_scale_new)
    if old.x_top is None or new.x_top is None or old.band != new.band:
        raise ValueError("old and new breakpoints differ in kind (trapezoid rows)")
    otx, ntx = np.array(old.x_top) / length_scale_old, np.array(new.x_top) / length_scale_new
    if np.array_equal(ox, nx) and np.array_equal(oy, ny) and np.array_equal(otx, ntx):
        return mesh
    x, y = mesh.nodes[:, 0], mesh.nodes[:, 1]
    yb, yt = oy[old.band[0]], oy[old.band[1]]
    sig = np.clip((y - yb) / (yt - yb), 0.0, 1.0)[:, None]
    ob = ox[None, :] + sig * (otx - ox)[None, :]  # each vertex's old breakpoints at its own σ
    nb = nx[None, :] + sig * (ntx - nx)[None, :]
    k = np.clip((x[:, None] >= ob).sum(axis=1) - 1, 0, ob.shape[1] - 2)
    rows = np.arange(len(x))
    x0, x1 = ob[rows, k], ob[rows, k + 1]
    f = np.clip((x - x0) / (x1 - x0), 0.0, 1.0)
    xn = nb[rows, k] + f * (nb[rows, k + 1] - nb[rows, k])
    nodes = np.column_stack([xn, _axis(y, oy, ny)])
    return replace(mesh, nodes=nodes, length_scale=length_scale_new)


def _area2(nodes: np.ndarray, tri: np.ndarray) -> np.ndarray:
    p = nodes[tri]
    return (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 2, 0] - p[:, 0, 0]) * (p[:, 1, 1] - p[:, 0, 1])


def orientation_flips(old: Mesh, new: Mesh) -> int:
    """Number of triangles of ``new`` (same triangles as ``old``, moved vertices) whose signed area changed sign or is
    ≤ 0 relative to the old orientation (a fold or a collapse)."""
    a0 = _area2(old.nodes, old.triangles)
    a1 = _area2(new.nodes, new.triangles)
    return int(np.count_nonzero(np.sign(a0) * a1 <= 0.0))


@dataclass(frozen=True)
class Morphed:
    mesh: Mesh
    morphed: bool  # False: a fresh mesh from ``remesh``
    reason: str  # "morphed", or why the fresh mesh was used
    move: float  # relative move (relative_move)


def morph(mesh: Mesh, old: Breakpoints, new: Breakpoints, length_scale_old: float, length_scale_new: float,
          remesh: Callable[[], Mesh], max_move: float = MAX_MOVE) -> Morphed:
    """Move ``mesh`` to the new geometry, or fall back to ``remesh()`` when the move exceeds ``max_move``, a triangle
    flips (``orientation_flips``) or the moved mesh fails the initial-mesh angle check (logged at INFO)."""
    m = relative_move(old, new)
    if m > max_move:
        logger.info("morph: move %.3f exceeds %.2f; fresh mesh", m, max_move)
        return Morphed(remesh(), False, f"move {m:.3f} exceeds {max_move:g}", m)
    return checked(mesh, move(mesh, old, new, length_scale_old, length_scale_new), m, remesh)


def checked(mesh: Mesh, moved: Mesh, m: float, remesh: Callable[[], Mesh]) -> Morphed:
    """The checks after a move, common to every map: orientation, then the initial-mesh angles."""
    flips = orientation_flips(mesh, moved) if moved is not mesh else 0
    if flips:
        logger.info("morph: %d triangles flipped or collapsed; fresh mesh", flips)
        return Morphed(remesh(), False, f"orientation: {flips} triangles flipped or collapsed", m)
    try:
        check_quality(moved)
    except ValueError as exc:
        logger.info("morph: moved mesh fails the angle check (%s); fresh mesh", exc)
        return Morphed(remesh(), False, f"quality: {exc}", m)
    logger.debug("morph: %d nodes moved, relative move %.3f", len(moved.nodes), m)
    return Morphed(moved, True, "morphed", m)


# --- The line map of the coated, embedded and layered families ------------------------------------------------------
# The fused mask outline is made of pieces of the coating, slab and gap-strip edges meeting at intersection points, so
# a breakpoint grid cannot carry these meshes. Every edge of every shape of the problem is a line; old and new lines
# correspond by (shape, edge) index, collinear edges form one line. A vertex on two non-parallel lines (a corner) goes
# to the intersection of the two new lines; a vertex on one line is interpolated between the anchors of that line
# (its edges' end points and its corners, at their new positions) by its old position along the line; every other
# vertex takes the harmonic extension (−Δu = 0 per component, P1 stiffness of the mesh, the line vertices as Dirichlet
# data) of the line vertices' displacements: R. Löhner, C. Yang, "Improved ALE mesh velocities for moving bodies",
# Commun. Numer. Methods Eng. 12(10) (1996) 599-608, eq. (10), k = 1 (its constant-coefficient form). The map is
# linear in the line data, so Z on the moved mesh is a smooth function of the geometry. A different shape list (a
# coating triangle ↔ quadrilateral, the gap strip appearing or vanishing, slabs merging), lines that stop being
# collinear, two corner lines becoming parallel or anchors changing order along a line is a topology change: a fresh
# mesh.

LINE_TOL = 1e-9  # a vertex lies on a line within this fraction of the length scale (a numerical tolerance)


class TopologyChange(Exception):
    """The new problem cannot carry the old mesh by the line map (a fresh mesh is needed)."""


def _shape_edges(problem) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray]:
    """(signature, A, B): every edge of every shape (dielectrics, then conductors) as end points (SI)."""
    sig, a, b = [], [], []
    for shape in [d.shape for d in problem.dielectrics] + [c.shape for c in problem.conductors]:
        if isinstance(shape, Rect):
            pts = [(shape.x0, shape.y0), (shape.x1, shape.y0), (shape.x1, shape.y1), (shape.x0, shape.y1)]
            pairs = list(zip(pts, pts[1:] + pts[:1]))
        elif isinstance(shape, Polygon):
            pts = list(shape.points)
            pairs = list(zip(pts, pts[1:] + pts[:1]))
        elif isinstance(shape, Segment):
            pairs = [((shape.x0, shape.y), (shape.x1, shape.y))]
        else:
            raise TopologyChange(f"no line map for {type(shape).__name__}")
        sig.append((type(shape).__name__, len(pairs)))
        a += [p for p, _ in pairs]
        b += [q for _, q in pairs]
    return sig, np.array(a, float), np.array(b, float)


def anchor_mesh(problem) -> Mesh:
    """A node-only stand-in for a mesh of ``problem``: the end points of every shape edge and
    every intersection of two non-parallel shape edges, no triangles. These are the anchors on which `LineMap.move`
    measures its range: the shape edges' end points and the corners (vertices on two non-parallel lines; a mesh of
    the fragmented geometry has a vertex exactly at each such intersection). So `line_move_before_meshing` gives the
    line map's relative move before any mesh exists, by the same code."""
    _, a, b = _shape_edges(problem)
    ls = problem.length_scale
    tol = LINE_TOL * ls
    d = b - a
    length = np.linalg.norm(d, axis=1)
    pts = [a, b]
    for i in range(len(a)):
        for j in range(i):
            if length[i] == 0 or length[j] == 0:
                continue
            den = _cross(d[i], d[j])
            if abs(den) <= 1e-12 * length[i] * length[j]:  # parallel (as `LineMap.build` on unit directions)
                continue
            t = _cross(a[j] - a[i], d[j]) / den
            u = _cross(a[j] - a[i], d[i]) / den
            if -tol / length[i] <= t <= 1 + tol / length[i] and -tol / length[j] <= u <= 1 + tol / length[j]:
                pts.append((a[i] + t * d[i])[None, :])
    x = np.unique(np.vstack(pts), axis=0)
    return Mesh(nodes=x / ls, triangles=np.zeros((0, 3), dtype=np.int64), region=np.zeros(0, dtype=np.int64),
                dirichlet_edges={}, length_scale=ls)


def line_move_before_meshing(problem0, problem1) -> float:
    """The relative move `morph_lines` would check for a mesh of ``problem0`` moved to ``problem1``, from the
    geometry alone; TopologyChange as `LineMap.move`."""
    return LineMap.build(anchor_mesh(problem0), problem0).move(problem1, problem1.length_scale)[1]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


@dataclass(frozen=True, eq=False)
class LineMap:
    """The line map of ``mesh`` (dimensionless, solved on ``problem``), built once per base mesh (`build`); ``move``
    maps it to a new problem of the same shapes."""

    mesh: Mesh
    sig: tuple
    a: np.ndarray  # (m, 2) old edge end points, SI
    b: np.ndarray
    group: np.ndarray  # (m,) line index of each edge
    first: np.ndarray  # (ng,) first edge of each line
    sense: np.ndarray  # (m,) +1 / −1: edge direction along its line's direction
    origin: np.ndarray  # (ng, 2) a point of each old line
    direction: np.ndarray  # (ng, 2) unit direction of each old line
    on_line: np.ndarray  # (n,) a line of each line vertex, −1 for interior vertices
    corner: np.ndarray  # (k,) vertex indices of the corners
    corner_lines: np.ndarray  # (k, 2) the two non-parallel lines of each corner
    line_corners: tuple  # per line: the corner vertices lying on it
    interior: np.ndarray  # vertex indices of the interior (harmonic) vertices
    fixed: np.ndarray  # vertex indices of every line vertex (corners included)
    solve_interior: object  # splu of K_II (None without interior vertices)
    k_ib: object  # K_IB (sparse)

    @staticmethod
    def build(mesh: Mesh, problem) -> "LineMap":
        import scipy.sparse.linalg as spla

        from cuzo.fem.assembly import assemble  # P1 stiffness of the mesh
        from cuzo.fem.elements import p1_stiffness

        ls = mesh.length_scale
        tol = LINE_TOL * ls
        sig, a, b = _shape_edges(problem)
        d = _unit(b - a)
        canon = np.where((d[:, 1] < 0) | ((d[:, 1] == 0) & (d[:, 0] < 0)), -1.0, 1.0)  # direction in [0°, 180°)
        dc = d * canon[:, None]
        # Collinear edges that overlap or touch form one line (few edges: O(m²) is fine); disjoint collinear segments
        # (e.g. the gap strip's top and the outer mask slab's top when between_traces = on_substrate) stay apart, since
        # their parameters may move them apart without any change of the mesh topology.
        parent = list(range(len(a)))

        def root(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        lo_s = np.minimum(np.einsum("ij,ij->i", a, dc), np.einsum("ij,ij->i", b, dc))
        hi_s = np.maximum(np.einsum("ij,ij->i", a, dc), np.einsum("ij,ij->i", b, dc))
        for i in range(len(a)):
            for j in range(i):
                if (abs(_cross(dc[j], dc[i])) < 1e-12 and abs(_cross(dc[j], a[i] - a[j])) <= tol
                        and lo_s[i] <= hi_s[j] + tol and lo_s[j] <= hi_s[i] + tol):
                    parent[root(i)] = root(j)
        roots = [root(i) for i in range(len(a))]
        index = {r_: g for g, r_ in enumerate(dict.fromkeys(roots))}
        group = np.array([index[r_] for r_ in roots])
        first = [roots.index(r_) for r_ in index]  # the first edge of each line
        first_a = np.array(first)
        origin, direction = a[first_a], dc[first_a]
        sense = np.sign(np.einsum("ij,ij->i", d, direction[group]))
        x = mesh.nodes * ls
        n = len(x)
        lines_of: list[list[int]] = [[] for _ in range(n)]
        for i in range(len(a)):  # vertices on edge i: distance ≤ tol, inside its extent
            ab = b[i] - a[i]
            length = float(np.hypot(*ab))
            rel = x - a[i]
            along = rel @ ab / length
            dist = np.abs(_cross(ab / length, rel))
            for v in np.nonzero((dist <= tol) & (along >= -tol) & (along <= length + tol))[0]:
                if group[i] not in lines_of[v]:
                    lines_of[v].append(int(group[i]))
        on_line = -np.ones(n, int)
        corner, corner_lines = [], []
        per_line: list[list[int]] = [[] for _ in first]
        for v, gs in enumerate(lines_of):
            if not gs:
                continue
            on_line[v] = gs[0]
            pair = next(((g1, g2) for k, g1 in enumerate(gs) for g2 in gs[k + 1:]
                         if abs(_cross(direction[g1], direction[g2])) > 1e-12), None)
            if pair is not None:
                corner.append(v)
                corner_lines.append(pair)
                for g in gs:
                    per_line[g].append(v)
        fixed = np.nonzero(on_line >= 0)[0]
        interior = np.nonzero(on_line < 0)[0]
        solve_interior, k_ib = None, None
        if len(interior):
            k = assemble(n, mesh.triangles, p1_stiffness(mesh.nodes, mesh.triangles, np.ones(len(mesh.triangles)))).tocsr()
            solve_interior = spla.splu(k[interior][:, interior].tocsc())
            k_ib = k[interior][:, fixed]
        return LineMap(mesh, tuple(sig), a, b, group, first_a, sense, origin, direction, on_line,
                       np.array(corner, int), np.array(corner_lines, int).reshape(-1, 2),
                       tuple(np.array(v, int) for v in per_line), interior, fixed, solve_interior, k_ib)

    def move(self, problem, length_scale_new: float) -> tuple[Mesh, float]:
        """(moved mesh in the coordinates of ``length_scale_new``, relative move: the largest relative change of any
        interval between neighbouring anchors on a line, and of the spacing of the horizontal lines); TopologyChange
        when the new problem cannot carry the mesh."""
        ls0, ls1 = self.mesh.length_scale, length_scale_new
        sig, a1, b1 = _shape_edges(problem)
        if tuple(sig) != self.sig:
            raise TopologyChange("the shapes differ in number or vertex count")
        if np.array_equal(a1, self.a) and np.array_equal(b1, self.b) and ls1 == ls0:
            return self.mesh, 0.0  # zero move: the same mesh, bit for bit
        tol1 = LINE_TOL * ls1
        f = self.first
        d1 = _unit(b1[f] - a1[f]) * self.sense[f][:, None]  # new direction of each line, oriented as the old one
        o1 = a1[f]
        da = np.abs(_cross(d1[self.group], a1 - o1[self.group]))
        db = np.abs(_cross(d1[self.group], b1 - o1[self.group]))
        if max(da.max(), db.max()) > tol1:
            raise TopologyChange("collinear edges stop being collinear")
        x0 = self.mesh.nodes * ls0
        new = np.full_like(x0, np.nan)
        if len(self.corner):  # corners: intersection of the two new lines
            g1, g2 = self.corner_lines[:, 0], self.corner_lines[:, 1]
            den = _cross(d1[g1], d1[g2])
            if np.any(np.abs(den) <= 1e-12):
                raise TopologyChange("two corner lines become parallel")
            tpar = _cross(o1[g2] - o1[g1], d1[g2]) / den
            new[self.corner] = o1[g1] + tpar[:, None] * d1[g1]
        rel_move = 0.0
        for g in range(len(f)):  # anchors of each line: its edges' end points and its corners
            edges = np.nonzero(self.group == g)[0]
            cs = self.line_corners[g]
            p_old = np.concatenate([self.a[edges], self.b[edges], x0[cs]])
            p_new = np.concatenate([a1[edges], b1[edges], new[cs]])
            s_old = (p_old - self.origin[g]) @ self.direction[g]
            s_new = (p_new - o1[g]) @ d1[g]
            order = np.argsort(s_old, kind="stable")
            s_old, s_new, p_new = s_old[order], s_new[order], p_new[order]
            keep = np.concatenate([[True], np.diff(s_old) > LINE_TOL * ls0])
            dup = np.cumsum(keep) - 1
            if np.any(np.abs(s_new - s_new[keep][dup]) > tol1):
                raise TopologyChange("points that coincide on a line separate")
            s_old, s_new, p_new = s_old[keep], s_new[keep], p_new[keep]
            if len(s_new) > 1:
                ds_old, ds_new = np.diff(s_old), np.diff(s_new)
                if np.any(ds_new <= 0):
                    raise TopologyChange("points change order along a line")
                rel_move = max(rel_move, float(np.max(np.abs((ds_new / ls1) / (ds_old / ls0) - 1.0))))
            members = np.nonzero(self.on_line == g)[0]
            members = members[np.isnan(new[members, 0])]  # line vertices (the corners are placed)
            if len(members):
                if len(s_old) == 1:
                    new[members] = p_new[0]
                else:
                    s = (x0[members] - self.origin[g]) @ self.direction[g]
                    k = np.clip(np.searchsorted(s_old, s, side="right") - 1, 0, len(s_old) - 2)
                    t = ((s - s_old[k]) / (s_old[k + 1] - s_old[k]))[:, None]
                    new[members] = p_new[k] + t * (p_new[k + 1] - p_new[k])
        horizontal = np.abs(self.direction[:, 1]) < 1e-12  # the spacing of the y-levels
        if horizontal.sum() > 1:
            order = np.argsort(self.origin[horizontal, 1])
            dy0 = np.diff(self.origin[horizontal, 1][order]) / ls0
            dy1 = np.diff(o1[horizontal, 1][order]) / ls1
            ok = dy0 > LINE_TOL
            if np.any(dy1[ok] <= 0):
                raise TopologyChange("horizontal lines change order")
            if ok.any():
                rel_move = max(rel_move, float(np.max(np.abs(dy1[ok] / dy0[ok] - 1.0))))
        if len(self.interior):
            disp = new[self.fixed] - x0[self.fixed]
            di = -np.column_stack([self.solve_interior.solve(np.asarray(self.k_ib @ disp[:, c]).ravel()) for c in (0, 1)])
            new[self.interior] = x0[self.interior] + di
        return replace(self.mesh, nodes=new / ls1, length_scale=ls1), rel_move


def morph_lines(line_map: LineMap, problem, length_scale_new: float, remesh: Callable[[], Mesh],
                max_move: float = MAX_MOVE) -> Morphed:
    """The line-map counterpart of ``morph``: the line map, then the same checks (range, orientation, angles) and the
    same fallback to ``remesh()``, logged."""
    try:
        moved, m = line_map.move(problem, length_scale_new)
    except TopologyChange as exc:
        logger.info("morph: topology change (%s); fresh mesh", exc)
        return Morphed(remesh(), False, f"topology: {exc}", float("inf"))
    if m > max_move:
        logger.info("morph: move %.3f exceeds %.2f; fresh mesh", m, max_move)
        return Morphed(remesh(), False, f"move {m:.3f} exceeds {max_move:g}", m)
    return checked(line_map.mesh, moved, m, remesh)
