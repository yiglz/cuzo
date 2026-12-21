"""gmsh implementation of the Mesher contract. Runs inside the process-wide guard.

Geometry is built with the OpenCASCADE kernel in dimensionless coordinates:
dielectric shapes, conductor holes and zero-thickness strips are fragmented into one
conforming partition; conductor pieces are removed (holes) and strips stay as embedded
edges. Boundary curves are classified by position onto conductor nets, dielectric
circles or outer sides. Element sizes grade from ``h_corner`` at conductor corners and
strip edges to ``h_max`` over ``grade_dist`` (Distance + Threshold size field), because
the field is singular there, and are bounded everywhere by the
local feature size of the geometry.
"""

import logging
import math
import re
import time
from collections import Counter
from dataclasses import replace
from types import ModuleType

import numpy as np

from cuzo.errors import CuzoError, InvalidInputError, MeshError, NodeLimitError, mesh_error
from cuzo.mesh.base import (MIN_ANGLE_DEG, Dirichlet, Disk, Mesh, MeshSettings, Polygon, Problem2D, Rect, Segment,
                                 check_dirichlet, check_quality, min_angles, projected_retry_nodes)
from cuzo.mesh.guard import gmsh_session

logger = logging.getLogger(__name__)

_LINE, _TRIANGLE = 1, 2  # gmsh element types: 2-node line, 3-node triangle
_REL_TOL = 1e-9  # position tolerance for classifying curves, relative to the domain extent (numerical tolerance)
# Dimensionless inputs to gmsh are rounded to this many decimals. gmsh's mesh
# changes with last-bit differences of its inputs (measured: scaling by 2 or 4
# reproduced the mesh, by 3 or 10 did not), so rounding makes scaled inputs mesh identically.
_DECIMALS = 12


def _q(v: float) -> float:
    return round(v, _DECIMALS)


RETRY_SIZE_FACTORS = (0.7, 0.5)  # retry policy: the size function × 0.7, then × 0.5


class MeshCache:
    """Initial meshes of one analysis, shared between the odd and even symmetry halves of a pair.

    The two half problems of a pair differ only in the condition on the symmetry side (an electric wall for the odd
    mode, a magnetic wall for the even mode). Nothing the mesher reads to build and size the mesh depends on it: the
    corners are conductor curves, the local-feature-size graph and the size fields are geometric; the condition
    only decides which outer curves carry a net's potential (`Mesh.dirichlet_edges`). Checked on 12 pair strata,
    2 boxes each, before this cache existed: nodes, triangles, regions, side and circle edges, first-attempt node
    counts and retry warnings identical.

    A key is everything `GmshMesher.mesh` reads except the outer conditions (dielectrics, conductors, length scale,
    the outer sides present, walls, settings, node limit and its name, the retry switch). A hit returns the cached
    mesh (arrays copied) with `dirichlet_edges` rebuilt for the new problem in exactly the curve order `_build`
    inserts them, so the result is the mesh a fresh call would return; it carries `reused_s`, the time the mesh
    took when it was generated, which the open-box time projection reads instead of the near-zero time of the hit
    (so the projection is unchanged). Only successful meshes are cached; a call that raises is repeated as before.
    """

    def __init__(self) -> None:
        self._entries: dict = {}

    @staticmethod
    def key(problem: Problem2D, settings: MeshSettings, max_nodes: int | None, limit_name: str, retry: bool,
            slot_form: str = "numba"):
        k = (problem.dielectrics, problem.conductors, problem.length_scale, tuple(sorted(problem.outer)), problem.walls,
             settings, max_nodes, limit_name, retry, slot_form, getattr(problem, "cuts", ()))
        try:
            hash(k)
        except TypeError:  # an unhashable input: not cached (meshed as before)
            return None
        return k

    def get(self, key, problem: Problem2D) -> Mesh | None:
        if key is None or key not in self._entries:
            return None
        mesh, plan, cost = self._entries[key]
        nets: dict = {}
        for kind, value, edges in plan:  # the insertion order of `_Geometry.curve_net` in `_build`
            if kind == "net":
                nets.setdefault(value, []).append(edges)
            elif isinstance(problem.outer[value], Dirichlet):
                nets.setdefault(problem.outer[value].net, []).append(edges)
        out = replace(mesh, nodes=mesh.nodes.copy(), triangles=mesh.triangles.copy(), region=mesh.region.copy(),
                      dirichlet_edges={k: np.vstack(v) for k, v in nets.items()},
                      side_edges={k: v.copy() for k, v in mesh.side_edges.items()},
                      circle_edges=mesh.circle_edges.copy(), circle_index=mesh.circle_index.copy(), reused_s=cost)
        try:
            check_dirichlet(out)
        except ValueError as exc:
            raise MeshError("boundary", str(exc)) from exc
        return out

    def put(self, key, mesh: Mesh, plan: list, cost: float) -> None:
        if key is not None:
            self._entries[key] = (mesh, plan, cost)


class GmshMesher:
    """Mesher backed by gmsh. ``timeout_s`` is passed to the guard (None: wait).

    ``retry`` switches the retry policy; ``slot_form`` selects how the slot bounds enter gmsh
    (`SLOT_FORMS`). The product constructs ``GmshMesher()``: retry on, the compiled form "numba".
    """

    def __init__(self, timeout_s: float | None = None, retry: bool = True, slot_form: str = "numba") -> None:
        if slot_form not in SLOT_FORMS:
            raise InvalidInputError("mesher.slot_form", f"{slot_form!r} is not one of {SLOT_FORMS}")
        self.timeout_s = timeout_s
        self.retry = retry
        self.slot_form = slot_form

    def mesh(self, problem: Problem2D, settings: MeshSettings, max_nodes: int | None = None,
             limit_name: str = "limit", cache: MeshCache | None = None) -> Mesh:
        """Initial mesh of ``problem``; MeshError("quality") if it has an angle below 20°.

        Retry policy: a mesh that fails the check is meshed again with the whole size
        function multiplied by RETRY_SIZE_FACTORS[0], and if that fails too by RETRY_SIZE_FACTORS[1] (factors of
        the original); each retry adds a warning to the returned mesh naming the failing angle, its position and
        the geometry; MeshError if every mesh fails. A mesh that passes the first time is unchanged and carries
        no warning.

        ``max_nodes`` (``limit_name`` names it in the message): a retry whose projected node count (first
        attempt / factor², ``projected_retry_nodes``) exceeds it is not generated; NodeLimitError instead
        The returned mesh carries the first attempt's node count (``Mesh.first_nodes``).

        ``cache``: the analysis's `MeshCache`; a mesh of the same problem up to its outer
        conditions is returned from it, else the mesh is generated and stored.
        """
        t0 = time.perf_counter()
        key = None if cache is None else MeshCache.key(problem, settings, max_nodes, limit_name, self.retry,
                                                       self.slot_form)
        if (hit := None if cache is None else cache.get(key, problem)) is not None:
            logger.debug("mesh: %d nodes, %d triangles reused from the other symmetry mode (generated in %.3f s)",
                         len(hit.nodes), len(hit.triangles), hit.reused_s)
            return hit
        self._want_plan = cache is not None  # `_generate` attaches the curve plan; its signature is unchanged
        mesh = self._generate(problem, settings)
        first = len(mesh.nodes)
        notes: list[str] = []
        for factor in RETRY_SIZE_FACTORS if self.retry else ():
            angles = min_angles(mesh)
            worst = int(np.argmin(angles))
            if angles[worst] >= MIN_ANGLE_DEG:
                break
            x, y = mesh.nodes[mesh.triangles[worst]].mean(axis=0) * mesh.length_scale * 1e6
            projected = projected_retry_nodes(first, factor)
            if max_nodes is not None and projected > max_nodes:
                raise NodeLimitError(
                    f"the initial mesh ({first} nodes) has a minimum angle of {angles[worst]:.3g}° below "
                    f"{MIN_ANGLE_DEG:g}° at ({x:.4g}, {y:.4g}) µm, and its retry with the size function × {factor:g} "
                    f"would have ≈ {projected} nodes, above the {limit_name} of {max_nodes}; not generated. A larger "
                    f"settings.budget.max_nodes allows it", projected)
            note = (f"initial mesh: minimum angle {angles[worst]:.3g}° below {MIN_ANGLE_DEG:g}° in the triangle "
                    f"centred at ({x:.4g}, {y:.4g}) µm; meshed again with the size function × {factor:g} "
                    f"(retry {len(notes) + 1} of {len(RETRY_SIZE_FACTORS)}); geometry: {describe(problem)}")
            logger.warning("mesh: %s", note)
            notes.append(note)
            mesh = self._generate(problem, replace(settings, size_factor=settings.size_factor * factor))
        mesh = replace(mesh, warnings=tuple(notes), first_nodes=first)
        try:  # the angle check of every initial mesh
            check_quality(mesh)
        except ValueError as exc:
            raise MeshError("quality", str(exc)) from exc
        logger.debug("mesh: %d nodes, %d triangles in %.3f s (%d retries)", len(mesh.nodes), len(mesh.triangles),
                     time.perf_counter() - t0, len(notes))
        if cache is not None:
            plan, mesh = mesh.curve_plan, replace(mesh, curve_plan=())
            cache.put(key, mesh, list(plan), time.perf_counter() - t0)
        return mesh

    _want_plan = False  # set by `mesh` for one call when a `MeshCache` is given

    def _generate(self, problem: Problem2D, settings: MeshSettings) -> Mesh:
        """One gmsh mesh of ``problem``. When `mesh` was given a `MeshCache`, the mesh carries the per-curve potential
        plan the cache needs (`Mesh.curve_plan`: (kind, net or side, edges) for every curve in `_Geometry.curve_net`'s
        insertion order in `_build`, outer sides included whatever their condition).

        At DEBUG level only it logs one "mesh phases" line: the wall
        time of the geometry build, the size fields, gmsh's generation (with gmsh's own 1D / 2D wall times from its
        logger) and the extraction, the field count, nodes and triangles. The timers only read clocks and gmsh's log;
        no option or call that shapes the mesh changes, so the mesh is the same with and without them."""
        debug = logger.isEnabledFor(logging.DEBUG)
        with gmsh_session(self.timeout_s) as gmsh:
            stage = "build"
            try:
                t0 = time.perf_counter()
                geo = _build(gmsh, problem)
                geo.slot_form = self.slot_form
                stage = "generate"
                t1 = time.perf_counter()
                _set_sizes(gmsh, problem, settings, geo)
                t2 = time.perf_counter()
                if debug:
                    gmsh.logger.start()
                gmsh.model.mesh.generate(2)
                t3 = time.perf_counter()
                gmsh_log = gmsh.logger.get() if debug else []
                if debug:
                    gmsh.logger.stop()
                stage = "extract"
                geo.want_plan = self._want_plan
                mesh = _extract(gmsh, problem, geo)
                if debug:
                    walls = _gmsh_walls(gmsh_log)
                    kinds = Counter(gmsh.model.mesh.field.getType(t) for t in gmsh.model.mesh.field.list())
                    logger.debug("mesh phases: build %.4f s, size fields %.4f s (%d fields: %s; slot bounds %d), generate "
                                 "%.4f s (gmsh 1D %s s, 2D %s s), extract %.4f s; %d nodes, %d triangles", t1 - t0, t2 - t1,
                                 sum(kinds.values()), " ".join(f"{k} {v}" for k, v in sorted(kinds.items())), geo.slots, t3 - t2,
                                 walls.get(1, "?"), walls.get(2, "?"), time.perf_counter() - t3, len(mesh.nodes),
                                 len(mesh.triangles))
            except CuzoError:
                raise
            except Exception as exc:
                raise mesh_error(stage, str(exc)) from exc
        return replace(mesh, curve_plan=tuple(geo.plan_edges)) if self._want_plan else mesh

def _gmsh_walls(lines: list[str]) -> dict[int, str]:
    """gmsh's own wall times per dimension from its log lines "Done meshing 1D (Wall 0.00123s, CPU …)" (DEBUG
    diagnosis only); a dimension gmsh did not report is missing."""
    out: dict[int, str] = {}
    for ln in lines:
        m = _WALL_RE.search(ln)
        if m:
            out[int(m.group(1))] = m.group(2)
    return out


_WALL_RE = re.compile(r"Done meshing (\d)D \(Wall ([0-9.eE+-]+)s")


class _Geometry:
    def __init__(self) -> None:
        self.region_surfaces: list[list[int]] = []
        self.curve_net: dict[int, int] = {}  # Dirichlet curves
        self.net_plan: dict[int, tuple[str, object]] = {}  # curve -> ("net", net) / ("side", side), for MeshCache
        self.want_plan = False
        self.plan_edges: list = []
        self.curve_side: dict[int, str] = {}  # outer-boundary curves
        self.curve_circle: dict[int, int] = {}  # curves on a circle
        self.circles: list[tuple[float, float, float]] = []
        self.corners: list[int] = []
        self.thin_surfaces: list[int] = []  # surfaces of the dielectrics marked thin_gap
        self.slots = 0  # slot bounds of this mesh (DEBUG line)
        self.keep: tuple = ()  # objects gmsh's compiled size callback reads, kept alive for the session
        self.slot_form = "numba"  # the mesher's `slot_form` (set by `GmshMesher._generate`)


def _scaled_rect(r: Rect, s: float) -> tuple[float, float, float, float]:
    return _q(r.x0 * s), _q(r.y0 * s), _q(r.x1 * s), _q(r.y1 * s)


def _scaled_disk(d: Disk, s: float) -> tuple[float, float, float]:
    return _q(d.cx * s), _q(d.cy * s), _q(d.r * s)


def _add_surface(occ, shape: Rect | Disk | Polygon, s: float) -> int:
    if isinstance(shape, Polygon):
        pts = [occ.addPoint(_q(x * s), _q(y * s), 0.0) for x, y in shape.points]
        lines = [occ.addLine(a, b) for a, b in zip(pts, pts[1:] + pts[:1])]
        return occ.addPlaneSurface([occ.addCurveLoop(lines)])
    if isinstance(shape, Rect):
        x0, y0, x1, y1 = _scaled_rect(shape, s)
        return occ.addRectangle(x0, y0, 0.0, _q(x1 - x0), _q(y1 - y0))
    cx, cy, r = _scaled_disk(shape, s)
    return occ.addDisk(cx, cy, 0.0, r, r)


def _midpoint(gmsh: ModuleType, curve: int) -> tuple[float, float]:
    lo, hi = gmsh.model.getParametrizationBounds(1, curve)
    x, y, _ = gmsh.model.getValue(1, curve, [0.5 * (lo[0] + hi[0])])
    return x, y


def _on_shape(x: float, y: float, shape, s: float, tol: float) -> bool:
    if isinstance(shape, Rect):
        x0, y0, x1, y1 = _scaled_rect(shape, s)
        inside_x, inside_y = x0 - tol <= x <= x1 + tol, y0 - tol <= y <= y1 + tol
        return (inside_x and (abs(y - y0) < tol or abs(y - y1) < tol)) or (inside_y and (abs(x - x0) < tol or abs(x - x1) < tol))
    if isinstance(shape, Disk):
        cx, cy, r = _scaled_disk(shape, s)
        return abs(math.hypot(x - cx, y - cy) - r) < tol
    if isinstance(shape, Polygon):
        pts = [(_q(px * s), _q(py * s)) for px, py in shape.points]
        for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
            dx, dy = bx - ax, by - ay
            tt = min(1.0, max(0.0, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)))
            if math.hypot(x - ax - tt * dx, y - ay - tt * dy) < tol:
                return True
        return False
    x0, x1, yy = _q(shape.x0 * s), _q(shape.x1 * s), _q(shape.y * s)
    return x0 - tol <= x <= x1 + tol and abs(y - yy) < tol


def _crosses(shape: Rect | Disk | Polygon | Segment, x: float) -> bool:
    """Whether the vertical line at x passes through the shape's interior or touches it."""
    if isinstance(shape, (Rect, Segment)):
        return shape.x0 <= x <= shape.x1
    if isinstance(shape, Polygon):
        return min(px for px, _ in shape.points) <= x <= max(px for px, _ in shape.points)
    return abs(x - shape.cx) <= shape.r


def _build(gmsh: ModuleType, p: Problem2D) -> _Geometry:
    s = 1.0 / p.length_scale
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("General.NumThreads", 1)  # reproducible meshes
    # Frontal-Delaunay, set explicitly: gmsh 4.15.2's default, so no mesh changes (checked bit-identical); a gmsh
    # version change can then not change the algorithm silently
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.add("cuzo")
    occ = gmsh.model.occ
    geo = _Geometry()

    base = [k for k, d in enumerate(p.dielectrics) if not d.overlay]
    over = [k for k, d in enumerate(p.dielectrics) if d.overlay]
    if len({p.dielectrics[k].er for k in over}) > 1:
        raise MeshError("build", "overlay dielectrics must share one εr")
    if len({p.dielectrics[k].thin_gap for k in over}) > 1:
        raise MeshError("build", "overlay dielectrics must share one thin_gap mark")
    d_tags = [_add_surface(occ, p.dielectrics[k].shape, s) for k in base]
    if over:  # the overlay regions united into one (the conformal mask; Dielectric docstring)
        o_tags = [_add_surface(occ, p.dielectrics[k].shape, s) for k in over]
        if len(o_tags) > 1:
            fused, _ = occ.fuse([(2, o_tags[0])], [(2, t) for t in o_tags[1:]])
            o_tags = [tag for dim, tag in fused if dim == 2]
        d_tags += o_tags
    tools: list[tuple[int, int]] = []
    tool_is_hole: list[bool] = []
    for c in p.conductors:
        if isinstance(c.shape, Segment):
            y = _q(c.shape.y * s)
            a, b = occ.addPoint(_q(c.shape.x0 * s), y, 0.0), occ.addPoint(_q(c.shape.x1 * s), y, 0.0)
            tools.append((1, occ.addLine(a, b)))
            tool_is_hole.append(False)
        else:
            tools.append((2, _add_surface(occ, c.shape, s)))
            tool_is_hole.append(True)
    if p.cuts:  # construction lines (Problem2D.cuts), fragmented with the rest after the conductors
        rects = [p.dielectrics[k].shape for k in base]
        if not all(isinstance(r, Rect) for r in rects):
            raise MeshError("build", "construction lines need a domain tiled by rectangles")
        y0, y1 = _q(min(r.y0 for r in rects) * s), _q(max(r.y1 for r in rects) * s)
        for x in p.cuts:
            if any(_crosses(c.shape, x) for c in p.conductors):
                raise MeshError("build", f"a construction line at x = {x / 1e-6:.4g} µm crosses a conductor")
            xc = _q(x * s)
            tools.append((1, occ.addLine(occ.addPoint(xc, y0, 0.0), occ.addPoint(xc, y1, 0.0))))
    nd, nc = len(d_tags), len(p.conductors)
    if nd + len(tools) > 1:
        _, pieces = occ.fragment([(2, t) for t in d_tags], tools)
    else:  # a single shape: nothing to fragment
        pieces = [[(2, d_tags[0])]]
    holes = {tag for k, m in enumerate(pieces[nd:nd + nc]) if tool_is_hole[k] for dim, tag in m if dim == 2}
    strip_curves: list[tuple[int, int]] = []  # (curve, net)
    for k, m in enumerate(pieces[nd:nd + nc]):
        if not tool_is_hole[k]:
            strip_curves += [(tag, p.conductors[k].net) for dim, tag in m if dim == 1]
    by_input = [[tag for dim, tag in pieces[i] if dim == 2 and tag not in holes] for i in range(nd)]
    covered = {tag for i in range(len(base), nd) for tag in by_input[i]}  # pieces under the overlay
    geo.region_surfaces = [[] for _ in p.dielectrics]
    for i, k in enumerate(base):
        geo.region_surfaces[k] = [tag for tag in by_input[i] if tag not in covered]
    if over:
        geo.region_surfaces[over[0]] = sorted(covered)
    geo.thin_surfaces = [t for k, d in enumerate(p.dielectrics) if d.thin_gap for t in geo.region_surfaces[k]]
    if holes:
        occ.remove([(2, t) for t in sorted(holes)], recursive=False)
    occ.synchronize()

    surfaces = [(2, t) for tags in geo.region_surfaces for t in tags]
    boundary = [c for _, c in gmsh.model.getBoundary(surfaces, combined=True, oriented=False, recursive=False)]
    xmin = ymin = math.inf
    xmax = ymax = -math.inf
    for d in p.dielectrics:
        if d.overlay:  # inside the domain
            continue
        if isinstance(d.shape, Rect):
            x0, y0, x1, y1 = _scaled_rect(d.shape, s)
        else:
            cx, cy, r = _scaled_disk(d.shape, s)
            x0, y0, x1, y1 = cx - r, cy - r, cx + r, cy + r
        xmin, ymin, xmax, ymax = min(xmin, x0), min(ymin, y0), max(xmax, x1), max(ymax, y1)
    tol = _REL_TOL * max(xmax - xmin, ymax - ymin)

    def circle_id(shape: Disk) -> int:
        c = _scaled_disk(shape, s)
        if c not in geo.circles:
            geo.circles.append(c)
        return geo.circles.index(c)

    corners: set[int] = set()
    for curve, net in strip_curves:
        geo.curve_net[curve] = net
        geo.net_plan[curve] = ("net", net)
        corners.update(pt for _, pt in gmsh.model.getBoundary([(1, curve)], combined=False, oriented=False))
    for curve in boundary:
        x, y = _midpoint(gmsh, curve)
        cond = next((c for c in p.conductors if not isinstance(c.shape, Segment) and _on_shape(x, y, c.shape, s, tol)), None)
        if cond is not None:
            geo.curve_net[curve] = cond.net
            geo.net_plan[curve] = ("net", cond.net)
            if isinstance(cond.shape, Disk):
                geo.curve_circle[curve] = circle_id(cond.shape)
            else:
                corners.update(pt for _, pt in gmsh.model.getBoundary([(1, curve)], combined=False, oriented=False))
            continue
        disk = next((d.shape for d in p.dielectrics if isinstance(d.shape, Disk) and _on_shape(x, y, d.shape, s, tol)), None)
        if disk is not None:
            side = "outer"
            geo.curve_circle[curve] = circle_id(disk)
        else:
            side = ("bottom" if abs(y - ymin) < tol else "top" if abs(y - ymax) < tol
                    else "left" if abs(x - xmin) < tol else "right" if abs(x - xmax) < tol else None)
        if side is None or side not in p.outer:
            raise MeshError("classify", f"boundary curve {curve} is on no conductor and no outer side")
        geo.curve_side[curve] = side
        geo.net_plan.setdefault(curve, ("side", side))  # whatever its condition: decided per problem on reuse
        if isinstance(p.outer[side], Dirichlet):
            geo.curve_net[curve] = p.outer[side].net
    geo.corners = sorted(corners)
    return geo


def describe(p: Problem2D) -> str:
    """The geometry of ``p`` in µm, for warnings: conductors and the domain extent."""
    um = 1e6

    def shape(c) -> str:
        if isinstance(c, Rect):
            return f"rect ({c.x0 * um:.4g}, {c.y0 * um:.4g})–({c.x1 * um:.4g}, {c.y1 * um:.4g})"
        if isinstance(c, Segment):
            return f"strip x {c.x0 * um:.4g}–{c.x1 * um:.4g} at y {c.y * um:.4g}"
        if isinstance(c, Polygon):
            return "polygon " + "–".join(f"({x * um:.4g}, {y * um:.4g})" for x, y in c.points)
        return f"disc ({c.cx * um:.4g}, {c.cy * um:.4g}) r {c.r * um:.4g}"
    rects = [d.shape for d in p.dielectrics if isinstance(d.shape, Rect)]
    box = (f"; domain x {min(r.x0 for r in rects) * um:.4g}–{max(r.x1 for r in rects) * um:.4g}, "
           f"y {min(r.y0 for r in rects) * um:.4g}–{max(r.y1 for r in rects) * um:.4g}") if rects else ""
    return "conductors " + ", ".join(shape(c.shape) for c in p.conductors) + box


def _straight(gmsh: ModuleType, curve: int, a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    """Whether a curve that gmsh does not type `Line` is a straight segment a–b: OCC returns some straight edges of
    fused shapes (the united mask) as `TrimmedCurve`. True
    when its points at a quarter, half and three quarters of the parameter range lie on the chord within tol."""
    lo, hi = gmsh.model.getParametrizationBounds(1, curve)
    u = [lo[0] + f * (hi[0] - lo[0]) for f in (0.25, 0.5, 0.75)]
    p = np.array(gmsh.model.getValue(1, curve, u), dtype=float).reshape(-1, 3)[:, :2]
    ab = b - a
    chord = float(np.linalg.norm(ab))
    if not chord > 0:  # a closed curve (a = b): not a segment; the same answer the NaN comparison gave
        return False
    cross = np.abs(ab[0] * (p[:, 1] - a[1]) - ab[1] * (p[:, 0] - a[0])) / chord
    return bool((cross <= tol).all())


def _features(gmsh: ModuleType) -> tuple[list[int], np.ndarray, np.ndarray, np.ndarray]:
    """The planar straight-line graph of the built model (dimensionless): vertex point tags, their coordinates
    (n, 2), straight segments as vertex index pairs (m, 2), and their coordinates (m, 2, 2). Curves that are not straight lines
    (circles) and their end points are left out; a straight curve of another gmsh type
    (`TrimmedCurve` from fused overlays, `_straight`) is a segment."""
    point_tags = [t for _, t in gmsh.model.getEntities(0)]
    index = {t: k for k, t in enumerate(point_tags)}
    xy = np.array([gmsh.model.getValue(0, t, [])[:2] for t in point_tags], dtype=float).reshape(-1, 2)
    tol = _REL_TOL * float(np.ptp(xy, axis=0).max()) if len(xy) else 0.0
    keep = np.ones(len(point_tags), dtype=bool)
    segs = []
    for _, c in gmsh.model.getEntities(1):
        ends = [t for _, t in gmsh.model.getBoundary([(1, c)], combined=False, oriented=False)]
        line = gmsh.model.getType(1, c) == "Line" or (
            len(ends) == 2 and _straight(gmsh, c, xy[index[ends[0]]], xy[index[ends[1]]], tol))
        if not line or len(ends) != 2:
            keep[[index[t] for t in ends]] = False
            continue
        segs.append((index[ends[0]], index[ends[1]]))
    seg = np.array(segs, dtype=np.int64).reshape(-1, 2)
    if not keep.all():  # drop points on circles and renumber
        new = np.cumsum(keep) - 1
        seg = seg[keep[seg].all(axis=1)]
        seg = new[seg]
        xy = xy[keep]
        point_tags = [t for t, k in zip(point_tags, keep) if k]
    return point_tags, xy, seg, xy[seg]


def _point_segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points p (n, 2) to segments a–b (m, 2 each): (n, m)."""
    ab = b - a
    ap = p[:, None, :] - a[None, :, :]
    tt = np.clip(np.einsum("nmk,mk->nm", ap, ab) / np.einsum("mk,mk->m", ab, ab), 0.0, 1.0)
    return np.linalg.norm(ap - tt[..., None] * ab[None, :, :], axis=2)


def lfs_features(xy: np.ndarray, seg: np.ndarray, pts: np.ndarray, tol: float):
    """Vertex and gap features of the local feature size, as defined by J. Ruppert, "A new and simple algorithm
    for quality 2-dimensional mesh generation", UC Berkeley, Computer Science Division, Technical Report
    UCB/CSD-92-694, 1992.

    Returns (lfs per vertex (n,), gap regions as rows (x0, y0, x1, y1, d)). lfs(v) is the smallest distance from
    v to another vertex or to a segment that does not end at v. A gap region is the rectangle between the
    overlapping parts of two parallel axis-aligned segments without a common end point, at distance d > tol, with
    an overlap longer than tol. Pure geometry, vectorised; lengths in the model's units.
    """
    n = len(xy)
    dv = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
    np.fill_diagonal(dv, np.inf)
    ds = _point_segment_distance(xy, pts[:, 0], pts[:, 1])
    incident = np.zeros((n, len(seg)), dtype=bool)
    incident[seg[:, 0], np.arange(len(seg))] = True
    incident[seg[:, 1], np.arange(len(seg))] = True
    ds[incident] = np.inf
    lfs = np.minimum(dv.min(axis=1, initial=np.inf), ds.min(axis=1, initial=np.inf))
    gaps = []
    d = pts[:, 1] - pts[:, 0]
    horiz = np.abs(d[:, 1]) <= tol
    vert = np.abs(d[:, 0]) <= tol
    for mask, along, across in ((horiz, 0, 1), (vert, 1, 0)):
        idx = np.flatnonzero(mask)
        if len(idx) < 2:
            continue
        lo = pts[idx, :, along].min(axis=1)
        hi = pts[idx, :, along].max(axis=1)
        pos = pts[idx, 0, across]
        i, j = np.triu_indices(len(idx), k=1)
        olo, ohi = np.maximum(lo[i], lo[j]), np.minimum(hi[i], hi[j])
        dist = np.abs(pos[i] - pos[j])
        share = (seg[idx[i]][:, :, None] == seg[idx[j]][:, None, :]).any(axis=(1, 2))
        ok = (ohi - olo > tol) & (dist > tol) & ~share
        for a, b, c0, c1, dd in zip(olo[ok], ohi[ok], np.minimum(pos[i], pos[j])[ok], np.maximum(pos[i], pos[j])[ok], dist[ok]):
            gaps.append((a, c0, b, c1, dd) if along == 0 else (c0, a, c1, b, dd))
    return lfs, np.array(sorted(set(gaps)), dtype=float).reshape(-1, 5)


def slot_features(xy: np.ndarray, seg: np.ndarray, tol: float, g: float, c_g: float) -> list[tuple]:
    """Slot features of the local-feature-size function: every pair of non-incident
    straight segments A, B other than the axis-aligned parallel pairs (the gap features of ``lfs_features``) whose
    angle φ satisfies sin(φ/2) < g / (2·c_g), parallel pairs that are not axis-aligned included, that face each other:
    each lies wholly on one side of the other's line, their projections on the bisector overlap by more than tol, and no
    other segment enters the facing region R (a conductor outline or any other feature between them blocks the pair:
    they must face each other through one dielectric region; the caller also requires R's centre to
    lie in a dielectric).

    Returns rows (n, c, quad): between the two lines d_A + d_B = L0(x) = n·x + c (the signed distances to the two
    lines, both positive there; n = n_A + n_B with the normals towards the other segment), and quad (4, 2) is the
    facing region R, the convex quadrilateral of the two overlapping parts, its caps perpendicular to the bisector.
    In R the bound c_g·L0 has gradient c_g·|n| = 2·c_g·sin(φ/2) < g, so it keeps the gradation of the size function
    (the condition above is that bound). In a parallel gap L0 = d, the gap feature's c_g·d. Lengths in model units.
    """
    if len(seg) < 2:
        return []
    a, b = xy[seg[:, 0]], xy[seg[:, 1]]
    d = b - a
    length = np.linalg.norm(d, axis=1)
    u = d / length[:, None]
    horiz, vert = np.abs(d[:, 1]) <= tol, np.abs(d[:, 0]) <= tol
    i, j = np.triu_indices(len(seg), k=1)
    cos = np.abs(np.einsum("nk,nk->n", u[i], u[j])).clip(0.0, 1.0)
    sin_half = np.sqrt((1.0 - cos) / 2.0)
    share = (seg[i][:, :, None] == seg[j][:, None, :]).any(axis=(1, 2))
    gap = (horiz[i] & horiz[j]) | (vert[i] & vert[j])
    keep = np.flatnonzero((sin_half < g / (2.0 * c_g)) & ~share & ~gap)
    out = []
    for p, q in zip(i[keep], j[keep]):
        ua, ub = u[p], u[q] if u[p] @ u[q] >= 0 else -u[q]
        na, nb = np.array([-ua[1], ua[0]]), np.array([-ub[1], ub[0]])
        sa = (np.array([a[q], b[q]]) - a[p]) @ na  # B's ends against A's line
        sb = (np.array([a[p], b[p]]) - a[q]) @ nb  # A's ends against B's line
        if not ((sa > tol).all() or (sa < -tol).all()) or not ((sb > tol).all() or (sb < -tol).all()):
            continue  # a segment crosses or touches the other's line: not facing
        na, nb = (na if sa[0] > 0 else -na), (nb if sb[0] > 0 else -nb)
        w = (ua + ub) / np.linalg.norm(ua + ub)
        za, zb = np.sort([a[p] @ w, b[p] @ w]), np.sort([a[q] @ w, b[q] @ w])
        lo, hi = max(za[0], zb[0]), min(za[1], zb[1])
        if hi - lo <= tol:
            continue
        on_a = lambda z: a[p] + (z - a[p] @ w) / (ua @ w) * ua  # noqa: E731
        on_b = lambda z: a[q] + (z - a[q] @ w) / (ub @ w) * ub  # noqa: E731
        quad = np.array([on_a(lo), on_a(hi), on_b(hi), on_b(lo)])
        others = np.ones(len(seg), dtype=bool)
        others[[p, q]] = False
        if _enters(quad, a[others], b[others], tol):
            continue
        n = na + nb
        out.append((n, -(na @ a[p] + nb @ a[q]), quad))
    return out


def _enters(quad: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    """True if any segment a[k]–b[k] has a part longer than tol strictly inside the convex quad, more than tol from its
    edges (Cyrus–Beck clipping against the quad's four inward half-planes)."""
    if len(a) == 0:
        return False
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    centre = quad.mean(axis=0)
    d = b - a
    for e in range(4):
        p, q = quad[e], quad[(e + 1) % 4]
        nrm = np.array([q[1] - p[1], p[0] - q[0]])
        nrm /= np.linalg.norm(nrm)
        if (centre - p) @ nrm < 0:
            nrm = -nrm  # inward
        num = (a - p) @ nrm - tol  # inside by more than tol: num + t·den > 0
        den = d @ nrm
        with np.errstate(divide="ignore", invalid="ignore"):
            t = -num / den
        enter, leave = den > 0, den < 0
        t0 = np.where(enter, np.maximum(t0, t), t0)
        t1 = np.where(leave, np.minimum(t1, t), t1)
        t1 = np.where((den == 0) & (num <= 0), -1.0, t1)  # parallel and outside
    return bool(((t1 - t0) * np.linalg.norm(d, axis=1) > tol).any())


def slot_expression(n: np.ndarray, c: float, quad: np.ndarray, c_g: float, g: float, k: float, h_max: float) -> str:
    """gmsh MathEval expression of a slot feature, in model units: k·min(h_max, F(x, y)) with
    F(x) = min over y in R of (c_g·L0(y) + g·|x − y|), the g-Lipschitz (McShane) extension of the bound c_g·L0 from
    the facing region R ([McShane] E. J. McShane, "Extension of range of functions", Bull. Amer. Math. Soc. 40(12) (1934)
    837–842, Theorem 1). Inside R, F = c_g·L0 (its gradient is below g); outside, the minimum over R lies on
    one of its four edges p→q, where it is closed-form: along the edge the bound changes by α = c_g·(L0(q) − L0(p))
    and the minimiser of α·s/ℓ + g·sqrt((s − s0)² + h²) is s0 − β·h / sqrt(1 − β²), β = α / (g·ℓ) (|β| < 1),
    clamped to [0, ℓ]. Only +, −, ·, /, sqrt, min and max, so the same string evaluates in Python (unit test)."""
    f = lambda v: f"({float(v):.17g})"  # noqa: E731
    lin = f"({f(c_g * n[0])}*x+{f(c_g * n[1])}*y+{f(c_g * c)})"
    terms = []
    out = []
    for e in range(4):
        p, q = quad[e], quad[(e + 1) % 4]
        ell = float(np.linalg.norm(q - p))
        ex, ey = (q - p) / ell
        lp, lq = c_g * (n @ p + c), c_g * (n @ q + c)
        beta = (lq - lp) / (g * ell)
        s0 = f"(((x-{f(p[0])})*{f(ex)})+((y-{f(p[1])})*{f(ey)}))"
        cr = f"(((x-{f(p[0])})*{f(ey)})-((y-{f(p[1])})*{f(ex)}))"  # signed: > 0 on the right of p→q
        h = f"sqrt({cr}*{cr})"
        s = f"min({f(ell)},max(0,{s0}-{f(beta / np.sqrt(1.0 - beta * beta))}*{h}))"
        terms.append(f"({f(lp)}+{f((lq - lp) / ell)}*{s}+{f(g)}*sqrt(({s}-{s0})*({s}-{s0})+{cr}*{cr}))")
        out.append(cr)
    # inward side of each edge: the quad's centre decides the sign
    centre = quad.mean(axis=0)
    signs = []
    for e in range(4):
        p, q = quad[e], quad[(e + 1) % 4]
        ex, ey = (q - p) / np.linalg.norm(q - p)
        signs.append(1.0 if (centre[0] - p[0]) * ey - (centre[1] - p[1]) * ex > 0 else -1.0)
    outside = "+".join(f"max(0,{f(-sg)}*{cr})" for sg, cr in zip(signs, out))
    inside = f"({lin}+{f(1e3 * g)}*({outside}))"  # 1e3·g: a penalty that switches the bound off outside R; a choice, not derived
    expr = inside
    for t in terms:
        expr = f"min({expr},{t})"
    return f"{f(k)}*min({f(h_max)},{expr})"


def _set_sizes(gmsh: ModuleType, p: Problem2D, st: MeshSettings, geo: _Geometry) -> None:
    """Size field: the minimum of linear ramps from a feature's size to h_max.

    *Local feature size:* every vertex v of the straight-line graph gets c_v·lfs(v) and every gap region (two
    parallel segments facing each other at distance d) gets c_g·d, each growing with slope g to h_max (Distance +
    Threshold per vertex size, Box with a transition per gap). The remaining ramps:

    Features are conductor corners and strip ends (h_min = h_corner) and every circle (h_min = the
    circle's edge length 2πr/circle_segments, the size the curvature option gives on it, or
    h_corner when circle_segments is 0). Without the circle ramps, a mesh whose only curved
    features are circles jumped from the circle's edge length straight to h_max and produced
    slivers. Every horizontal layer that
    spans the domain's width and is thinner than h_max (the microstrip substrate; mask and cover
    layers) also bounds the size by its thickness inside it: with h_max = 0.5 × margin far larger than the
    layer, the layer otherwise fills with slivers far from the trace; that bound is the
    gap feature of the layer. gmsh fields Distance, Threshold, Box and Min: the gmsh 4.15 reference manual,
    "Specifying mesh element sizes", and C. Geuzaine, J.-F. Remacle, "Gmsh: a 3-D finite element mesh generator
    with built-in pre- and post-processing facilities", Int. J. Numer. Methods Eng. 79(11) (2009) 1309-1331.
    Every size is multiplied by ``st.size_factor`` (distances are not),
    which scales the whole size function uniformly (the generic retry).
    """
    s = 1.0 / p.length_scale
    k = st.size_factor
    gmsh.option.setNumber("Mesh.ElementOrder", 1)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", st.circle_segments)  # elements per 2π on curves
    gmsh.option.setNumber("Mesh.MeshSizeMax", _q(k * st.h_max * s))
    f = gmsh.model.mesh.field

    def ramp(h_min: float, points: list[int] = (), curves: list[int] = ()) -> int:
        dist = f.add("Distance")
        if points:
            f.setNumbers(dist, "PointsList", list(points))
        if curves:
            f.setNumbers(dist, "CurvesList", list(curves))
            f.setNumber(dist, "Sampling", max(100, 4 * st.circle_segments))  # points per curve (this project's choice)
        th = f.add("Threshold")
        f.setNumber(th, "InField", dist)
        f.setNumber(th, "SizeMin", _q(k * min(h_min, st.h_max) * s))
        f.setNumber(th, "SizeMax", _q(k * st.h_max * s))
        f.setNumber(th, "DistMin", 0.0)
        f.setNumber(th, "DistMax", _q(st.grade_dist * s))
        return th

    fields = [ramp(st.h_corner, points=geo.corners)] if geo.corners else []
    for ic, (_, _, r) in enumerate(geo.circles):  # r is dimensionless here
        curves = sorted(c for c, ci in geo.curve_circle.items() if ci == ic)
        h_circle = 2 * math.pi * r * p.length_scale / st.circle_segments if st.circle_segments > 0 else st.h_corner
        fields.append(ramp(h_circle, curves=curves))
    fields += _lfs_fields(gmsh, st, s, k, geo)
    if not fields:
        return
    if len(fields) == 1:
        f.setAsBackgroundMesh(fields[0])
        return
    lowest = f.add("Min")
    f.setNumbers(lowest, "FieldsList", fields)
    f.setAsBackgroundMesh(lowest)


def _lfs_fields(gmsh: ModuleType, st: MeshSettings, s: float, k: float, geo: _Geometry) -> list[int]:
    """gmsh fields of the local-feature-size bound; sizes in model units (lengths × s), times k.

    A gap region counts only if the two segments face each other through the meshed domain (its centre lies in a
    dielectric surface): the faces of a conductor face each other through the conductor, which is not meshed, so
    they constrain no triangle."""
    if st.lfs_vertex <= 0:
        return []
    f = gmsh.model.mesh.field
    tags, xy, seg, pts = _features(gmsh)
    if len(xy) == 0 or len(seg) == 0:
        return []
    h_max = st.h_max * s
    tol = _REL_TOL * float(np.ptp(xy, axis=0).max())
    lfs, gaps = lfs_features(xy, seg, pts, tol)
    fields = []
    sizes: dict[float, list[int]] = {}
    for tag, size, (vx, vy) in zip(tags, st.lfs_vertex * lfs, xy):
        if size < h_max:
            sizes.setdefault(_q(size), []).append(tag)
    for size, tags in sorted(sizes.items()):
        dist = f.add("Distance")
        f.setNumbers(dist, "PointsList", tags)
        th = f.add("Threshold")
        f.setNumber(th, "InField", dist)
        f.setNumber(th, "SizeMin", _q(k * size))
        f.setNumber(th, "SizeMax", _q(k * h_max))
        f.setNumber(th, "DistMin", 0.0)
        f.setNumber(th, "DistMax", _q((h_max - size) / st.lfs_slope))
        fields.append(th)
    surfaces = [t for tags in geo.region_surfaces for t in tags]
    # A gap whose centre lies in a thin layer (``Dielectric.thin_gap``) gets c_g,thin·d. With c_g,thin = c_g
    # (or no marked region) the marked test is skipped, so the fields are exactly those of plain c_g sizing.
    thin = geo.thin_surfaces if st.lfs_gap_thin != st.lfs_gap else []
    coarsened = 0
    for x0, y0, x1, y1, d in gaps:
        size = st.lfs_gap * d
        if min(size, st.lfs_gap_thin * d if thin else size) >= h_max:
            continue
        centre = [0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.0]
        if thin and any(gmsh.model.isInside(2, t, centre) for t in thin):
            size = st.lfs_gap_thin * d
            coarsened += 1
            if size >= h_max:
                continue
        elif size >= h_max or not any(gmsh.model.isInside(2, t, centre) for t in surfaces):
            continue
        box = f.add("Box")
        for name, v in (("VIn", k * size), ("VOut", k * h_max), ("XMin", x0), ("XMax", x1), ("YMin", y0), ("YMax", y1),
                        ("Thickness", (h_max - size) / st.lfs_slope)):
            f.setNumber(box, name, _q(v))
        fields.append(box)
    if thin:
        logger.debug("mesh: %d of %d gap features in thin layers sized with c_g,thin = %g", coarsened, len(gaps),
                     st.lfs_gap_thin)
    # Slot features: facing non-incident segment pairs the gap features do not cover; a bound only where it is
    # below h_max somewhere in R and R faces through a dielectric (its centre lies in one), as for gaps.
    slots = []
    for n, c, quad in slot_features(xy, seg, tol, st.lfs_slope, st.lfs_gap):
        if st.lfs_gap * float((quad @ n + c).min()) >= h_max:
            continue
        centre = [*quad.mean(axis=0), 0.0]
        if not any(gmsh.model.isInside(2, t, centre) for t in surfaces):
            continue
        slots.append((n, c, quad))
    geo.slots = len(slots)
    if geo.slot_form == "matheval":  # the test-only reference form
        for n, c, quad in slots:
            me = f.add("MathEval")
            f.setString(me, "F", slot_expression(n, c, quad, st.lfs_gap, st.lfs_slope, k, h_max))
            fields.append(me)
    elif slots and geo.slot_form == "numba":  # the product form: the same values, compiled (`slot_numba`)
        import ctypes

        from cuzo.mesh import slot_numba
        data = slot_numba.pack([slot_bound(n, c, quad, st.lfs_gap, st.lfs_slope, k, h_max).params for n, c, quad in slots])
        geo.keep = (data, slot_numba.size_callback)  # alive until the session ends
        ierr = ctypes.c_int()
        gmsh.lib.gmshModelMeshSetSizeCallback(slot_numba.size_callback.ctypes, ctypes.c_void_p(data.ctypes.data),
                                              ctypes.byref(ierr))
        if ierr.value != 0:
            raise MeshError("generate", f"gmshModelMeshSetSizeCallback failed ({ierr.value})")
    return fields


# How the slot bounds enter gmsh (`GmshMesher(slot_form=...)`): "numba" (the product form: compiled, called by gmsh
# as a C function) or "matheval" (one MathEval field per slot), kept as the test-only reference the product's meshes
# are compared with.
SLOT_FORMS = ("numba", "matheval")


def slot_bound(n: np.ndarray, c: float, quad: np.ndarray, c_g: float, g: float, k: float, h_max: float):
    """The slot bound of ``slot_expression`` as a function bound(x, y, lc) = min(lc, k·min(h_max, F(x, y))) for gmsh's
    size callback.

    *Same values:* F is evaluated with the operations of the MathEval string in the same order, on the same constants
    (each passed through the same '%.17g' text), so its value is the string's value bit for bit (unit test; the meshes
    of 537 analyses, 923 gmsh meshes, were identical).
    *Why faster:* gmsh evaluates the size about 50 000–90 000 times per mesh in 1D, at about 7 µs per MathEval field
    and evaluation (measured). Most points are far from R, where the slot cannot
    bind; a lower bound skips the exact evaluation there. Every edge term of F is c_g·L0 at a point of R plus g times
    the distance to it, so it is ≥ Fmin + g·dist(x, R) ≥ Fmin + g·dist(x, bbox R), Fmin = c_g·min over R of L0 (at a
    vertex, L0 being linear); F is the min of the first operand (``inside``, computed exactly as in F) and the edge
    terms, so F ≥ min(inside, that bound × (1 − 1e-9)) (the factor absorbs rounding). If k·min(h_max, the bound) ≥
    lc, then min(lc, k·min(h_max, F)) = lc exactly, and F is not evaluated."""
    f = lambda v: float(f"{float(v):.17g}")  # noqa: E731  (the constants exactly as the string carries them)
    lin = (f(c_g * n[0]), f(c_g * n[1]), f(c_g * c))
    edges, signs = [], []
    centre = quad.mean(axis=0)
    for e in range(4):
        p, q = quad[e], quad[(e + 1) % 4]
        ell = float(np.linalg.norm(q - p))
        ex, ey = (q - p) / ell
        lp, lq = c_g * (n @ p + c), c_g * (n @ q + c)
        beta = (lq - lp) / (g * ell)
        edges.append((f(p[0]), f(p[1]), f(ex), f(ey), f(ell), f(beta / np.sqrt(1.0 - beta * beta)), f(lp),
                      f((lq - lp) / ell), f(g)))
        signs.append(f(-(1.0 if (centre[0] - p[0]) * ey - (centre[1] - p[1]) * ex > 0 else -1.0)))
    big, kk, hm = f(1e3 * g), f(k), f(h_max)  # big = 1e3·g: as in the linear bound above (a choice, not derived)
    fmin = c_g * float((quad @ n + c).min())
    (bx0, by0), (bx1, by1) = quad.min(axis=0), quad.max(axis=0)

    def inside(x: float, y: float) -> float:
        outside = 0.0
        for (px, py, ex, ey, *_), sg in zip(edges, signs):
            cr = ((x - px) * ey) - ((y - py) * ex)
            outside = outside + max(0, sg * cr) if outside else max(0, sg * cr)
        return (lin[0] * x + lin[1] * y + lin[2]) + big * outside

    def value(x: float, y: float) -> float:
        expr = inside(x, y)
        for px, py, ex, ey, ell, bb, lp, sl, gg in edges:
            s0 = ((x - px) * ex) + ((y - py) * ey)
            cr = ((x - px) * ey) - ((y - py) * ex)
            h = math.sqrt(cr * cr)
            s = min(ell, max(0, s0 - bb * h))
            expr = min(expr, lp + sl * s + gg * math.sqrt((s - s0) * (s - s0) + cr * cr))
        return kk * min(hm, expr)

    def bound(x: float, y: float, lc: float) -> float:
        dx = max(bx0 - x, 0.0, x - bx1)
        dy = max(by0 - y, 0.0, y - by1)
        if kk * min(hm, min(inside(x, y), (fmin + g * math.sqrt(dx * dx + dy * dy)) * (1.0 - 1e-9))) >= lc:
            return lc
        v = value(x, y)
        return v if v < lc else lc

    bound.value = value
    bound.params = (lin, big, kk, hm, fmin, g, (float(bx0), float(by0), float(bx1), float(by1)), edges, signs)  # numba form
    return bound


# Per-surface coverage: every surface given to gmsh has triangles, and
# their area equals the area enclosed by the surface's own meshed boundary (the oriented boundary curves' mesh edges,
# shoelace) to round-off. The meshed boundary, not the CAD area: on a circle the chords cut off area, so only the
# boundary polygon is equal to round-off. Round-off bound: the relative error of summing n terms in double precision
# is ≤ n·u (u = 2⁻⁵³ ≈ 1.1e-16); a gmsh mesh has at most about 2 × the default node ceiling (`NODE_CEILING`
# = 200 000 nodes) = 4e5 triangles, so ≤ 4.4e-11; COVERAGE_RTOL = 1e-9 of the surface area keeps a margin above that
# bound and is far below any missing triangle (coordinates are the dimensionless mesh coordinates).
COVERAGE_RTOL = 1e-9


def coverage_mismatch(tri_area: float, boundary_area: float) -> bool:
    """True when a surface's triangle area differs from its boundary polygon's area by more than COVERAGE_RTOL."""
    return not tri_area > 0 or abs(tri_area - boundary_area) > COVERAGE_RTOL * abs(boundary_area)


def _check_coverage(gmsh: ModuleType, geo: "_Geometry", xy: np.ndarray, lookup: np.ndarray) -> None:
    """Raise MeshError("coverage") when a surface has no triangles or does not cover its meshed boundary."""
    for surfs in geo.region_surfaces:
        for surf in surfs:
            etypes, _, enodes = gmsh.model.mesh.getElements(2, surf)
            tri = [lookup[np.asarray(en, dtype=np.int64).reshape(-1, 3)] for et, en in zip(etypes, enodes) if et == _TRIANGLE]
            if not tri or not len(np.vstack(tri)):
                raise MeshError("coverage", f"surface {surf} has no triangles")
            t = xy[np.vstack(tri)]
            u, v = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
            tri_area = float(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum() / 2)
            bnd = 0.0
            for dim, tag in gmsh.model.getBoundary([(2, surf)], combined=False, oriented=True):
                etypes, _, enodes = gmsh.model.mesh.getElements(1, abs(tag))
                for et, en in zip(etypes, enodes):
                    if et != _LINE:
                        continue
                    e = xy[lookup[np.asarray(en, dtype=np.int64).reshape(-1, 2)]]
                    a = float(np.sum(e[:, 0, 0] * e[:, 1, 1] - e[:, 1, 0] * e[:, 0, 1]) / 2)
                    bnd += a if tag > 0 else -a
            if coverage_mismatch(tri_area, abs(bnd)):
                raise MeshError("coverage", f"surface {surf}: triangle area {tri_area:.12g} differs from the area "
                                f"{abs(bnd):.12g} enclosed by its meshed boundary (relative {COVERAGE_RTOL:g})")


def _extract(gmsh: ModuleType, p: Problem2D, geo: _Geometry) -> Mesh:
    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    lookup = np.full(int(tags.max()) + 1, -1, dtype=np.int64)
    lookup[tags] = np.arange(len(tags))
    xy = np.asarray(coords, dtype=float).reshape(-1, 3)[:, :2]

    tri_blocks, reg_blocks = [], []
    for ri, surfs in enumerate(geo.region_surfaces):
        for surf in surfs:
            etypes, _, enodes = gmsh.model.mesh.getElements(2, surf)
            for et, en in zip(etypes, enodes):
                if et != _TRIANGLE:
                    raise MeshError("extract", f"unexpected element type {et}")
                tri = lookup[np.asarray(en, dtype=np.int64).reshape(-1, 3)]
                tri_blocks.append(tri)
                reg_blocks.append(np.full(len(tri), ri, dtype=np.int64))
    if not tri_blocks:
        raise MeshError("extract", "no triangles generated")
    _check_coverage(gmsh, geo, xy, lookup)
    triangles = np.vstack(tri_blocks)
    used, compact = np.unique(triangles, return_inverse=True)
    remap = np.full(len(tags), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))

    def curve_edges(curve: int) -> np.ndarray:
        etypes, _, enodes = gmsh.model.mesh.getElements(1, curve)
        blocks = [np.asarray(en, dtype=np.int64).reshape(-1, 2) for et, en in zip(etypes, enodes) if et == _LINE]
        e = remap[lookup[np.vstack(blocks)]] if blocks else np.zeros((0, 2), dtype=np.int64)
        if (e < 0).any():
            raise MeshError("extract", f"curve {curve} has nodes outside the triangle mesh")
        return e

    def group(mapping: dict[int, object]) -> dict:
        out: dict = {}
        for curve, key in mapping.items():
            out.setdefault(key, []).append(curve_edges(curve))
        return {k: np.vstack(v) for k, v in out.items()}

    circ = group(geo.curve_circle)
    circle_edges = np.vstack(list(circ.values())) if circ else np.zeros((0, 2), dtype=np.int64)
    circle_index = np.concatenate([np.full(len(v), k, dtype=np.int64) for k, v in circ.items()]) if circ else np.zeros(0, dtype=np.int64)
    mesh = Mesh(
        nodes=xy[used],
        triangles=compact.reshape(-1, 3),
        region=np.concatenate(reg_blocks),
        dirichlet_edges=group(geo.curve_net),
        length_scale=p.length_scale,
        side_edges=group(geo.curve_side),
        circles=tuple(geo.circles),
        circle_edges=circle_edges,
        circle_index=circle_index,
    )
    if geo.want_plan:
        geo.plan_edges = [(kind, value, curve_edges(curve)) for curve, (kind, value) in geo.net_plan.items()]
    try:
        check_dirichlet(mesh)
    except ValueError as exc:
        raise MeshError("boundary", str(exc)) from exc
    return mesh
