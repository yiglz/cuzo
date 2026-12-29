"""Conductor-interior meshing for the magnetoquasistatic solve of conductor loss.

**What it meshes:** a cross-section of convex quadrilateral conductors (every signal conductor is a rectangle or a
trapezoid with base angle ≥ 40°, every return plane a rectangle) in a rectangular box, possibly a
symmetry half (the box's left side on the symmetry line). The field region (dielectrics and air alike: they are
non-magnetic, so the magnetoquasistatic solve does not distinguish them) is one unstructured region.

**Every conductor piece is transfinite.** A lossy conductor whose first skin cell h_w is below h_in is
split into a core (the polygon offset inward by T at each physical face), one skin patch per physical face and one
corner patch per physical corner; otherwise it is one transfinite quadrilateral. Across a face the layer distribution
(first cell h_w at the face, ratio GROWTH, rescaled to end exactly at T); along a face the 1D rule below. Opposite sides
of a quadrilateral carry equal node counts by construction: one edge of each opposite pair is the *source* of the
along distribution and the other takes its fractions (a trapezoid's top face gets the bottom face's count, a
shear; a symmetry cut gets its opposite face's).

**The along-face rule** (in the face's own coordinate): between consecutive breakpoints of a face (its ends and its
feature points, the
projections of the signal conductors' edges on a plane's long face), cells grow by GROWTH from each graded end up to
the face's cap, the two ramps meeting in the middle. Feature points at one place are one breakpoint (`_distinct`). An end is graded with the first cell h0 = min(h_w, h_c) when it
is a physical corner (both faces there physical) or a feature point; an end on a symmetry cut is not graded.

**The field region:** gmsh's Frontal-Delaunay with the boundary's node spacing extended inward and a background field,
the minimum of h0 + (GROWTH − 1)·d from every graded point, h_in + (GROWTH − 1)·d from every signal conductor's faces,
the section's caps (`Section.caps`: a size inside a rectangle; a pair's half-gap, below) and h_far. The three gmsh
options this relies on (`Mesh.Algorithm` 6, Frontal-Delaunay; `General.NumThreads` 1; `Mesh.MeshSizeExtendFromBoundary`
1) are set explicitly (gmsh 4.15.2's defaults). **A pair's half-gap:** the field
cells between the symmetry line and the trace's inner face are capped at (s/2) / N_FAR inside the rectangle from the
symmetry line to the trace's inner base corner over the trace's height, so that at least N_FAR cells lie across the
half-gap, whatever s; `d_min` does not contain s.

**The field region's acceptance** (the lossless mesher's angle check is not touched): the first attempt is
accepted when the field region's smallest angle is at least 12° (`FIELD_MIN_ANGLE_DEG`). Below it a **second attempt**
meshes the section at the same sizes with aids (`with_aids`): construction lines in the gaps and at the plane ends, and
smaller cells on a plane's or coplanar ground's face where a conductor lies close to it. It is accepted at 12° too, and
its points carry estimates like the first's. When it is refused, or cannot be built, the section without aids is
retried: the field region's size function (its sizes and slope; not the caps) is raised, × 1/0.7, then × 1/0.5 (`RETRY_SIZE_FACTORS`), each retry
accepted at 20° (`base.MIN_ANGLE_DEG`). Against the conductors' structured nodes,
which stay, a smaller field size makes thinner triangles, so the downward retry of the lossless mesher is inverted
here. When all three fail, two more attempts make the field region finer, × 0.7 then × 0.5
(`FINER_RETRY_SIZE_FACTORS`), each accepted at 20°: where a structured face's spacing lies far
below the field's size beside it (a return plane's far end, a mildly near-triangular top face), a finer field meets it at
better angles. All six failing → `MeshError` stage "quality", its message listing every attempt.
A mesh accepted at a retry differs from the level's own field region (at × 1/0.5 its background equals the level
below's); the failed attempts are warnings, the count is `attempts` (1 – 6), and the caller reports no estimates from a
mesh accepted at a retry (`attempts` > 1 and no `aided` section).
Conductor pieces get no smallest-angle bound; their largest angle must not exceed 180° − θ_min + m
(m = `LARGEST_ANGLE_MARGIN_DEG`, set from measured angles), else `MeshError` stage
"quality"; θ_min is each piece's own polygon's, its triangles found by their centroids (`_check_largest`;
gcpw's ground and plane share one conductor index).

**Levels:** level L halves every structured 1D interval L times and divides the field region's sizes and slope by
2^L (r = 2 exactly in every structured piece).

**The level −1 companions** (for the error estimate E-C, the companion-mesh estimate). The first (`mesh_companion`):
level 0's structured lists thinned to every other point (`_thin`; a source side thinned once, its opposite side
mirrored, so opposite sides match by construction), the field region's sizes and slope doubled; one attempt, accepted
at the conductors' largest-angle bound; its field region's smallest angle refuses nothing: the caller
warns below 10° (neither the 12° nor the 20° above applies: it only feeds the estimate). The second
(`mesh_even_companion`) differs through a conductor's thickness only: every cell there is about twice level 0's, the
middle ones included, which `_thin` can leave as they are.

**Before gmsh is called** (`refuse_above`, `_check_lengths`), since gmsh does not return on a cell of zero length and
a time budget cannot stop it: a structured list with two nodes at one place raises `MeshError`; a mesh whose structured
nodes alone are above the caller's node limit raises that limit's error. The count is a lower bound of the mesh's nodes.

**Units:** lengths in metres in and out; gmsh works in units of the reference length ``L_ref`` (the smallest conductor
dimension), with coordinates rounded to 12 decimals.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from cuzo.errors import InvalidInputError, MeshError, NativeMeshError, mesh_error
from cuzo.mesh.base import MIN_ANGLE_DEG
from cuzo.mesh.guard import gmsh_session

logger = logging.getLogger(__name__)

# The mesh-design constants, taken unchanged from an earlier mesh trial of the conductor-loss solve: growth ratio,
# h_w = δ / K_H0, h_c = d_min / K_C, h_in = d_min / K_IN, N_FAR, and T = min(K_T·δ, d_min / T_CAP).
GROWTH = 1.2
K_H0 = 6.0
K_C = 64.0
K_IN = 6.0
N_FAR = 4.0
K_T = 3.0
T_CAP = 3.0
# The field region's retry: the size function × 1/0.7, then × 1/0.5 (the lossless mesher's retry factors inverted;
# its own policy is unchanged). Against structured boundary nodes a smaller field size makes thinner triangles
# (measured on a trapezoidal microstrip pair at 10 MHz, level 2: × 0.7, × 0.5 gave 15.82°, 11.36°;
# × 1.2 … × 2.0 all ≥ 20.35°).
RETRY_SIZE_FACTORS = (1 / 0.7, 1 / 0.5)
# When the three attempts above fail, two more with the field region's size function × 0.7, then × 0.5, each
# accepted at 20°. Where a structured face's spacing
# lies far below the field's size beside it (a return plane's far end; a mildly near-triangular top face), a finer field
# meets it at better angles. Tried only after the three, so every mesh accepted by them is unchanged.
FINER_RETRY_SIZE_FACTORS = (0.7, 0.5)
# The first attempt's acceptance angle: just below the smallest first-attempt angle seen on 1458 conductor-loss
# meshes, 12.27°. Above it a retry would only coarsen the field region and the estimate's partner with it. It is not
# a bound on the error of R and L.
FIELD_MIN_ANGLE_DEG = 12.0
# The margin m of the conductors' largest-angle bound, set from measured angles: every conductor triangle's largest
# angle ≤ 180° − θ_min + m, θ_min the conductor polygon's smallest interior angle. Measured on 156 meshes
# (4 cases, 13 designs, levels 0–2): largest − (180° − θ_min) ≤ 1e-7°.
LARGEST_ANGLE_MARGIN_DEG = 1.0
# The error estimate's level −1 companion (`mesh_companion`): its field region's sizes and slope × 2.
# COMPANION_MIN_ANGLE_DEG (half of the 20° initial-mesh angle) refuses nothing; it names the angle below which the
# caller warns.
COMPANION_FACTOR = 2.0
COMPANION_MIN_ANGLE_DEG = 10.0
# The fewest cells the even companion's list keeps between its skin layers, so that halving it still coarsens every cell
# by about 2; this project's choice.
EVEN_CORE_CELLS = 5
# The aids of a refused section's second attempt (`with_aids`), choices of this project: a gap line's reach beyond the
# conductors in gap widths, and the largest cell of a coarse face under a layer in layer heights.
LINE_REACH = 1.0
LAYER_CELL = 0.5
# A gap wider than this many times its line's length gets no line: so short a line between two planes only disturbs the
# field region there. This project's choice.
WIDE_GAP = 2.0
_REL_TOL = 1e-9  # point matching, relative to L_ref (a numerical tolerance)
ZERO_LENGTH = 1e-13  # a mesh interval at or below this fraction of the box is of zero length (a numerical tolerance)

Point = tuple[float, float]


@dataclass(frozen=True)
class Quad:
    """One conductor: a convex quadrilateral, counter-clockwise, metres. Edge k runs V_k → V_{k+1}."""

    vertices: tuple[Point, Point, Point, Point]
    index: int  # conductor index (the triangles' region)
    physical: tuple[bool, bool, bool, bool]  # edge k a physical face (True) or a symmetry cut (False)
    source: tuple[int, int]  # the source edge of the opposite pairs (0, 2) and (1, 3)
    features: tuple[tuple[float, ...], ...] = ((), (), (), ())  # per edge, breakpoints (m from V_k); source edges only
    cap: tuple[float, float, float, float] = (math.inf,) * 4  # per edge, the largest along-face cell (m)
    lossy: bool = True  # skin layers at its physical faces when the design has them
    signal: bool = True  # a signal conductor (its faces enter the field region's face field)
    spans: tuple[tuple[float, float, float], ...] = ()  # (x0, x1, size): the largest cell of a horizontal source face there


def _geometry_note(sec: "Section") -> str:
    """The two measures of the geometry kinds the mesher is known to fail on: the signal traces' smallest
    top / bottom width ratio, and the smallest gap between a signal trace and a plane face facing it (µm)."""
    ratios, gaps = [], []
    for q in sec.conductors:
        if not q.signal:
            continue
        v = q.vertices
        ratios.append(abs(v[2][0] - v[3][0]) / abs(v[1][0] - v[0][0]))
        y_lo, y_hi = min(p[1] for p in v), max(p[1] for p in v)
        for c in sec.conductors:
            if c.signal:
                continue
            c_lo, c_hi = min(p[1] for p in c.vertices), max(p[1] for p in c.vertices)
            if c_lo >= y_hi:
                gaps.append(c_lo - y_hi)
            elif c_hi <= y_lo:
                gaps.append(y_lo - c_hi)
    return (f"the trace's top / bottom width ratio is {min(ratios):.3g} and the nearest plane is {min(gaps) * 1e6:.3g} µm from "
            f"the trace") if ratios and gaps else "no signal trace or plane found"


@dataclass(frozen=True)
class Section:
    conductors: tuple[Quad, ...]
    box: tuple[float, float, float, float]  # x0, x1, y0, y1 (m)
    symmetric: bool  # the box's left side x = x0 is a symmetry line
    # field-region size caps: (x0, x1, y0, y1, size) rectangles (m), one more term of the background field (a pair's
    # half-gap)
    caps: tuple[tuple[float, float, float, float, float], ...] = ()
    lines: tuple[tuple[Point, Point], ...] = ()  # construction lines in the field region: the mesh conforms to them
    aids: bool = True  # a refused first attempt is followed by one on the section with its aids (`with_aids`)


@dataclass(frozen=True)
class Design:
    """The level-0 mesh design (metres)."""

    h_w: float  # first skin layer cell; inf: no layers
    thickness: float  # skin layer thickness T
    h0: float  # first along-face cell at a graded end
    h_in: float  # the cap inside a signal conductor, and the field region's face size
    h_far: float  # the largest cell anywhere
    growth: float = GROWTH


@dataclass
class ConductorMesh:
    p: np.ndarray  # (n, 2) metres
    t: np.ndarray  # (m, 3), counter-clockwise
    region: np.ndarray  # (m,) conductor index, −1 in the field region
    sym_nodes: np.ndarray  # nodes on the symmetry line (empty if not symmetric)
    box_nodes: np.ndarray  # nodes on the box's other sides
    min_angle_field_deg: float
    max_angle_deg: dict[int, float]  # per conductor index, the largest angle
    triangles_per_conductor: dict[int, int]
    layers: bool
    mesh_s: float
    attempts: int
    warnings: list[str] = field(default_factory=list)
    aided: "Section | None" = None  # the section with its aids, when the mesh is the second attempt's (`with_aids`)


def design_for(delta: float, d_min: float, h_far: float) -> Design:
    """The design for one skin depth δ (m; inf at DC): h_w = δ / K_H0, T = min(K_T·δ, d_min / T_CAP), h_c = d_min / K_C,
    h_in = d_min / K_IN, h0 = min(h_w, h_c). F-1 (a mesh per frequency point): one design per point."""
    h_w = delta / K_H0
    return Design(h_w=h_w, thickness=min(K_T * delta, d_min / T_CAP), h0=min(h_w, d_min / K_C), h_in=d_min / K_IN,
                  h_far=h_far)


def design_union(delta_min: float, d_min: float, h_far: float) -> Design:
    """F-2's one design for every point of a call (one mesh for all frequencies): the layers of the smallest δ
    and, inward, the union of every lower point's grading: a geometric grading from h_w(δ_min) at ratio GROWTH up to
    h_in, its thickness the depth where a cell reaches h_in, at most d_min / T_CAP."""
    h_w = delta_min / K_H0
    h_in = d_min / K_IN
    depth, h = 0.0, h_w
    while h < h_in:
        depth += h
        h *= GROWTH
    return Design(h_w=h_w, thickness=min(depth, d_min / T_CAP), h0=min(h_w, d_min / K_C), h_in=h_in, h_far=h_far)


def _ramp(h0: float, hmax: float, limit: float, g: float) -> list[float]:
    pts, x, h = [0.0], 0.0, min(h0, hmax)
    while x + h < limit:
        x += h
        pts.append(x)
        h = min(h * g, hmax)
    return pts


def graded(length: float, ha: float | None, hb: float | None, hmax: float, g: float) -> list[float]:
    """Positions 0 … length: first cells ha at 0 and hb at the end, grown by g up to hmax.
    Both ends graded: the two ramps meet in the middle and the gap is filled with equal
    cells, a gap below half the larger last cell first given back to the ramps (no sliver cell where they meet). One end
    None (not graded, a symmetry cut): one ramp from the other end over the whole length, a last cell below half its
    neighbour merged into it. Both None: equal cells of at most hmax."""
    if ha is None and hb is None:
        n = max(1, math.ceil(length / hmax - 1e-9))  # 1e-9: a rounding guard (numerical tolerance)
        return [length * k / n for k in range(n + 1)]
    if ha is None:
        return [length - v for v in reversed(graded(length, hb, None, hmax, g))]
    if hb is None:
        pts = _ramp(ha, hmax, length, g)
        if len(pts) > 1 and length - pts[-1] < 0.5 * (pts[-1] - pts[-2]):
            pts.pop()
        return [*pts, length]
    left = _ramp(ha, hmax, length / 2, g)
    right = [length - v for v in _ramp(hb, hmax, length / 2, g)]

    def lasts() -> tuple[float, float]:
        return (left[-1] - left[-2] if len(left) > 1 else min(ha, hmax),
                right[-2] - right[-1] if len(right) > 1 else min(hb, hmax))

    while True:
        gap = right[-1] - left[-1]
        cl, cr = lasts()
        if gap >= 0.5 * max(cl, cr) or (len(left) == 1 and len(right) == 1):
            break
        if cl >= cr and len(left) > 1:
            left.pop()
        elif len(right) > 1:
            right.pop()
        else:
            left.pop()
    gap = right[-1] - left[-1]
    n = max(1, int(round(gap / min(max(lasts()), hmax))))
    return [*left, *(left[-1] + gap * k / n for k in range(1, n)), *reversed(right)]


def _layer(h_w: float, g: float, T: float) -> list[float]:
    """Fractions 0 … 1 of T: cells h_w·g^i, rescaled to end exactly at T."""
    cells, s, h = [], 0.0, h_w
    while s < T:
        cells.append(h)
        s += h
        h *= g
    if len(cells) > 1 and s - T > 0.5 * cells[-1]:
        s -= cells.pop()
    return [float(v) for v in np.concatenate([[0.0], np.cumsum(cells)]) / s]


def _refine(fr: Sequence[float], level: int) -> list[float]:
    out = list(fr)
    for _ in range(level):
        new = [out[0]]
        for a, b in zip(out[:-1], out[1:]):
            new += [0.5 * (a + b), b]
        out = new
    return out


def _trim_points(fr: Sequence[float], length: float, ta: float, tb: float) -> list[float]:
    """The face's points restricted to [ta, length − tb], both ends included: a point
    closer to an end than half its spacing to its inner neighbour is dropped."""
    s = [f * length for f in fr]
    lo, hi = ta, length - tb
    mid = [v for v in s if lo < v < hi]
    if len(mid) >= 2 and mid[0] - lo < 0.5 * (mid[1] - mid[0]):
        mid = mid[1:]
    if len(mid) >= 2 and hi - mid[-1] < 0.5 * (mid[-1] - mid[-2]):
        mid = mid[:-1]
    if len(mid) == 1 and min(mid[0] - lo, hi - mid[0]) < 0.25 * (hi - lo):
        mid = []
    return [lo, *mid, hi]


def _fractions(s: Sequence[float]) -> list[float]:
    """Ascending points as fractions of their span."""
    return [0.0, *((v - s[0]) / (s[-1] - s[0]) for v in s[1:-1]), 1.0]


def _trim(fr: Sequence[float], length: float, ta: float, tb: float) -> list[float]:
    """`_trim_points` as fractions of the span."""
    return _fractions(_trim_points(fr, length, ta, tb))


def _dist(a: Point, b: Point) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def _proj(p: Point, a: Point, b: Point) -> Point:
    L2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
    s = ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / L2
    return (a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1]))


def _offset(poly: Sequence[Point], ts: Sequence[float]) -> list[Point]:
    """The counter-clockwise convex polygon offset inward by ts[k] at edge k (vertex k: edges k − 1 and k)."""
    n = len(poly)
    lines = []
    for k in range(n):
        (x0, y0), (x1, y1) = poly[k], poly[(k + 1) % n]
        L = math.hypot(x1 - x0, y1 - y0)
        d = ((x1 - x0) / L, (y1 - y0) / L)
        lines.append(((x0 - ts[k] * d[1], y0 + ts[k] * d[0]), d))
    out = []
    for k in range(n):
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        det = d1[0] * (-d2[1]) - d1[1] * (-d2[0])
        rx, ry = p2[0] - p1[0], p2[1] - p1[1]
        s = (rx * (-d2[1]) - ry * (-d2[0])) / det
        out.append((p1[0] + s * d1[0], p1[1] + s * d1[1]))
    return out


def _distinct(points: Sequence[float], tol: float) -> tuple[float, ...]:
    """The feature points of an edge, those within ``tol`` of an earlier one left out (the order kept): two traces' edges
    exactly above each other ask for one node of the plane, not for two with a cell of zero length between."""
    out: list[float] = []
    for d in points:
        if all(abs(d - e) > tol for e in out):
            out.append(d)
    return tuple(out)


def _edge_fractions(q: Quad, design: Design, anchors: dict | None = None) -> tuple[list[list[float]], list[Point]]:
    """Level-0 along fractions of every edge (0 … 1 from V_k), opposite edges with equal counts; and the graded points
    (physical corners and feature points, on every edge) for the field region's background. With ``anchors`` (a dict),
    the indices of each edge's feature points are recorded in it (the companion's thinning keeps them)."""
    v = q.vertices
    corner = [q.physical[k - 1] and q.physical[k] for k in range(4)]  # vertex k physical
    fr: list[list[float] | None] = [None] * 4
    graded_pts: list[Point] = [v[k] for k in range(4) if corner[k]]
    for src in q.source:
        L = _dist(v[src], v[(src + 1) % 4])
        feats = _distinct(q.features[src], _REL_TOL * L)
        cuts = [0.0, *sorted(feats), L]
        ends = [design.h0 if corner[src] else None, *([design.h0] * len(feats)),
                design.h0 if corner[(src + 1) % 4] else None]
        pos = [0.0]
        feat_idx = []
        for i in range(len(cuts) - 1):
            span = cuts[i + 1] - cuts[i]
            hmax = q.cap[src] if q.cap[src] > 0 else design.h_far  # cap 0: the far size (a plane's long face)
            if q.spans and v[src][1] == v[(src + 1) % 4][1]:
                xa, xb = (v[src][0] + (v[(src + 1) % 4][0] - v[src][0]) * (cuts[j] / L) for j in (i, i + 1))
                xm = 0.5 * (xa + xb)
                hmax = min([hmax, *(size for x0, x1, size in q.spans if x0 < xm < x1)])
            seg = graded(span, ends[i], ends[i + 1], hmax, design.growth)
            pos += [cuts[i] + s for s in seg[1:]]
            if i < len(cuts) - 2:
                feat_idx.append(len(pos) - 1)
        if anchors is not None:
            n = len(pos) - 1
            anchors[src] = set(feat_idx)
            anchors[(src + 2) % 4] = {n - i for i in feat_idx}
        fr[src] = [p / L for p in pos]
        fr[(src + 2) % 4] = [1.0 - f for f in reversed(fr[src])]
        for other in (src, (src + 2) % 4):  # the feature points on the source edge and, mirrored, on its opposite
            a, b = v[other], v[(other + 1) % 4]
            for d in feats:
                f = d / L if other == src else 1.0 - d / L
                graded_pts.append((a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])))
    return [list(f) for f in fr], graded_pts  # type: ignore[arg-type]


def _thin(fr: Sequence[float], anchors: set[int]) -> list[float]:
    """The companion's thinning of one level-0 list: between consecutive anchors (the list's ends and its feature
    points) every other point is
    kept; a run of an odd number of cells leaves the cell at its coarse end (the larger end cell) unmerged, and in a
    list that mirrors itself (within 1e-9) its middle run merges inward from both ends, leaving the middle cell (or the
    middle three when the parity leaves no single middle cell). The list is read in a canonical orientation
    (the lexicographically smaller of it and its mirror; ties of the coarse end go to the far end of it).
    Only the source side of a pair of opposite sides is thinned here; the opposite side takes the result mirrored
    (`_pieces`), so their counts and positions match by construction, whatever the rounding."""
    n = len(fr) - 1
    pal = all(abs(fr[i] - (1.0 - fr[n - i])) <= 1e-9 for i in range(n + 1))  # 1e-9, 12 decimals: numerical tolerances
    # the reading orientation: the lexicographically smaller of the list and its mirror,
    # compared at 12 decimals; it picks only which end a tie of the coarse-end rule goes to, never whether two sides
    # match (they match by construction)
    rev = not pal and (tuple(round(1.0 - f, 12) for f in reversed(fr)) < tuple(round(f, 12) for f in fr))
    g = [1.0 - f for f in reversed(fr)] if rev else list(fr)
    an = sorted({0, n} | {(n - i if rev else i) for i in anchors if 0 < i < n})
    keep = [0]
    for s, e in zip(an[:-1], an[1:]):
        m = e - s
        if m % 2 == 0:
            keep += list(range(s + 2, e + 1, 2))
        elif m == 1:
            keep.append(e)
        elif pal and s + e == n:  # the middle run of a self-mirrored list: inward from both ends
            c = (m - 1) // 2  # the middle cell's offset in the run
            left = list(range(s + 2, s + c + 1, 2)) if c % 2 == 0 else list(range(s + 2, s + c, 2))
            mid = [s + c + 1] if c % 2 == 0 else [s + c, s + c + 1, s + c + 2]
            keep += sorted(set(left + mid + [n - i for i in left])) + [e]
        elif g[e] - g[e - 1] >= g[s + 1] - g[s]:  # the coarse end at e: that cell stays
            keep += list(range(s + 2, e, 2)) + [e]
        else:  # the coarse end at s
            keep += [s + 1] + list(range(s + 3, e + 1, 2))
    idx = sorted({n - i for i in keep} if rev else set(keep))  # the kept indices of the list as given
    return [fr[i] for i in idx]


def _halve(fr: Sequence[float], anchors: set[int]) -> list[float]:
    """The even companion's thinning through a conductor's thickness: between consecutive anchors a run of m cells becomes
    m / 2 cells, rounded down (up below 5 cells), their ends at equal steps of the run's index, linear between two
    points of the list. Every cell grows by about 2, the middle and the ends of the run alike."""
    n = len(fr) - 1
    an = sorted({0, n} | {i for i in anchors if 0 < i < n})
    out = [fr[0]]
    for s, e in zip(an[:-1], an[1:]):
        m = e - s
        k = (m + 1) // 2 if m < 5 else m // 2
        for j in range(1, k):
            i, w = divmod(j * m, k)
            out.append(fr[s + i] + (w / k) * (fr[s + i + 1] - fr[s + i]) if w else fr[s + i])
        out.append(fr[e])
    return out


def _short_source(q: Quad) -> int:
    """The source side that runs through the conductor's thickness: the shorter of the two."""
    return min(q.source, key=lambda k: _dist(q.vertices[k], q.vertices[(k + 1) % 4]))


def _even_depth(q: Quad, design: Design, lay: Sequence[float], fr: Sequence[float]) -> int:
    """The node of the skin layers' list ``lay`` at which the even companion's layers end: the last even one that leaves at
    least `EVEN_CORE_CELLS` cells between the layers, never below the second; a layer of one cell stays. ``fr`` the
    list of the side through the thickness."""
    n = len(lay) - 1
    if n == 1:
        return 1
    k = _short_source(q)
    ends = [q.physical[k - 1], q.physical[(k + 1) % 4]]
    length = _dist(q.vertices[k], q.vertices[(k + 1) % 4])
    core = len(_trim_points(fr, length, design.thickness * ends[0], design.thickness * ends[1])) - 1
    j = n - n % 2
    while core + sum(ends) * (n - j) < EVEN_CORE_CELLS and j > 2:
        j -= 2
    return j


def _pieces(q: Quad, design: Design, layers: bool, level: int, thin: bool = False, even: bool = False):
    """[(polygon, region)], [(a, b, fractions a → b)] for one conductor (metres). ``thin``: the level −1 companion's
    structured lists (level 0's, thinned by `_thin`; level must be 0). ``even`` (with ``thin``): the even companion's:
    through the thickness the skin layers and the core are read as one list. Its layers are pairs of level 0's cells and
    end at `_even_depth`; the rest of the thickness is thinned by `_halve`, the lists along the faces by `_thin`."""
    v = list(q.vertices)
    feat: dict = {}
    base, graded_pts = _edge_fractions(q, design, feat if thin else None)
    if thin and level != 0:
        raise ValueError("the companion's lists are thinned from level 0's")
    if not layers:
        if thin:  # thin the source side; the opposite side takes it mirrored
            for src in q.source:
                base[src] = (_halve if even and src == _short_source(q) else _thin)(base[src], feat.get(src, set()))
                base[(src + 2) % 4] = [1.0 - f for f in reversed(base[src])]
        return [(v, q.index)], [(v[k], v[(k + 1) % 4], _refine(base[k], level)) for k in range(4)], graded_pts
    T = design.thickness
    lay0 = _layer(design.h_w, design.growth, T)
    cut = len(lay0) - 1
    if even:
        cut = _even_depth(q, design, lay0, base[_short_source(q)])
        T *= lay0[cut]
    ts = [T if q.physical[k] else 0.0 for k in range(4)]
    inner = _offset(v, ts)
    if even:
        lay = [f / lay0[cut] for f in (lay0[:cut + 1:2] if cut % 2 == 0 else lay0)]
    else:
        lay = _thin(lay0, set()) if thin else _refine(lay0, level)
    tol = _REL_TOL * max(_dist(v[0], v[2]), _dist(v[1], v[3]))
    feet = {}
    for k in range(4):  # the feet of inner vertex k on edge k (A_k) and on edge k − 1 (B_{k−1})
        feet[(k, "A")] = _proj(inner[k], v[k], v[(k + 1) % 4])
        feet[(k, "B")] = _proj(inner[k], v[k - 1], v[k])
        for key, sym in (("A", not q.physical[k - 1] and q.physical[k]), ("B", q.physical[k - 1] and not q.physical[k])):
            if sym:  # a symmetry cut meets this face at a right angle: the foot is the vertex itself
                if _dist(feet[(k, key)], v[k]) > tol:
                    raise mesh_error("conductor", "a symmetry cut must be perpendicular to its neighbouring faces")
                feet[(k, key)] = v[k]
    # the trimmed fractions of every face patch (source edges), the opposite edge taking them reversed
    trimmed: list[list[float] | None] = [None] * 4
    for src in q.source:
        opp = (src + 2) % 4
        k = src if q.physical[src] or not q.physical[opp] else opp
        a, b = v[k], v[(k + 1) % 4]
        A, B = feet[(k, "A")], feet[((k + 1) % 4, "B")]
        if even:  # level 0's points between the companion's feet: the rest of its layers, its core, the rest of its layers
            depth, length = lay0[cut], _dist(a, b)
            la, lb = _dist(a, A) / depth, _dist(B, b) / depth  # level 0's own layers along this face
            s = _trim_points(base[k], length, la, lb)
            s = [f * la for f in lay0[cut:-1] if la > 0] + s + [length - f * lb for f in reversed(lay0[cut:-1]) if lb > 0]
            want = {base[k][i] * length for i in feat.get(k, set())}
            thinned = _halve if src == _short_source(q) else _thin
            trimmed[k] = thinned(_fractions(s), {j for j, x in enumerate(s) if x in want})
            trimmed[(k + 2) % 4] = [1.0 - f for f in reversed(trimmed[k])]
            continue
        trimmed[k] = _refine(_trim(base[k], _dist(a, b), _dist(a, A), _dist(B, b)), level)
        if thin:  # the feature points that survive the trim, found by the trim's own arithmetic, then the thinning
            length = _dist(a, b)
            lo, hi = _dist(a, A), _dist(a, b) - _dist(B, b)
            want = {(base[k][i] * length - lo) / (hi - lo) for i in feat.get(k, set())}
            trimmed[k] = _thin(trimmed[k], {j for j, f in enumerate(trimmed[k]) if f in want})
        trimmed[(k + 2) % 4] = [1.0 - f for f in reversed(trimmed[k])]
    pieces, segs = [], []
    for k in range(4):
        I0, I1 = inner[k], inner[(k + 1) % 4]
        segs.append((I0, I1, trimmed[k]))  # the core's side k
        if not q.physical[k]:
            continue
        A, B = feet[(k, "A")], feet[((k + 1) % 4, "B")]
        pieces.append(([A, B, I1, I0], q.index))  # face patch k
        segs += [(A, B, trimmed[k]), (A, I0, lay), (B, I1, lay)]
        if q.physical[k - 1]:  # corner patch at vertex k
            Bm = feet[(k, "B")]
            pieces.append(([Bm, v[k], A, I0], q.index))
            segs += [(v[k], A, lay), (v[k], Bm, lay)]
    pieces.append((inner, q.index))
    return pieces, segs, graded_pts


def _angles(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """(m, 3) interior angles in degrees."""
    e = np.linalg.norm(p[t][:, [1, 2, 0]] - p[t][:, [2, 0, 1]], axis=2)  # edge opposite vertex i
    b, c = e[:, [1, 2, 0]], e[:, [2, 0, 1]]
    return np.degrees(np.arccos(np.clip((b ** 2 + c ** 2 - e ** 2) / (2 * b * c), -1.0, 1.0)))


def _piece_of(sec: Section, p: np.ndarray, t: np.ndarray, region: np.ndarray, tol: float) -> np.ndarray:
    """Per triangle, the position in ``sec.conductors`` of the piece (a convex counter-clockwise quad of the triangle's
    conductor index) that holds its centroid; −1 for field triangles. A conductor triangle whose centroid lies in none of
    its index's pieces, or in more than one (signed distance to every edge ≥ −``tol``), raises `MeshError` stage
    "conductor": the assignment is never skipped or guessed."""
    out = np.full(len(t), -1, dtype=np.int64)
    c = p[t].mean(axis=1)
    for idx in sorted({q.index for q in sec.conductors}):
        sel = np.flatnonzero(region == idx)
        hits = np.zeros(len(sel), dtype=np.int64)
        for j, q in enumerate(sec.conductors):
            if q.index != idx:
                continue
            v = np.asarray(q.vertices, dtype=float)
            e = np.roll(v, -1, axis=0) - v
            d = (e[:, 0][None, :] * (c[sel, 1][:, None] - v[:, 1][None, :])
                 - e[:, 1][None, :] * (c[sel, 0][:, None] - v[:, 0][None, :])) / np.hypot(e[:, 0], e[:, 1])[None, :]
            inside = np.all(d >= -tol, axis=1)
            hits += inside
            out[sel[inside]] = j
        if np.any(hits != 1):
            raise MeshError("conductor", f"the conductor-loss mesh of this cross-section is inconsistent: of conductor {idx}'s "
                                         f"{len(sel)} triangles, {int(np.sum(hits == 0))} lie in none of its pieces and "
                                         f"{int(np.sum(hits > 1))} in more than one")
    return out


def _check_largest(sec: Section, m: dict, ang: np.ndarray, stage: str, d_min: float) -> None:
    """The conductors' largest-angle bound per piece: every triangle of a conductor piece has
    its largest angle ≤ 180° − θ_min + m, θ_min **that piece's** polygon's smallest interior angle; the pieces in
    ``sec.conductors`` order, the first above its bound raising `MeshError` ``stage``. One piece per index (striplines,
    microstrip and the families like them) is the per-conductor check; gcpw's coplanar ground and plane (one index, two
    pieces) are each checked against their own polygon."""
    piece = _piece_of(sec, m["p"], m["t"], m["region"], _REL_TOL * d_min)
    for j, q in enumerate(sec.conductors):
        bound = 180.0 - _smallest_interior_deg(q.vertices) + LARGEST_ANGLE_MARGIN_DEG
        if not np.any(piece == j):
            raise MeshError("conductor", f"the conductor-loss mesh of this cross-section is inconsistent: a piece of "
                                         f"conductor {q.index} holds no triangle")
        worst_c = float(ang[piece == j].max())
        if worst_c > bound:
            raise MeshError(stage, f"conductor {q.index}: largest angle {worst_c:.4f}° above {bound:.4f}° "
                                   "(180° minus the polygon's smallest angle, plus the margin)")


def refuse_above(sec: Section, design: Design, level: int, limit: int) -> None:
    """`InvalidInputError` when the structured nodes of ``sec``'s mesh alone are above the node ``limit``, before gmsh is
    called: first the capped faces' cells, before their lists are built (`graded` leaves no cell above 1.5 times the
    cap); then every piece's inner grid points and every segment's inner nodes, each once: a lower bound of the mesh's
    nodes."""
    def refuse(n: int) -> None:
        if n > limit:
            raise InvalidInputError("settings.budget.max_nodes", f"the conductor mesh at level {level} has at least {n} nodes, "
                                                                 f"above the node limit {limit}")

    refuse(int(sum(_dist(q.vertices[k], q.vertices[(k + 1) % 4]) / (1.5 * q.cap[k]) for q in sec.conductors for k in q.source
                   if q.cap[k] > 0)) * 2 ** level)
    tol = _REL_TOL * max(sec.box[1] - sec.box[0], sec.box[3] - sec.box[2])
    key = lambda a, b: tuple(sorted((round(x / tol), round(y / tol)) for x, y in (a, b)))  # noqa: E731
    n = 0
    for q in sec.conductors:
        pieces, segs, _ = _pieces(q, design, math.isfinite(design.h_w) and design.h_w < design.h_in and q.lossy, level)
        inner = {key(a, b): len(fr) - 2 for a, b, fr in segs}
        n += sum(inner.values()) + sum(inner.get(key(v[0], v[1]), 0) * inner.get(key(v[1], v[2]), 0) for v, _ in pieces)
    refuse(n)


def _check_lengths(sec: Section, segs) -> None:
    """`MeshError` when two consecutive nodes of a structured list lie at one place: gmsh does not return on a cell of
    zero length."""
    size = max(sec.box[1] - sec.box[0], sec.box[3] - sec.box[2])
    for a, b, fr in segs:
        if float(np.min(np.diff(fr))) * _dist(a, b) <= ZERO_LENGTH * size:
            raise MeshError("quality", f"the conductor-loss mesh of this cross-section cannot be built: two of its nodes coincide "
                            f"on the face from ({a[0] * 1e6:.6g}, {a[1] * 1e6:.6g}) to ({b[0] * 1e6:.6g}, {b[1] * 1e6:.6g}) µm; "
                            f"{_geometry_note(sec)}. The lossless analysis of the same input runs as usual")


def _parts(sec: Section, design: Design, layers: bool, level: int, thin: bool = False, even: bool = False):
    """Every conductor's structured pieces, face segments and graded points (`_pieces`), and the signal faces."""
    pieces, segs, gpts, signal_edges = [], [], [], []
    for q in sec.conductors:
        pc, sg, gp = _pieces(q, design, layers and q.lossy, level, thin, even)
        pieces += pc
        segs += sg
        gpts += gp
        if q.signal:
            signal_edges += [(q.vertices[k], q.vertices[(k + 1) % 4]) for k in range(4) if q.physical[k]]
    return pieces, segs, gpts, signal_edges


def mesh_section(sec: Section, design: Design, level: int = 0) -> ConductorMesh:
    """The mesh of ``sec`` at ``level``, the field region's smallest angle checked and retried (module docstring)."""
    t0 = time.perf_counter()
    d_min = min(min(_dist(q.vertices[k], q.vertices[(k + 1) % 4]) for k in range(4)) for q in sec.conductors)
    layers = math.isfinite(design.h_w) and design.h_w < design.h_in
    parts = _parts(sec, design, layers, level)
    _check_lengths(sec, parts[1])
    warnings: list[str] = []
    tried: list[str] = []
    for attempt, factor in enumerate((1.0, None, *RETRY_SIZE_FACTORS, *FINER_RETRY_SIZE_FACTORS)):
        aided = None
        if factor is None:  # the second attempt: the first's sizes on the section with its aids
            if not sec.aids:
                continue
            aided = with_aids(sec, design)
            try:
                aided_parts = _parts(aided, design, layers, level)
                _check_lengths(aided, aided_parts[1])
                m = _generate(aided, design, level, 1.0, *aided_parts, d_min)
            except MeshError as exc:  # not built: the retries follow
                if isinstance(exc, NativeMeshError):
                    raise
                tried.append("not built with construction lines")
                warnings.append(f"conductor mesh: not built with construction lines ({exc})")
                continue
        else:
            m = _generate(sec, design, level, factor, *parts, d_min)
        fa = _angles(m["p"], m["t"])[m["region"] < 0]
        worst = float(fa.min()) if len(fa) else 180.0
        bound = FIELD_MIN_ANGLE_DEG if attempt <= 1 else MIN_ANGLE_DEG
        if worst >= bound:
            break
        how = "with construction lines" if factor is None else f"at size × {factor:g}"
        tried.append(f"{worst:.2f}° {how}")
        warnings.append(f"conductor mesh: field-region angle {worst:.2f}° below {bound:g}° {how}")
    else:
        # each attempt's size and acceptance angle (FIELD_MIN_ANGLE_DEG twice, then MIN_ANGLE_DEG)
        raise MeshError("quality", f"the conductor-loss mesh of this cross-section cannot be built: the field region's smallest "
                        f"angle stays below its acceptance angle at all {len(tried)} attempts: {'; '.join(tried)}; "
                        f"{_geometry_note(sec)}. The lossless analysis of the same input runs as usual")
    ang = _angles(m["p"], m["t"])
    max_angle = {q.index: float(ang[m["region"] == q.index].max()) for q in sec.conductors}
    _check_largest(sec, m, ang, "quality", d_min)
    tri = {q.index: int(np.sum(m["region"] == q.index)) for q in sec.conductors}
    x0, x1, y0, y1 = sec.box
    tol = _REL_TOL * d_min
    px, py = m["p"][:, 0], m["p"][:, 1]
    on_sym = np.abs(px - x0) < tol if sec.symmetric else np.zeros(len(px), dtype=bool)
    on_box = (np.abs(px - x1) < tol) | (np.abs(py - y0) < tol) | (np.abs(py - y1) < tol)
    if not sec.symmetric:
        on_box |= np.abs(px - x0) < tol
    out = ConductorMesh(p=m["p"], t=m["t"], region=m["region"], sym_nodes=np.flatnonzero(on_sym),
                        box_nodes=np.flatnonzero(on_box), min_angle_field_deg=worst, max_angle_deg=max_angle,
                        triangles_per_conductor=tri, layers=layers, mesh_s=time.perf_counter() - t0,
                        attempts=len(tried) + 1, warnings=warnings, aided=aided)
    logger.debug("conductor mesh level %d: %d nodes, %d triangles, field angle %.2f°, %d attempt(s), %.3f s", level,
                 len(out.p), len(out.t), worst, out.attempts, out.mesh_s)
    return out


def with_aids(sec: Section, design: Design) -> Section:
    """``sec`` with the aids of a second attempt; sizes in the field region are the design's own.

    *Gap lines:* a vertical construction line at the centre of every gap between conductors side by side; it reaches
    LINE_REACH gap widths beyond them, at most half way to the plane below and above (or the box); none where the gap is
    wider than WIDE_GAP times the line's length.
    *Plane ends:* where two planes end above each other, a vertical line from corner to corner.
    *Near nodes:* feature points of a plane closer than the first cell h0 are one (two edges almost above each other).
    *Layers:* where a conductor faces a plane or a coplanar ground across a layer of height h, and under the gaps of a
    row, the cells of a coarse face (a plane's or a ground's, which otherwise grow to the far size) are at most
    LAYER_CELL·h between the facing ends.
    A cell of length L allows no field angle above atan(2h / L), and a long cell under a fine field much less."""
    box = [(min(v[0] for v in q.vertices), max(v[0] for v in q.vertices), min(v[1] for v in q.vertices),
            max(v[1] for v in q.vertices)) for q in sec.conductors]
    tol = 1e-9 * (sec.box[1] - sec.box[0])
    sig = [b for b, q in zip(box, sec.conductors) if q.signal]
    lo, hi = min(b[2] for b in sig), max(b[3] for b in sig)
    row = [b[2] < hi - tol and b[3] > lo + tol for b in box]  # the traces and coplanar grounds; the others are planes
    below = max((b[3] for b, r in zip(box, row) if not r and b[3] <= lo + tol), default=sec.box[2])
    above = min((b[2] for b, r in zip(box, row) if not r and b[2] >= hi - tol), default=sec.box[3])
    level = sorted((b for b, r in zip(box, row) if r), key=lambda b: b[0])
    lines = []
    for a, c in zip(level, level[1:]):
        s, x, y0, y1 = c[0] - a[1], 0.5 * (a[1] + c[0]), min(a[2], c[2]), max(a[3], c[3])
        if s > tol and min(a[3], c[3]) > max(a[2], c[2]) + tol:
            ya, yb = max(y0 - LINE_REACH * s, 0.5 * (y0 + below)), min(y1 + LINE_REACH * s, 0.5 * (y1 + above))
            if s <= WIDE_GAP * (yb - ya):
                lines.append(((x, ya), (x, yb)))
    planes = [b for b, r in zip(box, row) if not r]
    if len(planes) == 2:  # the open space between the ends of two planes: a line from corner to corner at each end
        p0, p1 = sorted(planes, key=lambda b: b[2])
        for k in (0, 1):
            if abs(p0[k] - p1[k]) <= tol and sec.box[k] != p0[k]:
                lines.append(((p0[k], p0[3]), (p1[k], p1[2])))
    out = []
    for i, q in enumerate(sec.conductors):
        spans = []
        if not q.signal:
            for j, c in enumerate(box):
                h = max(c[2] - box[i][3], box[i][2] - c[3])
                x0, x1 = max(c[0], box[i][0]), min(c[1], box[i][1])
                if j != i and h > tol and x1 - x0 > tol and (row[i] or row[j]):
                    spans.append((x0, x1, LAYER_CELL * h))
            if not row[i]:  # under a gap of the row, where a gap line can end near this face: the smaller neighbour's size
                for a, c in zip(level, level[1:]):
                    hs = [max(b[2] - box[i][3], box[i][2] - b[3]) for b in (a, c)]
                    if c[0] - a[1] > tol and min(hs) > tol:
                        spans.append((a[1], c[0], LAYER_CELL * min(hs)))
        out.append(q if q.signal else replace(q, spans=tuple(spans),
                                              features=tuple(_distinct(f, design.h0) for f in q.features)))
    return replace(sec, conductors=tuple(out), lines=tuple(lines))


def mesh_companion(sec: Section, design: Design) -> ConductorMesh:
    """The level −1 companion of ``sec``'s level-0 mesh at ``design``, for the error estimate of R and L: every
    structured list of level 0 thinned by
    `_thin` (source sides thinned, opposite sides mirrored by construction), the field region's sizes and growth slope
    doubled (`_generate` with factor 2) and a pair's half-gap cap doubled; **one attempt, no retry**. Accepted when
    every conductor's largest angle is within the largest-angle bound (as the level-0 mesh); otherwise `MeshError` stage
    "companion" (the caller reports the estimates null). The field
    region's smallest angle refuses nothing (no floor is set); it is returned (`min_angle_field_deg`), and the caller
    warns below `COMPANION_MIN_ANGLE_DEG` (10°). Level 0's bounds are not applied to the companion, which only feeds the
    estimate. The field angle is logged at DEBUG."""
    return _companion(sec, design)


def mesh_even_companion(sec: Section, design: Design) -> ConductorMesh | None:
    """The second companion: `mesh_companion` with every cell through a conductor's thickness about twice level 0's, the
    middle ones included (`_pieces` with ``even``). `_thin` leaves an odd run's coarse end or middle cell as it is; on
    thin conductors that hides most of R's error from the first companion. None where both have the same lists."""
    layers = math.isfinite(design.h_w) and design.h_w < design.h_in
    if _parts(sec, design, layers, 0, thin=True)[1] == _parts(sec, design, layers, 0, thin=True, even=True)[1]:
        return None
    return _companion(sec, design, even=True)


def _companion(sec: Section, design: Design, even: bool = False) -> ConductorMesh:
    t0 = time.perf_counter()
    d_min = min(min(_dist(q.vertices[k], q.vertices[(k + 1) % 4]) for k in range(4)) for q in sec.conductors)
    layers = math.isfinite(design.h_w) and design.h_w < design.h_in
    parts = _parts(sec, design, layers, 0, thin=True, even=even)
    sec2 = Section(sec.conductors, sec.box, sec.symmetric,
                   tuple((x0, x1, y0, y1, COMPANION_FACTOR * s) for x0, x1, y0, y1, s in sec.caps), sec.lines)
    _check_lengths(sec, parts[1])
    m = _generate(sec2, design, 0, COMPANION_FACTOR, *parts, d_min)
    ang = _angles(m["p"], m["t"])
    field = ang[m["region"] < 0]
    worst = float(field.min()) if len(field) else 180.0
    logger.debug("conductor companion mesh: %d nodes, field angle %.2f°", len(m["p"]), worst)
    max_angle = {q.index: float(ang[m["region"] == q.index].max()) for q in sec.conductors}
    _check_largest(sec, m, ang, "companion", d_min)
    x0, x1, y0, y1 = sec.box
    tol = _REL_TOL * d_min
    px, py = m["p"][:, 0], m["p"][:, 1]
    on_sym = np.abs(px - x0) < tol if sec.symmetric else np.zeros(len(px), dtype=bool)
    on_box = (np.abs(px - x1) < tol) | (np.abs(py - y0) < tol) | (np.abs(py - y1) < tol)
    if not sec.symmetric:
        on_box |= np.abs(px - x0) < tol
    tri = {q.index: int(np.sum(m["region"] == q.index)) for q in sec.conductors}
    return ConductorMesh(p=m["p"], t=m["t"], region=m["region"], sym_nodes=np.flatnonzero(on_sym),
                         box_nodes=np.flatnonzero(on_box), min_angle_field_deg=worst, max_angle_deg=max_angle,
                         triangles_per_conductor=tri, layers=layers, mesh_s=time.perf_counter() - t0, attempts=1)


def _generate(sec: Section, design: Design, level: int, factor: float, pieces, segs, gpts, signal_edges,
              L_ref: float) -> dict:
    s = 2.0 ** -level * factor
    sc = lambda v: round(v / L_ref, 12)  # noqa: E731
    P = lambda pt: (sc(pt[0]), sc(pt[1]))  # noqa: E731
    tol = _REL_TOL * 1e3  # gmsh-side point tolerance (a numerical tolerance, this project's choice)
    slope = (design.growth - 1.0) * 2.0 ** -level
    with gmsh_session() as gmsh:
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            # The options this mesher relies on, set explicitly (gmsh 4.15.2's defaults; a version change can
            # then not change them silently): Frontal-Delaunay, one thread, the boundary spacing extended inward
            gmsh.option.setNumber("Mesh.Algorithm", 6)
            gmsh.option.setNumber("General.NumThreads", 1)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
            gmsh.model.add("conductor")
            occ = gmsh.model.occ
            x0, x1, y0, y1 = (sc(v) for v in sec.box)
            box = occ.addRectangle(x0, y0, 0, x1 - x0, y1 - y0)
            tools = []
            for poly, _ in pieces:
                pts = [occ.addPoint(*P(pt), 0) for pt in poly]
                lines = [occ.addLine(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
                tools.append((2, occ.addPlaneSurface([occ.addCurveLoop(lines)])))
            marks = [(1, occ.addLine(occ.addPoint(*P(a), 0), occ.addPoint(*P(b), 0))) for a, b in sec.lines]
            _, out_map = occ.fragment([(2, box)], tools + marks)
            occ.synchronize()
            surf_region, surf_piece = {}, {}
            for i, outs in enumerate(out_map[1:1 + len(tools)]):
                if len(outs) != 1:
                    raise mesh_error("conductor", f"piece {i}: {len(outs)} surfaces after the fragment")
                surf_piece[outs[0][1]] = i
                surf_region[outs[0][1]] = pieces[i][1]
            for _, tag in gmsh.model.getEntities(2):
                surf_region.setdefault(tag, -1)
            point_xy = {t: tuple(gmsh.model.getValue(0, t, [])[:2]) for _, t in gmsh.model.getEntities(0)}

            def point_at(pt: Point) -> int:
                a = P(pt)
                hit = [t for t, q in point_xy.items() if abs(q[0] - a[0]) < tol and abs(q[1] - a[1]) < tol]
                if len(hit) != 1:
                    raise mesh_error("conductor", f"no unique point at {pt} m ({len(hit)})")
                return hit[0]

            curve_ends = {c: sorted(abs(e) for _, e in gmsh.model.getBoundary([(1, c)], oriented=True))
                          for _, c in gmsh.model.getEntities(1)}
            targets: dict[int, list[float]] = {}
            for a, b, fr in segs:
                pa, pb = point_at(a), point_at(b)
                for c, ends in curve_ends.items():
                    if ends != sorted([pa, pb]):
                        continue
                    u0, _ = (w[0] for w in gmsh.model.getParametrizationBounds(1, c))
                    start = tuple(gmsh.model.getValue(1, c, [u0])[:2])
                    f = list(fr) if math.hypot(start[0] - P(a)[0], start[1] - P(a)[1]) < tol else \
                        [1.0 - w for w in reversed(fr)]
                    if c in targets and len(targets[c]) != len(f):
                        raise mesh_error("conductor", f"curve {c}: two distributions ({len(targets[c])}, {len(f)})")
                    targets[c] = f
                    break
                else:
                    raise mesh_error("conductor", f"no curve for the segment {a} → {b} m")
            for c, f in targets.items():
                gmsh.model.mesh.setTransfiniteCurve(c, len(f))
            for tag, i in surf_piece.items():
                gmsh.model.mesh.setTransfiniteSurface(tag, "Left", [point_at(pt) for pt in pieces[i][0]])
            fm = gmsh.model.mesh.field
            fields = []
            if gpts:  # graded points that are not geometry points (feature points on a face) become free points
                pt_tags = set()
                for pt in gpts:
                    a = P(pt)
                    hit = [t for t, q in point_xy.items() if abs(q[0] - a[0]) < tol and abs(q[1] - a[1]) < tol]
                    pt_tags.add(hit[0] if hit else occ.addPoint(a[0], a[1], 0))
                occ.synchronize()
                pt_tags = sorted(pt_tags)
                fd = fm.add("Distance")
                fm.setNumbers(fd, "PointsList", pt_tags)
                fe = fm.add("MathEval")
                fm.setString(fe, "F", f"{sc(design.h0) * s} + {slope * factor} * F{fd}")
                fields.append(fe)
            if signal_edges:
                curves = sorted({c for c, ends in curve_ends.items()
                                 if any(_on_segment(point_xy[ends[0]], P(a), P(b), tol)
                                        and _on_segment(point_xy[ends[1]], P(a), P(b), tol) for a, b in signal_edges)})
                fc = fm.add("Distance")
                fm.setNumbers(fc, "CurvesList", curves)
                fm.setNumber(fc, "Sampling", 100)  # points per curve: this project's choice
                fe = fm.add("MathEval")
                fm.setString(fe, "F", f"{sc(design.h_in) * s} + {slope * factor} * F{fc}")
                fields.append(fe)
            for cx0, cx1, cy0, cy1, size in sec.caps:  # a size cap inside a rectangle (a pair's half-gap)
                fb = fm.add("Box")
                # a retry never raises a cap: at least N_FAR cells across the half-gap on every attempt
                fm.setNumber(fb, "VIn", sc(size) * 2.0 ** -level * min(factor, 1.0))
                fm.setNumber(fb, "VOut", sc(design.h_far) * s)
                fm.setNumber(fb, "XMin", sc(cx0))
                fm.setNumber(fb, "XMax", sc(cx1))
                fm.setNumber(fb, "YMin", sc(cy0))
                fm.setNumber(fb, "YMax", sc(cy1))
                fields.append(fb)
            ff = fm.add("MathEval")
            fm.setString(ff, "F", f"{sc(design.h_far) * s}")
            fields.append(ff)
            fmin = fm.add("Min")
            fm.setNumbers(fmin, "FieldsList", fields)
            fm.setAsBackgroundMesh(fmin)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.model.mesh.generate(1)
            for c, f in targets.items():
                tags, _, u = gmsh.model.mesh.getNodes(1, c, False, True)
                if len(tags) != len(f) - 2:
                    raise mesh_error("conductor", f"curve {c}: {len(tags)} inner nodes, {len(f) - 2} expected")
                u0, u1 = (w[0] for w in gmsh.model.getParametrizationBounds(1, c))
                ps, pe = gmsh.model.getValue(1, c, [u0]), gmsh.model.getValue(1, c, [u1])
                for fv, i in zip(f[1:-1], np.argsort(u)):
                    gmsh.model.mesh.setNode(int(tags[i]), [ps[j] + fv * (pe[j] - ps[j]) for j in range(3)],
                                            [u0 + fv * (u1 - u0)])
            gmsh.model.mesh.generate(2)
            tags, coords, _ = gmsh.model.mesh.getNodes()
            index = {int(t): i for i, t in enumerate(tags)}
            p = coords.reshape(-1, 3)[:, :2] * L_ref
            tri, reg = [], []
            for _, tag in gmsh.model.getEntities(2):
                types, _, enodes = gmsh.model.mesh.getElements(2, tag)
                for ty, en in zip(types, enodes):
                    if ty != 2:
                        raise mesh_error("conductor", f"element type {ty} in surface {tag}")
                    tt = np.array([index[int(w)] for w in en], dtype=np.int64).reshape(-1, 3)
                    tri.append(tt)
                    reg.append(np.full(len(tt), surf_region[tag], dtype=np.int64))
        except MeshError:
            raise
        except Exception as exc:  # gmsh raises plain exceptions
            raise mesh_error("conductor", str(exc)) from exc
    t = np.vstack(tri)
    region = np.concatenate(reg)
    xy = p[t]
    ar = (xy[:, 1, 0] - xy[:, 0, 0]) * (xy[:, 2, 1] - xy[:, 0, 1]) - (xy[:, 2, 0] - xy[:, 0, 0]) * (xy[:, 1, 1] - xy[:, 0, 1])
    t[ar < 0] = t[ar < 0][:, [0, 2, 1]]
    used = np.unique(t)
    remap = -np.ones(len(p), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return {"p": p[used], "t": remap[t], "region": region}


def _smallest_interior_deg(v: Sequence[Point]) -> float:
    out = 180.0
    for k in range(len(v)):
        a, b, c = v[k - 1], v[k], v[(k + 1) % len(v)]
        u, w = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
        cos = (u[0] * w[0] + u[1] * w[1]) / (math.hypot(*u) * math.hypot(*w))
        out = min(out, math.degrees(math.acos(max(-1.0, min(1.0, cos)))))
    return out


def _on_segment(q: Point, a: Point, b: Point, tol: float) -> bool:
    ax, ay = b[0] - a[0], b[1] - a[1]
    L = math.hypot(ax, ay)
    cross = abs(ax * (q[1] - a[1]) - ay * (q[0] - a[0])) / L
    s = (ax * (q[0] - a[0]) + ay * (q[1] - a[1])) / L
    return cross < tol and -tol <= s <= L + tol
