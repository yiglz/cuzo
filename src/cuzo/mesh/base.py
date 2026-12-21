"""Mesher contract: the 2D problem description it consumes and the mesh it returns.

Geometry builds a ``Problem2D`` (SI lengths); a ``Mesher`` turns it into a ``Mesh`` in
dimensionless coordinates (all lengths divided by ``Problem2D.length_scale``).
Shapes: axis-aligned rectangles, discs (coax test geometry), horizontal segments
(zero-thickness conductors) and simple polygons (trapezoidal conductors and the conformal mask).
"""

import math
from dataclasses import dataclass, field
from typing import Literal, Protocol

import numpy as np

GROUND = 0  # net id of the ground net; signal nets are 1, 2, ...

Side = Literal["bottom", "top", "left", "right", "outer"]  # "outer": a curved outer boundary


@dataclass(frozen=True)
class Rect:
    x0: float
    y0: float
    x1: float
    y1: float

    def __post_init__(self) -> None:
        if not (self.x1 > self.x0 and self.y1 > self.y0):
            raise ValueError(f"degenerate rectangle {self}")


@dataclass(frozen=True)
class Disk:
    cx: float
    cy: float
    r: float

    def __post_init__(self) -> None:
        if not self.r > 0:
            raise ValueError(f"degenerate disk {self}")


@dataclass(frozen=True)
class Segment:
    """Horizontal zero-thickness conductor from (x0, y) to (x1, y)."""

    x0: float
    x1: float
    y: float

    def __post_init__(self) -> None:
        if not self.x1 > self.x0:
            raise ValueError(f"degenerate segment {self}")


@dataclass(frozen=True)
class Polygon:
    """Simple polygon, vertices in order (either orientation), not repeated at the end (trapezoidal traces)."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        pts = self.points
        if len(pts) < 3 or len(set(pts)) != len(pts):
            raise ValueError(f"degenerate polygon {self}")
        area = 0.5 * sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
        if area == 0:
            raise ValueError(f"degenerate polygon {self}")


@dataclass(frozen=True)
class Dielectric:
    """A dielectric region. The base regions (``overlay`` False) tile the domain. Overlay regions (the conformal
    mask) lie inside it, all with one εr: the mesher unites them into one region (the first overlay's
    index in ``Problem2D.dielectrics``) that replaces whatever base region it covers.

    ``thin_gap`` marks a thin layer (mask, cover or a slab of a layered side): a gap feature whose
    region's centre lies in a marked region gets the size ``MeshSettings.lfs_gap_thin``·d instead of
    ``lfs_gap``·d. Set by the builder for the open families only (every mask piece, the embedded cover with what it
    merges with, every slab of a side with two or more slabs); overlay pieces must agree on it."""

    shape: Rect | Disk | Polygon
    er: float
    overlay: bool = False
    thin_gap: bool = False


@dataclass(frozen=True)
class Conductor:
    """A conductor held at the net's potential: a hole (Rect, Disk) or an embedded Segment."""

    shape: Rect | Disk | Segment | Polygon
    net: int


@dataclass(frozen=True)
class Dirichlet:
    net: int


@dataclass(frozen=True)
class Neumann:
    pass


@dataclass(frozen=True)
class Problem2D:
    """Dielectric shapes tiling the domain, conductors, and a condition per outer side."""

    dielectrics: tuple[Dielectric, ...]
    conductors: tuple[Conductor, ...]
    outer: dict[Side, Dirichlet | Neumann]
    length_scale: float  # L_ref, m
    walls: tuple[Side, ...] = ("left", "right")  # artificial outer sides, bracketed for truncation
    # Vertical construction lines x = c (m), bottom to top of the domain: the mesh conforms to them; they split no
    # region, belong to no conductor and change no condition. A line must not cross a conductor.
    cuts: tuple[float, ...] = ()


@dataclass(frozen=True)
class MeshSettings:
    """Target element sizes in metres; the mesher scales them like the geometry."""

    h_max: float  # largest element size
    h_corner: float  # element size at conductor corners and strip edges
    grade_dist: float  # distance over which the size grows from h_corner to h_max
    circle_segments: int = 0  # > 0: at least this many elements around each full circle
    # Local-feature-size sizing: vertex features get c_v · lfs, gap features (parallel segment pairs) c_g · their
    # distance, both growing with slope g. The values are tuned: of 18 candidate combinations, tried on 300 drawn
    # stripline and microstrip geometries, the one with the lowest median initial node count among those whose
    # meshes all pass the angle check after the retries, with at most 1 % of meshes retried.
    # lfs_vertex = 0 switches the feature sizing off.
    lfs_gap: float = 1.0  # c_g, tuned
    # c_g,thin: c_g of a gap feature whose region's centre lies in a dielectric marked ``Dielectric.thin_gap``;
    # tuned on thin-layer meshes by the same rule among 1.0, 1.5, 2.0 and 2.5 (2.5 retried 2.98 % of its meshes).
    # 1.0 = c_g. Unmarked inputs (striplines, plain microstrip) do not depend on it. Slot features keep lfs_gap.
    lfs_gap_thin: float = 2.0  # c_g,thin, tuned
    lfs_vertex: float = 0.5  # c_v, tuned
    lfs_slope: float = 0.5  # g, tuned
    size_factor: float = 1.0  # every element size × this factor (the generic retry: × 0.7, then × 0.5)


_EMPTY = np.zeros((0, 2), dtype=np.int64)


@dataclass(frozen=True)
class Mesh:
    """First-order triangle mesh in dimensionless coordinates, with its boundary edges.

    ``dirichlet_edges`` holds every edge held at a net's potential (conductor outlines,
    embedded strips, Dirichlet outer sides); ``side_edges`` every outer-boundary edge by
    side, whatever its condition; ``circle_edges`` every edge lying on a circle of
    ``circles`` (cx, cy, r), with the circle's index in ``circle_index``.
    """

    nodes: np.ndarray  # (n, 2) float
    triangles: np.ndarray  # (m, 3) int, node indices
    region: np.ndarray  # (m,) int, index into Problem2D.dielectrics
    dirichlet_edges: dict[int, np.ndarray]  # net -> (k, 2) node pairs
    length_scale: float  # L_ref, m (for logging only)
    side_edges: dict[str, np.ndarray] = field(default_factory=dict)
    circles: tuple[tuple[float, float, float], ...] = ()
    circle_edges: np.ndarray = field(default_factory=lambda: _EMPTY)
    circle_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    # True when every triangle's refinement edge is (v1, v2), as newest-vertex bisection keeps it.
    nvb_ordered: bool = False
    # Warnings from building this mesh (the generic retry); adapt() passes them to the result.
    warnings: tuple[str, ...] = ()
    # Node count of the first meshing attempt before any retry (the base of the pre-mesh projections);
    # 0 when unknown. Not part of the mesh itself (no mesh hash includes it).
    first_nodes: int = 0
    # The meshing time of a mesh taken from an analysis's `MeshCache` (the time it took when it
    # was generated for the other symmetry mode); 0 for a mesh generated by this call. Not part of the mesh itself.
    reused_s: float = 0.0
    # The per-curve potential plan ((kind, net or side, edges) in `_build`'s curve order) of a mesh generated for
    # a `MeshCache`; empty otherwise, and removed before `GmshMesher.mesh` returns. Not part of the mesh itself.
    curve_plan: tuple = ()

    @property
    def dirichlet(self) -> dict[int, np.ndarray]:
        """Net -> sorted node indices held at that net's potential."""
        return {net: np.unique(e) for net, e in self.dirichlet_edges.items()}


def check_dirichlet(mesh: Mesh) -> None:
    """Raise ValueError if a node is held at the potentials of two nets."""
    nodes = mesh.dirichlet
    nets = sorted(nodes)
    for i, a in enumerate(nets):
        for b in nets[i + 1:]:
            if np.intersect1d(nodes[a], nodes[b]).size:
                raise ValueError(f"nodes held at the potentials of both net {a} and net {b}")


# Smallest interior angle accepted in an initial mesh: the acceptance threshold, chosen at the bound of Delaunay
# refinement. J. Ruppert, "A new and simple algorithm for quality 2-dimensional mesh generation", UC Berkeley,
# Computer Science Division, Technical Report UCB/CSD-92-694, 1992, § 4 (after the proof of Lemma 2, p. 16), shows
# that its analysis holds, so the algorithm halts, for any minimum angle α ≤ 20°. G. L. Miller, S. E. Pav,
# N. J. Walkington, "When and why Delaunay refinement algorithms work", Int. J. Comput. Geom. Appl. 15(1) (2005)
# 25-54, § 1 (p. 26), states the bound of Ruppert's algorithm as arcsin(1/(2√2)) ≈ 20.7°. The residual estimator
# needs shape-regular meshes and bisection keeps the initial shapes.
MIN_ANGLE_DEG = 20.0

# Pre-mesh projections. BOX_NODE_GROWTH: the largest first-attempt node ratio n(k) / n(k - 1) between consecutive
# open boxes over every measured step, rounded up to one decimal (measured: 65 797 steps, largest 2.2722).
BOX_NODE_GROWTH = 2.3


def projected_box_nodes(previous_first_nodes: int) -> int:
    """Projected first-attempt node count of open box k from box k - 1's first attempt."""
    return math.ceil(previous_first_nodes * BOX_NODE_GROWTH)


def projected_retry_nodes(first_nodes: int, factor: float) -> int:
    """Projected node count of a retry with the whole size function x ``factor``: in 2D the element
    count scales with area / size^2, so nodes / factor^2 (measured over 58 retries at x 0.7:
    at most 2.035 against 1 / 0.49 = 2.041)."""
    return math.ceil(first_nodes / factor**2)


def min_angles(mesh: Mesh) -> np.ndarray:
    """Smallest interior angle of each triangle, in degrees."""
    p = mesh.nodes[mesh.triangles]
    e = np.linalg.norm(p[:, [1, 2, 0]] - p[:, [2, 0, 1]], axis=2)  # edge opposite vertex i
    b, c = e[:, [1, 2, 0]], e[:, [2, 0, 1]]
    cos = np.clip((b**2 + c**2 - e**2) / (2 * b * c), -1.0, 1.0)  # law of cosines
    return np.degrees(np.arccos(cos)).min(axis=1)


def check_quality(mesh: Mesh, min_angle_deg: float = MIN_ANGLE_DEG) -> None:
    """Raise ValueError naming the angle and the triangle's centroid (µm) if any angle is too small."""
    angles = min_angles(mesh)
    worst = int(np.argmin(angles))
    if angles[worst] < min_angle_deg:
        x, y = mesh.nodes[mesh.triangles[worst]].mean(axis=0) * mesh.length_scale * 1e6
        raise ValueError(f"minimum angle {angles[worst]:.3g}° is below {min_angle_deg:g}° "
                         f"in the triangle centred at ({x:.4g}, {y:.4g}) µm")


class Mesher(Protocol):
    def mesh(self, problem: Problem2D, settings: MeshSettings) -> Mesh: ...
