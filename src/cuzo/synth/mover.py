"""Which morph map moves a solved part's mesh to a new geometry.

- core-6 cross-sections (one dielectric slab per side, no cover, no mask; rectangular or trapezoidal traces) and
  cpw / gcpw: the breakpoint maps of `mesh.morph`;
- coated, embedded and layered cross-sections: the line map (`mesh.morph.LineMap`), built once per base mesh from
  the problem the mesh was solved on, and moved to the problem of the new geometry (`api.half_problem`).
Both go through the same checks after a move (the relative move range, the triangle orientation and the minimum
angle of 20°) and the same fallback to a fresh mesh.
"""

import math
from collections.abc import Callable

from cuzo.api import half_problem
from cuzo.errors import SolverError
from cuzo.geometry.builder import CoplanarSI, StriplineSI, morph_breakpoints
from cuzo.mesh.base import Mesh
from cuzo.mesh.morph import (LineMap, Morphed, TopologyChange, line_move_before_meshing, morph, morph_lines, move,
                                  relative_move)


def uses_line_map(g) -> bool:
    """True for a cross-section with several slabs on a side, a cover or a mask (`ResolvedStripline.layered`)."""
    if isinstance(g, StriplineSI):
        return g.slabs_below is not None or g.slabs_above is not None
    if isinstance(g, CoplanarSI):  # cpw / gcpw: the breakpoint map with the ground edges
        return False
    return g.mask is not None or bool(g.cover) or g.slabs_below is not None


def _breakpoints(g, margin: float):
    return morph_breakpoints(g, margin, None if isinstance(g, StriplineSI) else margin)  # open boxes: top = side


def predicted_move(g0, g1, kind: str, margin: float, margin1: float | None = None) -> float:
    """The relative move `Mover.morph` checks against `MAX_MOVE` when a mesh of ``g0`` (part ``kind``, box or side
    margin ``margin``) is moved to ``g1`` (margin ``margin1``, by default the same), from the geometry alone, before any
    analysis: the
    breakpoint rule (`relative_move`) or the line map's rule on the anchor stand-in (`line_move_before_meshing`);
    inf when the shapes cannot be mapped (a topology change)."""
    margin1 = margin if margin1 is None else margin1
    try:
        if not uses_line_map(g0):
            return relative_move(_breakpoints(g0, margin), _breakpoints(g1, margin1))
        return line_move_before_meshing(half_problem(g0, kind, margin), half_problem(g1, kind, margin1))
    except (TopologyChange, ValueError):
        return math.inf


class Mover:
    """Moves the mesh of one solved half (``mesh`` on ``problem``, geometry ``g0``, part ``kind``, ``margin``)."""

    def __init__(self, mesh: Mesh, problem, g0, kind: str, margin: float):
        self.mesh, self.problem, self.g0, self.kind, self.margin = mesh, problem, g0, kind, margin
        self.lines = uses_line_map(g0)
        # band corners check their estimate on the moved mesh on the line map and on coplanar meshes (the morph
        # range was established on core-6 cross-sections only); core-6 corners rely on the morph range
        self.check_corner_estimate = self.lines or isinstance(g0, CoplanarSI)
        self._map: LineMap | None = None

    def _line_map(self) -> LineMap:
        if self._map is None:
            self._map = LineMap.build(self.mesh, self.problem)
        return self._map

    def problem_at(self, g1, margin1: float):
        return half_problem(g1, self.kind, margin1)

    def move(self, g1, margin1: float) -> Mesh:
        """The mesh moved to ``g1`` (no check), for the shape derivative; a topology change there is a SolverError
        (the derivative is not defined at a point where the cross-section changes its shape list)."""
        problem1 = self.problem_at(g1, margin1)
        if not self.lines:
            return move(self.mesh, _breakpoints(self.g0, self.margin), _breakpoints(g1, margin1),
                        self.problem.length_scale, problem1.length_scale)
        try:
            return self._line_map().move(problem1, problem1.length_scale)[0]
        except TopologyChange as exc:
            raise SolverError(f"shape derivative: the cross-section changes its shapes at this point ({exc})") from exc

    def morph(self, g1, margin1: float, remesh: Callable[[], Mesh], problem1=None) -> Morphed:
        """The mesh moved to ``g1`` with the checks and the fallback to ``remesh()`` (`mesh.morph`)."""
        problem1 = self.problem_at(g1, margin1) if problem1 is None else problem1
        if not self.lines:
            return morph(self.mesh, _breakpoints(self.g0, self.margin), _breakpoints(g1, margin1),
                         self.problem.length_scale, problem1.length_scale, remesh=remesh)
        return morph_lines(self._line_map(), problem1, problem1.length_scale, remesh)
