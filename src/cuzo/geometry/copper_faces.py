"""The lossless cross-section with the copper faces moved and the dielectrics in place.

A rough copper face carries its charge on the tips of its profile, outside its mean surface, so the capacitance of a line
with rough copper is that of smooth copper whose faces lie there. Only the copper moves: a dielectric boundary drawn flush
with a rough face of a trace (the substrate's surface at the trace's bottom, a boundary at its top) lies at that face's mean
surface, and every other boundary, the outer surface of a mask or a cover included, stays as drawn. So one line described at
different levels of its drawn faces is one cross-section.

Coordinates are the lossless builder's (`geometry.builder`): y = 0 on the lower plane's drawn face.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from cuzo.geometry.families import ResolvedStripline
from cuzo.mesh.base import Conductor, Dielectric, Polygon, Problem2D, Rect, Segment

SAME = 1e-9  # two heights nearer than this share of the section's length are one


@dataclass(frozen=True)
class CopperFaces:
    """``line``: the resolved line with its copper moved (µm; its dielectric fields are the drawn line's and are not read).
    ``below`` / ``above``: how far the lower and the upper plane's facing face moves into the section (µm; ``top`` the
    upper plane's drawn height, None without one). ``flush``: (drawn height of a trace face, height of its mean surface),
    µm, for every trace face."""

    line: ResolvedStripline
    below: float
    above: float
    top: float | None
    flush: tuple[tuple[float, float], ...]
    moved: bool  # whether any copper face lies elsewhere than drawn

    def height(self, y: float) -> float:
        """Where a dielectric boundary drawn at ``y`` (µm) lies: at the mean surface of the trace face it is flush with, at
        a plane's moved face, otherwise where it is drawn; never outside the moved planes."""
        tol = SAME * (self.line.h + self.line.t)
        for face, mean in self.flush:
            if abs(y - face) <= tol:
                y = mean
                break
        y = self.below if y <= tol or y < self.below else y
        end = None if self.top is None else self.top - self.above
        return y if end is None or (y < end and y < self.top - tol) else end


def _above(shape: Rect | Polygon, y0: float) -> Rect | Polygon | None:
    """The part of ``shape`` above the height ``y0`` (Sutherland–Hodgman against the half-plane); None if empty."""
    if isinstance(shape, Rect):
        return None if shape.y1 <= y0 else Rect(shape.x0, max(shape.y0, y0), shape.x1, shape.y1)
    pts, out = shape.points, []
    if min(y for _, y in pts) >= y0:
        return shape
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        if ay >= y0:
            out.append((ax, ay))
        if (ay >= y0) != (by >= y0):
            out.append((ax + (bx - ax) * (y0 - ay) / (by - ay), y0))
    out = list(dict.fromkeys(out))
    return Polygon(tuple(out)) if len(out) >= 3 else None


def _shifted(shape: Rect | Segment | Polygon, dy: float) -> Rect | Segment | Polygon:
    if isinstance(shape, Rect):
        return Rect(shape.x0, shape.y0 + dy, shape.x1, shape.y1 + dy)
    if isinstance(shape, Segment):
        return Segment(shape.x0, shape.x1, shape.y + dy)
    return Polygon(tuple((x, y + dy) for x, y in shape.points))


def place(drawn: Problem2D, copper: Problem2D, faces: CopperFaces, um: float) -> Problem2D:
    """``drawn``'s dielectrics with the boundaries at `CopperFaces.height`, around the conductors of ``copper``, the same
    section built from ``faces.line`` (whose lower plane lies ``faces.below`` higher). ``um``: 1 µm in m."""
    def at(y: float) -> float:
        h = faces.height(y / um)
        return y if h == y / um else h * um

    slabs: list[Dielectric] = []
    surface = min((c.shape.y if isinstance(c.shape, Segment) else c.shape.y0 if isinstance(c.shape, Rect)
                   else min(y for _, y in c.shape.points)) for c in drawn.conductors)  # a mask lies on the trace's bottom level
    for d in drawn.dielectrics:
        if d.overlay:
            shape = _above(d.shape, at(surface))
        else:
            y0, y1 = at(d.shape.y0), at(d.shape.y1)
            shape = Rect(d.shape.x0, y0, d.shape.x1, y1) if y1 > y0 else None
        if shape is not None:
            slabs.append(replace(d, shape=shape))
    moved = tuple(Conductor(_shifted(c.shape, faces.below * um), c.net) for c in copper.conductors)
    return replace(drawn, dielectrics=tuple(slabs), conductors=moved)
