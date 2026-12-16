"""Resolved geometry (SI) → 2D problem regions for the mesher.

Stripline cross-section: the planes are the bottom (y = 0) and top (y = b) of the domain, both on
the ground net; the trace is a conductor hole centred at x = 0 (an embedded segment when t = 0); the
side walls at x = ±(w/2 + side_margin) are artificial. Symmetric and offset stripline share this
builder: the slabs below the trace (h, er_below), beside it (t, er_fill) and above it (h_top, er_above)
need not be equal.

Edge-coupled pair (s = edge-to-edge gap): traces at x ∈ [−s/2 − w, −s/2] (net 1) and
[s/2, s/2 + w] (net 2); side walls at x = ±(s/2 + w + side_margin). Half domain (x ≥ 0,
one trace, net 1): the symmetry plane x = 0 is an electric wall (φ = 0, odd mode) or a
magnetic wall (∂φ/∂n = 0, even mode), so the half-domain capacitance of the trace is
C_odd = C11 − C12 or C_even = C11 + C12 directly.

Layered cross-sections: several dielectric slabs per side (``slabs_below`` / ``slabs_above``, from the trace
outwards; None keeps the single slab of h / h_top, which builds exactly as a single-slab input), the embedded cover
(``MicrostripSI.cover``) and the conformal mask (``MicrostripSI.mask``, drawn as the mitred perpendicular offset of
the trace), whose pieces are overlay dielectrics that the mesher unites into one region.

Coplanar lines: cpw / gcpw (``CoplanarSI``, ``build_coplanar``, ``build_coplanar_half``): coplanar grounds as
conductors on the ground net, "wide" grounds to the box side walls.
"""

from dataclasses import dataclass, replace
from typing import Literal

from cuzo.mesh.base import GROUND, Conductor, Dielectric, Dirichlet, Neumann, Polygon, Problem2D, Rect, Segment

SIGNAL = 1  # net id of the single signal trace

SlabsSI = tuple[tuple[float, float], ...]  # (thickness m, εr), from the trace outwards


@dataclass(frozen=True)
class StriplineSI:
    """Resolved stripline geometry in metres (see families.ResolvedStripline)."""

    w: float
    t: float
    h: float
    h_top: float
    er_below: float
    er_above: float
    er_fill: float
    s: float | None = None  # pair gap (edge to edge), None for a single line
    w_top: float | None = None  # trapezoid top width; None (or = w) for a rectangle
    slabs_below: SlabsSI | None = None  # several slabs (sum h), from the trace down; None: one slab
    slabs_above: SlabsSI | None = None  # several slabs (sum h_top), from the trace up; None: one slab
    split: "Split" = ()  # slab groups kept apart from equal-εr neighbours (`_merge_named`); () for every other input

    @property
    def b(self) -> float:
        """Plane spacing."""
        return self.h + self.t + self.h_top


Split = tuple[frozenset[str], ...]  # groups of named pieces (B0…, F, A0… / C0…, AIR)


def _merge_named(pieces: list[tuple[float, float, float, str]], split: Split) -> list[tuple[float, float, float, set]]:
    """`_merge_slabs` on named pieces (y0, y1, εr, name), except that two pieces of equal εr are not merged when a
    group of ``split`` holds one and not the other (an εr tolerance on one slab of a merged equal-εr region is
    analysed on the region built unmerged at its group's faces). Returns (y0, y1, εr, names merged)."""
    pieces = [p for p in pieces if p[1] > p[0]]
    merged = [(*pieces[0][:3], {pieces[0][3]})]
    last = pieces[0][3]
    for y0, y1, er, name in pieces[1:]:
        apart = any((name in grp) != (last in grp) for grp in split)
        if er == merged[-1][2] and not apart:
            merged[-1] = (merged[-1][0], y1, er, merged[-1][3] | {name})
        else:
            merged.append((y0, y1, er, {name}))
        last = name
    return merged


def _named_stack(y: float, slabs: SlabsSI, prefix: str, down: bool) -> list[tuple[float, float, float, str]]:
    """The slabs (from the trace outwards) as named pieces, bottom first; names prefix + index from the trace."""
    out = []
    for i, (d, er) in enumerate(slabs):
        out.append((y - d, y, er, f"{prefix}{i}") if down else (y, y + d, er, f"{prefix}{i}"))
        y = y - d if down else y + d
    return out[::-1] if down else out


def _merge_slabs(slabs: list[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
    """Drop empty slabs and merge neighbouring horizontal slabs (y0, y1, er) with the same εr."""
    slabs = [s for s in slabs if s[1] > s[0]]
    merged = [slabs[0]]
    for y0, y1, er in slabs[1:]:
        if er == merged[-1][2]:
            merged[-1] = (merged[-1][0], y1, er)
        else:
            merged.append((y0, y1, er))
    return merged


def trace_shape(g: "StriplineSI | MicrostripSI", x0: float) -> Rect | Segment | Polygon:
    """The trace with its bottom-left corner at (x0, h): a strip (t = 0), a rectangle, or the trapezoid with the
    bottom width w and the top width w_top centred on it. w_top = w (or None) gives exactly the rectangle, so
    rectangular inputs build the same rectangle."""
    if g.t == 0:
        return Segment(x0, x0 + g.w, g.h)
    if g.w_top is None or g.w_top == g.w:
        return Rect(x0, g.h, x0 + g.w, g.h + g.t)
    e = (g.w - g.w_top) / 2
    return Polygon(((x0, g.h), (x0 + g.w, g.h), (x0 + g.w - e, g.h + g.t), (x0 + e, g.h + g.t)))


def _trace(g: StriplineSI, x0: float) -> Rect | Segment | Polygon:
    return trace_shape(g, x0)


def _stack_down(y: float, slabs: SlabsSI) -> list[tuple[float, float, float]]:
    """Slabs (y0, y1, εr) listed from y downwards (from the trace outwards), bottom first."""
    out = []
    for d, er in slabs:
        out.append((y - d, y, er))
        y -= d
    return out[::-1]


def _stack_up(y: float, slabs: SlabsSI) -> list[tuple[float, float, float]]:
    out = []
    for d, er in slabs:
        out.append((y, y + d, er))
        y += d
    return out


def _slabs(g: StriplineSI) -> list[tuple[float, float, float]]:
    if g.split:  # only for an εr tolerance on one slab of a merged equal-εr region
        below = _named_stack(g.h, g.slabs_below or ((g.h, g.er_below),), "B", down=True)
        above = _named_stack(g.h + g.t, g.slabs_above or ((g.h_top, g.er_above),), "A", down=False)
        return [(y0, y1, er) for y0, y1, er, _ in _merge_named([*below, (g.h, g.h + g.t, g.er_fill, "F"), *above], g.split)]
    below = [(0.0, g.h, g.er_below)] if g.slabs_below is None else _stack_down(g.h, g.slabs_below)
    above = [(g.h + g.t, g.b, g.er_above)] if g.slabs_above is None else _stack_up(g.h + g.t, g.slabs_above)
    return _merge_slabs([*below, (g.h, g.h + g.t, g.er_fill), *above])


def build_stripline(g: StriplineSI, side_margin: float, side_wall: Literal["neumann", "dirichlet"]) -> Problem2D:
    """Build the stripline problem (single line or pair); ``side_margin`` is the distance from
    the outer trace edge to a side wall (m)."""
    if side_margin <= 0:
        raise ValueError("side_margin must be > 0")
    wall = Neumann() if side_wall == "neumann" else Dirichlet(GROUND)
    if g.s is None:
        x = g.w / 2 + side_margin
        conductors = (Conductor(_trace(g, -g.w / 2), SIGNAL),)
    else:
        x = g.s / 2 + g.w + side_margin
        conductors = (Conductor(_trace(g, -g.s / 2 - g.w), 1), Conductor(_trace(g, g.s / 2), 2))
    return Problem2D(
        dielectrics=tuple(Dielectric(Rect(-x, y0, x, y1), er) for y0, y1, er in _slabs(g)),
        conductors=conductors,
        outer={"bottom": Dirichlet(GROUND), "top": Dirichlet(GROUND), "left": wall, "right": wall},
        length_scale=g.b,
    )


def build_stripline_half(g: StriplineSI, side_margin: float, mode: Literal["odd", "even"],
                         side_wall: Literal["neumann", "dirichlet"] = "neumann") -> Problem2D:
    """Half of a symmetric pair (x ≥ 0) with an electric (odd) or magnetic (even) wall at x = 0."""
    if g.s is None:
        raise ValueError("a half domain needs a pair (s)")
    if side_margin <= 0:
        raise ValueError("side_margin must be > 0")
    x = g.s / 2 + g.w + side_margin
    plane = Dirichlet(GROUND) if mode == "odd" else Neumann()
    wall = Neumann() if side_wall == "neumann" else Dirichlet(GROUND)
    return Problem2D(
        dielectrics=tuple(Dielectric(Rect(0.0, y0, x, y1), er) for y0, y1, er in _slabs(g)),
        conductors=(Conductor(_trace(g, g.s / 2), SIGNAL),),
        outer={"bottom": Dirichlet(GROUND), "top": Dirichlet(GROUND), "left": plane, "right": wall},
        length_scale=g.b,
        walls=("right",),
    )


@dataclass(frozen=True)
class MicrostripSI:
    """Resolved surface microstrip in metres: substrate h (εr er_sub) on the plane, trace t on top,
    air above (see families.ResolvedStripline with family 'surface_ms')."""

    w: float
    t: float
    h: float
    er_sub: float
    er_fill: float
    s: float | None = None
    er_air: float = 1.0
    w_top: float | None = None  # trapezoid top width; None (or = w) for a rectangle
    slabs_below: SlabsSI | None = None  # several substrate slabs (sum h), from the trace down; None: one
    cover: SlabsSI | None = None  # embedded cover above the trace layer, from the trace up
    mask: "MaskSI | None" = None  # conformal mask (coated microstrip)
    split: "Split" = ()  # slab groups kept apart from equal-εr neighbours (`_merge_named`); () for every other input

    @property
    def stack_top(self) -> float:
        """Top of the dielectric stack (m): the trace top, the cover top, or the highest point of the mask; the box
        top lies ``top_margin`` above it."""
        top = self.h + self.t + (sum(d for d, _ in self.cover) if self.cover else 0.0)
        if self.mask is not None:
            m = self.mask
            top = max(top, self.h + self.t + m.on_trace, self.h + m.on_substrate,
                      self.h + (m.between_traces if self.s is not None else 0.0))
        return top

    @property
    def length_scale(self) -> float:
        """L_ref, the length the mesher divides all lengths by: substrate plus trace thickness."""
        return self.h + self.t

    @property
    def footprint(self) -> float:
        """Half-width of the conductors: outer trace edge from the centre."""
        return self.w / 2 if self.s is None else self.s / 2 + self.w


def build_microstrip(g: MicrostripSI, side_margin: float, top_margin: float,
                     wall: Literal["neumann", "dirichlet"] = "neumann") -> Problem2D:
    """Open microstrip truncated to a box with artificial walls.

    The plane is the bottom of the box (ground). The side walls at x = ±(footprint + side_margin)
    and the top wall at y = h + t + top_margin are artificial (``Problem2D.walls``): the
    adaptive loop brackets them with flux-free (Neumann) and grounded (Dirichlet) walls.
    Horizontal slabs span the full box width, so layers added later (mask, cover) fit the
    same box.
    """
    if side_margin <= 0 or top_margin <= 0:
        raise ValueError("box margins must be > 0")
    x = g.footprint + side_margin
    y_top = g.stack_top + top_margin
    slabs = _ms_slabs(g, y_top)
    if g.s is None:
        conductors = (Conductor(_ms_trace(g, -g.w / 2), SIGNAL),)
    else:
        conductors = (Conductor(_ms_trace(g, -g.s / 2 - g.w), 1), Conductor(_ms_trace(g, g.s / 2), 2))
    side = Neumann() if wall == "neumann" else Dirichlet(GROUND)
    return Problem2D(
        dielectrics=(*(Dielectric(Rect(-x, y0, x, y1), er, thin_gap=thin) for y0, y1, er, thin in slabs),
                     *_mask_pieces(g, x, half=False)),
        conductors=conductors,
        outer={"bottom": Dirichlet(GROUND), "top": side, "left": side, "right": side},
        length_scale=g.length_scale,
        walls=("left", "right", "top"),
    )


def _ms_trace(g: MicrostripSI, x0: float) -> Rect | Segment | Polygon:
    return trace_shape(g, x0)


def _ms_slabs(g: MicrostripSI, y_top: float) -> list[tuple[float, float, float, bool]]:
    """Horizontal slabs (y0, y1, εr, thin_gap) of the microstrip box: substrate stack, trace layer (fill), cover, air
    up to y_top, merged as `_merge_slabs` merges them.

    ``thin_gap`` marks the thin layers whose narrow gaps the mesher sizes more coarsely, judged on the merged slabs: a
    merged slab holding a cover slab and no substrate slab (the embedded cover with the trace-layer fill it merges
    with), and every merged slab holding a substrate slab when two or more merged slabs hold substrate slabs (a side
    with two or more slabs). So an input slab split at one εr builds and meshes as the unsplit slab, and a cover of
    the substrate's εr merges into one slab (a buried single-slab microstrip) that is not marked. One merged
    substrate slab, no separate cover: nothing marked (plain surface microstrip)."""
    below = [(0.0, g.h, g.er_sub)] if g.slabs_below is None else _stack_down(g.h, g.slabs_below)
    cover = _stack_up(g.h + g.t, g.cover) if g.cover else []
    y_air = cover[-1][1] if cover else g.h + g.t
    pieces = [*((*b, "below") for b in below), (g.h, g.h + g.t, g.er_fill, "fill"), *((*c, "cover") for c in cover),
              (y_air, y_top, g.er_air, "air")]
    pieces = [p for p in pieces if p[1] > p[0]]
    merged = [(*pieces[0][:3], {pieces[0][3]})]  # the merge of `_merge_slabs`, with the kinds of the pieces merged
    for y0, y1, er, kind in pieces[1:]:
        if er == merged[-1][2]:
            merged[-1] = (merged[-1][0], y1, er, merged[-1][3] | {kind})
        else:
            merged.append((y0, y1, er, {kind}))
    layered = sum("below" in kinds for *_, kinds in merged) >= 2
    out = [(y0, y1, er, ("below" in kinds and layered) or ("cover" in kinds and "below" not in kinds))
           for y0, y1, er, kinds in merged]
    if not g.split:
        return out
    # The region built unmerged at the split group's faces; each piece keeps the thin_gap mark of the physically
    # merged slab it lies in (slabs are counted after the physical merge), so only the interface differs.
    named = [*_named_stack(g.h, g.slabs_below or ((g.h, g.er_sub),), "B", down=True), (g.h, g.h + g.t, g.er_fill, "F"),
             *(_named_stack(g.h + g.t, g.cover, "C", down=False) if g.cover else []), (y_air, y_top, g.er_air, "AIR")]
    return [(y0, y1, er, next(thin for a, b, _, thin in out if a <= 0.5 * (y0 + y1) <= b))
            for y0, y1, er, _ in _merge_named(named, g.split)]


@dataclass(frozen=True)
class MaskSI:
    """Conformal mask thicknesses in metres (families.Mask)."""

    on_substrate: float
    on_trace: float
    on_side: float
    between_traces: float
    er: float


def _coating(g: MicrostripSI, x0: float) -> Polygon | None:
    """Mitred perpendicular offset of the trace with its bottom-left corner at (x0, h): each edge
    moved outward along its normal (top by on_trace, sides by on_side), adjacent offset lines joined at their
    intersection, the sides extended down to the substrate surface y = h. None if it adds nothing to the trace."""
    m, h, t = g.mask, g.h, g.t
    if m.on_trace == 0 and (m.on_side == 0 or t == 0):
        return None
    e = 0.0 if (g.w_top is None or t == 0) else (g.w - g.w_top) / 2  # inset of the top corners
    length = (t * t + e * e) ** 0.5
    y_top = h + t + m.on_trace
    if t == 0:  # a strip: the sides are vertical (zero height)
        dx_bottom = dx_top = m.on_side
    else:
        # Right side from (x0 + w, h) to (x0 + w − e, h + t); outward normal (t, e)/length. Its offset line meets
        # y = h at x0 + w + on_side·length/t and y = y_top at that point − e·(y_top − h)/t.
        dx_bottom = m.on_side * length / t
        dx_top = dx_bottom - e * (y_top - h) / t
    xl, xr = x0, x0 + g.w
    if xr + dx_top <= xl - dx_top:  # the side lines meet below y_top (narrow top, on_side 0): a triangle
        y_apex = h + t * (g.w + 2 * dx_bottom) / (2 * e)
        return Polygon(((xl - dx_bottom, h), (xr + dx_bottom, h), (0.5 * (xl + xr), y_apex)))
    return Polygon(((xl - dx_bottom, h), (xr + dx_bottom, h), (xr + dx_top, y_top), (xl - dx_top, y_top)))


def _clip_right(shape: Rect | Polygon) -> Rect | Polygon | None:
    """The part of ``shape`` with x ≥ 0 (Sutherland–Hodgman against the half-plane), None if empty."""
    if isinstance(shape, Rect):
        return None if shape.x1 <= 0 else Rect(max(shape.x0, 0.0), shape.y0, shape.x1, shape.y1)
    pts, out = shape.points, []
    for (ax, ay), (bx, by) in zip(pts, pts[1:] + pts[:1]):
        if ax >= 0:
            out.append((ax, ay))
        if (ax >= 0) != (bx >= 0):
            out.append((0.0, ay + (by - ay) * (0.0 - ax) / (bx - ax)))
    out = list(dict.fromkeys(out))
    if len(out) < 3:
        return None
    area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(out, out[1:] + out[:1]))
    return Polygon(tuple(out)) if area != 0 else None


def _top_corners(g: MicrostripSI, x0: float, coating: Polygon | None) -> tuple[float, float]:
    """x of the left and right outer top corners of the trace at x0 with its coating: the ends of
    the coating's top edge (its apex when the coating is a triangle), or the trace's own top corners without a
    coating."""
    if coating is None:
        e = 0.0 if (g.w_top is None or g.t == 0) else (g.w - g.w_top) / 2
        return x0 + e, x0 + g.w - e
    y_top = max(y for _, y in coating.points)
    xs = [x for x, y in coating.points if y == y_top]
    return min(xs), max(xs)


def _mask_pieces(g: MicrostripSI, x: float, half: bool) -> tuple[Dielectric, ...]:
    """The conformal mask as overlay dielectrics: the coating of each trace, the slab on the substrate surface
    (on_substrate) outward from a vertical face below each coating's outer top corner, and the gap strip
    (between_traces) between the facing coatings' top corners (none where they meet or overlap); the mesher unites
    them. Rectangles: the slab lies outside [l − on_side, r + on_side], so the mask is one conformal coat whose part
    on the substrate meets the coating's outer face and does not lie over the trace; trapezoids: the same rule at the
    coating's outer top corners, this product's own definition. ``half``: clipped to x ≥ 0."""
    if g.mask is None:
        return ()
    m, h = g.mask, g.h
    starts = [-g.w / 2] if g.s is None else [-g.s / 2 - g.w, g.s / 2]
    coatings = [_coating(g, x0) for x0 in starts]
    corners = [_top_corners(g, x0, c) for x0, c in zip(starts, coatings)]
    shapes: list[Rect | Polygon] = [c for c in coatings if c is not None]
    left, right = corners[0][0], corners[-1][1]
    if m.on_substrate > 0:
        shapes += [Rect(-x, h, left, h + m.on_substrate), Rect(right, h, x, h + m.on_substrate)]
    if g.s is not None and m.between_traces > 0 and corners[0][1] < corners[1][0]:
        shapes.append(Rect(corners[0][1], h, corners[1][0], h + m.between_traces))
    if half:
        shapes = [c for c in (_clip_right(sh) for sh in shapes) if c is not None]
    return tuple(Dielectric(sh, m.er, overlay=True, thin_gap=True) for sh in shapes)  # a thin layer (thin_gap)


# --- Symmetry halves -----------------------------------------------------------------------------------------
# A laterally symmetric cross-section (checked by `mirror_symmetric`, never assumed) is solved on x ≥ 0 only.
# Single line: magnetic wall (∂φ/∂n = 0) at x = 0; the full line's C is twice the half-domain C. Pair: one
# trace (net 1) with an electric wall (φ = 0, odd mode) or a magnetic wall (even mode) at x = 0; the half-
# domain capacitance of the trace is C_odd = C11 − C12 or C_even = C11 + C12 directly.

def _half_trace(g: "StriplineSI | MicrostripSI", y: float) -> Rect | Segment | Polygon:
    """Right half [0, w/2] of a centred single trace whose bottom is at height y (a trapezoid's right half for
    w_top < w)."""
    if g.t == 0:
        return Segment(0.0, g.w / 2, y)
    if g.w_top is None or g.w_top == g.w:
        return Rect(0.0, y, g.w / 2, y + g.t)
    return Polygon(((0.0, y), (g.w / 2, y), (g.w_top / 2, y + g.t), (0.0, y + g.t)))


def build_stripline_half_line(g: StriplineSI, side_margin: float,
                              side_wall: Literal["neumann", "dirichlet"] = "neumann") -> Problem2D:
    """Half of a single stripline (x ≥ 0) with a magnetic wall at x = 0; C_full = 2 · C_half."""
    if g.s is not None:
        raise ValueError("a single line has no gap; use build_stripline_half for a pair")
    if side_margin <= 0:
        raise ValueError("side_margin must be > 0")
    x = g.w / 2 + side_margin
    wall = Neumann() if side_wall == "neumann" else Dirichlet(GROUND)
    return Problem2D(
        dielectrics=tuple(Dielectric(Rect(0.0, y0, x, y1), er) for y0, y1, er in _slabs(g)),
        conductors=(Conductor(_half_trace(g, g.h), SIGNAL),),
        outer={"bottom": Dirichlet(GROUND), "top": Dirichlet(GROUND), "left": Neumann(), "right": wall},
        length_scale=g.b,
        walls=("right",),
    )


def build_microstrip_half(g: MicrostripSI, side_margin: float, top_margin: float, mode: Literal["odd", "even"],
                          wall: Literal["neumann", "dirichlet"] = "neumann") -> Problem2D:
    """Half (x ≥ 0) of the open microstrip box of `build_microstrip`, same margins; the symmetry plane x = 0
    is an electric wall (odd mode of a pair) or a magnetic wall (even mode, or a single line); the right
    and top walls stay artificial and bracketed."""
    if side_margin <= 0 or top_margin <= 0:
        raise ValueError("box margins must be > 0")
    if g.s is None and mode != "even":
        raise ValueError("a single line is solved with the magnetic wall (mode 'even')")
    x = g.footprint + side_margin
    y_top = g.stack_top + top_margin
    slabs = _ms_slabs(g, y_top)
    trace = _half_trace(g, g.h) if g.s is None else _ms_trace(g, g.s / 2)
    plane = Dirichlet(GROUND) if mode == "odd" else Neumann()
    side = Neumann() if wall == "neumann" else Dirichlet(GROUND)
    return Problem2D(
        dielectrics=(*(Dielectric(Rect(0.0, y0, x, y1), er, thin_gap=thin) for y0, y1, er, thin in slabs),
                     *_mask_pieces(g, x, half=True)),
        conductors=(Conductor(trace, SIGNAL),),
        outer={"bottom": Dirichlet(GROUND), "top": side, "left": plane, "right": side},
        length_scale=g.length_scale,
        walls=("right", "top"),
    )


def morph_breakpoints(g: "StriplineSI | MicrostripSI", side_margin: float, top_margin: float | None = None,
                      half: bool = True):
    """Breakpoints (m) of the cross-section built by this module, for mesh morphing (`mesh.morph`): x at the
    symmetry plane (half domain), the trace edges and the side walls; y at the bottom plane, the trace bottom and
    top, and the top plane (stripline, y = b) or the box top (microstrip, y = h + t + ``top_margin``). With t = 0
    the trace bottom and top coincide and one y breakpoint is used."""
    from cuzo.mesh.morph import Breakpoints

    if isinstance(g, CoplanarSI):
        return _coplanar_breakpoints(g, side_margin, half)
    if g.s is None:
        edges = [g.w / 2]
    else:
        edges = [g.s / 2, g.s / 2 + g.w]
    xs = edges + [edges[-1] + side_margin]  # x ≥ 0: trace edge(s), side wall
    x = [0.0, *xs] if half else [*(-v for v in reversed(xs)), *xs]
    top = g.b if isinstance(g, StriplineSI) else g.h + g.t + top_margin
    y = [0.0, g.h, g.h + g.t, top] if g.t > 0 else [0.0, g.h, top]
    if not is_trapezoid(g):
        return Breakpoints(tuple(x), tuple(y))
    # Trapezoid: the trace edges' top row, each edge set back by e towards its trace centre.
    e = (g.w - g.w_top) / 2
    inset = [-e] if g.s is None else [e, -e]  # x ≥ 0: a single line's right edge; a pair's inner and outer edge
    xt = [v + d for v, d in zip(edges, inset)] + [xs[-1]]
    x_top = [0.0, *xt] if half else [*(-v for v in reversed(xt)), *xt]
    return Breakpoints(tuple(x), tuple(y), tuple(x_top), (1, 2))


def _coplanar_breakpoints(g: "CoplanarSI", margin: float, half: bool):
    """Breakpoints of a cpw / gcpw box: x at the symmetry plane,
    the trace edge(s), the ground's gap-facing edge, its outer edge (finite w_gnd) and the side wall; y at the bottom
    wall and the substrate bottom (cpw), h, h + t and the box top (side and top margin equal, as `build_coplanar`). A
    trapezoid adds the top row: the trace edges set back by e towards their trace's centre, the ground's gap edge by e
    towards the ground."""
    from cuzo.mesh.morph import Breakpoints

    edges = [g.w / 2] if g.s is None else [g.s / 2, g.s / 2 + g.w]
    grounds = [g.ground_inner] + ([g.ground_inner + g.w_gnd] if g.w_gnd is not None else [])
    xs = edges + grounds + [g.footprint + margin]
    x = [0.0, *xs] if half else [*(-v for v in reversed(xs)), *xs]
    lower = [] if g.plane else [-margin]
    y = [*lower, 0.0, g.h, g.h + g.t, g.stack_top + margin] if g.t > 0 else [*lower, 0.0, g.h, g.stack_top + margin]
    if not is_trapezoid(g):
        return Breakpoints(tuple(x), tuple(y))
    e = (g.w - g.w_top) / 2
    inset = ([-e] if g.s is None else [e, -e]) + [e] + ([0.0] if g.w_gnd is not None else [])
    xt = [v + d for v, d in zip(edges + grounds, inset)] + [xs[-1]]
    x_top = [0.0, *xt] if half else [*(-v for v in reversed(xt)), *xt]
    k = len(lower) + 1  # index of y = h
    return Breakpoints(tuple(x), tuple(y), tuple(x_top), (k, k + 1))


def is_trapezoid(g) -> bool:
    """True for a trace with sloped sides (t > 0, w_top < w)."""
    return g.t > 0 and g.w_top is not None and g.w_top != g.w


def etch_factor(g) -> float:
    """EF = t / ((w − w_top)/2) of a trapezoid."""
    return g.t / ((g.w - g.w_top) / 2)


def with_values(g, /, ef: float | None = None, **values):  # positional g: a cpw / gcpw gap is a field "g"
    """``g`` with the given fields replaced (SI); for a trapezoid the etch factor stays fixed (w_top = w − 2t/EF)
    unless ``ef`` gives a new one. A rectangle is a plain ``replace``."""
    if not is_trapezoid(g):
        if ef is not None:
            raise ValueError("a rectangle has no etch factor")
        return replace(g, **values)
    ef = etch_factor(g) if ef is None else ef
    out = replace(g, **values)
    return replace(out, w_top=out.w - 2 * out.t / ef)


def _mirror(shape: Rect | Segment | Polygon) -> Rect | Segment | Polygon:
    if isinstance(shape, Rect):
        return Rect(-shape.x1, shape.y0, -shape.x0, shape.y1)
    if isinstance(shape, Polygon):
        return Polygon(tuple((-x, y) for x, y in reversed(shape.points)))
    return Segment(-shape.x1, -shape.x0, shape.y)


def mirror_symmetric(p: Problem2D, rel_tol: float = 1e-12) -> bool:
    """True if the full-domain problem maps onto itself under x → −x: every dielectric onto one with the same
    εr, the conductors onto themselves (a single trace onto itself; the two traces of a pair onto each other,
    nets 1 ↔ 2), and the left and right outer conditions alike. Lengths compared to rel_tol × length_scale."""
    tol = rel_tol * p.length_scale

    def key(shape):
        if isinstance(shape, Polygon):  # the vertex cycle, counter-clockwise from its smallest vertex
            pts = [(round(x / tol), round(y / tol)) for x, y in shape.points]
            area = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(pts, pts[1:] + pts[:1]))
            if area < 0:
                pts.reverse()
            k = pts.index(min(pts))
            return ("polygon", tuple(pts[k:] + pts[:k]))
        return tuple(round(v / tol) for v in ((shape.x0, shape.y0, shape.x1, shape.y1) if isinstance(shape, Rect)
                                              else (shape.x0, shape.y, shape.x1)))

    if any(not isinstance(d.shape, (Rect, Polygon)) for d in p.dielectrics) or any(not isinstance(c.shape, (Rect, Segment, Polygon)) for c in p.conductors):
        return False
    # Coplanar grounds: the conductors on the ground net must map onto each other as a set.
    grounds = [c for c in p.conductors if c.net == GROUND]
    if {key(c.shape) for c in grounds} != {key(_mirror(c.shape)) for c in grounds}:
        return False
    # The overlay pieces (the mask) are compared as a set of shapes: their union maps onto itself if the set does.
    diel = {(key(d.shape), d.er, d.overlay, d.thin_gap) for d in p.dielectrics}
    if diel != {(key(_mirror(d.shape)), d.er, d.overlay, d.thin_gap) for d in p.dielectrics}:
        return False
    signals = [c for c in p.conductors if c.net != GROUND]
    if len(signals) == 1:
        c = signals[0]
        ok = key(_mirror(c.shape)) == key(c.shape)
    elif len(signals) == 2:
        a, b = signals
        ok = key(_mirror(a.shape)) == key(b.shape) and {a.net, b.net} == {1, 2}
    else:
        return False
    return ok and type(p.outer.get("left")) is type(p.outer.get("right"))


# --- Coplanar lines --------------------------------------------------------------------------------------------------
# cpw / gcpw: the trace (or pair) on the substrate top with a coplanar ground on each side at the gap g (edge to edge,
# at the bottom). All grounds are one net with the plane: the grounds are conductor holes on GROUND.
# "Wide" grounds (w_gnd None) reach the box side walls at every open box; a finite w_gnd ends inside
# the box. gcpw: the plane is the box bottom (y = 0). cpw: no plane, the substrate [0, h] has air below it down to an
# artificial bottom wall at y = −margin, bracketed like the side and top walls. A trapezoidal trace gives the grounds'
# gap-facing edges the same slope: the bottom edge at the gap g, the top edge set back by (w − w_top)/2.

@dataclass(frozen=True)
class CoplanarSI:
    """Resolved cpw / gcpw in metres (families.ResolvedStripline with g)."""

    w: float
    t: float
    h: float
    er_sub: float
    er_fill: float
    g: float
    plane: bool  # True: gcpw (plane below the substrate); False: cpw
    s: float | None = None
    w_gnd: float | None = None  # None: "wide", to the box side walls
    w_top: float | None = None
    er_air: float = 1.0

    @property
    def length_scale(self) -> float:
        """L_ref, the length the mesher divides all lengths by: substrate plus trace thickness, as microstrip."""
        return self.h + self.t

    @property
    def trace_edge(self) -> float:
        """Outer trace edge from the centre (bottom)."""
        return self.w / 2 if self.s is None else self.s / 2 + self.w

    @property
    def ground_inner(self) -> float:
        """x of the right ground's gap-facing bottom edge."""
        return self.trace_edge + self.g

    @property
    def footprint(self) -> float:
        """Half-width the open box is measured from: the outer ground edge for a finite w_gnd, the gap-facing ground
        edge for wide grounds (which then reach the side wall). The side walls lie ``side_margin`` beyond it."""
        return self.ground_inner + (self.w_gnd or 0.0)

    @property
    def stack_top(self) -> float:
        return self.h + self.t


def _ground_shape(g: CoplanarSI, x_wall: float, right: bool) -> Rect | Segment | Polygon:
    """The right (or mirrored left) coplanar ground: from the gap at x = ground_inner to the side wall (wide) or to
    ground_inner + w_gnd; a strip for t = 0; the gap-facing edge sloped by the trace's inset for a trapezoid."""
    x0 = g.ground_inner
    x1 = x_wall if g.w_gnd is None else x0 + g.w_gnd
    if g.t == 0:
        shape = Segment(x0, x1, g.h)
    elif g.w_top is None or g.w_top == g.w:
        shape = Rect(x0, g.h, x1, g.h + g.t)
    else:
        e = (g.w - g.w_top) / 2
        shape = Polygon(((x0, g.h), (x1, g.h), (x1, g.h + g.t), (x0 + e, g.h + g.t)))
    return shape if right else _mirror(shape)


def _cp_slabs(g: CoplanarSI, y_bottom: float, y_top: float) -> list[tuple[float, float, float]]:
    below = [] if g.plane else [(y_bottom, 0.0, g.er_air)]
    return _merge_slabs([*below, (0.0, g.h, g.er_sub), (g.h, g.h + g.t, g.er_fill), (g.h + g.t, y_top, g.er_air)])


def build_coplanar(g: CoplanarSI, side_margin: float, top_margin: float,
                   wall: Literal["neumann", "dirichlet"] = "neumann") -> Problem2D:
    """Open cpw / gcpw truncated to a box: side walls at x = ±(footprint + side_margin), top
    wall at y = h + t + top_margin, and for cpw a bottom wall at y = −top_margin; every artificial wall is bracketed
    by the adaptive loop (Neumann / grounded)."""
    if side_margin <= 0 or top_margin <= 0:
        raise ValueError("box margins must be > 0")
    x = g.footprint + side_margin
    y_top = g.stack_top + top_margin
    side = Neumann() if wall == "neumann" else Dirichlet(GROUND)
    if g.s is None:
        signals = (Conductor(trace_shape(g, -g.w / 2), SIGNAL),)
    else:
        signals = (Conductor(trace_shape(g, -g.s / 2 - g.w), 1), Conductor(trace_shape(g, g.s / 2), 2))
    grounds = (Conductor(_ground_shape(g, x, right=False), GROUND), Conductor(_ground_shape(g, x, right=True), GROUND))
    return Problem2D(
        dielectrics=tuple(Dielectric(Rect(-x, y0, x, y1), er) for y0, y1, er in _cp_slabs(g, -top_margin, y_top)),
        conductors=(*signals, *grounds),
        outer={"bottom": Dirichlet(GROUND) if g.plane else side, "top": side, "left": side, "right": side},
        length_scale=g.length_scale,
        walls=("left", "right", "top") if g.plane else ("left", "right", "top", "bottom"),
    )


def build_coplanar_half(g: CoplanarSI, side_margin: float, top_margin: float, mode: Literal["odd", "even"],
                        wall: Literal["neumann", "dirichlet"] = "neumann") -> Problem2D:
    """Half (x ≥ 0) of `build_coplanar`, same margins: an electric (odd) or magnetic (even, or a single line) wall at
    x = 0; the right ground; the right, top (and for cpw the bottom) walls stay artificial and bracketed."""
    if side_margin <= 0 or top_margin <= 0:
        raise ValueError("box margins must be > 0")
    if g.s is None and mode != "even":
        raise ValueError("a single line is solved with the magnetic wall (mode 'even')")
    x = g.footprint + side_margin
    y_top = g.stack_top + top_margin
    trace = _half_trace(g, g.h) if g.s is None else trace_shape(g, g.s / 2)
    sym = Dirichlet(GROUND) if mode == "odd" else Neumann()
    side = Neumann() if wall == "neumann" else Dirichlet(GROUND)
    return Problem2D(
        dielectrics=tuple(Dielectric(Rect(0.0, y0, x, y1), er) for y0, y1, er in _cp_slabs(g, -top_margin, y_top)),
        conductors=(Conductor(trace, SIGNAL), Conductor(_ground_shape(g, x, right=True), GROUND)),
        outer={"bottom": Dirichlet(GROUND) if g.plane else side, "top": side, "left": sym, "right": side},
        length_scale=g.length_scale,
        walls=("right", "top") if g.plane else ("right", "top", "bottom"),
    )
