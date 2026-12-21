"""Structure-family detection and geometry resolution.

Supported, single-ended and edge-coupled:
- symmetric stripline (`sym_sl`): one dielectric slab between the trace and each
  reference plane, equal thicknesses and equal εr (above, below and the fill beside the trace);
- offset stripline (`offset_sl`): the same with unequal distances or materials
  (inhomogeneous included);
- surface microstrip (`surface_ms`): the trace on an outer copper layer with
  nothing outside it (air), the dielectric between the trace and its plane. Either
  board side works; the bottom side is the mirror image;
- coated microstrip (`coated_ms`): surface microstrip with a solder mask next to the trace (a mask layer
  with a thickness > 0; all thicknesses null or 0 mean no mask); the conformal mask geometry
  is drawn by the builder, so the fill beside the trace stays air by default (the mask beside the trace is that
  geometry);
- embedded microstrip (`embedded_ms`): an inner trace with a plane on one side only and dielectric up to
  the board surface on the other (the cover); a mask beyond the cover is a planar coating of thickness
  `on_substrate`.
- coplanar waveguide (`cpw`): an outer trace with same-layer grounds at gap `g` and no plane on either side
  (the substrate with air below it); grounded coplanar waveguide (`gcpw`): the same with a plane on the
  substrate side. All grounds are one net. A coplanar line has one substrate slab, no
  mask and no cover; with planes on both sides it is not supported.
- broadside-coupled stripline (`broadside_sl`): two traces of equal width and thickness on two signal layers between two
  planes, one above the other, centred on x = 0, with only dielectric between them; the stack mirror-symmetric about the
  plane midway between the traces (slab by slab, the fills included). ``h`` is the lower trace's distance to its plane,
  ``h_top`` the upper trace's to its plane, ``h_mid`` the distance between the traces.
Several dielectric slabs per side are resolved for every family: the slab lists run from the trace outwards; a
single slab keeps the single-slab fields only (``below``, ``above`` None), so those inputs resolve exactly as a
single-slab line. Every other structure raises UnsupportedStructureError. Lengths are in µm.
"""

import math
from dataclasses import dataclass, replace

from cuzo.errors import InvalidInputError, UnsupportedStructureError
from cuzo.geometry.stackup import Layer, Material
from cuzo.geometry.structure import Structure


@dataclass(frozen=True)
class Mask:
    """Conformal solder mask next to an outer trace (µm): null thicknesses are 0, and
    ``between_traces`` defaults to ``on_substrate``."""

    on_substrate: float
    on_trace: float
    on_side: float
    between_traces: float
    er: float


Slabs = tuple[tuple[float, float], ...]  # (thickness µm, εr), from the trace outwards


@dataclass(frozen=True)
class ResolvedStripline:
    """Resolved geometry of the line (µm)."""

    family: str
    w: float
    t: float
    h: float  # trace bottom to lower plane
    h_top: float | None  # trace top to upper plane; None for microstrip (air above)
    er_below: float
    er_above: float
    er_fill: float  # dielectric beside the trace, on the trace layer
    s: float | None = None  # pair gap (edge to edge, at the bottom); None for a single line
    warnings: tuple[str, ...] = ()
    w_top: float | None = None  # trace top width (µm); = w for a rectangle (set by `resolve`)
    # Several slabs per side (from the trace outwards; None = the one slab of h / h_top), the embedded
    # cover (``above`` of an open family: the dielectric above the trace layer up to the surface), the mask.
    below: Slabs | None = None
    above: Slabs | None = None
    mask: Mask | None = None
    # Coplanar grounds (cpw, gcpw): gap g to the same-layer grounds and their width (None = "wide": to the
    # box side walls); None for every other family.
    g: float | None = None
    w_gnd: float | None = None
    # For the `layers.<id>` tolerance keys: the stackup ids of the dielectric slabs on
    # each side, from the trace outwards (the cover of embedded microstrip above; a single slab included), and whether
    # the last slab above is the planar mask beyond an embedded cover (its id is then the mask layer's).
    ids_below: tuple[str, ...] = ()
    ids_above: tuple[str, ...] = ()
    planar_mask: bool = False
    # Which neighbouring dielectric the trace-layer fill is made of, in the builder's terms
    # ("below" = the substrate / lower side, "above" = the cover / upper side), when the input says so (`fill`
    # above / below, or the prepreg default with one prepreg side); None for a material fill or an undetermined one.
    # Used only to split a merged equal-εr region for an εr tolerance on one of its slabs.
    fill_side: str | None = None
    # For lossy mode: the stackup ids of the line's reference planes, the plane on the trace's
    # dielectric side first (microstrip, gcpw: that plane only; stripline: the lower plane, then the upper one).
    plane_ids: tuple[str, ...] = ()
    substrate_id: str | None = None  # cpw / gcpw: the substrate's stackup id (lossy mode; `ids_below` stays empty there)
    # For lossy mode: what the trace-layer fill is made of, as `_fill_er` / `_outer_fill_er` choose it: () air,
    # ("<signal id>.fill",) a fill material, (layer id,) a neighbouring dielectric, or (below id, above id) when the
    # equal-εr default cannot tell the side; and the coated microstrip's mask layer id.
    fill_ids: tuple[str, ...] = ()
    mask_id: str | None = None
    # Broadside pair: the distance between the traces (µm), the slabs between them from the lower trace up, and whether
    # the trace on `signal_layer` is the lower one (conductor 1 of the matrices); None / () / True for every other family.
    h_mid: float | None = None
    mid: Slabs = ()
    signal_lower: bool = True
    # A pair of two widths: the second trace's bottom and top widths (µm; the trace at larger x of an edge-coupled pair,
    # the trace on `broadside_layer` of a broadside pair); None when both traces have width w. A broadside pair: the
    # second trace's thickness ``t2`` (None: t), the fill beside the upper trace (None: er_fill, the lower one's) and the
    # horizontal distance ``dx`` between the traces' centres.
    w2: float | None = None
    w_top2: float | None = None
    t2: float | None = None
    er_fill_upper: float | None = None
    dx: float = 0.0
    # Three or four traces side by side: the traces after the second, each (gap to its left neighbour, bottom width, top
    # width) in µm, left to right; () for one trace or a pair.
    more: tuple[tuple[float, float, float], ...] = ()
    # For lossy mode, a broadside pair: the stackup ids of the slabs between the traces (from the lower trace up), the
    # layer(s) the upper trace's fill is made of (``fill_ids`` is the lower trace's), and the two trace layers' ids
    # (lower, upper).
    ids_mid: tuple[str, ...] = ()
    fill_ids_upper: tuple[str, ...] = ()
    trace_layer_ids: tuple[str, ...] = ()

    @property
    def layered(self) -> bool:
        """True for a layered cross-section (several slabs on a side, a cover or a mask); synthesis and the
        tolerance band treat it on their layered paths."""
        return self.below is not None or self.above is not None or self.mask is not None


def _reject_unsupported(st: Structure) -> None:
    if st.solve_mode != "analyze":
        raise UnsupportedStructureError("analyze() does not synthesize; call synthesize() for solve.mode 'synthesize'")
    if st.w_gnd is not None and st.g is None:
        raise InvalidInputError("structure.w_gnd", "only allowed with a coplanar gap g")
    if st.more and st.tolerances is not None:
        raise UnsupportedStructureError("a tolerance band of three or four lines is not supported yet")
    if st.w2 is not None and st.w2 != st.w and st.tolerances is not None:
        raise UnsupportedStructureError("a tolerance band of a pair of two widths is not supported yet")


@dataclass(frozen=True)
class _Walk:
    plane: Layer | None  # the reference plane reached, or None
    dielectrics: list[Layer]  # dielectric layers passed, from the trace outwards
    mask: Layer | None  # the mask layer reached at the board surface, if any
    surface: bool  # True: reached the board surface without any copper


def _reference(layers: tuple[Layer, ...], i: int, step: int, choice: str, field: str) -> _Walk:
    """Walk from the signal layer (index i) in direction ``step`` to the reference plane or the board surface."""
    dielectrics: list[Layer] = []
    j = i + step
    while 0 <= j < len(layers):
        layer = layers[j]
        if layer.kind == "dielectric":
            dielectrics.append(layer)
        elif layer.kind == "copper":
            if layer.role == "plane":
                if choice == "none":
                    return _Walk(None, dielectrics, None, False)
                if choice not in ("auto", layer.id):
                    raise InvalidInputError(field, f"the nearest plane in this direction is '{layer.id}', not '{choice}'")
                return _Walk(layer, dielectrics, None, False)
            raise UnsupportedStructureError(f"signal layer '{layer.id}' between the trace and its reference plane is not supported yet")
        else:  # mask: the board surface
            if choice not in ("auto", "none"):
                raise InvalidInputError(field, f"no plane '{choice}' in this direction")
            return _Walk(None, dielectrics, layer, True)
        j += step
    if choice not in ("auto", "none"):
        raise InvalidInputError(field, f"no plane '{choice}' in this direction")
    return _Walk(None, dielectrics, None, True)


def _slabs(dielectrics: list[Layer]) -> Slabs:
    return tuple((d.thickness, d.material.er) for d in dielectrics)


def _mask(layer: Layer | None) -> Mask | None:
    """The conformal mask of a mask layer, or None when every thickness is null or 0 (no mask modelled)."""
    if layer is None:
        return None
    m = {k: (v or 0.0) for k, v in layer.mask.items()}
    if not any(m.values()):
        return None
    between = layer.mask["between_traces"]
    return Mask(m["on_substrate"], m["on_trace"], m["on_side"], m["on_substrate"] if between is None else between,
                layer.material.er)


ER_AIR = 1.0  # relative permittivity of air (taken as vacuum)


def _outer_fill_er(signal: Layer, substrate: Layer, outward: str) -> float:
    """Fill beside an outer trace: air by default; ``outward`` is
    'above' for a top-side trace and 'below' for a bottom-side one."""
    fill = signal.fill
    if isinstance(fill, Material):
        return fill.er
    if fill is None or fill == outward:
        return ER_AIR
    return substrate.material.er


def _fill_side(signal: Layer, below: Layer, above: Layer) -> str | None:
    """The side ("above" / "below") whose dielectric the fill is made of, as `_fill_er` chooses it; None for a material
    fill or the equal-εr default."""
    fill = signal.fill
    if isinstance(fill, Material):
        return None
    if fill in ("above", "below"):
        return fill
    prepreg = [side for side, d in (("above", above), ("below", below)) if d.subtype == "prepreg"]
    return prepreg[0] if len(prepreg) == 1 else None


def _fill_ids(signal: Layer, below: Layer, above: Layer) -> tuple[str, ...]:
    """The layer(s) the fill of an inner trace is made of, as `_fill_er` chooses (for lossy mode)."""
    fill = signal.fill
    if isinstance(fill, Material):
        return (f"{signal.id}.fill",)
    if fill in ("above", "below"):
        return ((above if fill == "above" else below).id,)
    prepreg = [d for d in (above, below) if d.subtype == "prepreg"]
    if len(prepreg) == 1:
        return (prepreg[0].id,)
    return (below.id, above.id)  # equal εr (else `_fill_er` raised): the side is not determined


def _outer_fill_ids(signal: Layer, substrate: Layer, outward: str) -> tuple[str, ...]:
    """As `_outer_fill_er`: a fill material, air (()), or the substrate (for lossy mode)."""
    fill = signal.fill
    if isinstance(fill, Material):
        return (f"{signal.id}.fill",)
    if fill is None or fill == outward:
        return ()
    return (substrate.id,)


def _fill_er(signal: Layer, below: Layer, above: Layer) -> float:
    fill = signal.fill
    if isinstance(fill, Material):
        return fill.er
    if fill == "above":
        return above.material.er
    if fill == "below":
        return below.material.er
    # Default for inner signal layers: the prepreg side.
    prepreg = [d for d in (above, below) if d.subtype == "prepreg"]
    if len(prepreg) == 1:
        return prepreg[0].material.er
    if above.material.er == below.material.er:
        return above.material.er
    raise InvalidInputError(f"stackup layer '{signal.id}'.fill", "cannot choose a default fill; give 'above', 'below' or a material")


# The supported trapezoid domain: a dielectric wedge θ at the trace top split once at its apex keeps both parts at or
# above the 20° minimum angle of every initial mesh only if θ ≥ 40°.
MIN_BASE_ANGLE_DEG = 40.0


def top_width(st: Structure, t: float) -> float:
    """Resolved top width w_top (µm) of the trace: `w_top`, or from `etch` (EF = t / ((w − w_top)/2), so
    w_top = w − 2t/EF), or w for a rectangle. InvalidInputError for a trapezoid of zero thickness, w_top ≤ 0,
    w_top > w, or a base angle below 40° (tan θ = EF)."""
    if st.etch is None and st.w_top is None:
        return st.w
    path = "structure.etch" if st.etch is not None else "structure.w_top"
    w_top = st.w - 2 * t / st.etch["value"] if st.etch is not None else st.w_top
    if w_top == st.w and st.etch is None:
        return st.w
    if t == 0:
        raise InvalidInputError(path, "a zero-thickness trace cannot be trapezoidal (give w_top = w or none)")
    if w_top <= 0:
        raise InvalidInputError(path, f"the resolved top width {w_top:g} µm must be > 0")
    if w_top > st.w:
        raise InvalidInputError(path, f"the top width {w_top:g} µm must not exceed the bottom width w = {st.w:g} µm")
    ef = t / ((st.w - w_top) / 2)
    angle = math.degrees(math.atan(ef))
    if angle < MIN_BASE_ANGLE_DEG - 1e-9:  # 1e-9° for rounding: EF = tan 40° given exactly is accepted
        raise InvalidInputError(path, f"base angle {angle:.4g}° (etch factor {ef:.4g}) is below {MIN_BASE_ANGLE_DEG:g}° "
                                      f"(etch factor tan 40° ≈ 0.839, the smallest supported); give a larger etch factor (w_top "
                                      f"closer to w)")
    return w_top


# Coated trapezoid pairs: an exposed air groove of angle 180° − 2θ between the facing coatings; in the symmetry half
# its apex is a 90° − θ wedge at the wall, so the 20° minimum angle of every initial mesh needs θ ≤ 70°.
MIN_GROOVE_DEG = 40.0


def groove_band(r: ResolvedStripline) -> tuple[float, float] | None:
    """The open interval (s_lo, s_hi) of the pair gap s (µm) in which a coated trapezoid pair leaves an exposed air
    groove below 40° (`check_groove`), or None when no s does (not a coated trapezoid pair, or a base angle ≤ 70°).
    It depends on t, the etch factor and the mask only, not on w or s, so synthesis excludes it from the search
    domain of s."""
    if r.family != "coated_ms" or r.s is None or r.mask is None or r.t == 0 or r.w_top >= r.w:
        return None
    m, e = r.mask, (r.w - r.w_top) / 2
    theta = math.degrees(math.atan(r.t / e))
    if 180.0 - 2.0 * theta >= MIN_GROOVE_DEG - 1e-9:  # 1e-9° for rounding: θ = 70° exactly is accepted
        return None
    dxb = m.on_side * math.hypot(r.t, e) / r.t
    top = r.t + m.on_trace
    s_lo, s_hi = max(0.0, 2 * dxb - 2 * e * top / r.t), 2 * dxb - 2 * e * m.between_traces / r.t
    return (s_lo, s_hi) if s_hi > s_lo else None


def check_groove(r: ResolvedStripline) -> None:
    """InvalidInputError for a coated trapezoid pair whose facing mitred coatings leave an exposed air groove below
    40°. The outer faces of the side coatings are parallel to the trace sides (base angle θ, tan θ = t/e,
    e = (w − w_top)/2) and meet the substrate dx_b = on_side·√(t² + e²)/t beyond the bottom corners; if the feet
    overlap they cross at y_x = (2·dx_b − s)·t/(2e) above the substrate, and the groove is exposed when
    between_traces < y_x < t + on_trace. Refused when 180° − 2θ < 40° (θ > 70°). Lengths µm."""
    if r.family != "coated_ms" or r.s is None or r.mask is None or r.t == 0 or r.w_top >= r.w:
        return
    m, e = r.mask, (r.w - r.w_top) / 2  # one etch factor: the same inset on every trace
    theta = math.degrees(math.atan(r.t / e))
    groove = 180.0 - 2.0 * theta
    if groove >= MIN_GROOVE_DEG - 1e-9:  # 1e-9° for rounding: θ = 70° exactly is accepted
        return
    dxb = m.on_side * math.hypot(r.t, e) / r.t
    top = r.t + m.on_trace
    gaps = [("structure.s", r.s)] if not r.more else [(f"structure.gaps[{i}]", s)
                                                       for i, s in enumerate([r.s, *(g for g, _, _ in r.more)])]
    for path, s in gaps:
        y_x = (2 * dxb - s) * r.t / (2 * e)
        if m.between_traces < y_x < top:
            break
    else:
        return
    s_lo, s_hi = max(0.0, 2 * dxb - 2 * e * top / r.t), 2 * dxb - 2 * e * m.between_traces / r.t
    raise InvalidInputError(
        path, f"the facing mask coatings of this trapezoid pair leave an air groove of {groove:.4g}° "
        f"(base angle {theta:.4g}°) whose apex at {y_x:.4g} µm above the substrate is above between_traces "
        f"({m.between_traces:g} µm) and below the coating top ({top:.4g} µm); grooves below {MIN_GROOVE_DEG:g}° "
        f"(base angle above 70°) are outside the supported domain. Ways out: between_traces above "
        f"{y_x:.4g} µm, or s outside {s_lo:.4g}–{s_hi:.4g} µm")


def resolve(layers: tuple[Layer, ...], st: Structure) -> ResolvedStripline:
    """Detect the family and resolve the geometry: `sym_sl`, `offset_sl`, `surface_ms`, `coated_ms`, `embedded_ms`,
    `cpw`, `gcpw` or `broadside_sl`; w_top resolved (`top_width`); coated trapezoid pairs checked for a groove below 40°
    (`check_groove`)."""
    r = _resolve(layers, st)
    r = replace(r, w_top=top_width(st, r.t))
    if st.w2 is not None and (st.w2 != st.w or st.more):  # the same etch factor; a pair of equal widths stays symmetric
        r = replace(r, w2=st.w2, w_top2=top_width(replace(st, w=st.w2), r.t))
    if st.more:
        r = replace(r, more=tuple((gap, w, top_width(replace(st, w=w), r.t)) for gap, w in st.more))
    check_groove(r)
    return r


def _resolve(layers: tuple[Layer, ...], st: Structure) -> ResolvedStripline:
    _reject_unsupported(st)
    index = {layer.id: k for k, layer in enumerate(layers)}
    if st.signal_layer not in index:
        raise InvalidInputError("structure.signal_layer", f"no layer with id '{st.signal_layer}'")
    i = index[st.signal_layer]
    signal = layers[i]
    if signal.kind != "copper" or signal.role != "signal":
        raise InvalidInputError("structure.signal_layer", "must be a copper layer with role 'signal'")

    # Layers are listed top to bottom: "above" walks towards index 0.
    if st.broadside_layer is not None:
        return _broadside(layers, index, i, st)
    up = _reference(layers, i, -1, st.reference_above, "structure.reference_above")
    down = _reference(layers, i, +1, st.reference_below, "structure.reference_below")
    if st.g is not None:
        return _coplanar(st, signal, up, down)
    if down.plane is not None and up.plane is None and up.surface:
        return _microstrip(st, signal, down, up, "above")
    if up.plane is not None and down.plane is None and down.surface:
        return _microstrip(st, signal, up, down, "below")
    if up.plane is None or down.plane is None:
        raise UnsupportedStructureError("only stripline (planes on both sides) and microstrip (a plane on one side, the "
                                        "board surface on the other) are supported yet")
    below, above = down.dielectrics, up.dielectrics
    er_below, er_above, er_fill = below[0].material.er, above[0].material.er, _fill_er(signal, below[0], above[0])
    # Equal dielectric distances and materials → sym_sl; otherwise offset_sl. With several slabs
    # the stacks must mirror each other slab by slab (from the trace outwards).
    symmetric = _slabs(below) == _slabs(above) and er_below == er_above == er_fill
    layered = len(below) > 1 or len(above) > 1
    r = ResolvedStripline(
        family="sym_sl" if symmetric else "offset_sl",
        w=st.w,
        t=signal.thickness,
        h=sum(d.thickness for d in below),
        h_top=sum(d.thickness for d in above),
        er_below=er_below,
        er_above=er_above,
        er_fill=er_fill,
        s=st.s if st.coupled else None,
        below=_slabs(below) if layered else None,
        above=_slabs(above) if layered else None,
        fill_side=_fill_side(signal, below[0], above[0]),
        ids_below=tuple(d.id for d in below),
        ids_above=tuple(d.id for d in above),
        plane_ids=(down.plane.id, up.plane.id),
        fill_ids=_fill_ids(signal, below[0], above[0]),
    )
    return _check_override(st, r)


def _check_override(st: Structure, r: ResolvedStripline) -> ResolvedStripline:
    if st.family not in ("auto", r.family):
        raise InvalidInputError("structure.family", f"'{st.family}' does not match the stackup (detected '{r.family}')")
    return r


_COPLANAR_V1 = ("this stackup is not supported for a coplanar line (cpw, gcpw): it needs one substrate slab under a "
                "trace on an outer layer, with no mask, no cover and no further slabs; give a stackup of that form")
_CPW_FINITE_GROUND = (
    "cpw (no plane) with a finite ground width w_gnd is not supported: with no ground reaching the domain "
    "boundary the open-boundary error estimate shrinks only logarithmically with the box, so the result cannot be "
    "converged. Use w_gnd null (wide grounds) or add a plane below the substrate (gcpw)")


def _coplanar(st: Structure, signal: Layer, up: _Walk, down: _Walk) -> ResolvedStripline:
    """cpw / gcpw: the trace on an outer copper layer (nothing outside it), one substrate slab on the other side,
    and then a plane (gcpw) or the board surface (cpw). Planes on both sides → UnsupportedStructureError; a mask, a
    cover or several slabs → UnsupportedStructureError; a plane deselected with reference 'none' is refused too,
    because the plane would still be there."""
    if up.plane is not None and down.plane is not None:
        raise UnsupportedStructureError("coplanar lines with planes on both sides are not supported; keep one plane, "
                                         "below the substrate (gcpw), or none (cpw)")
    if not up.dielectrics and up.surface:
        outer, inner, outward = up, down, "above"
    elif not down.dielectrics and down.surface:
        outer, inner, outward = down, up, "below"
    else:
        raise UnsupportedStructureError(_COPLANAR_V1)
    if _mask(outer.mask) is not None or len(inner.dielectrics) != 1:
        raise UnsupportedStructureError(_COPLANAR_V1)
    if inner.plane is None and not inner.surface:
        raise UnsupportedStructureError("a plane lies beyond the substrate of this coplanar line; reference 'none' "
                                        "cannot remove it (a plane makes it gcpw)")
    if inner.mask is not None and _mask(inner.mask) is not None:
        raise UnsupportedStructureError(_COPLANAR_V1)
    substrate = inner.dielectrics[0]
    r = ResolvedStripline(
        family="gcpw" if inner.plane is not None else "cpw",
        w=st.w,
        t=signal.thickness,
        h=substrate.thickness,
        h_top=None,
        er_below=substrate.material.er,
        er_above=ER_AIR,
        er_fill=_outer_fill_er(signal, substrate, outward),
        s=st.s if st.coupled else None,
        g=st.g,
        w_gnd=st.w_gnd,
        substrate_id=substrate.id,
        plane_ids=(inner.plane.id,) if inner.plane is not None else (),
        fill_ids=_outer_fill_ids(signal, substrate, outward),
    )
    r = _check_override(st, r)
    if r.family == "cpw" and r.w_gnd is not None:
        raise UnsupportedStructureError(_CPW_FINITE_GROUND)
    return r


def _microstrip(st: Structure, signal: Layer, inner: _Walk, outer: _Walk, outward: str) -> ResolvedStripline:
    """Microstrip families: the dielectric ``inner`` between the trace and its plane; on the other side ``outer``
    reaches the board surface: nothing (surface_ms), a mask right next to the trace (coated_ms), or dielectric
    (embedded_ms; a mask beyond it is a planar coating of thickness on_substrate)."""
    if not inner.dielectrics:
        raise InvalidInputError("structure.signal_layer", "the trace needs a dielectric between it and its plane")
    below = _slabs(inner.dielectrics)
    substrate = inner.dielectrics[0]
    mask, cover = None, None
    ids_above, planar = tuple(d.id for d in outer.dielectrics), False
    if outer.dielectrics:
        cover = _slabs(outer.dielectrics)
        coating = _mask(outer.mask)
        if coating is not None and coating.on_substrate > 0:
            cover = (*cover, (coating.on_substrate, coating.er))
            ids_above, planar = (*ids_above, outer.mask.id), True
        family, er_above = "embedded_ms", outer.dielectrics[0].material.er
        er_fill = _fill_er(signal, substrate, outer.dielectrics[0]) if outward == "above" else \
            _fill_er(signal, outer.dielectrics[0], substrate)
        fs = _fill_side(signal, substrate, outer.dielectrics[0]) if outward == "above" else \
            _fill_side(signal, outer.dielectrics[0], substrate)
        fill_side = fs if outward == "above" or fs is None else {"above": "below", "below": "above"}[fs]  # builder terms
        fill_ids = _fill_ids(signal, substrate, outer.dielectrics[0]) if outward == "above" else             _fill_ids(signal, outer.dielectrics[0], substrate)
        mask_id = None
    else:
        mask = _mask(outer.mask)
        family, er_above = ("coated_ms" if mask is not None else "surface_ms"), ER_AIR
        er_fill = _outer_fill_er(signal, substrate, outward)
        fill_side = None
        fill_ids = _outer_fill_ids(signal, substrate, outward)
        mask_id = outer.mask.id if mask is not None else None
    r = ResolvedStripline(
        family=family,
        w=st.w,
        t=signal.thickness,
        h=sum(d for d, _ in below),
        h_top=None,
        er_below=substrate.material.er,
        er_above=er_above,
        er_fill=er_fill,
        s=st.s if st.coupled else None,
        below=below if len(below) > 1 else None,
        above=cover,
        mask=mask,
        fill_side=fill_side,
        ids_below=tuple(d.id for d in inner.dielectrics),
        ids_above=ids_above,
        planar_mask=planar,
        plane_ids=(inner.plane.id,),
        fill_ids=fill_ids,
        mask_id=mask_id,
    )
    return _check_override(st, r)


def _broadside(layers: tuple[Layer, ...], index: dict[str, int], i: int, st: Structure) -> ResolvedStripline:
    """A broadside pair: the traces on `signal_layer` and `broadside_layer`, dielectric only between them, a plane
    beyond each; rectangles (strips for zero thickness). Each trace its own width and thickness, any stack, a horizontal
    offset between the traces' centres. The tolerance band is refused (UnsupportedStructureError)."""
    if st.tolerances is not None:
        raise UnsupportedStructureError("a tolerance band of a broadside pair is not supported yet")
    if st.w_top is not None or st.etch is not None:
        raise UnsupportedStructureError("a trapezoidal broadside pair is not supported yet; give rectangles (no w_top or etch)")
    if st.broadside_layer not in index:
        raise InvalidInputError("structure.broadside_layer", f"no layer with id '{st.broadside_layer}'")
    j = index[st.broadside_layer]
    second = layers[j]
    if second.kind != "copper" or second.role != "signal":
        raise InvalidInputError("structure.broadside_layer", "must be a copper layer with role 'signal'")
    hi, lo = min(i, j), max(i, j)  # layers run top to bottom: the upper trace has the smaller index
    between = layers[hi + 1:lo]
    if any(layer.kind != "dielectric" for layer in between):
        raise UnsupportedStructureError("a broadside pair needs only dielectric between its two traces")
    upper, lower = layers[hi], layers[lo]
    up = _reference(layers, hi, -1, st.reference_above, "structure.reference_above")
    down = _reference(layers, lo, +1, st.reference_below, "structure.reference_below")
    if up.plane is None or down.plane is None:
        raise UnsupportedStructureError("a broadside pair needs a plane above its upper trace and below its lower trace")
    below, above = down.dielectrics, up.dielectrics
    mid = list(reversed(between))  # from the lower trace up
    fill_lo, fill_hi = _fill_er(lower, below[0], mid[0]), _fill_er(upper, mid[-1], above[0])
    layered = len(below) > 1 or len(above) > 1
    t2 = layers[j].thickness
    r = ResolvedStripline(
        family="broadside_sl",
        w=st.w,
        t=layers[i].thickness,
        h=sum(d.thickness for d in below),
        h_top=sum(d.thickness for d in above),
        er_below=below[0].material.er,
        er_above=above[0].material.er,
        er_fill=fill_lo,
        below=_slabs(below) if layered else None,
        above=_slabs(above) if layered else None,
        ids_below=tuple(d.id for d in below),
        ids_above=tuple(d.id for d in above),
        plane_ids=(down.plane.id, up.plane.id),
        h_mid=sum(d.thickness for d in mid),
        mid=_slabs(mid),
        signal_lower=i == lo,
        t2=None if t2 == layers[i].thickness else t2,
        er_fill_upper=None if fill_hi == fill_lo else fill_hi,
        dx=st.broadside_offset,
        fill_ids=_fill_ids(lower, below[0], mid[0]),
        ids_mid=tuple(d.id for d in mid),
        fill_ids_upper=_fill_ids(upper, mid[-1], above[0]),
        trace_layer_ids=(lower.id, upper.id),
    )
    return _check_override(st, r)
