"""Synthesis variables other than w and s: h, h_top, t, g and er. For each: what it moves (a sweep's too, `synth.sweep`),
which way Z moves with it, and its default range.

What moves (the names are those of the tolerance keys):
- h: the one dielectric slab between the trace and the lower plane (microstrip, gcpw: the substrate), h_top: the one
  slab between the trace and the upper plane (stripline). Each moves alone, so a symmetric stripline becomes offset;
- t: the thickness of the signal layer (cpw, gcpw: of the coplanar grounds too), at fixed h and h_top; a trapezoid keeps
  its etch factor;
- g: the coplanar gap (cpw, gcpw);
- er: the εr of the slab under the trace (microstrip, cpw, gcpw) and of the slabs under it that have the same εr, or of
  every dielectric of a homogeneous stripline, those between the traces of a broadside pair included; a fill material of
  that same εr moves with it, on both trace layers of a broadside pair.

Which way Z moves (`rising`), for the exact problem. Z = 1/(c0·√(C·C0)) falls when C and C0 both rise, or one of them
rises and the other stays. Two principles ([PS] G. Pólya, G. Szegő, *Isoperimetric Inequalities in Mathematical Physics*,
Princeton Univ. Press, 1951, ch. II, §§ 2.4, 2.6): C is the least energy ∫ε|∇φ|² over the potentials with the
conductors' values (Dirichlet), and 1/C the least ∫|D|²/ε over the divergence-free flux fields with unit charge on the
trace (Thomson). They hold for a single line and for the odd half of a pair (its symmetry plane grounded), which
carries Zodd and Zdiff = 2·Zodd.
- er rises: ε rises pointwise, so C rises and C0 stays: Z falls.
- h rises with a plane below (h_top: above): the plane moves away from a cross-section that stays. A potential of the
  old domain, extended by zero into the added strip, is admissible at the same energy, so C and C0 fall: Z rises.
- h rises on a cpw, which has no plane: dielectric replaces the air below, so C rises and C0 stays: Z falls.
- g rises with wide grounds: the grounds shrink. The old potential, zero in the space they leave, is admissible at the
  same energy, so C and C0 fall: Z rises. A ground of finite width moves instead of shrinking: no direction follows.
- t rises on microstrip, cpw and gcpw: the trace (and the grounds) grow upwards and contain the old ones, also as a
  trapezoid of fixed etch factor, whose sides keep their lines; the mask coating grows with them. Under air ε falls
  nowhere, so C and C0 rise: Z falls. Under a cover the trace layer takes the cover's place beside the trace: the
  same follows when εr does not rise from the trace layer outwards, else no direction follows.
- t rises on a stripline: the upper plane moves too, so the trace growing and the plane leaving oppose each other.
  Rectangular trace: open the cross-section along a curve Γ from the trace to infinity that no flux crosses, and shift
  the part above Γ up by δ, with D = 0 in the opened strip. This flux field is admissible for the thicker trace and has
  the old energy or less, so C and C0 rise: Z falls. It needs (1) Γ: the mid-line, when the cross-section is its own
  mirror image about it (single or pair); or, for a single line, the flux line that parts the flux to the two planes;
  (2) in the second case ε not lower after the shift: εr not rising from the trace layer outwards on either side; and
  Γ not turning back in x: E_x ≥ 0 for x > 0, because for every λ ≥ 0 the difference φ(2λ − x, y) − φ(x, y) on x > λ is
  ≥ 0 on the boundary of its domain, so everywhere (maximum principle; ε depends on y only). A trapezoid, an offset
  pair and every other stripline: no direction follows.
Where no direction follows, `rising` is None and the search covers the range both ways (`synth.root`).
"""

import math
from dataclasses import dataclass

from cuzo.errors import InvalidInputError
from cuzo.geometry.families import MIN_GROOVE_DEG

VARIABLES = ("h", "h_top", "t", "g", "er")
# Default ranges: chosen limits, not material or process data; `structure.solve.range` replaces them. The lengths take the
# ratios of the w and s ranges: w/h in [0.05, 20] read as h in [w/20, 20·w].
RANGE_LO, RANGE_HI = 0.05, 20.0
T_LO, T_HI = 0.02, 2.0  # t, × the smallest of w and the distances to the planes
ER_LO, ER_HI = 1.0, 20.0  # er: air to a high-εr ceramic
_PLACEHOLDER_T = 1e-3  # × the limit of t (or w): a thickness at which the request is resolved, never analysed


@dataclass(frozen=True)
class Moved:
    """What one variable moves in the caller's input."""

    name: str
    layers: tuple[str, ...] = ()  # stackup ids whose thickness (h, h_top, t) or εr (er) is the variable; () for w, s, g
    fills: tuple[str, ...] = ()  # er: the trace layers whose own fill material moves too


@dataclass(frozen=True)
class Varied:
    """What one variable moves in the caller's input, its direction and its default range (µm; εr)."""

    name: str
    layers: tuple[str, ...]  # as `Moved`
    fills: tuple[str, ...]  # as `Moved`
    rising: bool | None  # Z rises with the variable (True), falls (False), or not derived (None)
    lo: float
    hi: float
    limit: float | None = None  # t: the geometry boundary; valid values lie below it


def inputs_at(stackup: dict, structure: dict, v: Moved | Varied, x: float) -> tuple[dict, dict]:
    """The caller's (stackup, structure) with the variable at ``x``; nothing of the caller's is changed."""
    if not v.layers:
        return stackup, {**structure, v.name: x}
    layers = []
    for layer in stackup["layers"]:
        if layer["id"] in v.layers:
            layer = ({**layer, "material": {**layer["material"], "er": x}} if v.name == "er"
                     else {**layer, "thickness": x})
        if layer["id"] in v.fills:
            layer = {**layer, "fill": {**layer["fill"], "er": x}}
        layers.append(layer)
    return {**stackup, "layers": layers}, structure


def placeholder_t(w: float, etch: dict | None) -> float:
    """A valid thickness (µm) for resolving a request that varies t: the given one is ignored, and can be one at which
    this w and etch factor leave no top width."""
    return _PLACEHOLDER_T * (w if etch is None else w * etch["value"] / 2)


def _not_rising(er: list[float]) -> bool:
    return all(b <= a for a, b in zip(er, er[1:]))


def _rising(r, vary: str) -> bool | None:
    """Whether Z rises (True) or falls (False) with the variable on the resolved cross-section ``r``, or None where no
    direction is derived (module docstring)."""
    if vary == "er":
        return False
    if vary == "h":
        return r.family != "cpw"
    if vary == "h_top":
        return True
    if vary == "g":
        return True if r.w_gnd is None else None
    above = [r.er_fill, *(e for _, e in r.above)] if r.above is not None else [r.er_fill, r.er_above]
    if r.h_top is None:  # t of microstrip, cpw, gcpw
        return False if r.family != "embedded_ms" or _not_rising(above) else None
    below = [r.er_fill, *(e for _, e in r.below)] if r.below is not None else [r.er_fill, r.er_below]
    if r.w_top != r.w:
        return None
    if r.family == "sym_sl" or (r.s is None and _not_rising(above) and _not_rising(below)):
        return False
    return None


def _t_limit(r, etch: dict | None) -> float | None:
    """The thickness (µm) that t must stay below at the fixed etch factor EF, or None: w·EF/2, where the top width
    vanishes; for a coated pair whose facing coatings meet in an air groove below 40° (`families.check_groove`: the
    groove's apex lies (2·dx_b − s)·EF/2 above the substrate at every t), also the t at which the coating top reaches
    that apex."""
    if etch is None:
        return None
    ef = etch["value"]
    limit = r.w * ef / 2
    if r.mask is not None and r.s is not None:
        dxb = r.mask.on_side * math.sqrt(1 + 1 / ef**2)
        apex = (2 * dxb - r.s) * ef / 2
        if 180.0 - 2 * math.degrees(math.atan(ef)) < MIN_GROOVE_DEG - 1e-9 and apex > r.mask.between_traces:
            limit = min(limit, apex - r.mask.on_trace)
    return limit


def moved(r, signal, vary: str, path: str = "structure.solve.vary") -> Moved:
    """What ``vary`` moves on the resolved cross-section ``r`` (µm, `families.ResolvedStripline`), whose signal layer is
    ``signal`` (`stackup.Layer`). InvalidInputError (``path``) where it has no meaning there or names more than one layer."""

    def refuse(why: str) -> InvalidInputError:
        return InvalidInputError(path, why)

    microstrip, coplanar = r.h_top is None, r.g is not None
    below = (r.substrate_id,) if coplanar else r.ids_below
    if vary in ("h", "h_top"):
        ids = below if vary == "h" else r.ids_above
        if vary == "h_top" and microstrip:
            raise refuse(f"h_top applies to a stripline; {r.family} has no upper plane")
        if len(ids) != 1:
            raise refuse(f"{vary} names one dielectric slab, and this trace has {len(ids)} on that side "
                         f"({', '.join(ids)})")
        return Moved(vary, tuple(ids))
    if vary == "t":
        return Moved(vary, (signal.id,))
    if vary != "er":
        return Moved(vary)
    own = {f"{i}.fill": i for i in (r.trace_layer_ids or (signal.id,))}
    fills = tuple(own[k] for k in (*r.fill_ids, *r.fill_ids_upper) if k in own)  # a material of its own beside a trace
    if microstrip:
        if len(r.fill_ids) == 2:  # equal neighbours and no side named: the fill would have to follow one of them
            raise refuse("er moves the substrate, and the trace-layer fill can belong to the substrate or to the cover "
                         "(equal εr): give the signal layer's `fill` ('above' or 'below')")
        same = (below[0],) if r.below is None else tuple(i for i, (_, e) in zip(below, r.below) if e == r.er_below)
        return Moved(vary, same, fills if r.er_fill == r.er_below else ())
    values = {r.er_below, r.er_above, r.er_fill, *(e for _, e in (*(r.below or ()), *r.mid, *(r.above or ())))}
    if r.er_fill_upper is not None:
        values.add(r.er_fill_upper)
    if len(values) != 1:
        raise refuse("er needs a stripline of one εr; this one has " + ", ".join(f"{e:g}" for e in sorted(values)))
    return Moved(vary, (*r.ids_below, *r.ids_mid, *r.ids_above), fills)


def varied(r, signal, vary: str, etch: dict | None) -> Varied:
    """The synthesis variable ``vary`` on the resolved cross-section ``r``: what it moves (`moved`, with its refusals),
    which way Z moves and the default range."""
    m, limit = moved(r, signal, vary), None
    if vary in ("h", "h_top"):
        lo, hi = RANGE_LO * r.w, RANGE_HI * (r.w if r.g is None else r.w + 2 * r.g)
    elif vary == "t":
        near = min(r.w, r.h) if r.h_top is None else min(r.w, r.h, r.h_top)
        lo, hi, limit = T_LO * near, T_HI * near, _t_limit(r, etch)
        if limit is not None and limit <= 0:
            raise InvalidInputError("structure.s", "at this etch factor and gap the facing mask coatings leave an air "
                                    "groove below 40° at every trace thickness")
    elif vary == "g":
        lo, hi = RANGE_LO * min(r.w, r.h), RANGE_HI * max(r.w, r.h)
    else:
        lo, hi = ER_LO, ER_HI
    return Varied(vary, m.layers, m.fills, _rising(r, vary), lo, hi, limit)
