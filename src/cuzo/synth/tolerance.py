"""Tolerance band: input tolerances → sensitivities and the min/max of Z0 (single line) or Zdiff (pair).

On the refined mesh of the nominal analysis (the line half, or the odd half of a pair: Zdiff = 2·Zodd):
1. sensitivities S_p = ∂Z/∂p by the discrete shape derivative (`synth.sensitivity`);
2. band by the extreme corners: corner_max puts each parameter at p + Δp⁺ where S_p ≥ 0 and at p − Δp⁻ where
   S_p < 0, corner_min the opposite; Z at both corners on the nominal mesh morphed to the corner geometry (one
   bracketed level, no refinement); band = [Z(corner_min), Z(corner_max)]. Z is close to multiplicatively
   separable, Z ≈ Z_vac(geometry)/√εeff, so a mixed term such as Δεr·Δw has the same sign at both extreme corners
   and shifts the band; a band summed from linear contributions misses that shift, the corners include it;
3. validity of the extreme-corner band: the signs of S at both corners (on the morphed corner meshes) must equal
   the nominal signs for every parameter whose contribution is ≥ 10 % of the band half-width
   H = Σ_p max(|S_p|·Δp⁺, |S_p|·Δp⁻); otherwise a warning and the full 2ⁿ corner evaluation (n ≤ 7),
   band = [min, max] over the corners. A corner whose move exceeds the ±20 % morph range, or whose moved mesh fails
   the 20° minimum-angle check, is analysed afresh, with a warning; a fresh corner whose adaptive run did not
   converge adds a warning naming the corner and its run's warnings, and `fresh_corners_converged` is false (its Z
   enters the band unchanged);
4. per-parameter contributions [min(S·Δp⁺, −S·Δp⁻), max(S·Δp⁺, −S·Δp⁻)], labelled as linear approximations;
   `est_error` = the nominal's estimate of the band quantity and the labelled envelope
   [min − est·Z, max + est·Z].

Coated, embedded and layered cross-sections: the meshes move by the line map (`synth.mover`), and the keys add the
mask (`mask_on_substrate`, `mask_on_trace`, `mask_on_side`, `mask_between_traces`, `er_mask`), the cover (`cover`,
`er_cover`) and the slabs (`layers.<id>.thickness` / `.er`); each key resolves to a target (`_layered_target`) with
the applicability rules of `plan`. An εr parameter moves the dielectric region(s) of its slab, with the trace-layer
fill when the fill is of the same εr (the core-6 rule). A slab that shares one region with air, or with the fill
when the input does not say which side the fill is made of, is refused; a slab that shares one region with another
slab of the same εr is analysed on that region built unmerged at the moved slab's faces (`split_groups`).

Parameters (resolved-geometry names): w, t (t > 0 only), h, h_top (stripline), s (pairs), g and w_gnd (cpw / gcpw);
`etch`, the etch factor EF of a trapezoid (w_top = w − 2t/EF follows w, t and EF); εr:
`er` for surface microstrip (the substrate) and for a homogeneous stripline (every dielectric), `er_below` /
`er_above` for an inhomogeneous stripline. A dielectric beside the trace (the fill) moves with the layer
it is made of: with `er` when it is that material, with `er_below` / `er_above` when its εr equals that side's.
t is perturbed at fixed h and h_top (b changes with t). Stripline side walls stay at the analysis's margin
(1.5·b of the perturbed geometry); the open-box margin of microstrip stays the nominal one.
"""

import itertools
import logging
import math
import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import c as C_LIGHT

from cuzo.adapt.loop import AdaptSettings, evaluate_fixed
from cuzo.adapt.truncation import WallBracket
from cuzo.api import Solved, fresh_half, half_problem
from cuzo.errors import InvalidInputError, UnsupportedStructureError
from cuzo.geometry.builder import CoplanarSI, MicrostripSI, StriplineSI, etch_factor, morph_breakpoints, with_values
from cuzo.geometry.families import MIN_BASE_ANGLE_DEG, check_groove
from cuzo.geometry.structure import MAX_TOLERANCE_PARAMETERS
from cuzo.mesh.morph import MAX_MOVE, morph, move
from cuzo.synth.mover import Mover, uses_line_map
from cuzo.synth.sensitivity import REL_STEP, dlnz_der, dlnz_dp

logger = logging.getLogger(__name__)

_UM = 1e-6  # m per µm
LENGTHS = ("w", "t", "h", "h_top", "s", "g", "w_gnd")  # g, w_gnd: cpw / gcpw
SHAPE = LENGTHS + ("etch",)  # parameters that move the geometry (the rest are εr)
MASK_KEYS = {"mask_on_substrate": "on_substrate", "mask_on_trace": "on_trace", "mask_on_side": "on_side",
             "mask_between_traces": "between_traces"}  # tolerance key → field of the conformal mask
LAYERED_ONLY = (*MASK_KEYS, "er_mask", "cover", "er_cover")  # with `layers.<id>.*`: coated, embedded, layered only
BETWEEN_NOTE = ("mask_on_substrate moves the mask on the substrate only: the mask between the traces (between_traces) "
                "keeps its value, also where the input left it null (it then took on_substrate's value); give "
                "mask_between_traces for its own tolerance")
STRONG_FRACTION = 0.1  # the corner sign check covers each parameter whose contribution is ≥ 10 % of H
MAX_FULL_CORNERS = MAX_TOLERANCE_PARAMETERS  # the 2ⁿ fallback covers n ≤ 7; larger sets are refused at validation


def resolve_tolerances(tolerances: dict[str, tuple[float, float]], r) -> dict[str, tuple[float, float]]:
    """Check that each tolerance applies to the resolved geometry ``r`` (families.ResolvedStripline) and that every
    one of the 2ⁿ corners is a valid input; InvalidInputError with the field path,
    the corner and the limit otherwise. Called at request validation, before any evaluation (`analyze()`,
    `synthesize()`). Returns the same (minus, plus) pairs."""
    for k in ("w2", "t2", "h_mid"):
        if k in tolerances:
            raise InvalidInputError(f"structure.tolerances.{k}", "applies to a pair of two different traces only" if k == "w2" else
                                    "applies to a broadside pair only")
    if r.layered:
        plan(r, tolerances)  # applicability of every key (raises), then the corners below
        check_corners(tolerances, r)
        return dict(tolerances)
    microstrip = r.h_top is None  # surface microstrip, or cpw / gcpw (one substrate slab, air above)
    coplanar = r.g is not None
    homogeneous = microstrip or r.er_below == r.er_above == r.er_fill
    for k, (minus, plus) in tolerances.items():
        path = f"structure.tolerances.{k}"
        if k in LAYERED_ONLY or k.startswith("layers."):
            raise InvalidInputError(path, "applies to a coated, embedded or layered cross-section only (a mask, a cover "
                                    "or several dielectric slabs per side)")
        if k in ("g", "w_gnd") and not coplanar:
            raise InvalidInputError(path, f"{k} applies to cpw / gcpw only")
        if k == "w_gnd" and r.w_gnd is None:
            raise InvalidInputError(path, "w_gnd null (wide grounds, to the box walls) has no width tolerance")
        if k == "s" and r.s is None:
            raise InvalidInputError(path, "s applies to a pair only")
        if k == "h_top" and microstrip:
            raise InvalidInputError(path, f"{'cpw / gcpw' if coplanar else 'surface microstrip'} has no h_top")
        if k == "t" and r.t == 0:
            raise InvalidInputError(path, "a zero-thickness trace has no thickness tolerance")
        if k == "etch" and r.w_top == r.w:
            raise InvalidInputError(path, "etch applies to a trapezoidal trace only (give w_top or structure.etch)")
        if k == "er" and not homogeneous:
            raise InvalidInputError(path, "the cross-section is inhomogeneous: give er_below / er_above")
        if k in ("er_below", "er_above") and homogeneous:
            raise InvalidInputError(path, "give er for " + ((f"the substrate of {r.family}" if coplanar else
                                                             "the substrate of surface microstrip") if microstrip
                                                            else "a homogeneous stripline"))
    check_corners(tolerances, r)
    return dict(tolerances)


def corner_values(r, tolerances: dict[str, tuple[float, float]], signs: tuple[int, ...]) -> dict[str, float]:
    """The parameter values at one tolerance corner (sign +1: nominal + plus, −1: nominal − minus)."""
    return {k: nominal_value(r, k) + (plus if sg > 0 else -minus)
            for (k, (minus, plus)), sg in zip(tolerances.items(), signs)}


def _violation(r, values: dict[str, float]) -> tuple[str, str] | None:
    """The first input rule a corner breaks, as (parameter, "value and limit"), or None. The rules are those of
    request validation and `resolve` for the parameters a tolerance can move: lengths > 0,
    εr ≥ 1; for a trapezoid (EF fixed unless `etch` moves it) w_top = w − 2t/EF > 0 and the base angle atan EF ≥ 40°
    (`families.top_width`)."""
    for k, v in values.items():
        if (k in LENGTHS or _thickness_key(k)) and v <= 0:
            return k, f"{k} would be {v:g} µm; a length must be > 0"
        if (k.startswith("er") or k.endswith(".er")) and v < 1.0:
            return k, f"{k} would be {v:g}; εr must be ≥ 1"
    if r.layered and r.family == "coated_ms" and r.s is not None and r.w_top != r.w and r.t > 0:
        groove = _groove_violation(r, values)
        if groove is not None:
            return groove
    if r.w_top != r.w and r.t > 0:
        w, t = values.get("w", r.w), values.get("t", r.t)
        ef = values.get("etch", nominal_value(r, "etch"))
        if ef <= 0:
            return "etch", f"the etch factor would be {ef:g}; it must be > 0"
        angle = math.degrees(math.atan(ef))
        if angle < MIN_BASE_ANGLE_DEG - 1e-9:  # as `families.top_width`
            return "etch", (f"the base angle would be {angle:.4g}° (etch factor {ef:.4g}), below {MIN_BASE_ANGLE_DEG:g}° "
                            "(the smallest supported base angle)")
        w_top = w - 2 * t / ef
        if w_top <= 0:
            moved = [p for p in ("w", "t", "etch") if p in values]
            return moved[0] if moved else "etch", f"the top width w − 2t/EF would be {w_top:g} µm; it must be > 0"
    return None


def check_corners(tolerances: dict[str, tuple[float, float]], r) -> None:
    """All 2ⁿ corners against the input rules, geometry only (no mesh, no solve; n ≤ 7, so at most 128 corners).
    The first violating corner raises InvalidInputError naming the parameter, the corner and the limit."""
    for signs in itertools.product((-1, 1), repeat=len(tolerances)):
        values = corner_values(r, tolerances, signs)
        bad = _violation(r, values)
        if bad is not None:
            k, why = bad
            corner = ", ".join(f"{p} {'+' if sg > 0 else '−'}{(t[1] if sg > 0 else t[0]):g}"
                               for (p, t), sg in zip(tolerances.items(), signs))
            raise InvalidInputError(f"structure.tolerances.{k}", f"at the tolerance corner ({corner}) {why}")


def nominal_value(r, k: str) -> float:
    """Nominal value of parameter k in µm (lengths), the etch factor, or εr."""
    if r.layered and k not in ("w", "t", "s", "etch"):
        return _target_value(r, _layered_target(r, k))
    if k in LENGTHS:
        return getattr(r, k)
    if k == "etch":
        return r.t / ((r.w - r.w_top) / 2)
    return r.er_above if k == "er_above" else r.er_below  # "er": the substrate, or the common εr


# --- Coated, embedded and layered cross-sections -------------------------------------------------------------------
# A target names what a key moves: ("geom", name) w, t, s, etch; ("slab", side, i, "d" | "er") the i-th slab from
# the trace outwards ("above" is the cover of embedded microstrip, its planar mask included); ("mask", field) a
# conformal-mask thickness; ("mask_er",) the mask's εr; ("all_er",) every dielectric of a homogeneous stripline.


def _thickness_key(k: str) -> bool:
    return k in MASK_KEYS or k == "cover" or k.endswith(".thickness")


def _is_shape(k: str) -> bool:
    """True for a key that moves the geometry (a length or the etch factor); False for an εr."""
    return k in SHAPE or _thickness_key(k)


def _stacks(r) -> tuple[list, list]:
    """(below, above): (thickness µm, εr, id) of each slab from the trace outwards; above = the cover of a microstrip
    family (with the planar mask beyond an embedded cover), the slabs above a stripline."""
    below = list(r.below) if r.below is not None else [(r.h, r.er_below)]
    if r.h_top is None:
        above = list(r.above or ())
    else:
        above = list(r.above) if r.above is not None else [(r.h_top, r.er_above)]
    ib = tuple(r.ids_below) + (None,) * (len(below) - len(r.ids_below))
    ia = tuple(r.ids_above) + (None,) * (len(above) - len(r.ids_above))
    return [(d, e, i) for (d, e), i in zip(below, ib)], [(d, e, i) for (d, e), i in zip(above, ia)]


def _layer_names(slabs, skip_last: bool = False) -> str:
    ids = [i for _, _, i in (slabs[:-1] if skip_last else slabs) if i is not None]
    return ", ".join(f"layers.{i}.thickness" for i in ids) or "layers.<id>.thickness"


def _layered_target(r, k: str) -> tuple:
    """What key k moves on the coated / embedded / layered cross-section ``r``; InvalidInputError when it does not
    apply."""
    path = f"structure.tolerances.{k}"
    below, above = _stacks(r)
    microstrip = r.h_top is None
    if k == "s":
        if r.s is None:
            raise InvalidInputError(path, "s applies to a pair only")
        return ("geom", k)
    if k == "t":
        if r.t == 0:
            raise InvalidInputError(path, "a zero-thickness trace has no thickness tolerance")
        return ("geom", k)
    if k == "etch":
        if r.w_top == r.w:
            raise InvalidInputError(path, "etch applies to a trapezoidal trace only (give w_top or structure.etch)")
        return ("geom", k)
    if k == "w":
        return ("geom", k)
    if k == "h":
        if len(below) > 1:
            raise InvalidInputError(path, "the trace has several dielectric slabs below it, so which slab a tolerance on "
                                    f"their total thickness moves is not defined: give {_layer_names(below)}")
        return ("slab", "below", 0, "d")
    if k == "h_top":
        if microstrip:
            raise InvalidInputError(path, "microstrip has no h_top" + (" (the cover's key is cover)"
                                                                        if r.family == "embedded_ms" else ""))
        if len(above) > 1:
            raise InvalidInputError(path, "the trace has several dielectric slabs above it, so which slab a tolerance on "
                                    f"their total thickness moves is not defined: give {_layer_names(above)}")
        return ("slab", "above", 0, "d")
    if k == "er":
        if microstrip:
            return ("slab", "below", 0, "er")
        if len({e for _, e, _ in below + above} | {r.er_fill}) == 1:
            return ("all_er",)
        raise InvalidInputError(path, "the cross-section is inhomogeneous: give er_below / er_above (the slabs next to "
                                "the trace) or layers.<id>.er")
    if k in ("er_below", "er_above"):
        if microstrip:
            raise InvalidInputError(path, "give er for the substrate (the slab under the trace)")
        if len({e for _, e, _ in below + above} | {r.er_fill}) == 1:
            raise InvalidInputError(path, "give er for a homogeneous stripline")
        return ("slab", "below" if k == "er_below" else "above", 0, "er")
    if k in MASK_KEYS or k == "er_mask":
        if r.mask is not None:
            if k == "mask_between_traces" and r.s is None:
                raise InvalidInputError(path, "mask_between_traces applies to a pair only")
            return ("mask_er",) if k == "er_mask" else ("mask", MASK_KEYS[k])
        if r.planar_mask and k in ("mask_on_substrate", "er_mask"):
            return ("slab", "above", len(above) - 1, "er" if k == "er_mask" else "d")
        if r.planar_mask:
            raise InvalidInputError(path, "the mask beyond the cover of embedded microstrip is a planar coating: "
                                    "mask_on_substrate and er_mask apply")
        raise InvalidInputError(path, "the cross-section has no mask")
    if k in ("cover", "er_cover"):
        if r.family != "embedded_ms":
            raise InvalidInputError(path, f"{k} applies to embedded microstrip only")
        n_cover = len(above) - (1 if r.planar_mask else 0)
        if n_cover != 1:
            raise InvalidInputError(path, f"the cover has {n_cover} dielectric slabs, so which slab {k} moves is not "
                                    f"defined: give {_layer_names(above, r.planar_mask)}"
                                    + (" (or .er)" if k == "er_cover" else ""))
        return ("slab", "above", 0, "er" if k == "er_cover" else "d")
    if k.startswith("layers."):
        lid, leaf = k[len("layers."):].rsplit(".", 1)
        for side, slabs in (("below", below), ("above", above)):
            for i, (_, _, sid) in enumerate(slabs):
                if sid == lid:
                    if side == "above" and r.planar_mask and i == len(slabs) - 1:
                        raise InvalidInputError(path, f"'{lid}' is the mask layer, not a dielectric slab: give "
                                                "mask_on_substrate / er_mask")
                    return ("slab", side, i, "d" if leaf == "thickness" else "er")
        raise InvalidInputError(path, f"'{lid}' is not a dielectric slab of this cross-section (a dielectric layer "
                                "between the trace and a plane, or of the cover)")
    raise InvalidInputError(path, "unknown tolerance key")


def _target_value(r, tg: tuple) -> float:
    """Nominal value of a target (µm, EF or εr)."""
    below, above = _stacks(r)
    if tg[0] == "slab":
        slab = (below if tg[1] == "below" else above)[tg[2]]
        return slab[0] if tg[3] == "d" else slab[1]
    if tg[0] == "mask":
        return getattr(r.mask, tg[1])
    if tg[0] == "mask_er":
        return r.mask.er
    if tg[0] == "all_er":
        return r.er_below
    return nominal_value(r, tg[1])


def plan(r, tolerances) -> dict[str, tuple]:
    """Key → target for a coated / embedded / layered cross-section, with these rules: every
    key applies, no target is named twice, a zero nominal thickness has no tolerance, and an εr target does not share
    one dielectric region with a slab it does not move (equal-εr neighbours merge into one region, `builder`)."""
    targets: dict[str, tuple] = {}
    seen: dict[tuple, str] = {}
    for k in tolerances:
        tg = _layered_target(r, k)
        if tg in seen:
            raise InvalidInputError(f"structure.tolerances.{k}", f"names the same parameter as {seen[tg]}")
        seen[tg] = k
        if _is_shape(k) and tg[0] != "geom" and _target_value(r, tg) <= 0:
            raise InvalidInputError(f"structure.tolerances.{k}", "a zero thickness has no tolerance")
        targets[k] = tg
        if tg[0] == "slab" and tg[3] == "er":
            _check_region(r, k, tg)
    return targets


def _region(r, tg: tuple) -> tuple[list, int, int, int]:
    """(seq, pos, lo, hi): the pieces from the bottom up ((side, i, εr): below slabs, the fill, above slabs, air above a
    microstrip), the target's index and the span [lo, hi] of its equal-εr region."""
    below, above = _stacks(r)
    seq = [("below", i, e) for i, (_, e, _) in reversed(list(enumerate(below)))] + [("fill", 0, r.er_fill)] + \
        [("above", i, e) for i, (_, e, _) in enumerate(above)] + ([("air", 0, 1.0)] if r.h_top is None else [])  # air: εr = 1
    pos = next(j for j, (side, i, _) in enumerate(seq) if (side, i) == (tg[1], tg[2]))
    lo = hi = pos
    while lo > 0 and seq[lo - 1][2] == seq[pos][2]:
        lo -= 1
    while hi < len(seq) - 1 and seq[hi + 1][2] == seq[pos][2]:
        hi += 1
    return seq, pos, lo, hi


def _fill_moves(r, tg: tuple) -> bool:
    """Whether an εr target on a slab moves the trace-layer fill: the slab next to the trace whose εr the fill has
    (the core-6 rule); when both neighbours of the fill have its εr (a merged region), the side the input names
    for the fill (`fill_side`). With at most one neighbour of the fill's εr, the core-6 rule alone decides."""
    if tg[2] != 0 or r.er_fill != _target_value(r, tg):
        return False
    below, above = _stacks(r)
    other = (above if tg[1] == "below" else below)
    if not other or other[0][1] != r.er_fill:
        return True
    return r.fill_side == tg[1]


def _piece(r, tg: tuple) -> str:
    """The builder's piece name of a slab target (`builder._merge_named`): B<i> below, A<i> (stripline) or C<i> (cover)."""
    return ("B" if tg[1] == "below" else ("A" if r.h_top is not None else "C")) + str(tg[2])


def split_groups(r, tolerances) -> tuple[frozenset, ...]:
    """For each εr key on one slab of a merged equal-εr region, the group of pieces it moves (the slab, with the
    fill when the fill moves with it), kept apart from its equal-εr neighbours in the build; () for every other
    input, which builds with its equal-εr neighbours merged."""
    if not getattr(r, "layered", False) or not tolerances:
        return ()
    groups = []
    for k, tg in plan(r, tolerances).items():
        if tg[0] != "slab" or tg[3] != "er":
            continue
        seq, pos, lo, hi = _region(r, tg)
        if any(j != pos and seq[j][0] != "fill" for j in range(lo, hi + 1)):
            groups.append(frozenset({_piece(r, tg)} | ({"F"} if _fill_moves(r, tg) else set())))
    return tuple(groups)


def _check_region(r, k: str, tg: tuple) -> None:
    """InvalidInputError when the slab of an εr target shares its dielectric region with air (a microstrip's air
    above), or with the fill when the input does not say which side the fill is made of. A target whose region
    holds another slab is analysed on the region built unmerged at the moved group's faces (`split_groups`; the
    fill moves with its neighbour of equal εr, the core-6 rule, or with the side the input names when both
    neighbours have its εr)."""
    seq, pos, lo, hi = _region(r, tg)
    below, above = _stacks(r)
    others = [seq[j] for j in range(lo, hi + 1) if j != pos and seq[j][0] != "fill"]
    if not others:
        return
    fill_in = any(seq[j][0] == "fill" for j in range(lo, hi + 1))
    both = fill_in and below and above and below[0][1] == above[0][1] == r.er_fill
    if any(side == "air" for side, _, _ in others) or (both and tg[2] == 0 and r.fill_side is None):
        names = ", ".join("air" if side == "air" else (
            f"layer {(below if side == 'below' else above)[i][2]}") for side, i, _ in others)
        why = "" if any(side == "air" for side, _, _ in others) else \
            " and the trace-layer fill's side is not given (stackup `fill`: above or below)"
        raise InvalidInputError(f"structure.tolerances.{k}", f"this slab forms one dielectric region with {names} (equal "
                                f"εr){why}, so a tolerance on its εr alone is not defined on this cross-section")


def _groove_violation(r, values: dict[str, float]) -> tuple[str, str] | None:
    """The groove rule (`families.check_groove`) at a corner of a coated trapezoid pair: the facing mask coatings
    must not leave an air groove below 40°."""
    w, t, s_ = values.get("w", r.w), values.get("t", r.t), values.get("s", r.s)
    ef = values.get("etch", nominal_value(r, "etch"))
    mask = replace(r.mask, **{f: values[k] for k, f in MASK_KEYS.items() if k in values})
    try:
        check_groove(replace(r, w=w, t=t, s=s_, w_top=w - 2 * t / ef, mask=mask))
    except InvalidInputError as exc:
        moved = [p for p in ("s", "w", "t", "etch", *MASK_KEYS) if p in values]
        return (moved[0] if moved else "s"), f"the mask groove rule fails: {exc.reason}"
    return None


def _slab_spans(g) -> tuple[list, tuple, list]:
    """(below, fill, above) y-spans (m) of the slabs of ``g`` from the trace outwards."""
    if isinstance(g, StriplineSI):
        below = g.slabs_below or ((g.h, g.er_below),)
        above = g.slabs_above or ((g.h_top, g.er_above),)
    else:
        below = g.slabs_below or ((g.h, g.er_sub),)
        above = g.cover or ()
    y, bs = g.h, []
    for d, _ in below:
        bs.append((y - d, y))
        y -= d
    y, ab = g.h + g.t, []
    for d, _ in above:
        ab.append((y, y + d))
        y += d
    return bs, (g.h, g.h + g.t), ab


def _slab_er(g, side: str, i: int) -> float:
    if isinstance(g, StriplineSI):
        slabs = g.slabs_below if side == "below" else g.slabs_above
        return slabs[i][1] if slabs is not None else (g.er_below if side == "below" else g.er_above)
    if side == "below":
        return g.slabs_below[i][1] if g.slabs_below is not None else g.er_sub
    return g.cover[i][1]


def _fill_with(g, tg: tuple) -> bool:
    """Whether the εr target ``tg`` moves the fill on the SI geometry ``g``: the group of ``g.split`` holding the slab
    when there is one, else the core-6 rule (the slab next to the trace whose εr the fill has)."""
    name = ("B" if tg[1] == "below" else ("A" if isinstance(g, StriplineSI) else "C")) + str(tg[2])
    for grp in getattr(g, "split", ()):
        if name in grp:
            return "F" in grp
    return tg[2] == 0 and g.er_fill == _slab_er(g, tg[1], 0)


def _flags_layered(g, problem, tg: tuple) -> np.ndarray:
    """1 for each dielectric of ``problem`` (the geometry ``g``) whose εr the target moves, else 0."""
    if tg[0] == "mask_er":
        return np.array([float(d.overlay) for d in problem.dielectrics])
    bs, fill, ab = _slab_spans(g)
    if tg[0] == "all_er":
        spans = [*bs, fill, *ab]
    else:
        spans = [(bs if tg[1] == "below" else ab)[tg[2]]]
        if _fill_with(g, tg):
            spans.append(fill)
    tol = 1e-9 * g.h  # overlap tolerance (numerical)
    return np.array([float(not d.overlay and any(min(d.shape.y1, y1) - max(d.shape.y0, y0) > tol for y0, y1 in spans))
                     for d in problem.dielectrics])


def _set_slab(g, side: str, i: int, dd: float = 0.0, de: float = 0.0, fill: bool = False):
    """``g`` with slab i on ``side`` thicker by dd (m) and its εr raised by de (with the fill when ``fill``)."""
    if isinstance(g, StriplineSI):
        name, total, er = ("slabs_below", "h", "er_below") if side == "below" else ("slabs_above", "h_top", "er_above")
    else:
        name, total, er = ("slabs_below", "h", "er_sub") if side == "below" else ("cover", None, None)
    slabs = getattr(g, name)
    out = {}
    if slabs is None:  # the single slab of h (h_top)
        out = {total: getattr(g, total) + dd, er: getattr(g, er) + de}
    else:
        lst = list(slabs)
        lst[i] = (lst[i][0] + dd, lst[i][1] + de)
        out[name] = tuple(lst)
        if total is not None:
            out[total] = sum(d for d, _ in lst)
        if i == 0 and er is not None:
            out[er] = getattr(g, er) + de
    if fill:
        out["er_fill"] = g.er_fill + de
    return with_values(g, **out) if any(k in out for k in ("h", "h_top")) else replace(g, **out)


def _perturbed_layered(g, changes: dict[str, float], targets: dict[str, tuple]):
    """``g`` (SI, coated / embedded / layered) with the given deltas (µm, EF, εr); the etch factor stays fixed unless
    `etch` moves it."""
    geom = {k: getattr(g, k) + d * _UM for k, d in changes.items() if targets[k] == ("geom", k) and k != "etch"}
    out = with_values(g, ef=etch_factor(g) + changes["etch"], **geom) if "etch" in changes else with_values(g, **geom)
    for k, d in changes.items():
        tg = targets[k]
        if tg[0] == "geom" or d == 0:
            continue
        if tg[0] == "slab" and tg[3] == "d":
            out = _set_slab(out, tg[1], tg[2], dd=d * _UM)
        elif tg[0] == "slab":
            out = _set_slab(out, tg[1], tg[2], de=d, fill=_fill_with(g, tg))
        elif tg[0] == "mask":
            out = replace(out, mask=replace(out.mask, **{tg[1]: getattr(out.mask, tg[1]) + d * _UM}))
        elif tg[0] == "mask_er":
            out = replace(out, mask=replace(out.mask, er=out.mask.er + d))
        else:  # all_er: every dielectric of a homogeneous stripline
            out = replace(out, er_below=out.er_below + d, er_above=out.er_above + d, er_fill=out.er_fill + d,
                          slabs_below=tuple((x, e + d) for x, e in out.slabs_below) if out.slabs_below else None,
                          slabs_above=tuple((x, e + d) for x, e in out.slabs_above) if out.slabs_above else None)
    return out


def _moved_materials(g, k: str) -> set[str]:
    """Which material parts ("below", "fill", "above") parameter k moves (module docstring)."""
    if isinstance(g, (MicrostripSI, CoplanarSI)):  # the substrate (cpw: never the air below it)
        return {"below"} | ({"fill"} if g.er_fill == g.er_sub else set())
    if k == "er":
        return {"below", "fill", "above"}
    side = "below" if k == "er_below" else "above"
    return {side} | ({"fill"} if g.er_fill == getattr(g, "er_" + side) else set())


def _perturbed(g, changes: dict[str, float]):
    """``g`` (SI) with the parameters changed by the given deltas (µm for lengths, the etch factor, absolute for εr);
    a trapezoid keeps its etch factor unless `etch` changes it (`builder.with_values`)."""
    lengths = {k: getattr(g, k) + d * _UM for k, d in changes.items() if k in LENGTHS}
    out = with_values(g, ef=etch_factor(g) + changes["etch"], **lengths) if "etch" in changes else with_values(g, **lengths)
    for k, d in changes.items():
        if k in SHAPE or d == 0:
            continue
        parts = _moved_materials(g, k)
        if isinstance(g, (MicrostripSI, CoplanarSI)):
            out = replace(out, er_sub=out.er_sub + d, er_fill=out.er_fill + (d if "fill" in parts else 0.0))
        else:
            out = replace(out, **{f"er_{part}": getattr(out, f"er_{part}") + d for part in parts})
    return out


def _region_flags(g, problem, k: str) -> np.ndarray:
    """1 for each dielectric of ``problem`` (the geometry ``g``) whose εr parameter k moves, else 0."""
    top = g.b if isinstance(g, StriplineSI) else np.inf
    spans = {"below": (0.0, g.h), "fill": (g.h, g.h + g.t), "above": (g.h + g.t, top)}
    moved = [spans[part] for part in _moved_materials(g, k)]
    tol = 1e-9 * g.h  # overlap tolerance (numerical)
    return np.array([float(any(min(d.shape.y1, y1) - max(d.shape.y0, y0) > tol for y0, y1 in moved))
                     for d in problem.dielectrics])


def _margin(g, nominal_margin: float, p) -> float:
    """Side margin of a perturbed geometry: stripline 1.5·b (the analysis's side-wall rule); microstrip the nominal
    box."""
    return p.side_margin_per_b * g.b if isinstance(g, StriplineSI) else nominal_margin


def _breakpoints(g, margin: float):
    return morph_breakpoints(g, margin, None if isinstance(g, StriplineSI) else margin)  # open boxes: top = side


def _z(kind: str, c: float, c0: float) -> float:
    """Z0 from a line half (C = 2·C_half) or Zdiff = 2·Zodd from the odd half."""
    if kind == "line":
        return float(1.0 / (C_LIGHT * np.sqrt(4 * c * c0)))
    return float(2.0 / (C_LIGHT * np.sqrt(c * c0)))


@dataclass(frozen=True)
class _State:
    """A solved geometry on which Z and its sensitivities are evaluated: the nominal, or a corner."""

    g: StriplineSI | MicrostripSI
    mesh: object
    problem: object
    margin: float
    z: float


class _BandOutOfTime(Exception):
    """The tolerance-band time budget ran out before the next corner."""


class _Band:
    def __init__(self, solved: Solved, p, s: AdaptSettings, r=None, targets: dict[str, tuple] | None = None,
                 deadline: float | None = None):
        self.kind, part = solved.parts[0]
        if self.kind not in ("line", "odd"):
            raise UnsupportedStructureError("tolerance analysis needs the symmetry half of the cross-section")
        self.p, self.s = p, s
        self.nominal = _State(solved.geometry, part.run.mesh, part.problem, part.margin,
                              _z(self.kind, float(part.c[0, 0]), float(part.c0[0, 0])))
        self.warnings: list[str] = []
        self.fresh_corners_converged = True  # every fresh corner's adaptive run converged
        self.layered = uses_line_map(solved.geometry)  # the line map; else the breakpoint maps (core-6, cpw / gcpw)
        self.r, self.targets = r, targets
        self.deadline = deadline  # perf_counter time at which the band budget ends; None: no band budget
        self.evaluated = 0  # corners evaluated (morphed or fresh)

    def remaining(self) -> float | None:
        return None if self.deadline is None else self.deadline - time.perf_counter()

    def _check_time(self) -> None:
        if self.deadline is not None and self.remaining() <= 0:
            raise _BandOutOfTime

    def _perturb(self, g, changes: dict[str, float]):
        return _perturbed_layered(g, changes, self.targets) if self.layered else _perturbed(g, changes)

    def _sensitivities_layered(self, st: _State, keys) -> dict[str, float]:
        """As `sensitivities`, on the line map: per µm, per unit EF or per unit εr (the step from the nominal value)."""
        out = {}
        mover = Mover(st.mesh, st.problem, st.g, self.kind, st.margin)
        for k in keys:
            if _is_shape(k):
                dv = REL_STEP * nominal_value(self.r, k)

                def moved(delta: float, k=k):
                    g1 = _perturbed_layered(st.g, {k: delta}, self.targets)
                    return mover.move(g1, _margin(g1, st.margin, self.p))

                out[k] = float(st.z * dlnz_dp(st.mesh, st.problem, moved, dv, self.p.order))
            else:
                out[k] = float(st.z * dlnz_der(st.mesh, st.problem, _flags_layered(st.g, st.problem, self.targets[k]),
                                               self.p.order))
        return out

    def sensitivities(self, st: _State, keys) -> dict[str, float]:
        """∂Z/∂p at ``st`` (Ω/µm, or Ω per unit εr) by the shape derivative."""
        if self.layered:
            return self._sensitivities_layered(st, keys)
        out = {}
        bp = _breakpoints(st.g, st.margin)
        for k in keys:
            if k in SHAPE:
                dv = REL_STEP * (etch_factor(st.g) if k == "etch" else getattr(st.g, k))

                def moved(delta: float, k=k):
                    if k == "etch":
                        g1 = with_values(st.g, ef=etch_factor(st.g) + delta)
                    else:
                        g1 = with_values(st.g, **{k: getattr(st.g, k) + delta})
                    m1 = _margin(g1, st.margin, self.p)
                    return move(st.mesh, bp, _breakpoints(g1, m1), st.problem.length_scale,
                                half_problem(g1, self.kind, m1).length_scale)

                per_unit = 1.0 if k == "etch" else _UM  # Ω per unit EF, Ω per µm
                out[k] = float(st.z * dlnz_dp(st.mesh, st.problem, moved, dv, self.p.order) * per_unit)
            else:
                out[k] = float(st.z * dlnz_der(st.mesh, st.problem, _region_flags(st.g, st.problem, k), self.p.order))
        return out

    def _corner_layered(self, changes: dict[str, float]):
        """(g1, morph result, εr-shifted problem, margin) of a corner on the line map."""
        nom = self.nominal
        g1 = _perturbed_layered(nom.g, changes, self.targets)
        g_geo = _perturbed_layered(nom.g, {k: d for k, d in changes.items() if _is_shape(k)}, self.targets)
        m1 = _margin(g_geo, nom.margin, self.p)
        geo_problem = half_problem(g_geo, self.kind, m1)
        flags = sum((d * _flags_layered(g_geo, geo_problem, self.targets[k]) for k, d in changes.items()
                     if not _is_shape(k)), np.zeros(len(geo_problem.dielectrics)))
        problem1 = replace(geo_problem, dielectrics=tuple(replace(d, er=d.er + dd)
                                                          for d, dd in zip(geo_problem.dielectrics, flags)))
        m = Mover(nom.mesh, nom.problem, nom.g, self.kind, nom.margin).morph(g_geo, m1, remesh=lambda: None,
                                                                             problem1=problem1)
        return g1, m, problem1, m1

    def corner(self, changes: dict[str, float]) -> _State:
        """Z at the nominal geometry changed by ``changes``, on the morphed nominal mesh, or afresh (with a
        warning) when the move is beyond the morph range or the moved mesh fails the angle check."""
        self._check_time()
        self.evaluated += 1
        if self.layered:
            g1, m, problem1, m1 = self._corner_layered(changes)
            return self._finish_corner(g1, m, problem1, m1, changes, check_estimate=True)
        nom = self.nominal
        g1 = _perturbed(nom.g, changes)
        g_geo = _perturbed(nom.g, {k: d for k, d in changes.items() if k in SHAPE})
        m1 = _margin(g_geo, nom.margin, self.p)
        flags = sum((d * _region_flags(g_geo, half_problem(g_geo, self.kind, m1), k)
                     for k, d in changes.items() if k not in SHAPE), np.zeros(len(nom.problem.dielectrics)))
        geo_problem = half_problem(g_geo, self.kind, m1)
        problem1 = replace(geo_problem, dielectrics=tuple(replace(d, er=d.er + dd)
                                                          for d, dd in zip(geo_problem.dielectrics, flags)))
        m = morph(nom.mesh, _breakpoints(nom.g, nom.margin), _breakpoints(g_geo, m1), nom.problem.length_scale,
                  problem1.length_scale, remesh=lambda: None)
        return self._finish_corner(g1, m, problem1, m1, changes, check_estimate=isinstance(nom.g, CoplanarSI))  # cpw

    def _finish_corner(self, g1, m, problem1, m1, changes: dict[str, float], check_estimate: bool = False) -> _State:
        if m.morphed and check_estimate:  # line map and cpw / gcpw: the corner's estimate is checked too
            lvl = evaluate_fixed(m.mesh, problem1, self.s, WallBracket(problem1, self.p.order))
            if lvl.est["z0"] <= self.p.err_tol:
                return _State(g1, m.mesh, problem1, m1, _z(self.kind, float(lvl.c_reported[0, 0]), float(lvl.c0_reported[0, 0])))
            m = replace(m, morphed=False, reason=f"estimate {lvl.est['z0']:.2e} on the moved mesh exceeds err_tol")
        if m.morphed:
            lvl = evaluate_fixed(m.mesh, problem1, self.s, WallBracket(problem1, self.p.order))
            return _State(g1, m.mesh, problem1, m1, _z(self.kind, float(lvl.c_reported[0, 0]), float(lvl.c0_reported[0, 0])))
        if m.reason.startswith("estimate"):  # only where the estimate is checked (line map, cpw / gcpw)
            text = f"a corner's estimate on the moved mesh exceeds err_tol ({m.reason}); that corner is analysed afresh"
        elif m.reason.startswith("topology"):
            text = f"a tolerance corner changes the shapes of the cross-section ({m.reason}); that corner is analysed afresh"
        elif m.move > MAX_MOVE:
            text = f"a tolerance moves the geometry by {m.move:.0%}, beyond the ±{MAX_MOVE:.0%} morph range; that corner is analysed afresh"
        else:
            text = f"a corner mesh failed the angle check ({m.reason}); that corner is analysed afresh"
        if text not in self.warnings:
            self.warnings.append(text)
        logger.info("tolerance: %s", text)
        s = self.s
        if self.deadline is not None:  # a fresh corner gets at most the band's remaining time
            self._check_time()
            s = replace(s, time_s=self.remaining() if s.time_s is None else min(s.time_s, self.remaining()))
        part = fresh_half(g1, self.kind, self.p, s)
        if not part.converged:  # never silent: an unconverged corner is reported as a warning
            self.fresh_corners_converged = False
            corner = ", ".join(f"{k} {'+' if d >= 0 else '−'}{abs(d):g}" for k, d in changes.items())
            why = "; ".join(part.warnings) or "no warning recorded"
            text = f"the fresh analysis of the tolerance corner ({corner}) did not converge ({why}); its Z is used in the band"
            if text not in self.warnings:
                self.warnings.append(text)
            logger.info("tolerance: %s", text)
        return _State(g1, part.run.mesh, part.problem, part.margin, _z(self.kind, float(part.c[0, 0]), float(part.c0[0, 0])))


def tolerance_band(solved: Solved, tolerances: dict[str, tuple[float, float]], r, p, s: AdaptSettings,
                   band_time_s: float | None = None, pair: tuple | None = None) -> dict:
    """The `tolerance` block of the result for the analysed geometry. ``band_time_s``
    (`settings.budget.band_time_s`): a time budget for the band after the nominal analysis,
    checked before every corner (a fresh corner gets at most the remaining time); when it runs out, the band is the
    min / max over the nominal and the corners evaluated so far, `converged` is false and a warning says how many
    corners were evaluated. None (the default): no band budget.

    `converged`: true only when the band is complete (its budget did not
    run out), the nominal's band-quantity output is converged (`nominal_converged`, the nominal's
    `quality.converged_by_output` of the quantity) and every fresh corner converged (`fresh_corners_converged`);
    an unconverged nominal adds a warning naming it (an unconverged fresh corner already adds one per corner, and
    the budget its own). The flag changes no value.

    ``pair``: (target, inputs, edits, split) of a pair solved whole (`synth.pairs`): the band of that target."""
    deadline = None if band_time_s is None else time.perf_counter() + band_time_s
    if pair is None:
        tols = resolve_tolerances(tolerances, r)
        band = _Band(solved, p, s, r, plan(r, tols) if r.layered else None, deadline)
        value_of = lambda k: nominal_value(r, k)  # noqa: E731
    else:
        from cuzo.synth.pairs import PairBand
        name, inputs, edits, split = pair
        tols, band = dict(tolerances), PairBand(solved, inputs, edits, p, s, name, split, deadline)
        value_of = band.nominal_value
    if r.mask is not None and r.s is not None and "mask_on_substrate" in tols and "mask_between_traces" not in tols:
        band.warnings.append(BETWEEN_NOTE)  # mask_between_traces keeps its value: the warning says so
    if pair is None:
        quantity = "z0" if band.kind == "line" else "z_diff"
        z = solved.result["outputs"][quantity]
        est = solved.result["quality"]["est_error_by_output"][quantity]
        nominal_converged = bool(solved.result["quality"]["converged_by_output"][quantity])
    else:
        quantity, z, est, nominal_converged = band.quantity, band.z, band.est, bool(solved.result["quality"]["converged"])
    sens = band.sensitivities(band.nominal, tols)
    contributions = {k: sorted((sens[k] * plus, -sens[k] * minus)) for k, (minus, plus) in tols.items()}
    size = {k: max(abs(sens[k]) * plus, abs(sens[k]) * minus) for k, (minus, plus) in tols.items()}
    half_width = sum(size.values())
    strong = [k for k in tols if half_width > 0 and size[k] >= STRONG_FRACTION * half_width]
    up = {k: (plus if sens[k] >= 0 else -minus) for k, (minus, plus) in tols.items()}
    down = {k: (-minus if sens[k] >= 0 else plus) for k, (minus, plus) in tols.items()}
    corners, flips = {}, []
    method = "extreme_corners"
    done = [(z, {k: 0.0 for k in tols})]  # the nominal, then every corner evaluated (the band if the budget runs out)
    complete = True
    try:
        for name, changes in (("min", down), ("max", up)):
            st = band.corner(changes)
            done.append((st.z, changes))
            sc = band.sensitivities(st, strong)
            flips += [k for k in strong if (sc[k] >= 0) != (sens[k] >= 0) and k not in flips]
            corners[name] = (st.z, changes)
        if flips:
            band.warnings.append(f"sensitivity sign changes at a corner ({', '.join(flips)}); the band is the min/max "
                                 f"over all 2^{len(tols)} corners")
            method = "all_corners"
            if len(tols) > MAX_FULL_CORNERS:  # unreachable: refused at validation (`geometry.structure`)
                raise InvalidInputError("structure.tolerances", f"at most {MAX_FULL_CORNERS} parameters")
            values = []
            for combo in sorted(set(itertools.product(*((-minus, plus) for minus, plus in tols.values())))):
                changes = dict(zip(tols, combo))
                values.append((band.corner(changes).z, changes))
                done.append(values[-1])
            corners = {"min": min(values, key=lambda v: v[0]), "max": max(values, key=lambda v: v[0])}
    except _BandOutOfTime:
        complete = False
        corners = {"min": min(done, key=lambda v: v[0]), "max": max(done, key=lambda v: v[0])}
        band.warnings.append(f"tolerance-band time budget ({band_time_s:g} s) ran out after {band.evaluated} corner "
                             f"evaluation(s); the band is the min / max over the nominal and those corners only, so it "
                             f"may be too narrow (converged = false)")
        logger.warning("tolerance: %s", band.warnings[-1])
    zmin, zmax = corners["min"][0], corners["max"][0]
    if not nominal_converged:  # never silent: the band rests on the nominal's mesh and value
        band.warnings.append(f"the nominal analysis's {quantity} is not converged (quality.converged_by_output); the "
                             f"band rests on it (converged = false)")
    logger.debug("tolerance: %s band [%.6g, %.6g] Ω, method %s, %d parameters", quantity, zmin, zmax, method, len(tols))
    return {
        "inputs": {k: [minus, plus] for k, (minus, plus) in tols.items()},
        "quantity": quantity,
        "nominal": z,
        "sensitivities": sens,
        "contributions": {k: list(v) for k, v in contributions.items()},
        "contributions_kind": "linear_approximation",
        "band": {"min": zmin, "max": zmax},
        "corners": {name: {k: value_of(k) + d for k, d in changes.items()} for name, (_, changes) in corners.items()},
        "method": method,
        "sensitivity_method": "shape_derivative",
        "warnings": band.warnings,
        "fresh_corners_converged": band.fresh_corners_converged,
        "nominal_converged": nominal_converged,
        "converged": complete and nominal_converged and band.fresh_corners_converged,
        "est_error": est,
        "band_with_est": [zmin - est * z, zmax + est * z],
    }
