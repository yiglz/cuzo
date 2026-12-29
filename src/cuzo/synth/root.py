"""Synthesis: a target impedance → one dimension or the εr: w, the pair gap s, h, h_top, t, g or er.

Flow:
1. validate the request (`structure.solve`: target, vary, range) and the settings;
2. starting point: the seed of `synth.initial_guess` (numerical inversion of a cited closed form), or, for a
   surface-microstrip pair varied in s (no closed form), one Newton step in ln s from s = w with the discrete
   shape derivative; without either, the geometric centre of the range;
3. bracket: Z at x0·(1 ± 0.1), then geometric expansion (factor 2) towards the target until g = Z − target
   changes sign or a range end is reached; a range end is analysed only when the expansion reaches it (lazy
   reachability); at a range end without a sign change the other end is analysed too, and a target outside the
   span of the two ends raises `TargetUnreachableError` with that span; a point whose analysis raises `MeshError`
   (range end or expansion point) is a meshing boundary: the effective end on its side is the nearest point
   analysed towards the interior, or the first analysable value stepped inward from it (×1.25, at most 8 steps)
   when there is none yet, with a warning; a target outside the span but within a range end's estimate
   (|Z(end) − target| ≤ est(end) · Z(end), est(end) the end analysis's `est_error_by_output` of the target output)
   is a plateau answer: that end is returned with `synthesis.converged = true` and a warning naming the plateau;
4. Brent's method ([Brent] R. P. Brent, *Algorithms for Minimization without Derivatives*, Prentice-Hall, 1973;
   `scipy.optimize.brentq`) on g inside the bracket, xtol = 1.28e-4 relative, maxiter 50. Inner evaluations at
   the product discretisation: on the refined mesh of the last fresh analysis with its vertices moved to the new
   geometry (`mesh.morph`, ±20 % range, 20° minimum-angle check; a warm start), one bracketed level without
   refinement; a fresh `analyze()` at product when the move is out of range, the moved mesh fails the angle check,
   or the estimate on the moved mesh exceeds err_tol (a point already analysed fresh in the same call reuses that
   analysis). For a Zdiff or Zodd target every inner evaluation solves only the odd half (Zdiff = 2·Zodd);
5. a fresh `analyze()` of the final geometry at the requested preset, returned with the `synthesis` block.

Trapezoids of the core-6 families: w is varied with the etch factor EF held fixed (`structure.etch` required for
vary w), so w_top = w − 2t/EF follows w; a range whose lower end is ≤ w_min = 2t/EF starts at w_min·END_STEP with a
warning (the geometry boundary), and every search point, morphed or fresh, is checked against w_min first. Pairs
varied in s keep w and w_top.

Coated, embedded and layered cross-sections: the inner meshes move by the line map (`synth.mover`); a fresh inner
analysis gets the family's product analysis budget (`presets`: 2 s core-6 and gcpw, 4 s embedded_ms, layered_sl and
cpw, 8 s coated_ms, 12 s layered_ms) and the final analysis's reserve is that budget, so the default total is the
family's search budget (`PRODUCT_SEARCH_S`) plus that reserve (for example 12 + 8 s coated_ms, 12 + 12 s
layered_ms). For a coated trapezoid pair varied in s, the groove band of s (`families.groove_band`: the facing mask
coatings leave an air groove below 40°) is excluded from the search: its inner ends stepped by END_STEP, the side
chosen by Z at those ends (Zdiff rises with s), a target in the gap between them is unreachable, and every search
point is checked against the band first.

The variables h, h_top, t, g and er (`synth.variables`: what each moves, which way Z moves with it, its default range)
follow the same flow. The value given for the varied quantity is ignored. Each search point is the caller's own input
with that value replaced, resolved as `analyze()` resolves it; the mesh move takes its geometry from there. Starting
points: the family's closed form inverted in the variable; for t, which no zero-thickness form holds, one Newton step in
ln t from the geometric centre of the range. Where Z is not known to move one way with the variable, the bracket search
goes from the start in steps of EXPAND to both range ends, first towards the side whose Z is closer to the target; the
first sign change is the solution, and a warning says that others may exist. Without one, the turning point of Z
nearest the target is narrowed (at most TURN_STEPS analyses) before the target is called unreachable.

The whole synthesis is bounded by `settings.budget.time_s` = the search budget (product 5 s, fine 120 s) plus a
reserve for the final analysis equal to the requested preset's analysis budget (product 2 s, fine 30 s), so by
default product 7 s, fine 150 s for core-6. A caller's `time_s` is the total, split between the search and the final
analysis in the default proportion (product 5 : 2, fine 120 : 30). A search that runs out of its share, or
`maxiter`, gives `synthesis.converged = false` with a warning, never an error; the final analysis then runs on the
best point found, always with its full reserve. A fresh inner analysis gets min(the family's product budget · k,
the search's remaining time), k = max(1, the caller's search budget / the default search budget) =
max(1, total / the default total): 1 at default settings or below them, so a larger caller budget also reaches the
inner analyses. An inner evaluation that does not converge (time budget or any other reason) is never used as a
data point, bracket point or range end: the search stops there with `synthesis.converged = false` and a warning
naming the point and the reason, and the final analysis runs at the closest valid evaluated point.
"""

import logging
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from scipy.constants import c as C_LIGHT
from scipy.optimize import brentq, minimize_scalar

from cuzo.adapt.loop import AdaptSettings, evaluate_fixed
from cuzo.adapt.truncation import WallBracket
from cuzo.api import (Solved, budget_class, half_problem, microstrip_meshing, phase8_family, resolved_si, solve,
                           stripline_meshing)
from cuzo.errors import InvalidInputError, MeshError, SolverError, TargetUnreachableError, UnsupportedStructureError
from cuzo.geometry._fields import check_keys, one_of, plain, positive, python_numbers, require_dict
from cuzo.geometry.builder import (CoplanarSI, StriplineSI, build_coplanar, build_microstrip, build_stripline,
                                       mirror_symmetric, with_values)
from cuzo.geometry.families import groove_band, resolve
from cuzo.geometry.stackup import validate_stackup
from cuzo.geometry.structure import validate_structure
from cuzo.hashing import input_hash
from cuzo.inputs import completed
from cuzo.laminates import SYNTHESIS_REFUSAL, refuse_reference
from cuzo.presets import PRESET_VALUES, resolve_settings, with_band_default
from cuzo.synth import initial_guess as ig
from cuzo.mesh import prepare
from cuzo.mesh.morph import MAX_MOVE
from cuzo.synth.mover import Mover, predicted_move
from cuzo.synth.sensitivity import REL_STEP, dlnz_dp
from cuzo.synth.tolerance import resolve_tolerances
from cuzo.synth.variables import ER_LO, VARIABLES, Varied, inputs_at, placeholder_t, varied

logger = logging.getLogger(__name__)

_UM = 1e-6  # m per µm
ROOT_XTOL = 1.28e-4  # relative: brentq's xtol is ROOT_XTOL × the bracket's lower end; calibrated as the largest
# 1e-6·2^k with |∂lnZ/∂lnx|·xtol ≤ 1e-4 (Z within 1e-4 relative) on every synthesis calibration case
MAXITER = 50  # Brent iterations
BRACKET_STEP = 0.1  # first bracket x0·(1 ± 0.1)
EXPAND = 2.0  # geometric expansion factor of the bracket
END_STEP, END_STEPS = 1.25, 8  # stepping inward from a meshing boundary with no analysed point yet
TURN_STEPS, TURN_TOL = 12, 0.02  # narrowing a turning point of Z: analyses, and tolerance in ln x (Z is flat there)
INNER_PRESET = "product"  # inner evaluations at the product discretisation
SEARCH_BUDGET_S = {"product": 5.0, "fine": 120.0}  # default search budget, s (product: core-6; per family below)
# Product search budget per family, s: the knee of the measured curve of converged syntheses against the search
# budget (the smallest budget after which more search adds little). Classes from the resolved input
# (`search_class`); fine keeps SEARCH_BUDGET_S["fine"] for every family.
PRODUCT_SEARCH_S = {"core-6": 5.0, "gcpw": 5.0, "embedded_ms": 5.0, "layered_sl": 8.0, "cpw": 8.0, "coated_ms": 12.0,
                    "layered_ms": 12.0}
TIME_BUDGET_S = {k: v + PRESET_VALUES[k].budget["time_s"] for k, v in SEARCH_BUDGET_S.items()}  # + final reserve
TARGETS = {"z0": "z0", "zdiff": "z_diff", "zodd": "z_odd"}  # request name → result output


@dataclass(frozen=True)
class Request:
    name: str  # "z0" | "zdiff" | "zodd"
    target: float  # Ω
    vary: str  # "w" | "s" | one of `variables.VARIABLES`
    lo: float  # µm (er: εr)
    hi: float
    structure: dict  # the request with solve = analyze and the varied field left to `at`
    family: str
    seed: float | None  # µm; None for surface-microstrip pairs varied in s and where no closed form reaches
    tolerances: dict | None = None  # `structure.tolerances` as given: applied to the final analysis only
    w_min: float | None = None  # µm; trapezoid varied in w at fixed EF: w_top > 0 ⇔ w > w_min = 2t/EF
    warnings: tuple[str, ...] = ()  # request-level warnings (the geometry boundary of the range)
    band: tuple[float | None, float] | None = None  # µm; the excluded open interval of s (groove band, END_STEP
    # applied; None as its lower end: one-sided, s_lo = 0), coated trapezoid pairs varied in s
    phase8: bool = False  # coated, embedded or layered (`api.phase8_family`): its product analysis budget
    cpw: bool = False  # family cpw: its product analysis budget (gcpw keeps the core-6 budget)
    groove: tuple[float, float] | None = None  # µm; the exact groove band (s_lo, s_hi) (closed form; s_lo may be 0)
    # Closed-form boundaries just beyond a range end that END_STEP stepped from (w_min, s_lo or s_hi):
    # a target beyond Z at that end is approached by bisection toward the boundary (`_approach`); None elsewhere
    lo_bound: float | None = None
    hi_bound: float | None = None
    search_s: float = 5.0  # the product search budget of the input's class (PRODUCT_SEARCH_S)
    budget_class: str = "core-6"  # `api.budget_class`: the class's product analysis budget
    varied: Varied | None = None  # h, h_top, t, g, er: what moves in the input; None for w and s
    pair: object | None = None  # a pair solved whole (`synth.pairs.PairRequest`); None for a line or a symmetric pair
    analysis_s: float | None = None  # one analysis of the search, and at product the final one, s; None: the family's product budget

    @property
    def unit(self) -> str:
        return "" if self.vary == "er" else " µm"

    @property
    def rising(self) -> bool | None:
        """Z falls with w; Zdiff and Zodd rise with s; None where the direction is not known (`variables`)."""
        return self.vary == "s" if self.varied is None else self.varied.rising


class _Plateau(Exception):
    """The target lies outside the span of the range ends but within the estimate of the end ``x``."""

    def __init__(self, x: float, z: float, est: float, why: str):
        super().__init__(x)
        self.x, self.z, self.est, self.why = x, z, est, why


class _SignChange(Exception):
    """A bracket (x1, f1, x2, f2) met while a turning point was narrowed."""


class _OutOfTime(Exception):
    pass


class _OutsideDomain(InvalidInputError):
    """A search point beyond the geometry boundary w ≤ w_min (never reached: the range starts above it; a guard), or
    inside the excluded groove band of s.

    Kept as a raise: a morphed point skips `resolve`, and
    at w ≤ w_min `with_values` gives w_top ≤ 0 and `trace_shape` builds the self-intersecting trapezoid without any
    error, so without this guard such a point would not provably end in a project error type."""


class _Unconverged(Exception):
    """An inner evaluation that did not converge: it ends the search and is not used."""

    def __init__(self, x: float, reason: str):
        super().__init__(x, reason)
        self.x, self.reason = x, reason


def _request(stackup: dict, structure: dict) -> Request:
    """Validate `structure.solve` for synthesis and resolve the fixed part of the geometry."""
    d = require_dict(structure, "structure")
    solve_ = require_dict(d.get("solve"), "structure.solve")
    if solve_.get("mode") != "synthesize":
        raise InvalidInputError("structure.solve.mode", "must be 'synthesize' for synthesize()")
    check_keys(solve_, "structure.solve", {"mode", "target", "vary"}, {"range"})
    target = require_dict(solve_["target"], "structure.solve.target")
    check_keys(target, "structure.solve.target", set(), set(TARGETS))
    if len(target) != 1:
        raise InvalidInputError("structure.solve.target", "give exactly one of z0, zdiff, zodd")
    name, = target
    value = positive(target[name], f"structure.solve.target.{name}")
    vary = one_of(solve_["vary"], "structure.solve.vary", ("w", "s", *VARIABLES))
    coupled = d.get("coupled", False)
    if not isinstance(coupled, bool):
        raise InvalidInputError("structure.coupled", "must be true or false")
    if coupled:
        if name == "z0":
            raise InvalidInputError("structure.solve.target", "a pair takes zdiff or zodd, not z0")
    else:
        if name != "z0":
            raise InvalidInputError("structure.solve.target", f"a single line takes z0, not {name}")
        if vary == "s":
            raise InvalidInputError("structure.solve.vary", "a single line has no gap s")
    if vary in VARIABLES:
        return _request_variable(stackup, d, solve_, name, value, vary)
    trapezoid = d.get("etch") is not None or (d.get("w_top") is not None and d.get("w_top") != d.get("w"))
    if trapezoid and vary == "w" and d.get("etch") is None:
        hint = ""
        w, w_top = d.get("w"), d.get("w_top")
        if isinstance(w, (int, float)) and isinstance(w_top, (int, float)) and w > w_top:
            try:  # the etch factor of the given input, EF = 2t / (w − w_top)
                t = resolve(validate_stackup(stackup), validate_structure(
                    {**d, "w_top": None, "solve": {"mode": "analyze"}, "tolerances": None})).t
                hint = f"; for the given w = {w:g} µm and w_top = {w_top:g} µm it is 2t / (w − w_top) = {2 * t / (w - w_top):.6g}"
            except InvalidInputError:
                hint = ""
        raise InvalidInputError("structure.etch", "synthesizing w of a trapezoid needs the etch factor "
                                "(structure.etch: {\"type\": \"etch_factor\", \"value\": EF}, EF = 2t / (w − w_top)): the "
                                "given w is ignored, so w_top cannot fix the etch factor" + hint)
    base = {**d, vary: 1.0, "solve": {"mode": "analyze"}}  # the varied value is ignored
    tolerances = base.pop("tolerances", None)  # the band is that of the final geometry
    stack = validate_stackup(stackup)
    w_min = None
    if trapezoid and vary == "w":  # resolve at a valid placeholder width: w_top > 0 needs w > 2t/EF
        t = resolve(stack, validate_structure({**base, "etch": None})).t
        w_min = 2 * t / float(d["etch"]["value"]) if t > 0 else None
        if w_min is not None:
            base[vary] = 2 * w_min  # placeholder only (ignored); the base-angle rule is checked by resolve
    st = validate_structure({**base, "tolerances": tolerances})
    try:
        r = resolve(stack, st)
    except InvalidInputError as exc:  # the s placeholder inside the groove band of a coated trapezoid pair: resolve
        if vary != "s" or exc.path != "structure.s":  # above it (the band does not depend on s)
            raise
        r = resolve(stack, validate_structure({**base, "s": 1e9, "tolerances": tolerances}))  # 1e9 µm: a placeholder, not physical
    if st.tolerances is not None:  # applicability now, before the search (the varied value is not known yet)
        resolve_tolerances({k: v for k, v in st.tolerances.items() if k != vary}, r)
    microstrip = r.h_top is None  # surface, coated, embedded (layered) microstrip: h is every slab below
    dd = r.h if microstrip else r.h + r.t + r.h_top  # d of the default range's upper end
    d_near = r.h if microstrip else min(r.h, r.h_top)  # the nearest plane: d of the default range's lower end
    if "range" in solve_:
        lo, hi = _range(solve_["range"], "must be [min, max] in µm")
    else:
        lo, hi = ig.RANGE_LO * d_near, ig.RANGE_HI * dd
    warnings: tuple[str, ...] = ()
    if w_min is not None and lo <= w_min:  # the geometry boundary
        if hi <= w_min * END_STEP:
            raise InvalidInputError("structure.solve.range", f"every w in [{lo:g}, {hi:g}] µm gives a top width ≤ 0 "
                                    f"(or within the inward step of it) at the etch factor {d['etch']['value']:g} "
                                    f"(w must exceed 2t/EF = {w_min:g} µm)")
        warnings = (f"the range's lower end w = {lo:g} µm gives a top width ≤ 0 at the etch factor "
                    f"{d['etch']['value']:g} (w ≤ 2t/EF = {w_min:g} µm); the search starts at w = {w_min * END_STEP:g} µm "
                    "(geometry boundary)",)
        lo = w_min * END_STEP
    band = gb = None
    if vary == "s" and (gb := groove_band(r)) is not None:  # the groove band: an excluded interval of s
        band = (gb[0] / END_STEP if gb[0] > 0 else None, gb[1] * END_STEP)
    lo_bound = w_min if w_min is not None and lo == w_min * END_STEP else None  # the closed-form boundary w_min
    return Request(name, value, vary, lo, hi, base, r.family, _seed(r, name, value, vary), tolerances, w_min, warnings,
                   band, phase8_family(r), r.family == "cpw", gb, lo_bound, search_s=PRODUCT_SEARCH_S[search_class(r)],
                   budget_class=budget_class(r))


def _range(rng, form: str) -> tuple[float, float]:
    """`structure.solve.range` as (min, max)."""
    if not isinstance(rng, (list, tuple)) or len(rng) != 2:
        raise InvalidInputError("structure.solve.range", form)
    lo, hi = (positive(v, f"structure.solve.range[{k}]") for k, v in enumerate(rng))
    if not lo < hi:
        raise InvalidInputError("structure.solve.range", "min must be below max")
    return lo, hi


def _request_variable(stackup: dict, d: dict, solve_: dict, name: str, value: float, vary: str) -> Request:
    """The request of a synthesis in h, h_top, t, g or er (`variables`). The given value of the variable is ignored;
    a thickness is refused on a zero-thickness trace, which models an ideal strip."""
    base = {**d, "solve": {"mode": "analyze"}}
    if vary == "g":
        base["g"] = 1.0  # placeholder only (ignored)
    family = base.get("family", "auto")
    if vary in ("h", "h_top") and family in ("sym_sl", "offset_sl"):
        base["family"] = "auto"  # the family of a stripline follows h and h_top
    tolerances = base.pop("tolerances", None)
    stack = validate_stackup(stackup)
    if vary == "t" and any(x.id == d.get("signal_layer") and x.role == "signal" and x.thickness == 0 for x in stack):
        raise InvalidInputError("structure.solve.vary", "the signal layer has zero thickness (an ideal strip); give it a "
                                "thickness > 0 to synthesize t")
    st = validate_structure({**base, "tolerances": tolerances})
    if vary == "t":
        if st.etch is None and st.w_top is not None and st.w_top != st.w:
            raise InvalidInputError("structure.etch", "synthesizing t of a trapezoid needs the etch factor "
                                    "(structure.etch: {\"type\": \"etch_factor\", \"value\": EF}, EF = 2t / (w − w_top)): "
                                    "w_top follows t at a fixed etch factor")
        stack = tuple(replace(x, thickness=placeholder_t(st.w, st.etch)) if x.id == st.signal_layer else x for x in stack)
    r = resolve(stack, st)
    if base.get("family", "auto") != family and (r.h_top is None or family == "sym_sl"):
        raise InvalidInputError("structure.family", f"{vary} moves one side of the trace only, which makes a symmetric "
                                "stripline offset: use 'auto' or 'offset_sl'" if r.h_top is not None else
                                f"'{family}' does not match the stackup (detected '{r.family}')")
    v = varied(r, next(x for x in stack if x.id == st.signal_layer), vary, st.etch)
    if st.tolerances is not None:  # applicability now, before the search
        resolve_tolerances({k: t for k, t in st.tolerances.items() if k != vary}, r)
    if "range" in solve_:
        lo, hi = _range(solve_["range"], "must be [min, max]" + ("" if vary == "er" else " in µm"))
        if vary == "er" and lo < ER_LO:
            raise InvalidInputError("structure.solve.range[0]", "εr must be >= 1")
    else:
        lo, hi = v.lo, v.hi
    warnings, hi_bound = (), None
    if v.limit is not None and hi >= v.limit:  # the geometry boundary of t
        why = f"t must stay below {v.limit:g} µm at the etch factor {st.etch['value']:g}"
        if lo >= v.limit / END_STEP:
            raise InvalidInputError("structure.solve.range", f"{why} (or the inward step of it); [{lo:g}, {hi:g}] µm "
                                    "leaves no thickness to search")
        hi, hi_bound = v.limit / END_STEP, v.limit
        if "range" in solve_:
            warnings = (f"{why}; the search ends at t = {hi:g} µm (geometry boundary)",)
    return Request(name, value, vary, lo, hi, base, r.family, _seed_variable(r, name, value, v), tolerances,
                   warnings=warnings, phase8=phase8_family(r), cpw=r.family == "cpw", hi_bound=hi_bound,
                   search_s=PRODUCT_SEARCH_S[search_class(r)], budget_class=budget_class(r), varied=v)


def _seed_variable(r, name: str, target: float, v: Varied) -> float | None:
    """The closed form of `_seed` inverted in h, h_top, g or er, or None: t (the forms hold a zero-thickness trace), and
    a target the form does not reach. Pairs: [Cohn55] on striplines, else the single line at half the pair target."""
    if v.name == "t":
        return None
    z = target / 2 if name == "zdiff" else target

    def z_at(x: float) -> float:
        p = {"h": r.h, "h_top": r.h_top, "g": r.g, "er": None, v.name: x}
        er_below = x if v.name == "er" else _weighted_er(r.below, r.er_below)
        if r.g is not None:
            return (ig.gcpw_z0 if r.family == "gcpw" else ig.cpw_z0)(r.w, p["g"], p["h"], er_below)
        if r.h_top is None:
            return ig.hj_z0(r.w / p["h"], er_below)
        b, er = ig.offset_heuristic(p["h"], r.t, p["h_top"], er_below, r.er_fill, _weighted_er(r.above, r.er_above))
        er = x if v.name == "er" else er
        return ig.cohn_z0(r.w, b, er) if r.s is None else ig.cohn55_z_odd(r.w, r.s, b, er)

    if (z_at(v.lo) - z) * (z_at(v.hi) - z) > 0:
        return None
    return brentq(lambda x: z_at(x) - z, v.lo, v.hi, xtol=1e-9 * v.lo, rtol=1e-12)


def search_class(r) -> str:
    """The product search budget class of a resolved input: `api.budget_class`."""
    return budget_class(r)


def _weighted_er(slabs, er: float) -> float:
    """Thickness-weighted mean εr of a side's slabs (a labelled heuristic), or ``er`` for a single slab."""
    if not slabs:
        return er
    return sum(d * e for d, e in slabs) / sum(d for d, _ in slabs)


def _seed(r, name: str, target: float, vary: str) -> float | None:
    """Closed-form seed in µm, or None (microstrip pairs varied in s: Newton step; no closed-form solution in the
    seed range: range centre). Coated, embedded and layered (labelled heuristics): [HJ] (E. Hammerstad, Ø. Jensen,
    "Accurate models for microstrip computer-aided design", IEEE MTT-S Int. Microwave Symp. Digest, 1980, 407–409)
    with the thickness-weighted εr of the slabs below (the substrate εr for one slab); layered stripline: the
    offset_sl heuristic with the thickness-weighted εr of each side. cpw / gcpw: [Wen] (C. P. Wen, "Coplanar
    waveguide: a surface strip transmission line suitable for nonreciprocal gyromagnetic device applications",
    IEEE Trans. MTT 17(12) (1969) 1087–1090) and [Simons] (R. N. Simons, *Coplanar Waveguide Circuits, Components,
    and Systems*, Wiley–IEEE Press, 2001)."""
    if r.g is not None:  # cpw / gcpw: [Wen] / [Simons] at the given g
        if vary == "s":
            return None
        z = target if name == "z0" else (target / 2 if name == "zdiff" else target)
        return ig.seed_w_coplanar(r.family == "gcpw", r.g, r.h, r.er_below, z)
    if r.h_top is None:  # surface, coated, embedded microstrip
        if vary == "s":
            return None
        z = target if name == "z0" else (target / 2 if name == "zdiff" else target)  # pair in w: Zdiff/2 ≈ Zodd
        return ig.seed_w_microstrip(r.h, _weighted_er(r.below, r.er_below), z)
    b, er = ig.offset_heuristic(r.h, r.t, r.h_top, _weighted_er(r.below, r.er_below), r.er_fill,
                                _weighted_er(r.above, r.er_above))  # = (b, εr) when symmetric
    if vary == "w":
        z = target if name == "z0" else (target / 2 if name == "zdiff" else target)
        return ig.seed_w_stripline(b, er, z)
    z_diff = target if name == "zdiff" else 2 * target
    return ig.seed_s_stripline_pair(r.w, b, er, z_diff)


@dataclass
class _Search:
    stackup: dict
    req: Request
    budget: dict  # caller's max_nodes / max_iterations
    deadline: float  # perf_counter time at which the budget runs out
    base: tuple[float, Solved] | None = None  # last fresh analysis (x, solved) whose band part is morphed
    fresh_count: int = 0
    morphed_count: int = 0
    records: list = field(default_factory=list)  # (x, Z, est)
    # Converged fresh analyses of this search, keyed on the exact evaluation point; a point evaluated fresh again
    # reuses its analysis (and its solved parts as the morphing base) instead of a second identical analysis. One
    # search = one synthesize() call; unconverged analyses are never stored.
    reused: dict[float, tuple[Solved, float, float]] = field(default_factory=dict)
    mover: Mover | None = None  # moves the base's mesh (`synth.mover`: breakpoints for core-6, the line map else)
    # k of the inner budget: a fresh inner analysis gets min(family budget·k, remaining),
    # k = max(1, the caller's search budget / the default one); 1 at default settings (the family budget exactly)
    inner_scale: float = 1.0

    @property
    def output(self) -> str:
        return TARGETS[self.req.name]

    def at(self, x: float) -> dict:
        return {**self.req.structure, self.req.vary: x}

    def inputs(self, x: float) -> tuple[dict, dict]:
        """(stackup, structure) of the search point ``x``."""
        v = self.req.varied
        return (self.stackup, self.at(x)) if v is None else inputs_at(self.stackup, self.req.structure, v, x)

    def geometry(self, x: float):
        """The SI geometry of the point ``x`` of h, h_top, t, g or er, resolved as `analyze()` resolves it."""
        stackup, structure = self.inputs(x)
        return resolved_si(resolve(validate_stackup(stackup), validate_structure(structure)))

    def remaining(self) -> float:
        return self.deadline - time.perf_counter()

    def _check_time(self) -> None:
        if self.remaining() <= 0:
            raise _OutOfTime

    def fresh(self, x: float) -> tuple[float, float]:
        """A fresh `analyze()` at the inner preset; it becomes the morphing base. A point already analysed fresh
        in this search reuses that analysis: the same input gives the same result, so nothing is solved."""
        if x in self.reused:
            solved, z, est = self.reused[x]
            self._set_base(x, solved)
            logger.debug("synthesis: %s = %.6g%s analysed before in this search; its analysis reused", self.req.vary, x,
                         self.req.unit)
            return self.record(x, z, est)
        self._check_time()
        solved, z, est = self._analysed(x)
        self.fresh_count += 1
        self._set_base(x, solved)
        logger.debug("synthesis: fresh analysis %s = %.6g%s: %s = %.6g Ω", self.req.vary, x, self.req.unit, self.output, z)
        self.reused[x] = (solved, z, est)
        return self.record(x, z, est)

    def _analysed(self, x: float) -> tuple[Solved, float, float]:
        """(analysis, Z, its estimate) at the inner preset; _Unconverged where it did not converge."""
        default = inner_time_s(self.req.phase8, self.req.cpw, self.req.budget_class)  # the family's product budget
        inner = default * self.inner_scale  # × k; k = 1.0 leaves it exact
        solved = solve(*self.inputs(x),
                       {"preset": INNER_PRESET, "budget": {**self.budget, "time_s": min(inner, self.remaining())}},
                       odd_only=self.req.name != "z0")  # Zdiff, Zodd: the odd half alone
        r = solved.result
        q = r["quality"]
        if not q["converged"]:  # never a data point, bracket point or range end
            self.fresh_count += 1
            raise _Unconverged(x, "; ".join(q["warnings"]) or "not converged")
        return solved, r["outputs"][self.output], q["est_error_by_output"][self.output]

    def _set_base(self, x: float, solved: Solved) -> None:
        kind, part = solved.parts[0]
        if kind in ("line", "odd"):
            self.base = (x, solved)
            self.mover = Mover(part.run.mesh, part.problem, solved.geometry, kind, part.margin)
        else:
            self.base, self.mover = None, None

    def record(self, x: float, z: float, est: float) -> tuple[float, float]:
        self.records.append((x, z, est))
        return z, est

    def morphed(self, x: float) -> tuple[float, float] | None:
        """Z and its estimate on the base mesh moved to ``x``; None when a fresh analysis is needed."""
        if self.base is None:
            return None
        self._check_time()
        _, solved = self.base
        kind, part = solved.parts[0]
        g0 = solved.geometry
        margin1 = part.margin
        if self.req.varied is None:
            g1 = with_values(g0, **{self.req.vary: x * _UM})  # a trapezoid keeps its etch factor
        else:
            g1 = self.geometry(x)
            margin1 = _margin_at(g1, part.margin)
        problem1 = half_problem(g1, kind, margin1)
        if self.req.varied is not None and not _same_regions(part.problem, problem1, self.req.vary == "er"):
            logger.info("synthesis: %s = %.6g%s changes the dielectric regions; fresh analysis", self.req.vary, x,
                        self.req.unit)
            return None
        m = self.mover.morph(g1, margin1, remesh=lambda: None, problem1=problem1)
        if not m.morphed:
            logger.info("synthesis: %s = %.6g%s not morphed (%s); fresh analysis", self.req.vary, x, self.req.unit, m.reason)
            return None
        p = PRESET_VALUES[INNER_PRESET]
        s = AdaptSettings(order=p.order, estimator="residual", strategy="bisect", theta=p.theta, safety=p.safety,
                          err_tol=p.err_tol, param_tol=p.param_tol)
        lvl = evaluate_fixed(m.mesh, problem1, s, WallBracket(problem1, p.order))
        est = lvl.est["z0"]  # the half has one signal net: Z0 of the line half, Zodd of the odd half
        if est > p.err_tol:
            logger.info("synthesis: estimate %.2e on the moved mesh exceeds err_tol %.1e; fresh analysis", est, p.err_tol)
            return None
        z = _z(kind, float(lvl.c_reported[0, 0]), float(lvl.c0_reported[0, 0]), self.req.name)
        self.morphed_count += 1
        return self.record(x, z, est)

    def g(self, x: float) -> float:
        """Z(x) − target at the inner preset (morphed when possible, else fresh). Every point, morphed or fresh, is
        checked against the geometry boundary first (morphed points skip `resolve`)."""
        if self.req.w_min is not None and x <= self.req.w_min:
            raise _OutsideDomain("structure.w", f"w = {x:g} µm gives a top width ≤ 0 (w ≤ 2t/EF = {self.req.w_min:g} µm)")
        if self.req.groove is not None and self.req.groove[0] < x < self.req.groove[1]:  # the exact groove band
            raise _OutsideDomain("structure.s", f"s = {x:g} µm lies in the excluded band of s "
                                 f"({_band_text(self.req.groove)}), where the facing mask coatings leave an air "
                                 f"groove below 40°")
        r = self.morphed(x)
        z, _ = r if r is not None else self.fresh(x)
        return z - self.req.target

    def dlnz_ds(self) -> float:
        """d ln Z / ds on the base mesh by the shape derivative; per µm."""
        x0, solved = self.base
        kind, part = solved.parts[0]
        g0 = solved.geometry
        dv = REL_STEP * x0

        def moved(delta: float):
            return self.mover.move(with_values(g0, s=(x0 + delta) * _UM), part.margin)

        return dlnz_dp(part.run.mesh, part.problem, moved, dv, PRESET_VALUES[INNER_PRESET].order)

    def dlnz_dx(self) -> float:
        """d ln Z / dx of h, h_top, t or g on the base mesh by the shape derivative; per µm."""
        x0, solved = self.base
        _, part = solved.parts[0]

        def moved(delta: float):
            g1 = self.geometry(x0 + delta)
            return self.mover.move(g1, _margin_at(g1, part.margin))

        return dlnz_dp(part.run.mesh, part.problem, moved, REL_STEP * x0, PRESET_VALUES[INNER_PRESET].order)


def _margin_at(g, margin: float) -> float:
    """The side margin of a moved geometry: a stripline's follows its plane spacing, as in `analyze()`; an open box keeps
    the base's."""
    return PRESET_VALUES[INNER_PRESET].side_margin_per_b * g.b if isinstance(g, StriplineSI) else margin


def _same_regions(p0, p1, er_varies: bool) -> bool:
    """Whether the dielectric regions of two problems correspond one to one, so that a mesh of the first carries the
    second: equal-εr neighbours merge into one region, so a varied εr can join or part two of them."""
    if len(p0.dielectrics) != len(p1.dielectrics):
        return False
    if er_varies:
        return all(a.shape == b.shape for a, b in zip(p0.dielectrics, p1.dielectrics))
    return all(a.er == b.er for a, b in zip(p0.dielectrics, p1.dielectrics))


def inner_time_s(phase8: bool, cpw: bool = False, budget_class: str | None = None, general=None) -> float:
    """The analysis budget of a fresh inner analysis: the input family's product budget (per budget class)."""
    return resolve_settings({"preset": INNER_PRESET}, phase8=phase8, cpw=cpw,
                            budget_class=budget_class, general=general)[0]["budget"]["time_s"]


def _band_text(band: tuple[float | None, float]) -> str:
    a, b = band
    return f"s < {b:g} µm" if a is None else f"{a:g} µm < s < {b:g} µm"


def _exclude_band(search: "_Search", warnings: list[str]) -> None:
    """Restrict the range of s to one side of the groove band: Zdiff rises with s, so
    a target ≤ Z(a) is searched on [lo, a], a target ≥ Z(b) on [b, hi]; between them it is unreachable. One-sided
    (a None, s_lo = 0): the search starts at b. Changes ``search.req``."""
    req = search.req
    a, b = req.band
    s_lo, s_hi = req.groove
    lo, hi = req.lo, req.hi
    if hi <= s_lo or lo >= s_hi:
        return  # the exact band lies outside the range
    text = (f"the facing mask coatings of this trapezoid pair leave an air groove below 40° for {_band_text(req.band)}"
            " (the excluded band of s, widened by the inward step at the geometry boundary); ")
    # A side of the band exists where the range reaches beyond the exact end; its stepped end is the END_STEP end, or
    # the range end itself when that lies between the stepped and the exact end (that zone is reachable and is
    # approached from there).
    below = a is not None and lo < s_lo
    above = hi > s_hi
    if not below and not above:
        raise InvalidInputError("structure.solve.range", text + f"every s in [{lo:g}, {hi:g}] µm lies in it")
    if below:
        a = max(a, lo)
    if above:
        b = min(b, hi)
    if not below:  # the band covers the lower end: start above it
        warnings.append(text + f"the search starts at s = {b:g} µm (geometry boundary)")
        search.req = replace(req, lo=b, lo_bound=s_hi)
        return
    if not above:  # the band covers the upper end: end below it
        warnings.append(text + f"the search ends at s = {a:g} µm (geometry boundary)")
        search.req = replace(req, hi=a, hi_bound=s_lo)
        return
    fa = search.g(a)  # the band lies inside the range: pick the side by Z at its stepped ends
    if fa >= 0:
        warnings.append(text + f"the target is reached below it; the search range is [{lo:g}, {a:g}] µm")
        search.req = replace(req, hi=a, hi_bound=req.groove[0])
        return
    fb = search.g(b)
    if fb <= 0:
        warnings.append(text + f"the target is reached above it; the search range is [{b:g}, {hi:g}] µm")
        search.req = replace(req, lo=b, lo_bound=req.groove[1])
        return
    # The target lies between Z at the stepped ends: approach the exact ends from both sides.
    found = _approach(search, a, fa, req.groove[0], warnings)
    if found is not None and found[0] == "bracket":
        x = found[1]
        warnings.append(text + f"the target is reached below it, approached to s = {x:g} µm; the search range is "
                        f"[{lo:g}, {x:g}] µm")
        search.req = replace(req, hi=x)
        return
    a, fa = found[1], found[2]
    found = _approach(search, b, fb, req.groove[1], warnings)
    if found[0] == "bracket":
        x = found[1]
        warnings.append(text + f"the target is reached above it, approached to s = {x:g} µm; the search range is "
                        f"[{x:g}, {hi:g}] µm")
        search.req = replace(req, lo=x)
        return
    b, fb = found[1], found[2]
    za, zb = fa + req.target, fb + req.target
    raise TargetUnreachableError(
        f"target {req.name} = {req.target:g} Ω lies in the gap of {req.name} = {za:.6g} … {zb:.6g} Ω left by the "
        f"excluded band {_band_text(req.band)} (an air groove below 40° between the facing mask coatings, outside "
        f"the supported domain; s approached to {a:g} and {b:g} µm). Ways out: a target ≤ {za:.6g} Ω (s ≤ {a:g} µm) or ≥ {zb:.6g} "
        f"Ω (s ≥ {b:g} µm), or a mask with between_traces above the groove apex", reachable=(za, zb))


def _approach(search: _Search, end: float, f_end: float, bound: float, warnings: list[str],
              ev=None) -> tuple:
    """Bisect in log space from a range end that END_STEP stepped from a closed-form boundary (w_min, s_lo, s_hi)
    toward that boundary, at most END_STEPS times, never evaluating the boundary itself, while the target lies
    beyond Z at the current end. Returns ("bracket", x, g(x), x_prev, g(x_prev)) at the first point with a sign
    change against the previous point (the closest analysed point before it), ("end", x, g(x)) with x the closest
    analysed point otherwise (the effective end), or
    ("mesh", x, g(x)) when a point did not mesh (a meshing boundary; ``ev`` returns None for it, and the
    effective end is the closest analysed point). ``ev`` defaults to ``search.g``."""
    if ev is None:
        def ev(x: float) -> float | None:  # the band's approach (`_exclude_band`): a MeshError ends it
            try:
                return search.g(x)
            except MeshError as exc:
                warnings.append(f"{search.req.vary} = {x:g} µm could not be meshed ({exc}); the approach toward "
                                f"{bound:g} µm stopped at {x_end:g} µm (meshing boundary)")
                return None
    x_end, f = end, f_end
    for _ in range(END_STEPS):
        x = math.sqrt(x_end * bound) if bound > 0 else x_end / END_STEP  # s_lo = 0: no log midpoint (never used)
        fx = ev(x)
        if fx is None:
            return ("mesh", x_end, f)
        if fx * f <= 0:
            return ("bracket", x, fx, x_end, f)
        x_end, f = x, fx
    logger.info("synthesis: %s approached to %g µm (boundary %g µm); the target lies beyond", search.req.vary, x_end,
                bound)
    return ("end", x_end, f)


def _z(kind: str, c: float, c0: float, name: str) -> float:
    """The target quantity from a half's reported C and C0 (F/m): Z0 = 1/(c0·√(C·C0)) with C = 2·C_half for a
    line half; Zodd = 1/(c0·√(C_odd·C0_odd)) for the odd half, Zdiff = 2·Zodd."""
    if kind == "line":
        return 1.0 / (C_LIGHT * math.sqrt(4 * c * c0))
    z_odd = 1.0 / (C_LIGHT * math.sqrt(c * c0))
    return 2 * z_odd if name == "zdiff" else z_odd


def _start(search: _Search) -> tuple[float, float | None, list[str]]:
    """(x0, reported seed, warnings): the closed-form seed, the Newton step, or the range centre."""
    req, warnings = search.req, []
    if req.pair is not None:
        return *search.start(), warnings
    if req.family in ("surface_ms", "coated_ms", "embedded_ms", "cpw", "gcpw") and req.vary == "s":
        s0 = min(max(float(req.structure["w"]), req.lo), req.hi)  # s = w, inside the range
        z0, _ = search.fresh(s0)
        if search.base is not None:
            dz_ds = z0 * search.dlnz_ds()
            if dz_ds > 0:
                s1 = ig.newton_step_ln_s(s0, z0, dz_ds, req.target)
                return min(max(s1, req.lo), req.hi), s1, warnings
            warnings.append(f"Newton step skipped: dZ/ds = {dz_ds:.3g} Ω/µm at s = {s0:g} µm is not positive")
        return s0, None, warnings
    if req.seed is not None:
        return min(max(req.seed, req.lo), req.hi), req.seed, warnings
    if req.vary == "t":
        return *_start_t(search), warnings
    logger.info("synthesis: no closed-form seed reaches the target; starting at the range centre")
    return math.sqrt(req.lo * req.hi), None, warnings


def _start_t(search: _Search) -> tuple[float, float | None]:
    """(t0, reported seed): one Newton step in ln t from the geometric centre of the range, with the shape derivative;
    the centre itself where it has no symmetry half, does not mesh or gives no derivative (a trace top level with a mask
    face: the cross-section changes its shapes there)."""
    req = search.req
    t0 = math.sqrt(req.lo * req.hi)
    try:
        z0, _ = search.fresh(t0)
        slope = t0 * z0 * search.dlnz_dx() if search.base is not None else 0.0  # dZ/d ln t, Ω
    except (MeshError, SolverError):
        return t0, None
    if slope == 0.0:
        return t0, None
    reach = math.log(req.hi / req.lo)
    t1 = t0 * math.exp(min(max((req.target - z0) / slope, -reach), reach))
    return min(max(t1, req.lo), req.hi), t1


def _seed_first(search: _Search, x0: float, a: float, b: float) -> bool:
    """Whether to analyse the seed x0 before the first bracket points a = x0·(1 − BRACKET_STEP) and
    b = x0·(1 + BRACKET_STEP). True only when x0 is not yet analysed in this
    search, the inner analysis gives a symmetry half (the morph base), and the existing morph-range check, evaluated
    on the geometry before any analysis (`mover.predicted_move`), keeps both moves x0 → a and x0 → b within
    `MAX_MOVE`. The check uses the inner preset's first box margin (open families; the closed side margin for
    striplines): the analysis can only grow the box, which shrinks the outer intervals' relative change, so the check
    is conservative. Otherwise the default path (a and b first). With both moves in range this path needs no more
    fresh analyses than the default one; a morph refused after the move (angles or estimate) still falls back to a
    fresh analysis and can add one."""
    if getattr(search, "stackup", None) is None:  # a search without inputs (a stub with no stackup):
        return False  # the default path
    if search.req.pair is not None:
        return search.seed_first(x0, a, b)
    if any(x == x0 for x, _, _ in search.records):
        return False
    p = PRESET_VALUES[INNER_PRESET]
    try:
        stackup, structure = search.inputs(x0)
        r = resolve(validate_stackup(stackup), validate_structure(structure))
    except InvalidInputError:
        return False
    g0 = resolved_si(r)
    if isinstance(g0, StriplineSI):
        margin = stripline_meshing(g0, p)[0]
        full = build_stripline(g0, margin, "neumann")
    else:
        margin = microstrip_meshing(g0, p)[0]
        full = (build_coplanar if isinstance(g0, CoplanarSI) else build_microstrip)(g0, margin, margin)
    if not (p.symmetry and mirror_symmetric(full)):
        return False  # no symmetry half: no morph base, so x0 first would add a fresh analysis
    kind = "line" if r.s is None else "odd"
    for x in (a, b):
        if x == x0:
            continue
        g1 = with_values(g0, **{search.req.vary: x * _UM}) if search.req.varied is None else search.geometry(x)
        if predicted_move(g0, g1, kind, margin, _margin_at(g1, margin)) > MAX_MOVE:
            return False
    return True


def _turning_point(search: _Search, lo: float, hi: float, ev) -> tuple[float, float, float, float] | None:
    """After an expansion over [lo, hi] without a sign change: where the analysed point closest to the target lies
    between two others, Z turns around near it, so |Z − target| is minimised between those two (bounded, at most
    TURN_STEPS analyses). Returns the bracket at the first sign change, or None."""
    pts = sorted({x: z - search.req.target for x, z, _ in search.records if lo <= x <= hi}.items())
    i = min(range(len(pts)), key=lambda k: abs(pts[k][1]))
    if i in (0, len(pts) - 1):
        return None
    (x1, _), (xm, fm), (x2, _) = pts[i - 1:i + 2]

    def size(u: float) -> float:
        x = math.exp(u)
        f = ev(x)
        if f is not None and f * fm <= 0:
            raise _SignChange((x, f, xm, fm) if x < xm else (xm, fm, x, f))
        return math.inf if f is None else abs(f)

    try:
        minimize_scalar(size, bounds=(math.log(x1), math.log(x2)), method="bounded",
                        options={"maxiter": TURN_STEPS, "xatol": TURN_TOL})
    except _SignChange as exc:
        return exc.args[0]
    return None


def _bracket(search: _Search, x0: float, warnings: list[str]) -> tuple[float, float, float, float]:
    """(a, g(a), b, g(b)) with a sign change, by expansion from x0 with lazy reachability; raises
    TargetUnreachableError when the target lies outside the span of Z at the two (effective) range ends. A bracket
    found only between points that the expansion did not evaluate one after the other (after both range ends)
    means the computed Z is not monotone there; physically it is, so that flags noise and a
    warning naming the points is appended to ``warnings``.

    Meshing limits: a point whose analysis raises MeshError (a range end or an expansion
    point) is a meshing boundary on its side of x0; the effective end on that side is the nearest point analysed
    so far towards the interior, or, when there is none yet, the first analysable value stepped inward from the
    failing point (×END_STEP, at most END_STEPS steps; the MeshError is raised when none is). A warning names
    the failing value and the effective end; a TargetUnreachableError reports the effective range and says that
    it was limited by meshing.

    Where the direction of Z is not known (``rising`` None), the expansion covers the range both ways, first towards the
    side whose Z is closer to the target, and the first sign change is the bracket; a warning says so."""
    req, unit = search.req, search.req.unit
    lo, hi = req.lo, req.hi
    failed: dict[str, tuple[float, MeshError]] = {}  # side → (failing value nearest the interior, its error)

    f0 = None  # g(x0) when the seed was analysed first (`_seed_first`)

    def ev(x: float) -> float | None:
        """g(x), or None when x cannot be meshed (then recorded as a boundary on its side)."""
        if x == x0 and f0 is not None:
            return f0
        try:
            return search.g(x)
        except MeshError as exc:
            side = "lower" if x < x0 else "upper"
            if side not in failed or (x > failed[side][0] if side == "lower" else x < failed[side][0]):
                failed[side] = (x, exc)
            return None

    def boundary(side: str) -> tuple[float, float]:
        """(effective end, g there) on ``side`` after a MeshError; updates lo or hi and appends the warning."""
        nonlocal lo, hi
        x_fail, exc = failed[side]
        good = [x for x, _, _ in search.records if (x > x_fail if side == "lower" else x < x_fail)]
        if good:
            x = min(good) if side == "lower" else max(good)
            f = next(z for x_, z, _ in search.records if x_ == x) - req.target
        else:
            for k in range(1, END_STEPS + 1):
                x = x_fail * END_STEP ** k if side == "lower" else x_fail / END_STEP ** k
                try:
                    f = search.g(x)
                    break
                except MeshError:
                    continue
            else:
                raise exc
        warnings.append(f"{req.vary} = {x_fail:g}{unit} could not be meshed ({exc}); the search used {x:g}{unit} as the "
                        f"effective {side} range end (meshing boundary)")
        logger.warning("synthesis: %s", warnings[-1])
        if side == "lower":
            lo = x
        else:
            hi = x
        return x, f

    a, b = max(x0 * (1 - BRACKET_STEP), lo), min(x0 * (1 + BRACKET_STEP), hi)
    base0 = None
    if _seed_first(search, x0, a, b):  # x0 is the morph base of both first bracket points
        try:
            f0 = search.g(x0)
            base0 = (search.base, search.mover)
        except MeshError:  # no boundary (x0 is on neither side): the default path
            f0 = None
    fa = ev(a)
    if base0 is not None and search.base is not base0[0]:  # a fell back to a fresh analysis (its morph refused by
        search.base, search.mover = base0  # its angles or estimate): b is still moved from x0, not 22 % from a
    fb = ev(b)
    if fa is None:
        a, fa = boundary("lower")
    if fb is None and a > b:  # both first points failed and the lower boundary stepped past b: b is below it too
        failed["lower"] = (b, failed.pop("upper")[1])
        b, fb = a, fa
    elif fb is None:
        b, fb = boundary("upper")
    rising = req.rising  # Z falls with w; Zdiff and Zodd rise with s (monotone in both)

    def expand(up: bool, x: float, f: float) -> tuple[float, float, float, float] | None:
        """From (x, f) in steps of EXPAND to the range end, up or down: the bracket at the first sign change, or None."""
        while x < hi if up else x > lo:
            x1 = min(x * EXPAND, hi) if up else max(x / EXPAND, lo)
            f1 = ev(x1)
            if f1 is None:
                x1, f1 = boundary("upper" if up else "lower")
            if f1 * f <= 0:
                return (x, f, x1, f1) if up else (x1, f1, x, f)
            x, f = x1, f1
        return None

    if rising is None:
        found = (a, fa, b, fb) if fa * fb <= 0 else None
        up_first = abs(fb) < abs(fa)
        for up in (up_first, not up_first):
            found = found or expand(up, *((b, fb) if up else (a, fa)))
        if found is None and req.hi_bound is not None and hi == req.hi:  # the last steps towards the geometry boundary
            f_hi = next(z for x, z, _ in search.records if x == hi) - req.target
            kind, x, fx, *prev = _approach(search, hi, f_hi, req.hi_bound, warnings, ev)
            if kind == "bracket":
                found = (prev[0], prev[1], x, fx)
            elif kind == "mesh":
                boundary("upper")
            hi = x
        found = found or _turning_point(search, lo, hi, ev)
        if found is not None:
            warnings.append(f"more than one {req.vary} can meet this target, because {req.name} need not move one way with "
                            f"{req.vary} on this cross-section; the result is the first solution met from the search's "
                            f"start, {req.vary} = {x0:.4g}{unit}, and lies in [{found[0]:.4g}, {found[2]:.4g}]{unit}")
            return found
    while rising is not None and fa * fb > 0:
        if (fb < 0) == rising:  # the target needs a larger x
            if b >= hi:
                break
            a, fa = b, fb
            b = min(b * EXPAND, hi)
            fb = ev(b)
            if fb is None:
                b, fb = boundary("upper")
        else:
            if a <= lo:
                break
            b, fb = a, fa
            a = max(a / EXPAND, lo)
            fa = ev(a)
            if fa is None:
                a, fa = boundary("lower")
    if rising is not None and fa * fb <= 0:
        return a, fa, b, fb
    # A range end stepped from a closed-form boundary was reached with the target beyond it: approach the boundary
    # by bisection; the effective end is the closest analysed point.
    approached = None
    if rising is None:
        pass  # covered both ways above
    elif (fb < 0) == rising and b >= hi and hi == req.hi and req.hi_bound is not None:
        kind, x, fx, *prev = _approach(search, b, fb, req.hi_bound, warnings, ev)
        if kind == "bracket":
            return prev[0], prev[1], x, fx
        if kind == "mesh":
            boundary("upper")
        hi, approached = x, ("upper", req.hi_bound)
    elif (fb < 0) != rising and a <= lo and lo == req.lo and req.lo_bound is not None:
        kind, x, fx, *prev = _approach(search, a, fa, req.lo_bound, warnings, ev)
        if kind == "bracket":
            return x, fx, prev[0], prev[1]
        if kind == "mesh":
            boundary("lower")
        lo, approached = x, ("lower", req.lo_bound)
    # A range end was reached without a sign change: analyse the other end too (lazy reachability).
    for side in ("lower", "upper"):
        end = lo if side == "lower" else hi
        if not any(x == end for x, _, _ in search.records) and ev(end) is None:
            boundary(side)
    pts = sorted(rec for rec in search.records if lo <= rec[0] <= hi)
    for (x1, z1, _), (x2, z2, _) in zip(pts, pts[1:]):  # a sign change anywhere (non-monotone Z_h)
        if (z1 - req.target) * (z2 - req.target) <= 0 and x1 < x2:
            warnings.append(f"computed {req.name} is not monotone in {req.vary}: the sign change lies between "
                            f"{req.vary} = {x1:g}{unit} ({z1:.6g} Ω) and {x2:g}{unit} ({z2:.6g} Ω), found only after both "
                            f"range ends were analysed (noise in the computed values)")
            logger.warning("synthesis: %s", warnings[-1])
            return x1, z1 - req.target, x2, z2 - req.target
    ends = [rec for rec in pts if rec[0] in (lo, hi)]
    zs = [z for _, z, _ in (ends if rising is not None else pts)]
    span = (min(zs), max(zs))
    near = [(abs(z - req.target), x, z, est) for x, z, est in ends if abs(z - req.target) <= est * z]
    why = ""
    if approached is not None:
        why += (f"; the {approached[0]} end was approached by bisection toward the geometry boundary "
                f"{req.vary} = {approached[1]:g}{unit}")
    if rising is None:
        why += (f"; {req.name} need not move one way with {req.vary} on this cross-section, and the range was searched in "
                f"steps of a factor {EXPAND:g}")
    if failed:
        why += "; the range was limited by meshing (" + ", ".join(
            f"{req.vary} = {x:g}{unit} could not be meshed" for x, _ in failed.values()) + ")"
    if near:  # within the end's estimate: the plateau answer
        _, x, z, est = min(near)
        raise _Plateau(x, z, est, why)
    raise TargetUnreachableError(
        f"target {req.name} = {req.target:g} Ω is outside the reachable range of {req.vary} in [{lo:g}, {hi:g}]{unit} "
        f"({INNER_PRESET}){why}", reachable=span)


def synthesize(stackup: dict, structure: dict, settings: dict | None = None, *, laminates: dict | None = None,
               target: dict | None = None, vary: str | None = None, range: Sequence[float] | None = None) -> dict:
    """Find one dimension or the εr for a target impedance (z0 of a single line; zdiff or zodd of a pair): w, s (pairs),
    h, h_top (stripline), t, g (cpw, gcpw) or er, as ``vary`` names it. ``target`` is the impedance with its value in Ω, as
    ``{"z0": 50}``, and ``range`` the lowest and highest value of the search; the three are the keys of `structure.solve`,
    which may hold them instead. ``schema`` may be left out of the stackup and the structure.

    Returns the full `analyze()` result of the synthesized geometry at the requested preset with the
    `synthesis` block. Raises InvalidInputError, UnsupportedStructureError,
    TargetUnreachableError (with the reachable range), MeshError or SolverError. A budget or `maxiter` that runs
    out is not an error: `synthesis.converged = false` with a warning. The native libraries are loaded before the
    clock starts (`cuzo.mesh.prepare`), as in `analyze`. ``laminates`` is a laminate record (`cuzo.laminates.load`):
    synthesis does not accept a laminate-library material, and its refusal then states the record's printed values.
    """
    prepare()
    t0 = time.perf_counter()
    stackup, structure = completed(stackup, structure, target=target, vary=vary, range=range)
    settings = plain(settings)
    if isinstance(structure, dict) and "solve" not in structure:
        raise InvalidInputError("structure.solve", 'give the target and what to vary, as target={"z0": 50}, vary="w"')
    refuse_reference(stackup, SYNTHESIS_REFUSAL, laminates)  # synthesis is lossless
    from cuzo.synth.pairs import PairSearch, reported, request

    if isinstance(structure, dict) and structure.get("widths") is not None:
        raise UnsupportedStructureError("synthesis of three or four lines is not supported yet")
    resolved, _ = resolve_settings(settings)
    req = request(stackup, structure) or _request(stackup, structure)
    general = None if req.pair is None else req.pair.general
    if req.phase8 or req.cpw or general:  # the family's analysis budget: the final reserve and the total
        resolved, _ = resolve_settings(settings, phase8=req.phase8, cpw=req.cpw, budget_class=req.budget_class, general=general)
    p_final = resolve_settings({"preset": resolved["preset"]}, phase8=req.phase8, cpw=req.cpw,
                               budget_class=req.budget_class, general=general)[0]["budget"]["time_s"]  # the final analysis's reserve
    if req.analysis_s is not None and resolved["preset"] == "product":
        p_final = req.analysis_s
    caller_budget = (settings or {}).get("budget") or {}
    # the default search budget: per family at product, SEARCH_BUDGET_S at fine
    search_s = req.search_s if resolved["preset"] == "product" else SEARCH_BUDGET_S[resolved["preset"]]
    if caller_budget.get("time_s") is None:
        resolved["budget"]["time_s"] = search_s + p_final  # TIME_BUDGET_S for core-6
    total = resolved["budget"]["time_s"]
    reserve = total * p_final / (search_s + p_final)  # default proportion
    if req.tolerances is not None:  # the final analysis's band budget (its default when not given)
        resolved = with_band_default(resolved)
    digest = input_hash(stackup, structure, resolved)
    budget = {k: resolved["budget"][k] for k in ("max_nodes", "max_iterations")}
    # k = the caller's search budget / the default one = total / the default total (the default proportion), ≥ 1
    inner_scale = max(1.0, total / (search_s + p_final))
    search = (_Search if req.pair is None else PairSearch)(stackup, req, budget, t0 + total - reserve, inner_scale=inner_scale)
    warnings: list[str] = list(req.warnings)
    converged, iterations, x0, seed, bracket = True, 0, None, None, None
    try:
        if req.band is not None:
            _exclude_band(search, warnings)
            req = search.req
        x0, seed, start_warnings = _start(search)
        warnings += start_warnings
        a, fa, b, fb = _bracket(search, x0, warnings)
        bracket = [a, b]
        if fa == 0 or fb == 0:
            x = a if fa == 0 else b
        else:
            # The ends are evaluated again as the root search starts. An end within the mesh noise of the target can then change
            # its sign on another mesh: the values that made the bracket are used in that case.
            ga, gb = search.g(a), search.g(b)
            if ga * gb > 0:
                ga, gb = fa, fb
            ends = {a: ga, b: gb}
            x, info = brentq(lambda v: ends[v] if v in ends else search.g(v), a, b, xtol=ROOT_XTOL * min(a, b),
                             maxiter=MAXITER, full_output=True, disp=False)
            iterations = info.iterations
            if not info.converged:
                converged = False
                warnings.append(f"root search stopped at maxiter ({MAXITER}) before xtol was met")
    except _Plateau as p:  # the range end within its estimate of the target, returned as converged
        x = p.x
        warnings.append(f"target {req.name} = {req.target:g} Ω lies beyond the plateau of {req.name} in {req.vary} "
                        f"(range [{req.lo:g}, {req.hi:g}]{req.unit}): the range end {req.vary} = {x:g}{req.unit} gives {p.z:.6g} Ω "
                        f"({INNER_PRESET}), within its estimate ({p.est * p.z:.3g} Ω) of the target, so that end is "
                        f"returned (plateau answer){p.why}")
        logger.warning("synthesis: %s", warnings[-1])
    except (_OutOfTime, _Unconverged) as exc:
        converged = False
        if isinstance(exc, _Unconverged):
            warnings.append(f"the inner evaluation at {req.vary} = {exc.x:g}{req.unit} did not converge ({exc.reason}); it is "
                            "not used, the search stopped there and the final analysis uses the closest valid point")
        else:
            warnings.append(f"time budget of the search ({total - reserve:g} s: {total:g} s less the {reserve:g} s "
                            "reserved for the final analysis) exhausted; the final analysis uses the best point found")
        logger.warning("synthesis: %s", warnings[-1])
        if search.records:
            lo_b, hi_b = bracket if bracket is not None else (req.lo, req.hi)
            inside = [rec for rec in search.records if lo_b <= rec[0] <= hi_b] or search.records
            x = min(inside, key=lambda rec: abs(rec[1] - req.target))[0]
        else:  # no analysis fitted into the budget: the starting point
            x = x0 if x0 is not None else min(max(req.seed or math.sqrt(req.lo * req.hi), req.lo), req.hi)
            if req.groove is not None and req.groove[0] < x < req.groove[1]:
                x = req.band[1]  # never a final geometry inside the groove band
    band_budget = {"band_time_s": resolved["budget"]["band_time_s"]} if "band_time_s" in resolved["budget"] else {}
    final_settings = {"preset": resolved["preset"], "budget": {**budget, "time_s": reserve, **band_budget}}
    final_stackup, final_structure = search.inputs(x)
    if req.tolerances is not None:
        final_structure = {**final_structure, "tolerances": req.tolerances}
    of_target = {} if req.pair is None else {"band_of": req.name}  # a pair solved whole: the band of the target's quantity
    final = solve(final_stackup, final_structure, final_settings, **of_target).result
    achieved = final["outputs"][TARGETS[req.name]] if req.pair is None else reported(final, req.name)[0]
    logger.debug("synthesis: %s = %.6g%s, %s %.6g Ω, %d fresh + %d morphed evaluations, %d Brent iterations, %.3f s",
                 req.vary, x, req.unit, req.name, achieved, search.fresh_count, search.morphed_count, iterations,
                 time.perf_counter() - t0)
    return python_numbers({
        **final,
        "input_hash": digest,
        "settings": resolved,
        "synthesis": {
            "varied": req.vary,
            "value": x,
            "target": {req.name: req.target},
            "achieved": achieved,
            "deviation": (achieved - req.target) / req.target,
            "root_tol": ROOT_XTOL,
            "iterations": iterations,
            "evaluations": search.fresh_count + search.morphed_count,
            "seed": seed,
            "bracket": bracket,
            "converged": converged,
            "warnings": warnings,
        },
    })

