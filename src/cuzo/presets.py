"""Settings validation, defaults and the solver parameters of each preset.

Each value's basis is stated where it is set. Missing budget fields take the preset defaults, so the
resolved settings (and the input hash) are the same whether a default is given or not.
"""

from dataclasses import dataclass
from typing import Any

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import check_keys, number, one_of, require_dict

PRESETS = ("product", "fine")
DEFAULT_PRESET = "product"
_BUDGET_KEYS = ("max_nodes", "max_iterations", "time_s", "band_time_s")
OPEN_METHODS = ("a",)  # open-boundary truncation estimate: "a", the growing box with the half-gap bracket
OPEN_SCHEDULES = ("double", "jump")  # open-box growth schedule: one doubling per box, or several doublings at once


@dataclass(frozen=True)
class Preset:
    # Adaptive loop
    order: int
    theta: float
    safety: float
    err_tol: float  # relative, on est(Z0)
    param_tol: float  # relative change of Z0 between levels
    budget: dict  # default max_nodes / max_iterations / time_s (None: no limit)
    # Stripline initial mesh and side walls, × plane spacing b
    h_max_per_b: float
    h_corner_per_b: float  # at trace corners / strip edges (singularity grading; thin traces: local-feature-size bound)
    grade_dist_per_b: float
    side_margin_per_b: float
    # Open structures (microstrip): growing bracketed box, × L = max(h + t, conductor width).
    # The growing bracketed box was chosen by an open-boundary study on 12 surface-microstrip cases (singles and
    # pairs) and an exact wire over ground. margin, growth, hmax_per_margin and trunc_fraction were set before any
    # measurement; that study used them unchanged and met its accuracy, mesh-size and time rules with them, which is
    # their basis. max_boxes is a safety cap the study never reached.
    open_margin_per_l: float = 5.0  # initial wall distance from the conductors (used unchanged by the open-box study)
    open_growth: float = 2.0  # margin factor per new box (used unchanged by the open-box study)
    open_hmax_per_margin: float = 0.5  # far-field element size of the initial mesh (used unchanged by the study)
    open_trunc_fraction: float = 0.5  # grow the box when truncation alone reaches this × err_tol (used by the study)
    open_max_boxes: int = 12  # safety cap when no budget is set (never reached in the study)
    open_method: str = "a"  # "a": the growing bracketed box with the half-gap truncation estimate
    # "jump" (the default) grows a box by 2^j doublings at once, j from the box's half-gap (adapt/domain.py
    # `jump_doublings`); "double" grows it by one doubling per box.
    open_schedule: str = "jump"
    # Solve a mirror-symmetric cross-section on its half (single line: magnetic wall; pair: odd and even mode
    # separately); False keeps the full domain (used to check the half against the full solve).
    symmetry: bool = True
    # Coated microstrip on a mesh of at least this many nodes marks with the larger θ and bisects the marked elements
    # this many times (adapt/loop.py `large_nodes`). There the mask's thin layers make the mesh large while 10 to 150
    # elements hold 60 % of the error indicator: with θ alone such runs took 4 to 10 levels that each added under 1 %
    # nodes. The size: just below the smallest mesh of those runs (4.6 k nodes) and above the stored synthesis and
    # tolerance-band calls' (2.7 k). θ and the bisections: the least total work, the node count summed over the levels,
    # among five candidates on a drawn set of 13 coated pairs of two widths (half the work of θ alone).
    coated_large_nodes: int = 4000
    coated_large_theta: float = 0.8
    coated_large_bisections: int = 2

    def __post_init__(self) -> None:
        if self.open_method not in OPEN_METHODS:
            raise InvalidInputError("preset.open_method", f"must be one of {OPEN_METHODS}, not {self.open_method!r}")
        if self.open_schedule not in OPEN_SCHEDULES:
            raise InvalidInputError("preset.open_schedule", f"must be one of {OPEN_SCHEDULES}, not {self.open_schedule!r}")


# order, theta, safety: P2, Dörfler θ = 0.6 and the residual estimator's safety factor F = 1/21.5, fixed together after
# a study of estimators and refinement strategies; F is calibrated on zero-thickness stripline tuning cases (smallest
# effectivity 21.58). The initial-mesh sizes are those that study used. Side walls at 1.5·b: Neumann and Dirichlet
# walls agree within 0.05 % there on the tuning cases.
_COMMON = dict(order=2, theta=0.6, safety=1 / 21.5,
               h_max_per_b=0.2, h_corner_per_b=0.05, grade_dist_per_b=0.5,
               side_margin_per_b=1.5)

PRESET_VALUES = {
    # Fine targets ≤ 0.1 % on exact cases: stop at est ≤ 0.05 % (factor 2 margin). Time budget 30 s: about 13× the
    # slowest measured fine case (2.36 s), so it bounds adversarial inputs without affecting measured ones.
    "fine": Preset(err_tol=5e-4, param_tol=5e-4, budget={"max_nodes": None, "max_iterations": None, "time_s": 30.0}, **_COMMON),
    # Chosen by a product-preset study on the tuning cases (P1 / P2 × five tolerances): P2 with
    # err_tol = param_tol = 1e-3 is the only candidate that converges within half the accuracy target with est ≥ error
    # on every case and has a warm median of at most 2 s per case. Time budget = the 2 s analysis target.
    "product": Preset(err_tol=1e-3, param_tol=1e-3, budget={"max_nodes": None, "max_iterations": None, "time_s": 2.0}, **_COMMON),
}


# Product time budget of the coated, embedded and multilayer families (`api.phase8_family`): measured, every
# reference coated / embedded / multilayer input converges at 4 s with no overrun. The core families (surface
# microstrip, symmetric and offset stripline; budget class "core-6") keep the preset's 2 s.
PHASE8_TIME_S = {"product": 4.0}
# Product time budget of cpw, from a budget sweep: the smallest measured budget at which every reference input of the
# family converges with zero overruns (cpw singles 3 s, pairs 4 s, so 4 s). gcpw keeps the preset's 2 s (480 / 480 at
# 2 s).
CPW_TIME_S = {"product": 4.0}
# Product time budget per budget class (`api.budget_class`), overriding PHASE8_TIME_S for that class: values chosen by
# the same rule (the smallest measured budget on a ladder of budgets at which every reference input of the class
# converges with zero overruns), within caps of 12 s for coated_ms and 16 s for layered_ms. Every other class keeps
# PHASE8_TIME_S / CPW_TIME_S / the preset.
CLASS_TIME_S = {"coated_ms": {"product": 8.0}, "layered_ms": {"product": 12.0}}  # coated 8 s;
# layered 12 s: the ladder's next step after 8 s, which fails the rule in fresh processes; 12 s is confirmed in fresh
# processes.
# Product time budget of a broadside pair, a pair of two different traces and three or four traces, per family: the
# time each family's warm 95th percentile is held to, set from untimed pilot runs at generous budgets on the ladder
# 2, 3, 4, 6, 8, 12, 16 s, doubled past 16 s; in a timed run on an idle machine every section of these families
# converged within it. Where the input's own default is larger (several slabs on a side), that one applies, so no
# default is lower than a single line's of the same cross-section.
GENERAL_TIME_S = {"product": {
    ("broadside", "broadside_sl"): 2.0,
    ("pair", "sym_sl"): 16.0, ("pair", "offset_sl"): 2.0, ("pair", "surface_ms"): 4.0, ("pair", "coated_ms"): 64.0,
    ("pair", "embedded_ms"): 4.0, ("pair", "cpw"): 12.0, ("pair", "gcpw"): 3.0,
    ("lines", "sym_sl"): 16.0, ("lines", "offset_sl"): 6.0, ("lines", "surface_ms"): 8.0, ("lines", "coated_ms"): 64.0,
    ("lines", "embedded_ms"): 12.0, ("lines", "cpw"): 32.0, ("lines", "gcpw"): 16.0,
}}


# The time limit (s) of an analysis with its refinement for a pair's mutual terms (`settings.mutual_refine`), where the caller
# gives no `budget.time_s`: about three times the slowest of 58 measured weakly coupled pairs. The first analysis keeps its
# own default, and the limit used is in the result; it is no part of the resolved settings, so `input_hash` is unchanged.
MUTUAL_TIME_S = 60.0


# Default tolerance-band budget, s (`settings.budget.band_time_s`): above the largest measured whole tolerance
# request, 32.6 s. Applied only to a request with `structure.tolerances` (`with_band_default`), so the resolved
# settings and `input_hash` of every other request are unchanged; and only at the product preset: a fine band can
# exceed 60 s by construction, so fine has no band budget.
DEFAULT_BAND_TIME_S = 60.0
BAND_DEFAULT_PRESETS = ("product",)


def with_band_default(resolved: dict) -> dict:
    """``resolved`` with `budget.band_time_s` = `DEFAULT_BAND_TIME_S` unless the caller set one, at a preset in
    `BAND_DEFAULT_PRESETS` (a request with tolerances)."""
    if "band_time_s" in resolved["budget"] or resolved["preset"] not in BAND_DEFAULT_PRESETS:
        return resolved
    return {**resolved, "budget": {**resolved["budget"], "band_time_s": DEFAULT_BAND_TIME_S}}


def resolve_settings(settings: Any, phase8: bool = False, cpw: bool = False,
                     budget_class: str | None = None, general: tuple[str, str] | None = None) -> tuple[dict, list[str]]:
    """Validate ``settings`` and fill defaults; return (resolved settings, warnings). ``phase8``: the input is of a
    coated, embedded or multilayer family (`api.phase8_family`), whose default product time budget is `PHASE8_TIME_S`;
    ``cpw``: the input resolves to family cpw, default `CPW_TIME_S`; ``budget_class`` (`api.budget_class`): a class in
    `CLASS_TIME_S` takes its value there for such an input (a substrate split into slabs of one εr is not one);
    ``general`` (`api.general_kind`): (kind, family) of a broadside pair, a pair of two different traces or three or
    four traces, whose default is the larger of `GENERAL_TIME_S` and the above. A caller's ``budget.time_s``
    overrides any of these, as any default."""
    s = {} if settings is None else require_dict(settings, "settings")
    check_keys(s, "settings", set(), {"preset", "budget", "mutual_refine", "width_check", "roughness_check", "one_mesh"})
    preset = one_of(s.get("preset", DEFAULT_PRESET), "settings.preset", PRESETS)
    budget = dict(PRESET_VALUES[preset].budget)
    if phase8 and preset in PHASE8_TIME_S:
        budget["time_s"] = PHASE8_TIME_S[preset]
    if cpw and preset in CPW_TIME_S:
        budget["time_s"] = CPW_TIME_S[preset]
    if phase8 and budget_class in CLASS_TIME_S and preset in CLASS_TIME_S[budget_class]:
        budget["time_s"] = CLASS_TIME_S[budget_class][preset]
    if general is not None and general in GENERAL_TIME_S.get(preset, {}):
        budget["time_s"] = max(budget["time_s"], GENERAL_TIME_S[preset][general])
    if "budget" in s:
        b = require_dict(s["budget"], "settings.budget")
        check_keys(b, "settings.budget", set(), set(_BUDGET_KEYS))
        for key in ("max_nodes", "max_iterations"):
            if b.get(key) is not None:
                v = b[key]
                if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
                    raise InvalidInputError(f"settings.budget.{key}", "must be a positive integer")
                budget[key] = v
        if b.get("time_s") is not None:
            t = number(b["time_s"], "settings.budget.time_s")
            if t <= 0:
                raise InvalidInputError("settings.budget.time_s", "must be > 0")
            budget["time_s"] = t
        if b.get("band_time_s") is not None:  # tolerance-band budget; only when given
            t = number(b["band_time_s"], "settings.budget.band_time_s")
            if t <= 0:
                raise InvalidInputError("settings.budget.band_time_s", "must be > 0")
            budget["band_time_s"] = t
    out = {"preset": preset, "budget": budget}
    if "mutual_refine" in s:  # opt-in refinement for the mutual terms; absent from the resolved settings otherwise
        if not isinstance(s["mutual_refine"], bool):
            raise InvalidInputError("settings.mutual_refine", "must be true or false")
        out["mutual_refine"] = s["mutual_refine"]
    if "width_check" in s:  # the return-width mark on request (off by default), for a lossy call with conductor
        # loss only; absent from the resolved settings otherwise
        if not isinstance(s["width_check"], bool):
            raise InvalidInputError("settings.width_check", "must be true or false")
        out["width_check"] = s["width_check"]
    if "one_mesh" in s:  # one conductor mesh across the frequencies on request, for a lossy call with conductor loss
        # only; absent from the resolved settings otherwise
        if not isinstance(s["one_mesh"], bool):
            raise InvalidInputError("settings.one_mesh", "must be true or false")
        out["one_mesh"] = s["one_mesh"]
    if "roughness_check" in s:  # the rough path's interpolation check on request, for a lossy call with roughness
        # only; absent from the resolved settings otherwise
        if not isinstance(s["roughness_check"], bool):
            raise InvalidInputError("settings.roughness_check", "must be true or false")
        out["roughness_check"] = s["roughness_check"]
    return out, []


def preset(resolved: dict) -> Preset:
    return PRESET_VALUES[resolved["preset"]]
