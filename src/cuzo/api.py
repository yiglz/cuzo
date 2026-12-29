"""Public API: ``analyze``.

Flow: validate → detect the family and resolve the geometry (µm) → convert µm → m (the
single physical unit conversion) → regions → adaptive loop
(mesh, P2 solves with εr and εr = 1, error estimate, bisection) → side-wall bracket →
C, C0 → line parameters with a per-quantity error estimate → ``result-v0``.
"""

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial, wraps

import numpy as np

from cuzo import __version__
from cuzo.adapt.domain import adapt_growing
from cuzo.adapt.loop import AdaptResult, AdaptSettings, adapt, apply_bracket, node_limit
from cuzo.adapt.truncation import WallBracket, dirichlet_wall_capacitances
from cuzo.errors import InvalidInputError, MeshError, NativeMeshError, UnsupportedStructureError
from cuzo.extract.general import general_line
from cuzo.extract.lines import single_line
from cuzo.extract.modal import mutual_estimate, odd_mode, symmetric_pair
from cuzo.geometry.builder import (BroadsideSI, CoplanarSI, MaskSI, MicrostripSI, StriplineSI, build_broadside,
                                       build_broadside_half, build_coplanar, build_coplanar_half, build_microstrip,
                                       build_microstrip_half, build_stripline, build_stripline_half,
                                       build_stripline_half_line, mirror_symmetric, y_mirror_symmetric)
from cuzo.geometry._fields import plain, python_numbers
from cuzo.geometry.copper_faces import CopperFaces, place
from cuzo.geometry.extremes import extreme_length, farthest_length
from cuzo.geometry.families import resolve
from cuzo.geometry.stackup import validate_stackup
from cuzo.geometry.structure import validate_structure
from cuzo.hashing import input_hash
from cuzo.inputs import completed
from cuzo.laminates import BAND_REFUSAL, LOSSLESS_REFUSAL, refuse_reference
from cuzo.mesh import prepare
from cuzo.mesh.base import GROUND, MeshSettings, Problem2D
from cuzo.mesh.first_size import first_mesh_nodes
from cuzo.mesh.gmsh_backend import MeshCache
from cuzo.presets import MUTUAL_TIME_S, preset, resolve_settings, with_band_default

logger = logging.getLogger(__name__)

_UM = 1e-6  # m per µm (SI definition of the micrometre)


def resolved_si(r, split: tuple = ()) -> StriplineSI | MicrostripSI | CoplanarSI:
    """The resolved geometry (µm, `families.ResolvedStripline`) in SI, as ``analyze()`` builds it: StriplineSI for
    sym_sl / offset_sl, MicrostripSI for surface_ms, coated_ms, embedded_ms (slabs, cover, mask), CoplanarSI for
    cpw / gcpw. The one unit conversion of the API; also used by scripts that rebuild `analyze()`'s meshes."""
    s_si = None if r.s is None else r.s * _UM
    w_top_si = None if r.w_top == r.w else r.w_top * _UM  # a trapezoid; None: the rectangle
    slabs = lambda v: None if v is None else tuple((d * _UM, er) for d, er in v)  # noqa: E731
    w2_si = None if r.w2 is None else r.w2 * _UM  # a pair of two widths: the second trace
    w_top2_si = None if r.w2 is None or r.w_top2 == r.w2 else r.w_top2 * _UM
    more = tuple((gap * _UM, w * _UM, None if wt == w else wt * _UM) for gap, w, wt in r.more)  # three or four traces
    if r.family == "broadside_sl":  # the trace on the signal layer is net 1; the builder takes them lower, upper
        first, other = (r.w, r.t), (r.w if r.w2 is None else r.w2, r.t if r.t2 is None else r.t2)
        (wl, tl), (wu, tu) = (first, other) if r.signal_lower else (other, first)
        return BroadsideSI(w=wl * _UM, t=tl * _UM, h=r.h * _UM, h_mid=r.h_mid * _UM, h_top=r.h_top * _UM,
                           er_below=r.er_below, er_above=r.er_above, er_fill=r.er_fill, slabs_mid=slabs(r.mid),
                           slabs_below=slabs(r.below), slabs_above=slabs(r.above),
                           lower_net=1 if r.signal_lower else 2, upper_net=2 if r.signal_lower else 1,
                           w_upper=None if wu == wl else wu * _UM, t_upper=None if tu == tl else tu * _UM,
                           er_fill_upper=r.er_fill_upper, dx=r.dx * _UM)
    if r.family in ("sym_sl", "offset_sl"):
        return StriplineSI(w=r.w * _UM, t=r.t * _UM, h=r.h * _UM, h_top=r.h_top * _UM,
                           er_below=r.er_below, er_above=r.er_above, er_fill=r.er_fill, s=s_si, w_top=w_top_si,
                           slabs_below=slabs(r.below), slabs_above=slabs(r.above), split=split, w2=w2_si,
                           w_top2=w_top2_si, more=more)
    if r.family in ("cpw", "gcpw"):  # coplanar grounds
        return CoplanarSI(w=r.w * _UM, t=r.t * _UM, h=r.h * _UM, er_sub=r.er_below, er_fill=r.er_fill, g=r.g * _UM,
                          plane=r.family == "gcpw", s=s_si, w_gnd=None if r.w_gnd is None else r.w_gnd * _UM,
                          w_top=w_top_si, w2=w2_si, w_top2=w_top2_si, more=more)
    if r.family in ("surface_ms", "coated_ms", "embedded_ms"):
        mask = None if r.mask is None else MaskSI(r.mask.on_substrate * _UM, r.mask.on_trace * _UM,
                                                  r.mask.on_side * _UM, r.mask.between_traces * _UM, r.mask.er)
        return MicrostripSI(w=r.w * _UM, t=r.t * _UM, h=r.h * _UM, er_sub=r.er_below, er_fill=r.er_fill, s=s_si,
                            w_top=w_top_si, slabs_below=slabs(r.below), cover=slabs(r.above), mask=mask, split=split,
                            w2=w2_si, w_top2=w_top2_si, more=more)
    raise UnsupportedStructureError(f"analysis of '{r.family}' is not supported yet")


def stripline_meshing(g: StriplineSI | BroadsideSI, p) -> tuple[float, MeshSettings, MeshSettings]:
    """(side margin, initial mesh settings of the full domain, of the symmetry halves) for stripline at preset p.

    The full domain and the halves use the same settings: the local-feature-size bound of the mesher covers
    the narrow half gap and the trace thickness. Used by `analyze()` and by the mesh-quality check of the
    reference cases, so both mesh the same way.
    """
    margin = p.side_margin_per_b * g.b
    initial = MeshSettings(h_max=p.h_max_per_b * g.b, h_corner=p.h_corner_per_b * g.b, grade_dist=p.grade_dist_per_b * g.b)
    return margin, initial, initial


def microstrip_meshing(gm: MicrostripSI | CoplanarSI, p) -> tuple[float, Callable[[float, bool], MeshSettings]]:
    """(first open-box margin, initial mesh settings as a function of (margin, half)) for surface microstrip at
    preset p; full domain and halves alike (see `stripline_meshing`). Used by `analyze()` and by the mesh-quality
    check of the reference cases. Coplanar lines use it unchanged with their footprint (`CoplanarSI.footprint`): the
    box walls stand the margin beyond the gap-facing ground edge (wide grounds) or the outer ground edge (finite
    w_gnd)."""
    size = max(gm.length_scale, 2 * gm.footprint)
    corner = p.h_corner_per_b * gm.length_scale

    def init(m: float, half: bool = False) -> MeshSettings:
        return MeshSettings(h_max=p.open_hmax_per_margin * m, h_corner=corner, grade_dist=m)
    return p.open_margin_per_l * size, init


@dataclass
class _Part:
    """One solved domain (the full cross-section, or one symmetry half) on its last level, bracketed."""

    c: np.ndarray
    c0: np.ndarray
    est: dict[str, float]
    converged: bool
    warnings: list[str]
    levels: int
    nodes: int
    run: AdaptResult | None = None  # kept for synthesis (mesh morphing); not read here
    problem: Problem2D | None = None
    margin: float = 0.0  # side margin (stripline) or box margin (microstrip) of ``problem``, m
    rel: dict | None = None  # per mode (δC/C, δC0/C0), discretisation + truncation (the mutual-term estimate)


def _finish(run, problem: Problem2D, order: int, margin: float = 0.0) -> _Part:
    last = run.levels[-1]
    if last.c_walls is None:  # stopped by a budget before a bracketed level: bracket the last one
        apply_bracket(last, *dirichlet_wall_capacitances(run.mesh, problem, order))
    # Side walls: midpoint of the Neumann and Dirichlet results; the estimate is the total.
    return _Part(last.c_reported, last.c0_reported, dict(last.est), run.converged, list(run.warnings),
                 len(run.levels), last.nodes, run, problem, margin,
                 last.rel_total if last.rel_disc is not None else None)


def _pair_halves(run_half: Callable[[str, AdaptSettings], _Part], s: AdaptSettings, odd_only: bool = False):
    """Odd and even mode of a symmetric pair on the half domain x ≥ 0.

    The half-domain capacitance of the trace is the mode capacitance (C_odd = C11 − C12 with an electric
    wall, C_even = C11 + C12 with a magnetic wall), so the Maxwell matrix is C11 = (C_even + C_odd)/2,
    C12 = (C_even − C_odd)/2, and `symmetric_pair` gives every output as for the full domain. Time budget:
    the odd mode runs first with half of it, the even mode with all that remains; node and iteration
    budgets apply to each half. Estimates are relative, per mode: Zodd and
    εeff_odd take the odd run's Z0 and εeff estimates, Zeven and εeff_even the even run's. Zdiff = 2·Zodd and
    Zcomm = Zeven/2 in value, with the same relative estimate as their mode (Zdiff's is Zodd's, Zcomm's is Zeven's); a pair
    delay's estimate is half its mode's εeff estimate.

    ``odd_only`` (synthesis inner evaluations for Zdiff / Zodd): the odd
    mode alone, with the same half of the time budget, so it is the odd run of the full analysis; C and C0 are
    then the odd half's 1×1 matrices (C_odd, C0_odd).
    """
    t_start = time.perf_counter()
    parts = {}
    for k, mode in enumerate(("odd",) if odd_only else ("odd", "even")):
        sk = s
        if s.time_s is not None:
            remaining = max(s.time_s - (time.perf_counter() - t_start), 1e-9)  # 1e-9 s: keeps it positive (guard)
            sk = replace(s, time_s=remaining / (2 - k))  # odd: half of it; even: all that remains
        parts[mode] = run_half(mode, sk)
    po = parts["odd"]
    if odd_only:
        eo = po.est["eps_eff"]
        est = {"z_odd": po.est["z0"], "z_diff": po.est["z0"], "eps_eff_odd": eo,
               "delay_odd_s_per_m": 0.5 * eo, "delay_odd_ps_per_mm": 0.5 * eo}
        return po.c, po.c0, est, [("odd mode: ", po)]
    pe = parts["even"]

    def maxwell(c_odd: float, c_even: float) -> np.ndarray:
        return np.array([[c_even + c_odd, c_even - c_odd], [c_even - c_odd, c_even + c_odd]]) / 2

    c = maxwell(float(po.c[0, 0]), float(pe.c[0, 0]))
    c0 = maxwell(float(po.c0[0, 0]), float(pe.c0[0, 0]))
    eo, ee = po.est["eps_eff"], pe.est["eps_eff"]
    est = {"z_odd": po.est["z0"], "z_even": pe.est["z0"], "z_diff": po.est["z0"], "z_comm": pe.est["z0"],
           "eps_eff_odd": eo, "eps_eff_even": ee,
           "delay_odd_s_per_m": 0.5 * eo, "delay_odd_ps_per_mm": 0.5 * eo,
           "delay_even_s_per_m": 0.5 * ee, "delay_even_ps_per_mm": 0.5 * ee}
    return c, c0, est, [("odd mode: ", po), ("even mode: ", pe)]


_ODD_KEYS = frozenset({"z_odd", "z_diff", "eps_eff_odd", "delay_odd_s_per_m", "delay_odd_ps_per_mm"})
_EVEN_KEYS = frozenset({"z_even", "z_comm", "eps_eff_even", "delay_even_s_per_m", "delay_even_ps_per_mm"})


def _converged_by_output(est: dict[str, float], kinds: tuple[str, ...], parts: list[_Part]) -> dict[str, bool]:
    """`quality.converged_by_output`: for every key of
    `est_error_by_output`, the `converged` flag of the solved part its estimate comes from. A single part ("line",
    "full", or the odd half alone): every key from it. A pair ("odd", "even"): the odd half's keys and the even
    half's keys as `_pair_halves` assigns their estimates. A key no part owns raises (never a silent default)."""
    if len(parts) == 1:
        return {k: parts[0].converged for k in est}
    conv = dict(zip(kinds, (pt.converged for pt in parts)))
    out = {}
    for k in est:
        if k in _ODD_KEYS:
            out[k] = conv["odd"]
        elif k in _EVEN_KEYS:
            out[k] = conv["even"]
        else:
            raise ValueError(f"estimate key {k!r} belongs to no solved part")
    return out


@dataclass(frozen=True)
class Solved:
    """``analyze()``'s result with what synthesis reuses: the SI geometry and the solved
    parts, labelled "line" (single-line half), "odd" / "even" (pair halves), "broadside" (the half holding both traces of
    a broadside pair) or "full" (no symmetry half)."""

    result: dict
    geometry: StriplineSI | MicrostripSI
    parts: tuple[tuple[str, _Part], ...]


def half_problem(g: StriplineSI | MicrostripSI, kind: str, margin: float) -> Problem2D:
    """The symmetry-half problem ``analyze()`` builds for part ``kind`` ("line", "odd", "even") with ``margin``
    (stripline: the side margin; microstrip: the box margin, sideways and on top)."""
    if isinstance(g, StriplineSI):
        return build_stripline_half_line(g, margin) if kind == "line" else build_stripline_half(g, margin, kind)
    if isinstance(g, CoplanarSI):  # coplanar half
        return build_coplanar_half(g, margin, margin, "even" if kind == "line" else kind)
    return build_microstrip_half(g, margin, margin, "even" if kind == "line" else kind)


def fresh_half(g: StriplineSI | MicrostripSI, kind: str, p, s: AdaptSettings) -> _Part:
    """A fresh adaptive solve of one symmetry half of ``g`` at preset ``p``, built and meshed as ``analyze()`` does
    (stripline: side margin p.side_margin_per_b·b, the half-domain initial mesh; microstrip: the growing box).
    Used by the tolerance analysis for a corner that cannot be morphed."""
    if isinstance(g, StriplineSI):
        margin, _, initial_half = stripline_meshing(g, p)
        problem = half_problem(g, kind, margin)
        run = adapt(problem, initial_half, s, bracket=WallBracket(problem, p.order))
        return _finish(run, problem, p.order, margin)
    grow = partial(adapt_growing, jump=p.open_schedule == "jump")
    margin0, init = microstrip_meshing(g, p)
    run, problem, box_margin, box_warnings = grow(
        lambda m: half_problem(g, kind, m), lambda m: init(m, True), margin0, p.open_growth,
        replace(s, trunc_fraction=p.open_trunc_fraction), p.order, p.open_max_boxes)
    run.warnings.extend(box_warnings)
    return _finish(run, problem, p.order, box_margin)


def solve(stackup: dict, structure: dict, settings: dict | None = None, odd_only: bool = False, *, split: tuple = (),
          band_of: str | None = None) -> Solved:
    """``analyze()`` with its geometry and solved parts kept (used by ``synthesize``).

    ``odd_only``: for a pair solved by symmetry halves, only the odd half is solved (as in the full analysis), and
    the result carries only the odd-mode outputs (z_odd, z_diff, eps_eff_odd, the odd delays) and their estimates;
    an internal result for the synthesis search, never returned to a caller. Ignored
    for a single line or a pair solved on the full domain. ``split``: slab groups kept apart from equal-εr neighbours.
    ``band_of``: the target whose tolerance band a pair solved whole gets (`synth.pairs`; None: Zdiff)."""
    keep: list[Solved] = []
    analyze(stackup, structure, settings, _keep=keep, _odd_only=odd_only, _split=split, _band_of=band_of)
    return keep[0]


def _sides_after_merge(slabs) -> int:
    """Number of slabs once equal-εr neighbours are merged (the builder's merge)."""
    if not slabs:
        return 1
    return 1 + sum(1 for (_, a), (_, b) in zip(slabs, slabs[1:]) if a != b)


def phase8_family(r) -> bool:
    """A coated, embedded or multilayer family for the default product time budget: coated_ms (a mask of non-zero
    thickness), embedded_ms (a cover), or a side with several slabs after merging equal-εr neighbours (layered
    microstrip or stripline). A substrate split into slabs of one εr builds the core mesh and keeps its budget."""
    return r.family in ("coated_ms", "embedded_ms") or _sides_after_merge(r.below) > 1 or _sides_after_merge(r.above) > 1


def budget_class(r) -> str:
    """The product budget class of a resolved input (synthesis search budgets; analysis budgets,
    `presets.CLASS_TIME_S`): coated_ms (a mask), embedded_ms (a cover), cpw, gcpw by family; another cross-section
    with several slabs on a side: layered_ms (microstrip) or layered_sl (stripline); otherwise core-6 (surface
    microstrip, symmetric or offset stripline)."""
    if r.family in ("coated_ms", "embedded_ms", "cpw", "gcpw"):
        return r.family
    if getattr(r, "layered", False):
        return "layered_ms" if r.h_top is None else "layered_sl"
    return "core-6"


def general_kind(r) -> tuple[str, str] | None:
    """(kind, family) of a resolved input for its default product time budget (`presets.GENERAL_TIME_S`):
    "broadside" for a broadside pair, "lines" for three or four traces, "pair" for a pair of two different traces;
    None for a single line and a pair of alike edge-coupled traces, whose budgets are unchanged."""
    if r.family == "broadside_sl":
        return "broadside", r.family
    if r.more:
        return "lines", r.family
    if r.w2 is not None:
        return "pair", r.family
    return None


def _x_max(shape) -> float:
    return max(x for x, _ in shape.points) if hasattr(shape, "points") else shape.x1


def _coplanar_resolved(r, kinds, parts) -> dict:
    """cpw / gcpw only: g, w_gnd as given (null = "wide"), and for wide grounds the ground width of each solved
    part's final box in µm (the grounds reach its side walls). Empty for other families."""
    if r.g is None:
        return {}
    out = {"g": r.g, "w_gnd": r.w_gnd}
    if r.w_gnd is None:
        # µm, the right ground's gap-facing edge: beyond the right trace (the last of three or four)
        right = r.w / 2 if r.s is None else r.s / 2 + (r.w if r.w2 is None else r.w2) + sum(gp + w for gp, w, _ in r.more)
        inner = right + r.g
        widths = {}
        for kind, (_, pt) in zip(kinds, parts):
            x_wall = max(_x_max(c.shape) for c in pt.problem.conductors if c.net == GROUND)
            widths[kind] = x_wall / _UM - inner
        out["w_gnd_final"] = widths
    return out


NODES_PER_S = {0: 2e4, 100_000: 1e4}  # by node count: no first mesh is made faster; measured: up to 7e3 nodes/s, 2e3 above 1e5 nodes
OWN_LIMIT_FLOOR = 20_000  # a caller's lower node limit is applied to the mesh itself, which such a count makes in seconds


def _refuse_large(problem: Problem2D, init: MeshSettings, s: AdaptSettings, default_time_s: float, stackup: dict,
                  structure: dict) -> None:
    """`InvalidInputError` before gmsh is called when the first mesh is sure to be above the node limit, or so large that
    neither the call's time budget nor the preset's default is enough to make it; it names the length farthest from the
    others. A time budget below the default never refuses a call: its first level runs, and the result is not converged."""
    n = first_mesh_nodes(problem, init).nodes
    limit = node_limit(s)[0]
    own = s.max_nodes is not None
    allowed_s = max(s.time_s, default_time_s) if s.time_s is not None else math.inf
    late = n > allowed_s * max((k, v) for k, v in NODES_PER_S.items() if n >= k)[1]
    above = n > (max(limit, OWN_LIMIT_FLOOR) if own else limit)
    if not (above or late):
        return
    logger.debug("analyze: refused, a first mesh of at least %.0f nodes", n)
    count = f"{float(f'{n:.2g}'):,.0f}".replace(",", " ")
    why = f"above the node limit of {limit}" if above else (
        f"more than {allowed_s:g} s allow; settings.budget.time_s sets a longer time")
    f = farthest_length(stackup, structure)
    if f is None or (own and above):
        raise InvalidInputError("settings.budget.max_nodes", f"the initial mesh has at least {count} nodes, {why}")
    raise InvalidInputError(f.path, f"{f.value:g} um beside the section's other lengths (about {f.typical:.3g} um) needs a first "
                                    f"mesh of at least {count} nodes, {why}")


def _too_extreme(stackup: dict, structure: dict) -> InvalidInputError | None:
    """The error that names the length no mesh can be made for, None when the call's lengths are within reach of each other."""
    f = extreme_length(stackup, structure)
    if f is None:
        return None
    return InvalidInputError(f.path, f"{f.value:g} um cannot be meshed beside the section's other lengths (about {f.typical:.3g} um)")


def _finite(x) -> bool:
    """No NaN and no infinity in the nested lists and dictionaries of ``x``."""
    if isinstance(x, dict):
        return all(_finite(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return all(_finite(v) for v in x)
    return not isinstance(x, float) or math.isfinite(x)


NOT_FINITE = "the result holds a value that is not finite; it is not converged"


def _guarded(run: Callable[..., dict]) -> Callable[..., dict]:
    """`analyze` with the native libraries loaded before any clock is read, the inputs completed (`inputs.completed`) as plain
    Python numbers and lists, an error that names the length where numbers too far apart broke the mesh or the arithmetic, no
    converged result that holds a value which is not finite, and plain Python numbers in the result."""
    @wraps(run)
    def call(stackup: dict, structure: dict, settings: dict | None = None, *, frequencies_hz: Sequence[float] | None = None,
             **internal) -> dict:
        prepare()
        stackup, structure = completed(stackup, structure, frequencies_hz=frequencies_hz)
        settings = plain(settings)
        try:
            result = run(stackup, structure, settings, **internal)
        except NativeMeshError:
            raise
        except (MeshError, ArithmeticError, ValueError) as exc:  # numbers too far apart for gmsh or for the arithmetic
            far = _too_extreme(stackup, structure)
            if far is None:
                raise
            raise far from exc
        if not _finite(result.get("points", result.get("outputs"))):  # never a converged result
            result["quality"]["converged"] = False
            result["quality"]["warnings"] = [*result["quality"]["warnings"], NOT_FINITE]
            for pt in result.get("points", ()):
                pt["converged"] = pt["converged"] and _finite(pt)
        return python_numbers(result)
    return call


@_guarded
def analyze(stackup: dict, structure: dict, settings: dict | None = None, *, laminates: dict | None = None,
            frequencies_hz: Sequence[float] | None = None,
            _keep: list | None = None, _odd_only: bool = False, _tol_scale: float = 1.0, _sink: list | None = None,
            _split: tuple = (), _hash_stackup: dict | None = None, _whole: bool = False,
            _band_of: str | None = None, _copper: CopperFaces | None = None) -> dict:
    """Analyse a single-ended line, an edge-coupled pair, or three or four traces side by side, of any supported family
    (symmetric or offset stripline; surface, coated or embedded microstrip; cpw; gcpw; several dielectric slabs per
    side), or a broadside-coupled stripline pair, adaptive P2. A pair whose two traces are alike (the section maps onto
    itself with the traces exchanged) has the odd and the even mode. A pair of two different traces and three or four
    traces are a general line (`extract.general`): its Maxwell matrices, modes, characteristic-impedance matrix and
    modal skew, with an estimate for each, and for a pair Zdiff and Zcm from the matrices.

    Raises InvalidInputError, UnsupportedStructureError, MeshError or SolverError.
    A budget that runs out is not an error: the result has
    ``converged = False`` and a warning. ``laminates`` is a laminate record (`cuzo.laminates.load`), read only by a call
    with a laminate-library material. ``_keep`` and ``_odd_only`` are internal (``solve``): the first receives
    the ``Solved`` record. ``_sink`` (internal, the lossy call) receives the ``Solved`` record of every
    analysis made, the returned one last, without changing what is computed (the mutual-term refinement included).
    ``_split`` (internal, the lossy call's split analysis): builder `split` groups that keep
    equal-εr slabs apart; () for every other call. ``_hash_stackup`` (internal, the lossy call with a laminate-library
    material): the stackup as given with the constructions it uses, hashed instead of the resolved one; None for every
    other call. ``_whole`` (internal): the whole section is solved even when a symmetry half applies. ``_copper``
    (internal, the lossy call with rough copper): the copper faces moved, the dielectrics in place
    (`geometry.copper_faces`); None for every other call.

    ``frequencies_hz`` (Hz) makes a lossy call, the same as `structure.solve.frequencies_hz`: it returns ``result-v1``
    (`cuzo.lossy`); without frequencies the call is the v0 call, unchanged. ``schema`` may be left out of the stackup and
    the structure: the current version is meant.

    The time budget bounds the analysis: the native libraries are loaded first (`cuzo.mesh.prepare`), before any
    clock is read, so a first call in a fresh installation spends its budget on the analysis, as every later call does.
    """
    t0 = time.perf_counter()
    resolved_settings, warnings = resolve_settings(settings)
    st = validate_structure(structure)
    if st.frequencies_hz is not None:
        from cuzo.lossy import analyze_lossy

        return analyze_lossy(stackup, structure, settings, laminates=laminates)
    # a laminate-library material only in a lossy call; nothing changes without one
    refuse_reference(stackup, BAND_REFUSAL if st.tolerances is not None else LOSSLESS_REFUSAL, laminates)
    r = resolve(validate_stackup(stackup), st)
    general = general_kind(r)
    if phase8_family(r) or r.family == "cpw" or general is not None:  # per-family default product time budget
        resolved_settings, warnings = resolve_settings(settings, phase8=phase8_family(r), cpw=r.family == "cpw",
                                                       budget_class=budget_class(r), general=general)
    if st.tolerances is not None:  # the default band budget; a request without tolerances is unchanged
        resolved_settings = with_band_default(resolved_settings)
    digest = input_hash(stackup if _hash_stackup is None else _hash_stackup, structure, resolved_settings)
    p = preset(resolved_settings)
    budget = resolved_settings["budget"]
    settings_adapt = AdaptSettings(
        order=p.order, estimator="residual", strategy="bisect", theta=p.theta, safety=p.safety,
        err_tol=p.err_tol * _tol_scale, param_tol=p.param_tol * _tol_scale, max_nodes=budget["max_nodes"],
        max_iterations=budget["max_iterations"], time_s=budget["time_s"], reserve_solves=1.0,  # one solve in reserve
        **(dict(large_nodes=p.coated_large_nodes, large_theta=p.coated_large_theta, large_bisections=p.coated_large_bisections)
           if r.family == "coated_ms" else {}))
    s_si = None if r.s is None else r.s * _UM
    w_top_si = None if r.w_top == r.w else r.w_top * _UM  # a trapezoid; None: the rectangle
    split = _split
    if st.tolerances is not None:  # every corner a valid input, before any evaluation
        from cuzo.synth.tolerance import resolve_tolerances, split_groups
        if whole := general is not None:
            from cuzo.synth.pairs import band_split, check_band
            edits = check_band(st.tolerances, (stackup, structure), r)
            split = band_split(r, st.tolerances)
        else:
            resolve_tolerances(st.tolerances, r)
            split = split_groups(r, st.tolerances)  # () unless an εr key targets one slab of a merged region
    to_check = [True]

    def check_first(problem: Problem2D, init: MeshSettings) -> None:  # once, before the first mesh
        if to_check:
            to_check.clear()
            default = resolve_settings({"preset": resolved_settings["preset"]}, phase8=phase8_family(r), cpw=r.family == "cpw",
                                       budget_class=budget_class(r), general=general)[0]
            _refuse_large(problem, init, settings_adapt, default["budget"]["time_s"], stackup, structure)

    def built(build: Callable[..., Problem2D], g, *args) -> Problem2D:  # the drawn section, or its copper moved
        problem = build(g, *args)
        return problem if _copper is None else place(problem, build(resolved_si(_copper.line), *args), _copper, _UM)

    pair = r.s is not None or r.family == "broadside_sl"
    alike = r.w2 is None and not r.more  # a pair of alike traces (a broadside pair: checked on its section below)
    if r.family == "broadside_sl":  # closed: planes at y = 0 and y = b, bracketed side walls
        g = resolved_si(r)
        margin, initial, _ = stripline_meshing(g, p)

        def closed(problem: Problem2D, s: AdaptSettings, init: MeshSettings = initial, mc: MeshCache | None = None) -> _Part:
            check_first(problem, init)
            return _finish(adapt(problem, init, s, bracket=WallBracket(problem, p.order),
                                 mesh_cache=mc), problem, p.order, margin)

        full_problem = built(build_broadside, g, margin, "neumann")
        # alike: the half turn about the section's centre exchanges the traces (with no offset, the mirror about the
        # mid-plane), checked on the built section
        alike = y_mirror_symmetric(full_problem, g.b, rotate=True)
        run_full = lambda s: closed(full_problem, s)  # noqa: E731
        run_half = lambda mode, s: closed(built(build_broadside_half, g, margin), s)  # noqa: E731
    elif r.family in ("sym_sl", "offset_sl"):  # closed: planes at y = 0 and y = b, bracketed side walls
        g = resolved_si(r, split)
        margin, initial, initial_half = stripline_meshing(g, p)

        cache = MeshCache() if r.s is not None else None  # the pair's halves share initial meshes

        def closed(problem: Problem2D, s: AdaptSettings, init: MeshSettings = initial, mc: MeshCache | None = None) -> _Part:
            check_first(problem, init)
            return _finish(adapt(problem, init, s, bracket=WallBracket(problem, p.order),
                                 mesh_cache=mc), problem, p.order, margin)

        full_problem = built(build_stripline, g, margin, "neumann")
        run_full = lambda s: closed(full_problem, s)  # noqa: E731
        run_half = lambda mode, s: closed(  # noqa: E731
            built(build_stripline_half_line, g, margin) if g.s is None else built(build_stripline_half, g, margin, mode), s,
            initial_half,
            cache)
    elif r.family in ("surface_ms", "coated_ms", "embedded_ms", "cpw", "gcpw"):  # open: growing bracketed box
        gm = resolved_si(r, split) if r.family not in ("cpw", "gcpw") else resolved_si(r)
        full, half_ = ((build_coplanar, build_coplanar_half) if isinstance(gm, CoplanarSI)
                       else (build_microstrip, build_microstrip_half))
        grow = partial(adapt_growing, jump=p.open_schedule == "jump")  # the growing bracketed box
        margin0, init = microstrip_meshing(gm, p)

        # the pair's halves share initial meshes
        cache = MeshCache() if r.s is not None else None

        def opened(make: Callable[[float], Problem2D], s: AdaptSettings, half: bool = False,
                   mc: MeshCache | None = None) -> _Part:
            check_first(make(margin0), init(margin0, half))
            run, problem, box_margin, box_warnings = grow(
                make, lambda m: init(m, half), margin0, p.open_growth, replace(s, trunc_fraction=p.open_trunc_fraction),
                p.order, p.open_max_boxes, **({"mesh_cache": mc} if mc is not None else {}))
            run.warnings.extend(box_warnings)
            return _finish(run, problem, p.order, box_margin)

        full_problem = built(full, gm, margin0, margin0)
        run_full = lambda s: opened(lambda m: built(full, gm, m, m), s)  # noqa: E731
        run_half = lambda mode, s: opened(lambda m: built(half_, gm, m, m, mode), s, True, cache)  # noqa: E731
    else:
        raise UnsupportedStructureError(f"analysis of '{r.family}' is not supported yet")
    # Symmetry halves: only when the full cross-section is checked
    # to be mirror-symmetric about x = 0, never assumed; otherwise, or with preset.symmetry off, the full domain.
    if _whole or not (p.symmetry and mirror_symmetric(full_problem)):
        part = run_full(settings_adapt)
        c, c0, est, parts = part.c, part.c0, part.est, [("", part)]
        kinds = ("full",)
    elif r.family == "broadside_sl":  # magnetic wall at x = 0 with both traces on it: C_full = 2 C_half, odd and even
        part = run_half("broadside", settings_adapt)  # modes from its 2 × 2 matrices; relative estimates unchanged
        c, c0, est, parts = 2 * part.c, 2 * part.c0, part.est, [("", part)]
        kinds = ("broadside",)
    elif r.s is None:  # single line: magnetic wall at x = 0, C_full = 2 C_half; relative estimates unchanged
        part = run_half("even", settings_adapt)
        c, c0, est, parts = 2 * part.c, 2 * part.c0, part.est, [("", part)]
        kinds = ("line",)
    else:
        c, c0, est, parts = _pair_halves(run_half, settings_adapt, _odd_only)
        kinds = ("odd",) if _odd_only else ("odd", "even")
    converged = all(pt.converged for _, pt in parts)
    quality_warnings = [f"{label}{w}" for label, pt in parts for w in pt.warnings]
    levels = sum(pt.levels for _, pt in parts)
    nodes = sum(pt.nodes for _, pt in parts)
    if not pair:
        outputs = {
            **single_line(float(c[0, 0]), float(c0[0, 0])),
            "z_odd": None, "z_even": None, "z_diff": None, "z_comm": None,
            "eps_eff_odd": None, "eps_eff_even": None,
            "delay_odd_s_per_m": None, "delay_even_s_per_m": None,
            "delay_odd_ps_per_mm": None, "delay_even_ps_per_mm": None,
            "c_matrix": None, "l_matrix": None,
        }
    elif len(kinds) == 1 and kinds[0] == "odd":  # odd half alone (``solve(odd_only=True)``): its outputs only
        outputs = odd_mode(float(c[0, 0]), float(c0[0, 0]))
    elif not alike:  # a general line: two different traces, or three or four traces
        outputs = {k: None for k in ("z0", "eps_eff", "c_pul", "c0_pul", "l_pul", "delay_ps_per_mm", "delay_s_per_m",
                                     "z_odd", "z_even", "eps_eff_odd", "eps_eff_even", "delay_odd_s_per_m",
                                     "delay_even_s_per_m", "delay_odd_ps_per_mm", "delay_even_ps_per_mm")}
        general, general_est = general_line(c, c0, parts[0][1].rel)
        outputs.update(general)
        est = general_est["by_output"]
    else:  # symmetric pair; single-line fields stay null
        outputs = {
            "z0": None, "eps_eff": None, "c_pul": None, "c0_pul": None, "l_pul": None,
            "delay_ps_per_mm": None, "delay_s_per_m": None,
            **symmetric_pair(c, c0),
        }
    logger.debug("analyze: %s%s, %d levels, %d nodes, est %.2e, %.3f s", r.family, " pair" if pair else "",
                 levels, nodes, max(est.values()), time.perf_counter() - t0)
    result = {
        "schema": "result-v0",
        "input_hash": digest,
        "family": r.family,
        "coupled": pair,
        "geometry_resolved": {"w": r.w, "w_top": r.w_top, "t": r.t, "h": r.h, "h_top": r.h_top, "s": r.s,
                              **_coplanar_resolved(r, kinds, parts),
                              **({"h_mid": r.h_mid} if r.family == "broadside_sl" else {}),
                              **({"w2": r.w2} if r.w2 is not None and not r.more else {}),
                              **({"widths": [r.w, r.w2, *(w for _, w, _ in r.more)],
                                  "gaps": [r.s, *(gp for gp, _, _ in r.more)]} if r.more else {}),
                              **({"t2": r.t2} if r.t2 is not None else {}),
                              **({"dx": r.dx} if r.dx else {})},
        "outputs": outputs,
        "synthesis": None,
        "quality": {
            "converged": converged,
            "est_error": max(est.values()),
            "est_error_by_output": est,
            "converged_by_output": _converged_by_output(est, kinds, [pt for _, pt in parts]),
            "est_error_mutual": _mutual(c, c0, kinds, [pt for _, pt in parts]) if pair and alike else None,
            **({} if alike else {"est_error_matrices": general_est["matrices"], "est_error_skew": general_est["skew"]}),
            "iterations": levels,
            "mesh_size": nodes,
            "warnings": [*quality_warnings, *r.warnings, *warnings],
        },
        "solver_version": __version__,
        "settings": resolved_settings,
    }
    geometry = g if r.family in ("sym_sl", "offset_sl", "broadside_sl") else gm
    solved = Solved(result, geometry, tuple(zip(kinds, (pt for _, pt in parts))))
    if st.tolerances is not None and kinds != ("odd",):  # tolerance band of the analysed geometry
        from cuzo.synth.tolerance import tolerance_band

        result["tolerance"] = tolerance_band(solved, st.tolerances, r, p, settings_adapt, budget.get("band_time_s"),
                                             **({"pair": (_band_of or "zdiff", (stackup, structure), edits, split)} if whole else {}))
        ran_out = [w for w in result["tolerance"]["warnings"] if w.startswith("tolerance-band time budget")]
        if ran_out:  # the band budget ran out: never silent; the other reasons of tolerance.converged = false
            result["quality"]["converged"] = False  # leave quality as it is (the nominal's own flag)
            result["quality"]["warnings"].append(ran_out[0])
    if _keep is not None:
        _keep.append(solved)
    if _sink is not None:
        _sink.append(solved)
    if resolved_settings.get("mutual_refine") and _keep is None and _tol_scale == 1.0 and kinds != ("odd",)             and pair and alike:
        return _refine_mutual(stackup, structure, settings, result, t0, _sink, _split, _copper)
    return result


# Opt-in mutual-term refinement: the targets are the accuracy targets of the coupling terms, c12 (c0_12) within 0.5 %
# relative where k_C = −c12/c11 (k_L = −c0_12/c0_11) ≥ 0.01, k within 1e-4 where k < 0.01; the FEXT term
# (k_L − k_C)/2 within 1e-4.
MUTUAL_K_SPLIT = 0.01
MUTUAL_REL_TOL = 5e-3
MUTUAL_ABS_TOL = 1e-4
MUTUAL_MAX_ROUNDS = 4  # refinement rounds after the first analysis (a fixed maximum, so the loop always ends)
MUTUAL_MIN_STEP = 0.5  # each round at least halves the tolerance scale: the estimate falls in steps (whole levels),
# so a ratio just below 1 would repeat the same mesh


def _mutual(c, c0, kinds: tuple[str, ...], parts: list[_Part]) -> dict | None:
    """`quality.est_error_mutual` of a pair solved in both modes, else None."""
    if kinds == ("odd", "even") and all(pt.rel is not None for pt in parts):
        return mutual_estimate(c, c0, parts[0].rel["line"], parts[1].rel["line"])
    if kinds in (("full",), ("broadside",)) and parts[0].rel is not None and {"odd", "even"} <= set(parts[0].rel):
        return mutual_estimate(c, c0, parts[0].rel["odd"], parts[0].rel["even"])
    return None


def mutual_ratios(result: dict) -> dict[str, float]:
    """Per mutual row (c12, c0_12, fext): target / estimate in the row's own measure; ≥ 1 is met.
    A missing estimate (no resolved coupling) counts as met only through the k measure."""
    m, o = result["quality"]["est_error_mutual"], result["outputs"]
    c, l_ = np.array(o["c_matrix"]), np.array(o["l_matrix"])
    k_c, k_l = float(-c[0, 1] / c[0, 0]), float(l_[0, 1] / l_[0, 0])

    def row(k: float, rel: float | None, k_est: float) -> float:
        if k >= MUTUAL_K_SPLIT and rel is not None:
            return math.inf if rel == 0 else MUTUAL_REL_TOL / rel
        return math.inf if k_est == 0 else MUTUAL_ABS_TOL / k_est

    return {"c12": row(k_c, m["c12"], m["k_c"]), "c0_12": row(k_l, m["c0_12"], m["k_l"]),
            "fext": math.inf if m["fext"] == 0 else MUTUAL_ABS_TOL / m["fext"]}


def _refine_mutual(stackup: dict, structure: dict, settings: dict, first: dict, t0: float,
                   sink: list | None = None, split: tuple = (), copper: CopperFaces | None = None) -> dict:
    """Re-analyse with err_tol and param_tol scaled by the smallest target / estimate ratio until every mutual row
    meets its target, at most MUTUAL_MAX_ROUNDS times, within the caller's time budget, or within MUTUAL_TIME_S (the
    first analysis included) when the caller gives none. The
    estimate is proportional to the per-capacitance relative errors, which the adaptive loop drives below err_tol,
    so the ratio is the needed reduction of err_tol to first order. Not met: `converged = false` and a warning."""
    total = first["settings"]["budget"]["time_s"]
    if (settings.get("budget") or {}).get("time_s") is None and total is not None:
        total = max(total, MUTUAL_TIME_S)
    inner = {k: v for k, v in settings.items() if k != "mutual_refine"}
    res, scale, rounds = first, 1.0, 0
    while rounds < MUTUAL_MAX_ROUNDS and min(mutual_ratios(res).values()) < 1.0:
        remaining = None if total is None else total - (time.perf_counter() - t0)
        if remaining is not None and remaining <= 0:
            break
        scale *= min(float(min(mutual_ratios(res).values())), MUTUAL_MIN_STEP)
        res = analyze(stackup, structure, {**inner, "budget": {**(inner.get("budget") or {}), "time_s": remaining}},
                      _tol_scale=scale, _sink=sink, _split=split, _copper=copper)
        rounds += 1
    met = bool(min(mutual_ratios(res).values()) >= 1.0)
    q = dict(res["quality"])
    q["mutual_refine"] = {"met": met, "rounds": rounds, "tol_scale": scale, "time_s": total}
    if not met:
        q["converged"] = False
        q["warnings"] = [*q["warnings"], f"mutual-term targets (the error targets of c12, c0_12 and fext in "
                         f"quality.est_error_mutual) not met after {rounds} refinement round(s) (err_tol × "
                         f"{scale:.3g}); the budget or the round limit ended it"]
    logger.debug("analyze: mutual refinement %d rounds, err_tol × %.3g, met %s", rounds, scale, met)
    return {**res, "input_hash": first["input_hash"], "settings": first["settings"], "quality": q}
