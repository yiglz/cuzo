"""Lossy mode: ``analyze()`` with ``structure.solve.frequencies_hz``. API layer: validation of the loss inputs, the
lossless analysis first, G on its final meshes, result assembly.

The lossless analysis is the v0 call of the same request without the lossy structure fields, so the result's
``lossless`` block is that call's ``result-v0``, bit for bit. The frequency points are evaluated on one common mesh per
solved part:
- the lossless analysis's final meshes, or those of a second analysis of the split cross-section when a merged
  equal-εr region has parts of different loss;
- with every material constant, ε′ does not change with frequency: C is that analysis's C at every point and G/ω is
  one evaluation per part (`adapt.loss.bracketed_loss`);
- with a frequency-dependent model (wideband Debye), each point is solved on the common mesh at its own ε′ assignment,
  with its estimate (`adapt.loop.evaluate_fixed`); if any point's estimate misses err_tol, the adaptive loop continues
  once from the common mesh, driven by the worst point, and every point is evaluated again on that final mesh.

**Conductor loss:** with the conductivity on the signal layer and the return planes, `conductor_part` runs
`conductor_loss.analyze_conductor`, the interior magnetoquasistatic solve of the cross-section (mesh design F-2: one
mesh for the call's points, sized from the skin depth; error estimator E-C: a coarser companion mesh; level 0), and
every point gets `r_matrix`, `l_matrix` and each mode's L from it, and α, β, Z, εeff from γ = √((R + jωL)(G + jωC))
with their first-order estimates; at f = 0, Z, εeff and the estimates of α, Z, εeff are null with a note. Without any
conductivity the result has dielectric loss only (R = 0), with a warning.

**A general line** (a pair of two different traces, three or four traces, a broadside pair whose traces differ): the
lossless analysis solves the whole section and gives its N × N matrices; each point gets C, G, R and L as N × N
matrices with per-entry estimates, and the line's modes, its characteristic-impedance matrix and a pair's Zdiff and
Zcm from them (`extract.lossy_general`). The return-width check and roughness are not available for it.
"""

from __future__ import annotations

import copy
import logging
import math
import time
from dataclasses import replace

import numpy as np
from scipy.constants import c as C_LIGHT

from cuzo import __version__
from cuzo.adapt.loop import AdaptSettings, _estimates, _gate, adapt, evaluate_fixed
from cuzo.adapt.loss import bracketed_loss
from cuzo.adapt.truncation import WallBracket
from cuzo.conductor_loss import (COMPANION_CALIBRATED, NODE_CEILING, ONE_MESH_CALIBRATED, matrix_estimates,
                                 matrix_truncation)
from cuzo.errors import InvalidInputError, SolverError, UnsupportedStructureError
from cuzo.extract.general import excitations, general_line
from cuzo.extract.lossy_general import dielectric_alpha, general_lossy, roughness_shares
from cuzo.extract.lossy_lines import estimates, estimates_rl, mode, mode_rl
from cuzo.extract.modal import mutual_estimate
from cuzo.geometry.copper_faces import CopperFaces, place
from cuzo.geometry.extremes import extreme_conductivity, farthest_length
from cuzo.geometry.families import resolve
from cuzo.geometry.loss import (DielectricLoss, loss_split_groups, material_losses, region_keys, return_planes,
                                     stack_pieces)
from cuzo.geometry.stackup import validate_stackup
from cuzo.geometry.structure import validate_structure
from cuzo.hashing import input_hash
from cuzo.laminates import resolve as resolve_library, result_record, with_entries
from cuzo.mesh.base import MeshSettings, Problem2D, Rect
from cuzo.plane_width import width_change
from cuzo.presets import preset

logger = logging.getLogger(__name__)

# The clock of the caller's time budget; one name, so that a test can set the remainder without waiting.
_now = time.perf_counter

# The texts of `loss_model.conductor` and the warnings beside them
CONDUCTOR_NOTE = "none: no conductivity given; R not computed; modal quantities with R = 0"
CONDUCTOR_UNSUPPORTED = "none: conductor loss is not computed for this family yet; modal quantities with R = 0"
CONDUCTOR_WIDE_GROUND = ("none: conductor loss needs a finite coplanar ground width; R not computed; modal quantities "
                         "with R = 0")
WIDE_GROUND_WARNING = ("conductor loss not computed: it needs a finite coplanar ground width (structure.w_gnd); with "
                       "grounds that reach the box's walls R and L have no finite limit; alpha, Z and eps_eff include "
                       "dielectric loss only")
CONDUCTOR_NOT_STARTED = ("none: the time budget ran out before conductor loss; R not computed; modal quantities "
                         "with R = 0")
# The method's text: what the product does.
CONDUCTOR_BASE = ("the interior magnetoquasistatic solve of the cross-section; R and L per mode, internal inductance "
                  "included; error estimates from a coarser companion mesh")
# The return-width mark on request: the clause of a call with the setting `width_check` true; a call without it (the
# default) has the method's text alone (its marks read not_checked).
_WIDTH_ON = ("with width_check, each point from the lowest upward is solved again with every return plane's width "
             "doubled, and R or L is marked where it changes")
CONDUCTOR_MQS = f"{CONDUCTOR_BASE}; {_WIDTH_ON}"
CONDUCTOR_MQS_NO_WIDTH = CONDUCTOR_BASE
# A line with coplanar grounds (gcpw): the ground-width mark runs with the setting `width_check`, by the same rule.
_GROUND_ON = "; coplanar grounds likewise"
CONDUCTOR_MQS_GCPW = CONDUCTOR_MQS + _GROUND_ON
CONDUCTOR_MQS_GCPW_NO_WIDTH = CONDUCTOR_BASE
NO_SIGMA_WARNING = ("conductor loss not computed: no conductivity is given on the signal layer and the return planes; "
                    "alpha, Z and eps_eff include dielectric loss only")
NOT_STARTED_WARNING = ("conductor loss not computed: the time budget ran out before the conductor-loss part started; "
                       "alpha, Z and eps_eff include dielectric loss only")
UNSUPPORTED_WARNING = ("conductor loss not computed: this family is not supported by the conductor-loss solve yet; "
                       "alpha, Z and eps_eff include dielectric loss only")
DC_NOTE = ("at f = 0 with conductor loss, the modal Z and eps_eff and the estimates of alpha, Z and eps_eff are null: "
           "with R > 0 they have no finite limit as f -> 0 (alpha = beta = 0)")
GENERAL_WIDTH_WARNING = ("the return-width check is not available for a line of several different traces; its points "
                         "read width_checked false")
GENERAL_DC_NOTE = ("at f = 0 the modal quantities of a line of several different traces are null: alpha = beta = 0, "
                   "eps_eff and the characteristic impedances have no finite limit")
NODE_FAR = 100.0  # a length this many times the typical one is named as the cause of a too large conductor mesh
SPLIT_NOTE = ("the frequency points were evaluated on a separate adaptive analysis of the cross-section split where "
              "dielectrics of equal εr differ in loss; their C differs from the lossless block's within the estimates")
_UM = 1e-6  # m per µm: the API's unit conversion, here for the stack pieces


SAME_C0 = 1e-9  # the relative round-off allowed between the lossy call's C0 and the lossless analysis'
LOSSY_NOT_LOSSLESS = ("the lossy call's capacitance without dielectrics differs from its own lossless analysis by {gap:.3g} "
                      "(relative); the two must be equal, so no result is returned. This is an error in cuzo, not in the input")


def lossless_request(structure: dict) -> dict:
    """The structure of the lossless call: without `solve.frequencies_hz` and `return_planes`."""
    out = {k: v for k, v in structure.items() if k != "return_planes"}
    if structure.get("solve") is not None:
        out["solve"] = {k: v for k, v in structure["solve"].items() if k != "frequencies_hz"}
    return out


def _region_keys(problem: Problem2D, r, losses: dict[str, DielectricLoss], copper: CopperFaces | None = None
                 ) -> list[str | None]:
    """The material of each region; ``copper``: the section has its copper faces moved, and its boundaries lie at
    `CopperFaces.height`."""
    regions = []
    for d in problem.dielectrics:
        if d.overlay:
            regions.append(None)
        elif isinstance(d.shape, Rect):
            regions.append((d.shape.y0, d.shape.y1))
        else:
            raise UnsupportedStructureError("a lossy call needs the cross-section's dielectrics as horizontal slabs (or "
                                            "the mask's coating); this cross-section has another region shape")
    at = (lambda y: y) if copper is None else (lambda y: y if math.isinf(y) and copper.top is None else copper.height(y))
    pieces = [(at(a) * _UM, at(b) * _UM, k) for a, b, k in stack_pieces(r)]
    return region_keys(regions, pieces, r.mask_id, losses, 1e-9 * problem.length_scale)


def region_tan(problem: Problem2D, r, losses: dict[str, DielectricLoss], f_hz: float, copper: CopperFaces | None = None
               ) -> np.ndarray:
    """tan δ of every region of ``problem`` at ``f_hz`` (`geometry.loss.region_keys` on the builder's slabs)."""
    return np.array([0.0 if k is None else losses[k].at(f_hz)[1] for k in _region_keys(problem, r, losses, copper)])


def problem_at(problem: Problem2D, r, losses: dict[str, DielectricLoss], f_hz: float, copper: CopperFaces | None = None
               ) -> tuple[Problem2D, np.ndarray]:
    """``problem`` with each lossy region's εr replaced by ε′(f), and the regions' tan δ(f)."""
    keys = _region_keys(problem, r, losses, copper)
    diel = tuple(d if k is None else replace(d, er=losses[k].at(f_hz)[0]) for d, k in zip(problem.dielectrics, keys))
    return replace(problem, dielectrics=diel), np.array([0.0 if k is None else losses[k].at(f_hz)[1] for k in keys])


def _layers(problem: Problem2D, r, losses: dict[str, DielectricLoss], f_hz: float, copper: CopperFaces | None = None) -> list:
    """What the section consists of at ``f_hz``: its slabs from bottom to top as [y0, y1, εr, tan δ], neighbours of one
    material joined (between them there is no boundary), then the mask's regions."""
    at, tan = problem_at(problem, r, losses, f_hz, copper)
    found = list(zip(at.dielectrics, tan.tolist()))
    out: list = []
    for d, t in sorted((x for x in found if not x[0].overlay), key=lambda x: x[0].shape.y0):
        if out and out[-1][2:] == [d.er, t]:
            out[-1][1] = d.shape.y1
        else:
            out.append([d.shape.y0, d.shape.y1, d.er, t])
    return [*out, *((d.shape, d.er, t) for d, t in found if d.overlay)]


def _combine(kinds: tuple[str, ...], vals: dict[str, tuple], general: bool = False) -> dict:
    """Per mode (C, C0, G/ω, ρ, ρ0) and the C, C0 and G/ω matrices from the parts' values (a single
    line's half doubles; the halves of a pair are its modes; a full-domain pair's modes from its matrices). A general
    line (``general``): its whole section's matrices and the excitations' estimates, no modes here. The half of a broadside
    pair without offset ("broadside") holds both traces' right halves: doubled, it is read as "full"."""
    if kinds == ("broadside",):
        c, c0, g, rel = vals["broadside"]
        kinds, vals = ("full",), {"full": (2 * c, 2 * c0, 2 * g, rel)}
    if general:
        c, c0, g, rel = vals["full"]
        return {"general": True, "modes": {}, "c": c, "c0": c0, "g": g, "rel": rel}

    def maxwell(o: float, e: float) -> np.ndarray:
        return np.array([[e + o, e - o], [e - o, e + o]]) / 2

    if kinds == ("line",):
        c, c0, g, rel = vals["line"]
        r = rel.get("line", (None, None)) if rel else (None, None)
        modes = {"single": (2 * c[0, 0], 2 * c0[0, 0], 2 * g[0, 0], *r)}
    elif kinds == ("odd", "even"):
        modes = {m: (vals[m][0][0, 0], vals[m][1][0, 0], vals[m][2][0, 0],
                     *(vals[m][3].get("line", (None, None)) if vals[m][3] else (None, None))) for m in kinds}
    elif kinds == ("full",):
        c, c0, g, rel = vals["full"]
        if c.shape == (1, 1):
            modes = {"single": (c[0, 0], c0[0, 0], g[0, 0], *(rel.get("line", (None, None)) if rel else (None, None)))}
        else:
            def oe(m):
                m11, m12 = 0.5 * (m[0, 0] + m[1, 1]), m[0, 1]
                return m11 - m12, m11 + m12
            (co, ce), (c0o, c0e), (go, ge) = oe(c), oe(c0), oe(g)
            rel = rel or {}
            modes = {"odd": (co, c0o, go, *rel.get("odd", (None, None))),
                     "even": (ce, c0e, ge, *rel.get("even", (None, None)))}
    else:
        raise UnsupportedStructureError(f"a lossy call cannot evaluate an analysis made of the parts {kinds}")
    modes = {k: tuple(None if x is None else float(x) for x in v) for k, v in modes.items()}
    if "single" in modes:
        c, c0, g = (np.array([[modes["single"][i]]]) for i in range(3))
    else:
        c, c0, g = (maxwell(modes["odd"][i], modes["even"][i]) for i in range(3))
    return {"modes": modes, "c": c, "c0": c0, "g": g}


def _check_against_lossless(own: dict, solved) -> None:
    """`SolverError` unless C0 of ``own`` (`_combine`'s, from the analysis' own meshes) is the C0 that the lossless
    analysis ``solved`` reports, within round-off: the two take the same solved parts, so a difference is a part combined
    in two ways (a half not doubled), and every value of the lossy call would be wrong with it."""
    out = solved.result["outputs"]
    c0 = np.asarray(own["c0"], dtype=float)
    if out.get("l_matrix") is None:
        ref = np.array([[out["c0_pul"]]])
    else:
        ref = np.linalg.inv(np.array(out["l_matrix"])) / C_LIGHT ** 2
        if not own.get("general"):  # the pair's modes take the mean of C11 and C22
            ref = 0.5 * (ref + ref[::-1, ::-1])
    gap = float(np.abs(c0 - ref).max() / np.abs(ref).max()) if c0.shape == ref.shape else math.inf
    if not gap <= SAME_C0:
        raise SolverError(LOSSY_NOT_LOSSLESS.format(gap=gap))


def _rel(pt) -> dict | None:
    return pt.rel


def constant_values(solved, r, losses, order: int, general: bool = False, copper: CopperFaces | None = None) -> dict:
    """Every material constant: C, C0 as the analysis reports them, G/ω once per part (frequency-independent)."""
    vals = {}
    for kind, pt in solved.parts:
        g = bracketed_loss(pt.run.mesh, pt.problem, order, region_tan(pt.problem, r, losses, 0.0, copper))["g"]
        vals[kind] = (pt.c, pt.c0, g, _rel(pt))
    own = _combine(tuple(k for k, _ in solved.parts), vals, general)
    _check_against_lossless(own, solved)
    return own


def _evaluate(mesh, problem: Problem2D, r, losses, order: int, s: AdaptSettings, f: float, copper: CopperFaces | None):
    """One part at one frequency on a fixed mesh: the bracketed level at ε′(f) and G/ω with ε″(f)."""
    pf, tan = problem_at(problem, r, losses, f, copper)
    lvl = evaluate_fixed(mesh, pf, s, WallBracket(pf, order))
    g = bracketed_loss(mesh, pf, order, tan)["g"]
    return lvl, g, pf


def dependent_values(solved, r, losses, order: int, s: AdaptSettings, freqs, general: bool = False,
                     copper: CopperFaces | None = None) -> tuple[list[dict], list[str], list[bool]]:
    """A frequency-dependent model: per point and part, the level at ε′(f) on the common mesh. If any point's
    estimate misses err_tol, the part's adaptive loop continues once from its mesh on the worst point's problem, and
    every point is evaluated again on that final mesh; a point still above err_tol is not converged (warning)."""
    kinds = tuple(k for k, _ in solved.parts)
    per_point = [dict() for _ in freqs]
    first: dict[str, tuple] = {}  # each part on the analysis' own mesh, before any continuation
    warnings: list[str] = []
    converged = [True] * len(freqs)
    for kind, pt in solved.parts:
        mesh = pt.run.mesh
        evals = [_evaluate(mesh, pt.problem, r, losses, order, s, f, copper) for f in freqs]
        first[kind] = (evals[0][0].c_reported, evals[0][0].c0_reported, evals[0][1], None)
        worst = max(range(len(freqs)), key=lambda i: _gate(evals[i][0].est))
        if s.err_tol is not None and _gate(evals[worst][0].est) > s.err_tol:
            pf = evals[worst][2]
            run = adapt(pf, MeshSettings(1.0, 1.0, 1.0), s, mesh=mesh,  # initial settings unused: starts from ``mesh``
                        bracket=WallBracket(pf, order))
            warnings.extend(f"points' common mesh ({kind}): {w}" for w in run.warnings)
            mesh = run.mesh
            evals = [_evaluate(mesh, pt.problem, r, losses, order, s, f, copper) for f in freqs]
            missed = [i for i, e in enumerate(evals) if _gate(e[0].est) > s.err_tol]
            for i in missed:
                converged[i] = False
            if missed:
                warnings.append(f"points' common mesh ({kind}): the estimate misses err_tol at "
                                f"{len(missed)} frequency point(s) after the one continuation (first {freqs[missed[0]]:g} Hz)")
        for i, (lvl, g, _) in enumerate(evals):
            per_point[i][kind] = (lvl.c_reported, lvl.c0_reported, g, lvl.rel_total if lvl.rel_disc is not None else None)
    _check_against_lossless(_combine(kinds, first, general), solved)
    return [_combine(kinds, v, general) for v in per_point], warnings, converged


def truncation(m: dict) -> dict | None:
    """The mode's box-truncation term, relative: the point's own half-gap |X_N − X_D| / (X_N + X_D) where both wall
    conditions were solved (kind "own_half_gap"), else the joint term 1.1 × J, J the largest relative half-gap of the
    three points solved with both walls (kind "joint_term"; `conductor_loss._truncation_term`; the factor 1.1 is chosen
    above the worst ratio, 1.072, of a point's half-gap to J on 40 cases solved with both walls at every point); None
    where neither is set (a time budget stopped the call before the three wall points). Not added to any estimate."""
    if m.get("half_gap_R") is not None:
        return {"r": m["half_gap_R"], "l": m["half_gap_L"], "kind": "own_half_gap"}
    if m.get("trunc_R") is not None:
        return {"r": m["trunc_R"], "l": m["trunc_L"], "kind": "joint_term"}
    return None


def _cx(z: complex | None) -> list[float] | None:
    return None if z is None else [z.real, z.imag]


def conductor_limit(settings: dict | None, elapsed_s: float) -> tuple[str, float | None]:
    """The conductor part's time limit: ("none", None) when the caller gives no `settings.budget.time_s` (the lossless
    default never reaches the conductor part: a wall-clock default would make results depend on the machine and its
    load); ("limit", T − elapsed) when that remainder is > 0; ("not_started", None) when it is ≤ 0. ``elapsed_s``: the
    time since the lossy call began."""
    t = ((settings or {}).get("budget") or {}).get("time_s")
    if t is None:
        return "none", None
    rest = float(t) - elapsed_s
    return ("limit", rest) if rest > 0 else ("not_started", None)


def conductor_part(stackup: dict, structure: dict, st, r, settings: dict | None = None,
                   limit: tuple[str, float | None] = ("none", None), rough: dict | None = None
                   ) -> tuple[dict | None, str, list[str]]:
    """Conductor loss for a lossy call: `analyze_conductor` (F-2, E-C, level 0; the time limit ``limit`` of
    `conductor_limit`; the node ceiling) when the conductivity is given on the signal layer or any return plane; then it
    must be given on all of them (`InvalidInputError` from `conductor_loss.prepare`, no default). Without any
    conductivity: None, the result has dielectric loss only, with a warning. A gcpw without a finite ground width, or a
    family the conductor solve does not support: None with a warning. The conductor meshes' node limit is the caller's
    `settings.budget.max_nodes` when given, else `conductor_loss.NODE_CEILING`. When the caller's time budget is spent
    before this part starts: None, `CONDUCTOR_NOT_STARTED`, with a warning. With ``rough`` (the rough faces):
    `roughness.rough_conductor` in place of `analyze_conductor` (its result carries each point's smooth values
    beside)."""
    from cuzo.conductor_loss import analyze_conductor
    from cuzo.geometry.conductor import FAMILIES

    from cuzo.conductor_loss import conductor_layers
    from cuzo.geometry.loss import general_line as is_general

    raw = {d.get("id"): d for d in stackup.get("layers", []) if isinstance(d, dict)}
    ids = (st.signal_layer, *conductor_layers(st, r))
    if not any(raw.get(i, {}).get("conductivity") is not None for i in ids):
        return None, CONDUCTOR_NOTE, [NO_SIGMA_WARNING]
    if r.family == "gcpw" and r.w_gnd is None:  # dielectric loss only, with its warning
        return None, CONDUCTOR_WIDE_GROUND, [WIDE_GROUND_WARNING]
    if r.family not in FAMILIES:
        return None, CONDUCTOR_UNSUPPORTED, [UNSUPPORTED_WARNING]
    if limit[0] == "not_started":
        return None, CONDUCTOR_NOT_STARTED, [NOT_STARTED_WARNING]
    budget = (settings or {}).get("budget") or {}
    width_check = bool((settings or {}).get("width_check", False))  # validated by `presets.resolve_settings`
    one_mesh = bool((settings or {}).get("one_mesh", False))
    extra = []
    if width_check and is_general(r):  # not available for a general line: its points read width_checked false
        width_check, extra = False, [GENERAL_WIDTH_WARNING]
    if rough and one_mesh:
        raise InvalidInputError("settings.one_mesh", "applies to a line with smooth conductors; a rough line is solved on "
                                "its band meshes")
    try:
        if rough:
            from cuzo.roughness import rough_conductor
            out = rough_conductor(stackup, structure, rough, max_nodes=budget.get("max_nodes"), time_s=limit[1],
                                  width_check=width_check, check=bool((settings or {}).get("roughness_check", False)))
        else:
            out = analyze_conductor(stackup, structure, axis="F-2", estimator="E-C", level=0,
                                    max_nodes=budget.get("max_nodes"), time_s=limit[1], width_check=width_check,
                                    **({"one_mesh": True} if one_mesh else {}))
    except InvalidInputError as exc:
        if exc.path != "settings.budget.max_nodes" or budget.get("max_nodes") is not None:
            raise
        raise _node_cause(stackup, structure, exc) from exc
    far = extreme_conductivity(stackup)
    if far is not None and not all(math.isfinite(m[k]) for pt in out["points"] for m in pt["modes"].values()
                                   for k in ("R", "L") if m[k] is not None):
        raise InvalidInputError(far[0], f"{far[1]:g} S/m is outside the range R and L can be solved for (copper: 5.8e7 S/m)")
    if r.family == "gcpw":  # coplanar grounds: the ground-width mark's sentence too
        return out, CONDUCTOR_MQS_GCPW if width_check else CONDUCTOR_MQS_GCPW_NO_WIDTH, [*out["warnings"], *extra]
    return out, CONDUCTOR_MQS if width_check else CONDUCTOR_MQS_NO_WIDTH, [*out["warnings"], *extra]


def _node_cause(stackup: dict, structure: dict, exc: InvalidInputError) -> InvalidInputError:
    """The conductor mesh's node-limit error of a call that set no limit, on the field that causes it: a conductivity far
    from a metal's (skin depth), else a length `NODE_FAR` from the others; ``exc`` itself when none stands out."""
    far = extreme_conductivity(stackup)
    if far is not None:
        return InvalidInputError(far[0], f"{far[1]:g} S/m: {exc.reason}")
    f = farthest_length(stackup, structure)
    if f is None or f.ratio < NODE_FAR:
        return exc
    return InvalidInputError(f.path, f"{f.value:g} um beside the section's other lengths (about {f.typical:.3g} um): {exc.reason}; "
                                     "settings.budget.max_nodes sets a higher limit")


def refuse_zero_thickness(stackup: dict, st, r) -> None:
    """`InvalidInputError` before any solve for a call that would reach the conductor solve (`conductor_part`: a
    conductivity given, a family it supports, finite coplanar grounds) with a signal layer of zero thickness."""
    from cuzo.conductor_loss import conductor_layers
    from cuzo.geometry.conductor import FAMILIES, check_thickness

    ids = (st.signal_layer, *conductor_layers(st, r))
    given = any(d.get("conductivity") is not None for d in stackup["layers"] if d.get("id") in ids)
    if given and r.family in FAMILIES and not (r.family == "gcpw" and r.w_gnd is None):
        check_thickness(stackup, ids)


def roughness_part(stackup: dict, st, r, planes: list[dict]) -> tuple[dict, dict, CopperFaces] | None:
    """Conductor roughness: None when no face of the line's copper is rough. Otherwise the inputs are validated
    (`InvalidInputError` with the field path: `roughness.parse`, and a level that would leave a conductor dimension
    ≤ 0 at DC, `roughness.dc_areas`, or where C and G are taken, `roughness.electrical_faces`) and `loss_model.roughness`'s
    record is returned with the rough faces (`roughness.parse`'s) and the copper faces that C and G are solved with. Called before the lossless analysis, so an invalid input costs no solve."""
    from cuzo import roughness as rg
    from cuzo import roughness_general as rgen
    from cuzo.conductor_loss import conductor_layers
    from cuzo.geometry.conductor import FAMILIES
    from cuzo.geometry.loss import general_line as is_general
    from cuzo.roughness_1d import too_deep

    second = st.broadside_layer if r.family == "broadside_sl" else None
    ids = (st.signal_layer, *conductor_layers(st, r))
    if not rg.given(stackup, ids):
        return None
    raw = {d.get("id"): d for d in stackup.get("layers", []) if isinstance(d, dict)}
    if not any(raw.get(i, {}).get("conductivity") is not None for i in ids):
        conductor: bool | str = False
    elif r.family not in FAMILIES:
        conductor = "the conductor-loss solve does not support this family yet"
    elif r.family == "gcpw" and r.w_gnd is None:
        conductor = "conductor loss needs a finite coplanar ground width"
    else:
        conductor = True
    faces, ignored = rg.parse(stackup, st.signal_layer, r.plane_ids, conductor, second)
    if not faces:
        return None
    path_of = {d.get("id"): f"stackup.layers[{k}].roughness" for k, d in enumerate(stackup["layers"])
               if isinstance(d, dict)}
    f_max = max(st.frequencies_hz)
    for f in faces.values():
        sigma = raw[f.layer].get("conductivity")
        if sigma and too_deep(f_max, f.rq_um * _UM, sigma):
            raise InvalidInputError(path_of[f.layer], rg.RQ_TOO_LARGE.format(rq=f.rq_um, f=f_max))
    areas = (rgen.dc_areas(faces, r, planes, path_of, st.signal_layer, r.plane_ids, second) if is_general(r) else
             rg.dc_areas(faces, r.t, r.w, r.w_top, r.s, planes, path_of,
                         grounds=(r.g, r.w_gnd) if r.family == "gcpw" else None))
    at = {k: rg.electrical_um(f, float(raw[f.layer]["conductivity"])) for k, f in faces.items()}
    copper = rg.electrical_faces(faces, at, r, planes, path_of, st.signal_layer, second)
    return rg.record(faces, ignored, areas, at), faces, copper


# ------------------------------------------------------------------------------------- a narrow return plane (`plane_width`)
def _widened(rel: dict | None, change: dict[str, float]) -> dict | None:
    """(ρ, ρ0) per excitation with the change of C and C0 by a narrow return plane added to both."""
    return None if rel is None else {k: tuple(None if x is None else x + change[k] for x in v) for k, v in rel.items()}


def widened_values(mv: dict, change: dict[str, float]) -> dict:
    """One point's values (`_combine`) with that change in their relative estimates; the values stay."""
    if mv.get("general"):
        return {**mv, "rel": _widened(mv["rel"], change), "widened": True}
    of = {k: change["line" if k == "single" else k] for k in mv["modes"]}
    return {**mv, "modes": {k: (*v[:3], *(None if x is None else x + of[k] for x in v[3:])) for k, v in mv["modes"].items()}}


def widened_quality(quality: dict, solved, change: dict[str, float], err_tol: float) -> dict[str, bool]:
    """Writes that change into the estimates of ``quality`` (the lossless analysis' copy) and into its converged flags by the
    analysis' own rule, est(Z0) ≤ ``err_tol`` per excitation; returns whether each excitation meets it."""
    (kind, first), *others = solved.parts
    rel = ({"odd": first.rel["line"], "even": others[0][1].rel["line"]} if others else first.rel)
    rel = _widened(rel, change)
    met = {k: 0.5 * (r + r0) <= err_tol for k, (r, r0) in rel.items()}
    c, c0 = (sum(getattr(pt, x) for _, pt in solved.parts) for x in ("c", "c0"))
    if "est_error_matrices" in quality:
        est = general_line(c, c0, rel)[1]
        quality.update(est_error_matrices=est["matrices"], est_error_skew=est["skew"])
        by_output = est["by_output"]
    else:
        by_output = _estimates(rel)
        if quality.get("est_error_mutual") is not None:
            o = solved.result["outputs"]
            quality["est_error_mutual"] = mutual_estimate(np.array(o["c_matrix"]), np.linalg.inv(np.array(o["l_matrix"])),
                                                          rel["odd"], rel["even"])
    quality["est_error_by_output"] = by_output = {k: None if v is None else float(v) for k, v in by_output.items()}
    quality["est_error"] = max(v for v in by_output.values() if v is not None)
    for key, ok in quality["converged_by_output"].items():
        own = "odd" if key == "z_diff" or "_odd" in key else "even" if key == "z_comm" or "_even" in key else None
        own = None if "est_error_matrices" in quality else own  # a general line's outputs hold every excitation
        quality["converged_by_output"][key] = bool(ok and (all(met.values()) if own is None else met[own]))
    return met


def _smooth_mode(omega: float, cm: dict, c: float, g: float, rho, rho0) -> dict:
    """A mode's values from the drawn section's R and L: as the main fields are formed, bit for bit as a call without
    roughness forms them."""
    est = estimates(rho, rho0)
    q = mode_rl(omega, cm["R"], cm["L"], c, omega * g)
    est.update(estimates_rl(omega, cm["R"], cm["L"], c, omega * g, cm["est_R"], cm["est_L"], est["c"], est["g"]))
    est.update(r=cm["est_R"], l=cm["est_L"])
    return {"r": cm["R"], "l": cm["L"], "alpha_np_per_m": q["alpha_np_per_m"], "beta_rad_per_m": q["beta_rad_per_m"],
            "z": _cx(q["z"]), "eps_eff": q["eps_eff"],
            "est": {k: est.get(k) for k in ("r", "l", "alpha", "z", "eps_eff")}}


# The insertion-loss budget; keys `modes.<m>.loss_budget` and `loss_model.loss_budget`. A(R, L, G) = `mode_rl`'s α (from
# the exact γ = √((R + jωL)(G + jωC))).
DB_PER_NP = 20.0 / math.log(10.0)  # 20·log10(e): dB per neper (a definition)
BUDGET_ORDER = ("dielectric", "conductor", "roughness")
# The validation statement: on every lossy result, word for word.
VALIDATION_STATEMENT = ("These loss values follow from the inputs and the stated models, verified against "
                        "independent field-solver references.")
BUDGET_DEFINITION = "telescoping differences of the exact attenuation constant"
# The budget's text.
BUDGET_TEXT = ("the attenuation split by telescoping differences of the exact attenuation constant, in the order "
               "dielectric, smooth conductor, roughness; the parts sum to the total attenuation")

# Each block's sources and limits, additive keys: `loss_model.conductor_sources` / `conductor_limits` (the conductor
# block is a text) and `sources` / `limits` inside each `loss_model.dielectric.<key>`; `loss_model.roughness` already
# carries both. Sources as `roughness.SOURCES` writes them.
# The line equations' source: the modal quantities follow from R, L, G and C by the telegrapher's equations.
SOURCE_PAUL = ("C. R. Paul, \"Analysis of Multiconductor Transmission Lines\", 2nd ed., Wiley-IEEE Press, 2008: the "
               "telegrapher's equations (the modal attenuation, phase constant, impedance and effective permittivity from "
               "R, L, G and C, computed exactly)")
# The sources of the interior magnetoquasistatic formulation, as `fem.mqs` states it; the texts end at the formulation.
CONDUCTOR_SOURCES = (
    "Konrad, IEEE Trans. Magn. 18(1), 284-292, 1982: the two-dimensional magnetoquasistatic (eddy-current) formulation "
    "with each conductor's total current imposed",
    "Weiss, Csendes, IEEE Trans. PAS-101(10), 3796-3803, 1982: the same formulation",
    SOURCE_PAUL,
)
# The limits of the interior solve: what the estimates cover, where the truncation is reported, the return planes'
# width and its check.
CONDUCTOR_LIMITS = ("the estimates cover the discretisation; the outer box's truncation is reported in `trunc`; the return "
                    "planes' width acts at low frequency and is checked with the setting width_check")
# Without conductor loss: the note's own clauses after "none: " and its warning's "alpha, Z and eps_eff include
# dielectric loss only" (NO_SIGMA_WARNING and the others above).
_NONE_LIMIT_TAIL = "alpha, Z and eps_eff include dielectric loss only"
# Dielectric blocks. G is first order in the loss tangent (higher orders are neglected); df is accepted up to 0.1 for
# that reason.
DIELECTRIC_G_LIMIT = "G is first order in the loss tangent, with df up to 0.1"
# G's estimate (`modes.<m>.est`): C's relative estimate times 1.25, not a bound; the factor is chosen on 162 comparisons
# where C's estimate alone gave est / error down to 0.95, and covers that ratio with about 19 % to spare.
DIELECTRIC_EST_LIMIT = "the estimate of G is the capacitance's relative estimate times 1.25"
# The constant model.
CONSTANT_LIMIT = ("the constant model applies er and df at every frequency; the wideband Debye model gives a "
                  "causal response")
# The wideband Debye model: causal by construction; f1 = 1 kHz and f2 = 1 THz are the product's defaults, not material
# data (the model describes no particular material).
DEBYE_LIMIT = "the wideband Debye model is causal by construction; f1 and f2 default to 1 kHz and 1 THz"
# The wideband Debye model's source; the closed form used is derived from the model's definition.
DEBYE_SOURCE = ("A. R. Djordjevic, R. M. Biljic, V. D. Likar-Smiljanic, T. K. Sarkar, \"Wideband frequency-domain "
                "characterization of FR-4 and time-domain causality\", IEEE Trans. EMC 43(4), 662-667, 2001: the wideband "
                "Debye model; the closed form used is derived from its definition")
# A typed er and df: the values are the caller's inputs.
TYPED_SOURCE = "er and df: the caller's inputs for this material"
# The laminate library supplies the inputs, not a model; no conversion is applied to a printed value; the layer's
# thickness and subtype are not checked against the construction's.
LIBRARY_LIMIT = ("er and df are the construction's Dk and Df printed at 10 GHz; the other printed frequencies are "
                 "reported beside them")


def conductor_record(note: str) -> tuple[list[str], str]:
    """`loss_model.conductor_sources` and `conductor_limits` for the conductor text ``note``: the interior solve's
    sources and its limits (`CONDUCTOR_LIMITS`); without conductor loss, the line equations' source and
    the note's own clauses."""
    if note.startswith("none: "):
        return [SOURCE_PAUL], f"{note[len('none: '):]}; {_NONE_LIMIT_TAIL}"
    return list(CONDUCTOR_SOURCES), CONDUCTOR_LIMITS


def dielectric_record(model: str, library: dict | None) -> dict:
    """`sources` and `limits` of one `loss_model.dielectric.<key>`: where er and df come from (the caller, or the
    maker's document as `library.document` names it), the model's source, the line equations'; the model's limits, G's,
    its estimate's and, for a library material, the library's."""
    if library is None:
        values = TYPED_SOURCE
    else:
        d = library["document"]
        values = (f"er and df: the construction's Dk and Df printed at 10 GHz in the maker's document: {d['maker']}, "
                  f"\"{d['title']}\", {d['revision']}, {d['date_printed']} (library.document; the places in library.dk "
                  f"and library.df)")
    sources = [values] + ([DEBYE_SOURCE] if model == "wideband_debye" else []) + [SOURCE_PAUL]
    limits = [DEBYE_LIMIT if model == "wideband_debye" else CONSTANT_LIMIT, DIELECTRIC_G_LIMIT, DIELECTRIC_EST_LIMIT]
    if library is not None:
        limits.append(LIBRARY_LIMIT)
        if library.get("er_freq_basis") not in (None, "printed"):
            limits.append(f"er_freq: {library['er_freq_basis']}")
    return {"sources": sources, "limits": "; ".join(limits)}


def budget_parts(omega: float, alpha: float | None, c: float, g_pul: float, smooth: tuple[float, float, float] | None,
                 conductor: bool, rough: bool) -> dict:
    """One point's and mode's budget: ``alpha`` the mode's α (None where the conductor part did not reach the point),
    ``c`` C, ``g_pul`` G (= ωg), ``smooth`` (R_s, L_s, α_s) of the smooth (drawn) section with conductor loss, α_s =
    A(R_s, L_s, G) as the call formed it. Without conductivity the dielectric part is α and the others 0; with it
    α_d = A(0, L_s, G), α_c = α_s − α_d, α_r = α − α_s (0 without roughness). Zeros where a loss is absent are
    structural (G = 0: α_d = 0). Signs as computed, not clamped. dB/m = 20·log10(e)·Np/m."""
    if alpha is None:
        np_ = {k: None for k in (*BUDGET_ORDER, "total")}
    elif not conductor:
        np_ = {"dielectric": 0.0 if g_pul == 0.0 else alpha, "conductor": 0.0, "roughness": 0.0, "total": alpha}
    else:
        r_s, l_s, a_s = smooth
        a_d = 0.0 if g_pul == 0.0 else mode_rl(omega, 0.0, l_s, c, g_pul)["alpha_np_per_m"]
        np_ = {"dielectric": a_d, "conductor": a_s - a_d, "roughness": alpha - a_s if rough else 0.0, "total": alpha}
    out = {f"{k}_np_per_m": v for k, v in np_.items()}
    out.update({f"{k}_db_per_m": None if v is None else v * DB_PER_NP for k, v in np_.items()})
    return out


def _abs_est(x, rel) -> np.ndarray | None:
    """Absolute per-entry estimates from relative ones; None when a nonzero entry has none."""
    if rel is None:
        return None
    x = np.asarray(x, float)
    out = np.zeros_like(x)
    for i in range(len(x)):
        for j in range(len(x)):
            e = rel[i][j]
            if e is None:
                if x[i, j] != 0.0:
                    return None
                continue
            out[i, j] = e * abs(x[i, j])
    return out


def general_point(f: float, mv: dict, pc: dict | None, conductor: bool, vp: dict, losses: dict, ok: bool,
                  dependent: bool, calibrated: bool = COMPANION_CALIBRATED, rough: tuple[dict, dict] | None = None) -> dict:
    """One point of a general line (`extract.lossy_general`): the matrices with their per-entry estimates (C's from the
    whole section's excitation estimates, G's 1.25 × C's, R's and L's the interior solve's `rl_est`; without
    conductivity L is the lossless one with its estimate), the modes, Zc and a pair's Zdiff and Zcm. With ``rough``
    (the drawn section's ``mv`` and ``vp``) also "smooth", the drawn section's values as a call without roughness gives them, the flags "roughness" (true where
    any excitation has it), "interp_check" and "corner" (the largest over the excitations); each mode's α beyond its
    dielectric part is then divided between conductor and roughness by the copper loss of the mode's own currents
    (`extract.lossy_general.roughness_shares`)."""
    omega = 2.0 * math.pi * f
    if dependent:  # ε′(f): this point's C and its estimates
        c, c0 = mv["c"], mv["c0"]
        _, gest = general_line(c, c0, mv["rel"])
        c_m, est_c, l_lossless, est_l0 = c.tolist(), gest["matrices"]["c_matrix"], _l_matrix(c0), gest["matrices"]["l_matrix"]
    else:  # as the analysis reports them, bit for bit
        o, q = vp["outputs"], vp["quality"]
        c_m, l_lossless = o["c_matrix"], o["l_matrix"]
        est_c, est_l0 = q["est_error_matrices"]["c_matrix"], q["est_error_matrices"]["l_matrix"]
        if mv.get("widened"):
            own = general_line(mv["c"], mv["c0"], mv["rel"])[1]["matrices"]
            est_c, est_l0 = own["c_matrix"], own["l_matrix"]
    g_m = (omega * mv["g"]).tolist()
    est_g = [[None if e is None else 1.25 * e for e in row] for row in est_c]
    point = {"f_hz": f, "r_matrix": None, "l_matrix": l_lossless, "g_matrix": g_m, "c_matrix": c_m}
    rl_est = rl_trunc = None
    est_r, est_l = None, est_l0
    if conductor:
        if pc is None:  # not computed (the conductor part's time budget)
            point.update(l_matrix=None)
        else:
            point.update(r_matrix=pc["r_matrix"], l_matrix=pc["l_matrix"])
            er, el = matrix_estimates(pc["modes"])
            rl_est = {"r": er, "l": el, "calibrated": calibrated}
            tr, tl = matrix_truncation(pc["modes"])
            rl_trunc = {"r": tr, "l": tl}
            est_r, est_l = er, el
    n = len(c_m)
    if point["l_matrix"] is None or f == 0.0:
        modes = [{"alpha_np_per_m": 0.0 if f == 0.0 and point["l_matrix"] is not None else None,
                  "beta_rad_per_m": 0.0 if f == 0.0 and point["l_matrix"] is not None else None,
                  "eps_eff": None, "resolved": None, "est": {"alpha": None, "eps_eff": None}} for _ in range(n)]
        lines = {"zc_matrix": None, "z_diff": None, "z_comm": None, "est": {"zc_matrix": None, "z_diff": None,
                                                                            "z_comm": None}}
        budget = [None] * n
    else:
        r = np.zeros((n, n)) if point["r_matrix"] is None else np.asarray(point["r_matrix"], float)
        est = {"r": np.zeros((n, n)) if point["r_matrix"] is None else _abs_est(r, est_r),
               "l": _abs_est(point["l_matrix"], est_l), "g": _abs_est(g_m, est_g), "c": _abs_est(c_m, est_c)}
        lines = general_lossy(r, np.asarray(point["l_matrix"]), np.asarray(g_m), np.asarray(c_m), f, est)
        modes = lines["modes"]
        a_d = dielectric_alpha(np.asarray(point["l_matrix"]), np.asarray(g_m), np.asarray(c_m), f)
        budget = [(a_d[k], m["alpha_np_per_m"]) for k, m in enumerate(modes)]
    smooth = None
    if rough and pc is not None:
        smooth = general_point(f, rough[0], pc["smooth"], conductor, rough[1], losses, ok, dependent, calibrated)
    shares = [0.0] * n
    if smooth is not None and f > 0.0:
        shares = roughness_shares(point["r_matrix"], smooth["r_matrix"], point["l_matrix"], np.asarray(g_m), np.asarray(c_m), f)
    for m, b, share in zip(modes, budget, shares):
        if b is None:
            np_ = {k: None for k in (*BUDGET_ORDER, "total")}
        else:
            a_d, a = b
            rough_part = share * (a - a_d) if share else 0.0
            np_ = {"dielectric": a_d, "conductor": a - a_d - rough_part if conductor else 0.0, "roughness": rough_part, "total": a}
        m["loss_budget"] = {**{f"{k}_np_per_m": v for k, v in np_.items()},
                            **{f"{k}_db_per_m": None if v is None else v * DB_PER_NP for k, v in np_.items()}}
    point.update({"modes": modes, "zc_matrix": lines["zc_matrix"], "z_diff": lines["z_diff"], "z_comm": lines["z_comm"],
                  "est": {"c_matrix": est_c, "g_matrix": est_g, "l_matrix": est_l if not conductor else None,
                          **lines["est"]},
                  "dielectric": {k: dict(zip(("eps_r", "tan_delta"), m.at(f))) for k, m in losses.items()},
                  "converged": ok, "band_checked": None})
    if conductor:
        point.update(width_checked=None if pc is None else False, rl_est=rl_est, rl_trunc=rl_trunc)
    if rough:
        point.update(_general_rough(pc, smooth))
    return point


SMOOTH_KEYS = ("r_matrix", "l_matrix", "modes", "zc_matrix", "z_diff", "z_comm", "est", "rl_est")


def _general_rough(pc: dict | None, smooth: dict | None) -> dict:
    """A rough general line's extra fields at one point (`general_point`); null at a point not computed."""
    if pc is None or smooth is None:
        return {"smooth": None, "roughness": None, "interp_check": None, "corner": None}
    q = list(pc["modes"].values())
    checks = [m["interp_check"] for m in q]
    corners = [m["corner"] for m in q]
    return {"smooth": {k: smooth[k] for k in SMOOTH_KEYS},
            "roughness": {**pc["flags"], "corner_low": any(m["corner_low"] for m in q)},
            "interp_check": None if None in checks else {x: max(c[x] for c in checks) for x in ("r", "l")},
            "corner": None if None in corners else {"s": corners[0]["s"],
                                                    "correction_rel": max(c["correction_rel"] for c in corners)}}


def _l_matrix(c0: np.ndarray) -> list:
    return (np.linalg.inv(c0) / C_LIGHT ** 2).tolist()  # L = μ0ε0·C0⁻¹


def analyze_lossy(stackup: dict, structure: dict, settings: dict | None = None, *, laminates: dict | None = None,
                  _force_split: bool = False, _err_tol_scale: float = 1.0) -> dict:
    """A lossy analysis: validate the loss inputs, run the lossless analysis, evaluate G (and, with a
    frequency-dependent model, C) on the common final meshes, assemble `result-v1`. When a merged equal-εr region has
    parts of different loss, the points come from a second analysis of the split cross-section. ``laminates`` is the
    record a laminate-library material names its construction in. ``_force_split``
    (tests) splits every slab; ``_err_tol_scale`` (tests) scales the points' err_tol to exercise the one continuation
    of the adaptive loop on the common mesh."""
    from cuzo.api import analyze  # the API module dispatches here; imported late to avoid a cycle

    t0 = time.perf_counter()
    t_call = _now()  # the caller's time budget counts from here
    st = validate_structure(structure)
    # laminate-library materials → the record's 10 GHz numbers, at one point, before anything reads the stackup;
    # without one the same object, unchanged. The hashes are those of the stackup as given, with the constructions and
    # documents its references resolved to.
    given = stackup
    stackup, library = resolve_library(stackup, laminates)
    layers = validate_stackup(stackup)
    given = with_entries(given, library)
    r = resolve(layers, st)
    losses, loss_warnings = material_losses(stackup, layers, st, r)
    planes = return_planes(st, r, layers)
    refuse_zero_thickness(stackup, st, r)
    rough = roughness_part(stackup, st, r, planes)  # validated before any solve; (record, faces) or None
    groups = loss_split_groups(r, losses, force=_force_split)
    sink: list = []
    v0 = analyze(stackup, lossless_request(structure), settings, _sink=sink, _hash_stackup=given)
    vp, solved = v0, sink[-1]  # the analysis the points come from
    if groups:
        sink_split: list = []
        vp = analyze(stackup, lossless_request(structure), settings, _sink=sink_split, _split=groups, _hash_stackup=given)
        solved = sink_split[-1]
    general = v0["outputs"].get("modes") is not None  # a general line (its whole section's matrices)
    p = preset(v0["settings"])
    order = p.order
    freqs = list(st.frequencies_hz)
    dependent = any(m.frequency_dependent for m in losses.values())
    if dependent:
        b = v0["settings"]["budget"]
        s = AdaptSettings(order=order, estimator="residual", strategy="bisect", theta=p.theta, safety=p.safety,
                          err_tol=p.err_tol * _err_tol_scale, param_tol=p.param_tol * _err_tol_scale,
                          max_nodes=b["max_nodes"], max_iterations=b["max_iterations"], time_s=b["time_s"],
                          reserve_solves=1.0)

    def values(result: dict, solved, copper: CopperFaces | None = None) -> tuple[list[dict], list[str], list[bool]]:
        """C, C0 and G/ω at every point from one analysis, its warnings, and whether each point converged."""
        ok = bool(result["quality"]["converged"])
        if not dependent:
            return [constant_values(solved, r, losses, order, general, copper)] * len(freqs), [], [ok] * len(freqs)
        found, warned, conv = dependent_values(solved, r, losses, order, s, freqs, general, copper)
        return found, warned, [ok and c for c in conv]

    per_point, extra_warnings, points_converged = values(vp, solved)
    limit = conductor_limit(settings, _now() - t_call)
    cond, conductor_note, cond_warnings = conductor_part(stackup, structure, st, r, settings, limit,
                                                         rough[1] if rough else None)
    drawn, vd = per_point, vp  # the drawn section's: the smooth values, and the points' own without roughness
    if rough and (rough[2].moved or any(  # a copper face or a boundary between two materials lies elsewhere than drawn
            _layers(place(pt.problem, pt.problem, rough[2], _UM), r, losses, f, rough[2]) != _layers(pt.problem, r, losses, f)
            for _, pt in solved.parts for f in freqs)):
        found: list = []
        vp = analyze(stackup, lossless_request(structure), settings, _sink=found, _split=groups, _hash_stackup=given,
                     _copper=rough[2])
        per_point, warned, conv = values(vp, found[-1], rough[2])
        extra_warnings.extend(f"C and G with the rough faces' charge at the peaks: {w}" for w in [*vp["quality"]["warnings"], *warned])
        points_converged = [a and b for a, b in zip(points_converged, conv)]
    names, weights = (("line",), np.eye(1)) if not v0["coupled"] else excitations(len(per_point[0]["c0"]))
    narrow = width_change(stackup, structure, r, planes, drawn[0]["c0"], names, weights,
                          (v0["settings"]["budget"].get("max_nodes") or NODE_CEILING),
                          conductor_limit(settings, _now() - t_call)[0] != "not_started")
    quality = copy.deepcopy(v0["quality"])
    if narrow is not None:  # a return plane narrower than the default rule's: C, C0 and G are a wide plane's
        per_point, drawn = ([widened_values(mv, narrow[0]) for mv in x] for x in (per_point, drawn))
        met = widened_quality(quality, sink[-1], narrow[0], p.err_tol)
        quality["return_plane_width"] = narrow[1]
        points_converged = [ok and all(met.values()) for ok in points_converged]
        extra_warnings.append(narrow[2])
    coplanar = cond is not None and r.family == "gcpw"  # the ground-width fields' lines
    calibrated = ONE_MESH_CALIBRATED if cond is not None and cond.get("one_mesh") else COMPANION_CALIBRATED
    if conductor_note == CONDUCTOR_NOT_STARTED:  # not computed at any point
        points_converged = [False] * len(points_converged)
    if cond is not None:
        if not cond["complete"]:
            points_converged = [ok and i < len(cond["points"]) for i, ok in enumerate(points_converged)]
        if any(f == 0.0 for f in freqs[:len(cond["points"])]) and not general:
            cond_warnings.append(DC_NOTE)
    if general and 0.0 in freqs:
        cond_warnings.append(GENERAL_DC_NOTE)
    points = []
    for i, (f, mv, ok) in enumerate(zip(freqs, per_point, points_converged)):
        omega = 2.0 * math.pi * f
        # with conductor loss: this point's R and L (None when the time budget stopped before it)
        pc = None if cond is None or i >= len(cond["points"]) else cond["points"][i]
        if general:
            points.append(general_point(f, mv, pc, cond is not None, vp, losses, ok, dependent, calibrated,
                                        (drawn[i], vd) if rough and cond is not None else None))
            continue
        modes = {}
        for name, (c, c0, g, rho, rho0) in mv["modes"].items():
            est = estimates(rho, rho0)
            if cond is None:  # dielectric loss only: L from C0, as the lossless analysis gives it
                l_pul = 1.0 / (C_LIGHT ** 2 * c0)
                q = mode(omega, l_pul, c, g)
            elif pc is None:  # not computed (the conductor part's time budget): conductor-dependent fields null
                l_pul, q = None, {"alpha_np_per_m": None, "beta_rad_per_m": None, "eps_eff": None, "z": None}
                est.update(alpha=None, z=None, eps_eff=None, r=None, l=None)
            else:  # R and L of the interior solve, G and C of the dielectric analysis
                cm = pc["modes"][name]
                l_pul = cm["L"]
                q = mode_rl(omega, cm["R"], l_pul, c, omega * g)
                est.update(estimates_rl(omega, cm["R"], l_pul, c, omega * g, cm["est_R"], cm["est_L"], est["c"],
                                        est["g"]))
                est.update(r=cm["est_R"], l=cm["est_L"])  # the interior solve's own (E-C, calibrated factors); null
                # when the mesh's companion could not be built
            modes[name] = {"c": c, "l": l_pul, "g": omega * g, "alpha_np_per_m": q["alpha_np_per_m"],
                           "beta_rad_per_m": q["beta_rad_per_m"], "eps_eff": q["eps_eff"], "z": _cx(q["z"]),
                           "est": est}
            if rough and cond is not None:  # additive, with roughness only: the drawn section's values
                cd, _, gd, *rhos = drawn[i]["modes"][name]
                modes[name]["smooth"] = None if pc is None else _smooth_mode(omega, pc["smooth"]["modes"][name], cd, gd, *rhos)
                modes[name]["roughness"] = None if pc is None else dict(pc["flags"], **(
                    {"corner_low": pc["modes"][name]["corner_low"]} if "corner_low" in pc["modes"][name] else {}))
                modes[name]["interp_check"] = None if pc is None else pc["modes"][name]["interp_check"]
                modes[name]["corner"] = None if pc is None else pc["modes"][name]["corner"]  # the corner term
            if cond is not None:  # additive, only with conductor loss: the mode's R
                modes[name]["r"] = None if pc is None else pc["modes"][name]["R"]
                modes[name]["trunc"] = None if pc is None else truncation(pc["modes"][name])
                modes[name]["width"] = None if pc is None else pc["modes"][name].get("width")
                modes[name]["width_change"] = None if pc is None else pc["modes"][name].get("width_change")
                if coplanar:  # additive, only on a line with coplanar grounds (absent elsewhere)
                    modes[name]["ground_width"] = None if pc is None else pc["modes"][name].get("ground_width")
                    modes[name]["ground_width_change"] = (None if pc is None else
                                                          pc["modes"][name].get("ground_width_change"))
            # additive, every lossy call: the insertion-loss budget
            sm, (cb, _, gb, *_) = None, drawn[i]["modes"][name]  # with roughness the first two parts are the smooth line's
            if cond is not None and pc is not None:
                if rough:  # the drawn section's R, L and α (`_smooth_mode`'s, bit for bit a call without roughness)
                    s_m = pc["smooth"]["modes"][name]
                    sm = (s_m["R"], s_m["L"], modes[name]["smooth"]["alpha_np_per_m"])
                else:  # the call's own R, L and α
                    sm = (pc["modes"][name]["R"], l_pul, q["alpha_np_per_m"])
            modes[name]["loss_budget"] = budget_parts(omega, q["alpha_np_per_m"], cb, omega * gb, sm, cond is not None,
                                                      bool(rough))
        pair = "odd" in modes
        if dependent:
            c_m, l_m = mv["c"].tolist(), _l_matrix(mv["c0"])
        else:  # as the analysis reports them, bit for bit
            o = vp["outputs"]
            c_m, l_m = (o["c_matrix"], o["l_matrix"]) if o.get("c_matrix") is not None else ([[o["c_pul"]]], [[o["l_pul"]]])
        r_m = None
        if cond is not None:
            r_m, l_m = (pc["r_matrix"], pc["l_matrix"]) if pc is not None else (None, None)
        points.append({
            "f_hz": f, "r_matrix": r_m, "l_matrix": l_m, "g_matrix": (omega * mv["g"]).tolist(), "c_matrix": c_m,
            "modes": modes,
            "z_diff": [2 * x for x in modes["odd"]["z"]] if pair and modes["odd"]["z"] is not None else None,
            "z_comm": [0.5 * x for x in modes["even"]["z"]] if pair and modes["even"]["z"] is not None else None,
            "dielectric": {k: dict(zip(("eps_r", "tan_delta"), m.at(f))) for k, m in losses.items()},
            "converged": ok, "band_checked": None,
        })
        if cond is not None:  # additive: whether the return-width check reached this point
            points[-1]["width_checked"] = None if pc is None else pc.get("width_checked")
            if coplanar:  # the coplanar ground's width mark (absent on other lines)
                points[-1]["ground_width_checked"] = None if pc is None else pc.get("ground_width_checked")
        if rough and cond is not None:  # additive, with roughness only
            if pc is None:
                points[-1]["smooth"] = None
            else:
                sm = pc["smooth"]
                zo = modes["odd"]["smooth"]["z"] if pair else None
                ze = modes["even"]["smooth"]["z"] if pair else None
                points[-1]["smooth"] = {"r_matrix": sm["r_matrix"], "l_matrix": sm["l_matrix"],
                                        "z_diff": [2 * x for x in zo] if zo is not None else None,
                                        "z_comm": [0.5 * x for x in ze] if ze is not None else None}
        if cond is not None:  # additive: the R and L matrices' per-entry relative estimates
            if pc is None:
                points[-1]["rl_est"] = None
            else:
                er, el = matrix_estimates(pc["modes"])
                points[-1]["rl_est"] = {"r": er, "l": el, "calibrated": calibrated}
    quality["warnings"] = [*quality["warnings"], *loss_warnings,
                           *(f"points' split analysis: {w}" for w in (vp["quality"]["warnings"] if groups else [])),
                           *extra_warnings, *cond_warnings]
    quality["converged"] = bool(v0["quality"]["converged"] and all(points_converged))
    quality["quasi_tem_limit_hz"] = None
    result = {
        "schema": "result-v1",
        "input_hash": input_hash(given, structure, v0["settings"]),
        "family": v0["family"],
        "coupled": v0["coupled"],
        "n_conductors": len(points[0]["c_matrix"]),
        "geometry_resolved": {**copy.deepcopy(v0["geometry_resolved"]), "return_planes": planes},
        "lossless": v0,
        "frequencies_hz": freqs,
        "points": points,
        "points_mesh": {"source": "split_analysis", "note": SPLIT_NOTE} if groups else
        {"source": "lossless_analysis", "note": None},
        "loss_model": {"conductor": conductor_note,
                       **dict(zip(("conductor_sources", "conductor_limits"), conductor_record(conductor_note))),
                       "dielectric": {k: m.report() for k, m in losses.items()},
                       "loss_budget": {"definition": BUDGET_DEFINITION, "order": list(BUDGET_ORDER), "text": BUDGET_TEXT},
                       "validation_statement": VALIDATION_STATEMENT},
        "quality": quality,
        "solver_version": __version__,
        "settings": copy.deepcopy(v0["settings"]),
    }
    for key, ref in library.items():  # additive, with a laminate-library material of the cross-section
        if key in losses:
            result["loss_model"]["dielectric"][key]["library"] = result_record(ref, losses[key].at)
    for key, m in losses.items():  # additive: each material's sources and limits
        block = result["loss_model"]["dielectric"][key]
        block.update(dielectric_record(m.model, block.get("library")))
    if rough:  # additive, with roughness only: the record, with the sections the call solved
        rec = copy.deepcopy(rough[0])
        if cond is not None:
            rec["sections"] = cond["sections"]
            rec["interp_check"] = cond["interp_check"]
            rec["corner_term"] = cond["corner_term"]  # additive: the corner term and where it applies
        result["loss_model"]["roughness"] = rec
    if cond is not None and cond["bands"] is not None:  # additive: the two-mesh call's band edge and the jump there
        jump = cond["bands"]["jump"]
        result["conductor_bands"] = {"edge_hz": cond["bands"]["edge_hz"], "jump": None if jump is None else
                                     {m: {"r": j["R"], "l": j["L"]} for m, j in jump.items()}}
    logger.debug("analyze_lossy: %d points, %.3f s", len(points), time.perf_counter() - t0)
    return result
