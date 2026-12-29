"""Conductor roughness: the input fields, their validation, `loss_model.roughness`'s record and the rough conductor
loss.

**The model the record describes:** the gradient model's
normal profile, σ(x) = σ_bulk·Φ(x/Rq) (G. Gold, K. Helmreich, "A Physical Surface Roughness Model and Its Applications",
IEEE Trans. MTT 65(10), 2017, Eq. 20), its one-dimensional surface impedance over [−5Rq, ∞) (ibid. Eqs. 25, 36), referred
to the mean surface; for the field outside, each rough face acts as a smooth face moved along its outward normal by
d = (X_s − X_m)/(ωμ0) carrying the rough surface resistance: moving the reference plane changes only the reactive term
(C. L. Holloway, E. F. Kuester, Radio Science 35(3), 661 – 681, 2000, § 2.5, Eqs. 78 – 79; and, by Eqs. 4 and 9 of
their IEEE Trans. MTT 48(10), 1601 – 1610, 2000, the loss depends on Im α_m only). That the displaced section's own L
carries the first-order change of a moved face is this project's own check (a perturbation integral over the moved
faces against the conductor call's finite-difference sensitivity), not a cited result. **The drawn face's level** states
where the drawn face lies in the profile, x µm outside the mean surface: "mean_surface" (x = 0), "peaks" (x = Rz / 2 of
that face; Rz as IPC-TM-650 2.2.17A defines it, a profile symmetric about its mean assumed) or {"um": x}. The face then
moves by m = d − x, so at DC (d = 0) each rough face lies x inside the drawn one and the copper area is smaller than drawn.

**Scope:** a lossy call with conductor loss and roughness is computed by `rough_conductor`. A lossless call accepts
`roughness` and ignores it without validation, as it does `df`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace

from cuzo import roughness_general as rgen
from cuzo.errors import InvalidInputError
from cuzo.geometry.copper_faces import CopperFaces

MODEL = "gradient"
LEVEL_NAMES = ("mean_surface", "peaks")
FACE_KEYS = ("top", "bottom", "sides")  # the copper layer's sides in the stackup's order (top first), and a trace's sides
FACE_FIELDS = ("rq", "rz", "level")
LAYER_FIELDS = ("model", *FACE_FIELDS, *FACE_KEYS)

SOURCES = (
    "G. Gold, K. Helmreich, \"A Physical Surface Roughness Model and Its Applications\", IEEE Trans. MTT 65(10), 2017: "
    "Eq. 20 (the profile), Eqs. 25 and 36 (the one-dimensional surface impedance over [-5Rq, inf))",
    "C. L. Holloway, E. F. Kuester, Radio Science 35(3), 661-681, 2000, section 2.5, Eqs. 78-79: moving the reference "
    "plane changes only the reactive term",
    "C. L. Holloway, E. F. Kuester, IEEE Trans. MTT 48(10), 1601-1610, 2000, Eqs. 4 and 9: the loss depends on the "
    "imaginary part of the magnetic polarisability only, so the reference plane does not enter it",
    "IPC-TM-650 2.2.18.1, 1994, section 6.0: the thickness between the tooth tips of the two foils is the electrical one (C and G)",
    "Simonovich, \"A Tale of Two Data Sheets and How Foil Roughness Affects Dk\", white paper, 2022, Eq. 1: the capacitance of a "
    "laminate thinner by the foils' roughness heights (C and G)",
)
RANGE = ("the one-dimensional surface impedance over [-5Rq, inf), referred to the mean surface; the move "
         "d = (X_s - X_m)/(omega mu0) does not depend on that range once it covers the profile")
LEVEL_NOTE = ("the level states where the drawn face lies in the profile, in um outside its mean surface: "
              "mean_surface 0, peaks half of that face's Rz, or a value in um")
COST = ("a call with roughness solves the conductor section at three moves of the rough faces and interpolates in "
        "the move")
# The limits text. Its numbers: 204 graded-profile reference rows, rq 0.3 - 3 um, corner angles 45 - 90 degrees and
# 0.71 % rms (rounded up from 0.00707) from the calibration of the corner term on those rows; `RANGE_PCT`: the product's
# call against every graded-profile reference read, rounded outward. A reference shapes the profile at a corner by a rule of its
# own, and R's ranges name it: with every face rough they hold for both rules read with the section at the mean surface, and so for
# every level, since a call at a level is the mean-surface call on the section moved by it; one rough trace face beside smooth ones is
# read under the rule whose single faces add up to all of them (1.07 to 1.09 times; the other rule 1.24 to 1.53 times). References
# that draw the face outside the mean surface and cut the profile at it hold another corner (down to -10.7 %) and are not counted.
# R's highest and L's lowest: the odd mode of a pair 30 um and 50 um apart.
RANGE_PCT = {
    "r": {"every_face_rough": [-2.3, 5.7], "beside_smooth_faces": [-4.7, 0.3]},
    "l": {"rectangle": [-1.1, 0.9], "sloped_sides": [-5.4, 1.1]},
}
LIMITS = ("the gradient model per rough face with a corner correction at every corner where two rough faces meet; the "
          "correction's two constants are calibrated against 204 graded-profile reference solutions on copper (rq 0.3 to "
          "3 um, up to 40 GHz, corner angles 45 to 90 degrees); against those references the resistance agrees within "
          "0.71 % rms; with every face rough it lies within -2.3 to +5.7 % of the references; "
          "the inductance lies within -1.1 to +0.9 % for rectangles and -5.4 to +1.1 % for sloped sides; C and G are those of "
          "smooth copper whose rough faces lie at the profile's peaks (electrical_um); the level sets where the drawn face lies "
          "in the profile and with it the direction of the inductance change")
CORNER_READ_MAX = 0.13719341864676862  # the corner term's largest relative correction on the reference rows, computed
# from them; a larger one warns

# Messages
NEEDS_CONDUCTOR = ("roughness acts on conductor loss only: give the copper conductivity of the signal layer and every "
                   "return plane, or remove 'roughness'")
NO_CONDUCTOR_LOSS = ("roughness acts on conductor loss only, which is not computed for this line ({why}); remove "
                     "'roughness'")
NOT_DICT = "must be an object"
UNKNOWN_KEY = "unknown key '{key}' (allowed: {allowed})"
BAD_MODEL = "unknown roughness model '{v}': the supported model is 'gradient' (a normal height profile with its rms height rq)"
NO_MODEL = "'model' is required when a face is rough (the supported model is 'gradient')"
BAD_POS = "must be a finite number > 0 (um)"
NO_RQ = "this face is given but has no rms height: give 'rq' (um) here or on the layer, or set the face to null"
NO_LEVEL = ("'level' is required for a rough face: 'mean_surface', 'peaks' (half of that face's rz) or {\"um\": x} "
            "(the drawn face x um outside the profile's mean surface); it states where the drawn face lies, and it "
            "changes R, L and C down to DC")
BAD_LEVEL = "must be 'mean_surface', 'peaks' or an object {\"um\": x} with x a finite number >= 0"
PEAKS_NO_RZ = ("'peaks' needs this face's rz (um, the peak-to-valley height): the level is then rz / 2; there is no "
               "default without it; give 'rz', or the level in um")
PLANE_SIDES = "a return plane's sides are not roughened: only its face toward the trace is"
DC_DIMENSION = ("with the rough faces moved to their mean surfaces (the levels given), the {what} at DC would be "
                "{value:g} um (drawn {drawn:g} um): the levels exceed the conductor; check 'level' and 'rz'")
MESSAGES = (NEEDS_CONDUCTOR, NO_CONDUCTOR_LOSS, NOT_DICT, UNKNOWN_KEY, BAD_MODEL, NO_MODEL, BAD_POS, NO_RQ, NO_LEVEL, BAD_LEVEL,
            PEAKS_NO_RZ, PLANE_SIDES, DC_DIMENSION, LEVEL_NOTE, COST, LIMITS, RANGE)


@dataclass(frozen=True)
class FaceRoughness:
    layer: str
    side: str  # "top" | "bottom" | "sides" (the stackup's sides; "sides" a trace's etched sides)
    role: str  # "trace_bottom" | "trace_top" | "trace_sides" | "plane_facing" (the cross-section's faces)
    rq_um: float
    rz_um: float | None
    level: str  # "mean_surface" | "peaks" | "um"
    level_um: float


def _layer_index(stackup: dict, lid: str) -> int:
    return next(k for k, d in enumerate(stackup["layers"]) if isinstance(d, dict) and d.get("id") == lid)


def given(stackup: dict, ids: tuple[str, ...]) -> bool:
    """Whether any of the layers ``ids`` carries a `roughness` other than null."""
    return any(stackup["layers"][_layer_index(stackup, lid)].get("roughness") is not None for lid in ids)


def _pos(v, path: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise InvalidInputError(path, BAD_POS)
    return float(v)


def _level(v, rz: float | None, path: str) -> tuple[str, float]:
    if v is None:
        raise InvalidInputError(path, NO_LEVEL)
    if v == "mean_surface":
        return "mean_surface", 0.0
    if v == "peaks":
        if rz is None:
            raise InvalidInputError(path, PEAKS_NO_RZ)
        return "peaks", rz / 2.0
    if isinstance(v, dict) and set(v) == {"um"}:
        x = v["um"]
        if not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) and x >= 0:
            return "um", float(x)
    raise InvalidInputError(path, BAD_LEVEL)


def _roles(stackup: dict, signal: str, planes: tuple[str, ...], second: str | None = None) -> dict[tuple[str, str], str]:
    """(layer id, stackup side) → the cross-section face it is. The trace's face toward the first reference plane is the
    cross-section's bottom face; a plane's face toward the signal layer is its facing face. ``second``: a broadside
    pair's second trace layer, its faces as the signal layer's."""
    i_s = _layer_index(stackup, signal)
    toward = "bottom" if _layer_index(stackup, planes[0]) > i_s else "top"
    away = "top" if toward == "bottom" else "bottom"
    out = {}
    for lid in (signal, *((second,) if second else ())):
        out.update({(lid, toward): "trace_bottom", (lid, away): "trace_top", (lid, "sides"): "trace_sides"})
    for p in planes:
        out[(p, "top" if _layer_index(stackup, p) > i_s else "bottom")] = "plane_facing"
    return out


def parse(stackup: dict, signal: str, planes: tuple[str, ...], conductor: bool | str, second: str | None = None
          ) -> tuple[dict[str, FaceRoughness], list[str]]:
    """The rough faces of the line (key "<layer>.<side>") and the faces given but not roughened (a plane's face away
    from the trace), from the signal layer's and the reference planes' `roughness`. ``conductor``:
    True when the call computes conductor loss; False when no conductivity is given; otherwise the reason it is not
    computed for this line (a self-contained phrase). ``second``: a broadside pair's second trace layer.
    `InvalidInputError` with the field path."""
    ids = (signal, *((second,) if second else ()), *planes)
    if not given(stackup, ids):
        return {}, []
    if conductor is not True:
        k = next(_layer_index(stackup, i) for i in ids if stackup["layers"][_layer_index(stackup, i)].get("roughness") is not None)
        raise InvalidInputError(f"stackup.layers[{k}].roughness",
                                NEEDS_CONDUCTOR if conductor is False else NO_CONDUCTOR_LOSS.format(why=conductor))
    roles = _roles(stackup, signal, planes, second)
    faces: dict[str, FaceRoughness] = {}
    ignored: list[str] = []
    for lid in ids:
        k = _layer_index(stackup, lid)
        raw = stackup["layers"][k].get("roughness")
        if raw is None:
            continue
        path = f"stackup.layers[{k}].roughness"
        if not isinstance(raw, dict):
            raise InvalidInputError(path, NOT_DICT)
        for key in raw:
            if key not in LAYER_FIELDS:
                raise InvalidInputError(f"{path}.{key}", UNKNOWN_KEY.format(key=key, allowed=", ".join(LAYER_FIELDS)))
        plane = lid in planes
        if plane and raw.get("sides") is not None:
            raise InvalidInputError(f"{path}.sides", PLANE_SIDES)
        model = raw.get("model")
        if model is not None and model != MODEL:
            raise InvalidInputError(f"{path}.model", BAD_MODEL.format(v=model))
        base = {f: raw.get(f) for f in FACE_FIELDS}
        if base["rq"] is not None:
            _pos(base["rq"], f"{path}.rq")
        if base["rz"] is not None:
            _pos(base["rz"], f"{path}.rz")
        for side in FACE_KEYS:
            if plane and side == "sides":
                continue
            fpath = f"{path}.{side}"
            if side in raw:
                fr = raw[side]
                if fr is None:  # this face smooth
                    continue
                if not isinstance(fr, dict):
                    raise InvalidInputError(fpath, NOT_DICT)
                for key in fr:
                    if key not in FACE_FIELDS:
                        raise InvalidInputError(f"{fpath}.{key}", UNKNOWN_KEY.format(key=key, allowed=", ".join(FACE_FIELDS)))
                v = {f: fr.get(f, base[f]) for f in FACE_FIELDS}
                src = {f: (f"{fpath}.{f}" if f in fr else f"{path}.{f}") for f in FACE_FIELDS}
                if v["rq"] is None:
                    raise InvalidInputError(fpath, NO_RQ)
            else:
                if base["rq"] is None:  # neither the layer nor the face gives a height: this face smooth
                    continue
                v, src = base, {f: f"{path}.{f}" for f in FACE_FIELDS}
            rq = _pos(v["rq"], src["rq"])
            rz = None if v["rz"] is None else _pos(v["rz"], src["rz"])
            if model is None:
                raise InvalidInputError(f"{path}.model", NO_MODEL)
            level, level_um = _level(v["level"], rz, src["level"])
            role = roles.get((lid, side))
            if role is None:
                ignored.append(f"{lid}.{side}")
                continue
            faces[f"{lid}.{side}"] = FaceRoughness(lid, side, role, rq, rz, level, level_um)
    return faces, ignored


def displaced(t: float, w: float, w_top: float | None, mb: float, mt: float, ms: float) -> tuple[float, float, float | None]:
    """A trace's thickness, bottom width and top width with its bottom face moved outward by ``mb``, its top by ``mt``
    and each side by ``ms`` along their outward normals (µm; negative = inward). Each face moves parallel to itself, so
    the sides keep their angle: with r = (w − w_top)/2 and L_s = √(r² + t²), t′ = t + m_b + m_t,
    w′ = w + 2(m_s·L_s + r·m_b)/t, w_top′ = w_top + 2(m_s·L_s − r·m_t)/t (the operations in a fixed order, so
    that sections computed earlier are reproduced bit for bit). ``w_top`` None: a rectangle (r = 0)."""
    wt = w_top or w
    r = (w - wt) / 2
    ls = math.hypot(r, t)
    t2 = t + mb + mt
    w2 = w + 2 * (ms * ls + r * mb) / t
    wt2 = wt + 2 * (ms * ls - r * mt) / t if w_top else None
    return t2, w2, wt2


def dc_areas(faces: dict[str, FaceRoughness], t: float, w: float, w_top: float | None, s: float | None,
             planes_um: list[dict], path_of: dict[str, str], grounds: tuple[float, float] | None = None) -> dict:
    """Each conductor's copper area at DC (every rough face moved inward by its level) against its drawn area, µm² per
    unit length of the cross-section; `InvalidInputError` where a dimension would not be > 0.
    ``grounds`` (g, w_gnd) on a gcpw line: its two grounds take the signal layer's faces: the gap face
    moves as the trace's side, the far end not ("grounds" in the result)."""
    by_role = {f.role: f for f in faces.values()}
    lv = {k: (by_role[k].level_um if k in by_role else 0.0) for k in ("trace_bottom", "trace_top", "trace_sides")}
    t2, w2, wt2 = displaced(t, w, w_top, -lv["trace_bottom"], -lv["trace_top"], -lv["trace_sides"])
    path = next((path_of[f.layer] for f in faces.values() if f.role.startswith("trace")), "roughness")
    for what, val, drawn in (("trace thickness", t2, t), ("trace bottom width", w2, w),
                             ("trace top width", wt2 if wt2 is not None else w2, w_top or w)):
        if val <= 0:
            raise InvalidInputError(path, DC_DIMENSION.format(what=what, value=val, drawn=drawn))
    if s is not None and s - (w2 - w) <= 0:
        raise InvalidInputError(path, DC_DIMENSION.format(what="gap between the traces", value=s - (w2 - w), drawn=s))
    wt_d = w_top or w
    n = 2 if s is not None else 1
    trace = {"drawn_um2": n * t * (w + wt_d) / 2, "dc_um2": n * t2 * (w2 + (wt2 if wt2 is not None else w2)) / 2}
    drawn_p = dc_p = 0.0
    for p in planes_um:
        lvl = next((f.level_um for f in faces.values() if f.role == "plane_facing" and f.layer == p["layer"]), 0.0)
        if p["thickness"] - lvl <= 0:
            raise InvalidInputError(path_of[p["layer"]], DC_DIMENSION.format(
                what=f"thickness of return plane {p['layer']}", value=p["thickness"] - lvl, drawn=p["thickness"]))
        drawn_p += p["width"] * p["thickness"]
        dc_p += p["width"] * (p["thickness"] - lvl)
    out = {"traces": trace, "return": {"drawn_um2": drawn_p, "dc_um2": dc_p}}
    if grounds is not None:
        g, wg = grounds
        dw = (w2 - w) / 2
        e, e2 = (w - wt_d) / 2, (w2 - (wt2 if wt2 is not None else w2)) / 2
        for what, val, drawn in (("gap between the trace and a ground", g - 2 * dw, g), ("ground width", wg + dw, wg),
                                 ("ground top width", wg + dw - e2, wg - e)):
            if val <= 0:
                raise InvalidInputError(path, DC_DIMENSION.format(what=what, value=val, drawn=drawn))
        out["grounds"] = {"drawn_um2": t * (2 * wg - e), "dc_um2": t2 * (2 * (wg + dw) - e2)}  # the section's two
        # grounds, each t · (its bottom width + its top width) / 2
    for v in out.values():
        v["ratio"] = v["dc_um2"] / v["drawn_um2"]
    return out


PEAKS_PER_RQ = 2.28  # the peaks' height above the mean surface over Rq, where no Rz is given: half the median Rz / Rq of five
# measured foils (4.35 to 5.20; Guo et al. 2014: Rz 8.41, 4.19, 2.29 um at Rq 1.91, 0.92, 0.44; Shlepnev, Nwachukwu 2011:
# 11.3, 3.1 at 2.6, 0.68)
E_FACE_HZ = 1e11  # the frequency whose magnetic face the electrical one never lies inside of: the top of the model's range


def electrical_um(f: FaceRoughness, sigma: float) -> float:
    """How far outside a rough face's mean surface its charge is taken to lie (µm), the same at every frequency: the peaks,
    Rz/2 or `PEAKS_PER_RQ`·Rq, since the thickness between the tooth tips is the electrical one (IPC-TM-650 2.2.18.1, § 6.0;
    Simonovich, white paper on foil roughness and Dk, 2022, Eq. 1), and at least the profile's magnetic face at 100 GHz:
    inside of it C would be too small for the inductance, and a wave faster than light in the dielectric."""
    from cuzo import roughness_1d as r1

    peaks = PEAKS_PER_RQ * f.rq_um if f.rz_um is None else f.rz_um / 2
    return max(peaks, r1.face_values(E_FACE_HZ, f.rq_um * 1e-6, sigma)[1] * 1e6)


def electrical_faces(faces: dict[str, FaceRoughness], at: dict[str, float], r, planes: list[dict], path_of: dict[str, str],
                     signal: str, second: str | None) -> CopperFaces:
    """The copper faces that C and G are solved with: each rough face ``at`` its distance outside its mean surface (µm).
    `InvalidInputError` where two of them would meet."""
    keys = (*MOVE_KEYS, *(rgen.SECOND_KEYS if second else ()))
    moves, level = dict.fromkeys(keys, 0.0), dict.fromkeys(keys, 0.0)
    for key, f in faces.items():
        k = _move_key(f, r.plane_ids, second)
        moves[k], level[k] = at[key] - f.level_um, f.level_um
    line, _, dims = rgen.moved_line(r, planes, moves, signal)
    rgen.check(dims, path_of, DISPLACED_DIMENSION, at="the capacitance")
    if r.family == "broadside_sl":  # rectangles
        line = replace(line, w_top2=line.w2)
    own, other = ("bottom", "top"), rgen.SECOND_KEYS[:2]
    traces = [(r.h, r.t, own)]
    if r.family == "broadside_sl":
        t2 = r.t if r.t2 is None else r.t2
        lower, upper = ((r.t, own), (t2, other)) if r.signal_lower else ((t2, other), (r.t, own))
        traces = [(r.h, *lower), (r.h + lower[0] + r.h_mid, *upper)]
    flush = tuple(p for y, t, (b, a) in traces for p in ((y, y + level[b]), (y + t, y + t - level[a])))
    top = None if r.h_top is None else traces[-1][0] + traces[-1][1] + r.h_top
    return CopperFaces(line, moves["plane_below"], moves["plane_above"], top, flush, any(moves.values()))


def record(faces: dict[str, FaceRoughness], ignored: list[str], areas: dict, electrical: dict[str, float]) -> dict:
    """`loss_model.roughness`: the model, its sources, each rough face as resolved, the
    faces given but not roughened, the copper areas at DC, the sections (null until they are solved), the stated limits
    and the cost."""
    return {
        "model": "gradient: normal height profile; each rough face as a smooth face moved by the profile's surface "
                 "reactance, carrying its surface resistance (the displaced-face form)",
        "sources": list(SOURCES),
        "faces": {k: {"rq_um": f.rq_um, "rz_um": f.rz_um, "level": f.level, "level_um": f.level_um, "role": f.role,
                      "electrical_um": electrical[k]}
                  for k, f in faces.items()},
        "not_roughened": [{"face": k, "why": "a return plane's face away from the trace is not roughened"} for k in ignored],
        "level_note": LEVEL_NOTE,
        "range": RANGE,
        "dc_copper_area": areas,
        "sections": None,
        "interp_check": False,
        "width_check_section": "lowest",
        "cost": COST,
        "limits": LIMITS,
        "range_against_references_pct": {q: {k: list(v) for k, v in d.items()} for q, d in RANGE_PCT.items()},
    }


# ------------------------------------------------------------------------------------------------ the displaced section
MOVE_KEYS = ("bottom", "top", "sides", "plane_below", "plane_above")  # outward moves (µm): the trace's faces; the facing
# face of the first reference plane (the one the trace's bottom faces) and of the second (a stripline's other plane)
CORE6 = ("surface_ms", "sym_sl", "offset_sl")
RQ_TOO_LARGE = "rq {rq:g} um is too large beside the skin depth at {f:g} Hz; rq is given in um"
DISPLACED_DIMENSION = ("with the rough faces moved for {at}, the {what} would be {value:g} um (drawn {drawn:g} um): the "
                       "roughness and its level are too large for this cross-section; check 'rq', 'rz' and 'level'")
STACK_UNSUPPORTED = ("conductor roughness is computed only for a line whose trace has one dielectric layer between it and "
                     "each return plane, listed next to both, on a surface microstrip, a symmetric or offset stripline or a "
                     "grounded coplanar line with a finite ground width (a coated, embedded or layered microstrip or "
                     "stripline through its equivalent of that form); this line {why}")
DISPLACED_MESH = "the conductor-loss mesh of the cross-section with the rough faces moved for {at} could not be built: "
ROUGH_SECTION_MESH = (
    "roughness: the conductor-loss mesh of the cross-section moved for {f_ghz:.4g} GHz ({moves}) could not be built; its "
    "top / bottom width ratio is {r_moved:.3g} (drawn: {r_drawn:.3g}). The mesher's message: ")
MESSAGES = (*MESSAGES, DISPLACED_DIMENSION, STACK_UNSUPPORTED, DISPLACED_MESH, ROUGH_SECTION_MESH, rgen.ROUGH_SECTION_MESH)


def top_bottom_ratio(stackup: dict, structure: dict) -> float:
    """The trace's resolved top / bottom width ratio (w_top / w; 1 for a rectangle), the measure the conductor mesher's
    own note gives for near-triangular traces."""
    from cuzo.geometry.families import resolve
    from cuzo.geometry.stackup import validate_stackup
    from cuzo.geometry.structure import validate_structure

    r = resolve(validate_stackup(stackup), validate_structure(structure))
    return (r.w_top if r.w_top is not None else r.w) / r.w


def moved_section_note(stackup: dict, structure: dict, moves: dict[str, float], f_hz: float) -> str:
    """`ROUGH_SECTION_MESH` filled for the section of ``moves`` (µm, keys `MOVE_KEYS`) at ``f_hz``: the moves that are
    not zero, the drawn trace's own top / bottom width ratio and the moved section's."""
    mv = ", ".join(f"{k} {v:+.3g} µm" for k, v in moves.items() if v != 0.0)
    return ROUGH_SECTION_MESH.format(f_ghz=f_hz / 1e9, moves=mv, r_drawn=top_bottom_ratio(stackup, structure),
                                     r_moved=top_bottom_ratio(*section_inputs(stackup, structure, moves)))


def displaced_inputs(stackup: dict, structure: dict, moves: dict[str, float], at: str = "the section"
                     ) -> tuple[dict, dict]:
    """The stackup and structure of the section with each rough face moved along its outward normal by ``moves`` (µm,
    keys `MOVE_KEYS`; negative = inward), every return plane at the drawn section's resolved width (the
    default width follows the trace's, so it is given explicitly; the box follows from it). The operations, in a fixed
    order so that sections computed earlier are reproduced bit for bit:
    the signal layer's thickness t + m_b + m_t; the dielectric toward the first plane − (m_b + m_e0), that plane + m_e0;
    the dielectric on the other side − (m_t + m_e1), the plane beyond it + m_e1; the widths by `displaced`; a pair's pitch
    kept, s′ = s − (w′ − w). "Toward the first plane" is the stackup's direction from the signal layer to
    the line's first reference plane. ``at`` names the section in
    messages. `InvalidInputError` where a dimension would not be > 0; `UnsupportedStructureError` for a family or stack the
    construction does not cover."""
    from cuzo.errors import UnsupportedStructureError
    from cuzo.geometry.families import resolve
    from cuzo.geometry.loss import return_planes
    from cuzo.geometry.stackup import validate_stackup
    from cuzo.geometry.structure import validate_structure

    st = validate_structure(structure)
    layers = validate_stackup(stackup)
    r = resolve(layers, st)
    if r.family not in (*CORE6, "gcpw") or (r.family == "gcpw" and r.w_gnd is None):
        raise UnsupportedStructureError(STACK_UNSUPPORTED.format(why=f"is of family {r.family}"))
    planes = return_planes(st, r, layers)
    su, sx = copy.deepcopy(stackup), copy.deepcopy(structure)
    sx["return_planes"] = {p["layer"]: {"width": p["width"]} for p in planes}
    if sx.get("etch") is not None:  # a trapezoid given by its etch factor: the top width as the smooth path resolves it
        # (`families.top_width`), so the faces below move from the drawn trapezoid (kept as an etch factor, the moved
        # section's top width would follow the moved thickness instead)
        sx["w_top"] = r.w_top
        del sx["etch"]
    L = su["layers"]
    i = _layer_index(su, st.signal_layer)
    step = 1 if _layer_index(su, r.plane_ids[0]) > i else -1
    if not _one_slab_each(L, i, step, r.plane_ids):
        raise UnsupportedStructureError(STACK_UNSUPPORTED.format(why="has another layer between them"))
    t = L[i]["thickness"]
    w = sx["w"]
    wt = sx.get("w_top") or w
    rr = (w - wt) / 2
    ls = math.hypot(rr, t)
    mb, mt, ms = moves["bottom"], moves["top"], moves["sides"]
    L[i]["thickness"] = t + mb + mt
    after = L[i + step] if 0 <= i + step < len(L) else None
    before = L[i - step] if 0 <= i - step < len(L) else None
    if after is not None:
        after["thickness"] -= mb + moves["plane_below"]
        if 0 <= i + 2 * step < len(L):
            L[i + 2 * step]["thickness"] += moves["plane_below"]
    if before is not None:
        before["thickness"] -= mt + moves["plane_above"]
        if 0 <= i - 2 * step < len(L):
            L[i - 2 * step]["thickness"] += moves["plane_above"]
    w2 = w + 2 * (ms * ls + rr * mb) / t
    sx["w"] = w2
    if sx.get("w_top"):
        sx["w_top"] = wt + 2 * (ms * ls - rr * mt) / t
    if sx.get("coupled"):
        sx["s"] = sx["s"] - (w2 - w)
    if r.family == "gcpw":  # the grounds take the signal layer's faces: the gap face moves as the
        # trace's side (its base by (w′ − w)/2 toward the trace), the far end not: g′ = g − (w′ − w), w_gnd′ = w_gnd + (w′ − w)/2
        sx["g"] = structure["g"] - (w2 - w)
        sx["w_gnd"] = structure["w_gnd"] + (w2 - w) / 2
    path = f"stackup.layers[{i}].roughness"
    checks = [("trace thickness", L[i]["thickness"], t, path), ("trace bottom width", w2, w, path)]
    if sx.get("w_top"):
        checks.append(("trace top width", sx["w_top"], wt, path))
    if sx.get("coupled"):
        checks.append(("gap between the traces", sx["s"], structure["s"], path))
    if r.family == "gcpw":
        e0, e1 = (w - wt) / 2, (w2 - (sx.get("w_top") or w2)) / 2
        checks += [("gap between the trace and a ground", sx["g"], structure["g"], path),
                   ("ground width", sx["w_gnd"], structure["w_gnd"], path),
                   ("ground top width", sx["w_gnd"] - e1, structure["w_gnd"] - e0, path)]
    for k in (i + step, i - step, i + 2 * step, i - 2 * step):
        if 0 <= k < len(L) and abs(k - i) <= 2:
            checks.append((f"thickness of layer {L[k]['id']}", L[k]["thickness"], stackup["layers"][k]["thickness"],
                           f"stackup.layers[{k}].roughness" if L[k].get("kind") == "copper" else path))
    for what, value, drawn, p in checks:
        if value <= 0:
            raise InvalidInputError(p, DISPLACED_DIMENSION.format(at=at, what=what, value=value, drawn=drawn))
    return su, sx


def _one_slab_each(L: list[dict], i: int, step: int, plane_ids: tuple[str, ...]) -> bool:
    """True when each return plane lies two layers from the signal layer ``i`` (``step`` toward the first plane) with a
    dielectric layer between: the stack `displaced_inputs` moves directly."""
    for k, plane in ((i + 2 * step, plane_ids[0]), *(((i - 2 * step, plane_ids[1]),) if len(plane_ids) > 1 else ())):
        near = k - step if plane == plane_ids[0] else k + step
        if not (0 <= k < len(L)) or L[k].get("id") != plane or L[near].get("kind") != "dielectric":
            return False
    return True


EQUIVALENT_FAMILIES = ("coated_ms", "embedded_ms")  # and a core-6 line with several dielectric layers on a side


def equivalent_inputs(stackup: dict, structure: dict) -> tuple[dict, dict, dict[int, int]]:
    """The equivalent core-6 inputs (`CORE6`: a surface microstrip or a symmetric or offset stripline, with one
    dielectric layer between the trace and each plane) whose conductor section is the drawn line's, since the conductor
    section is drawn from the resolved trace, its distances to the planes and the planes alone
    (`geometry.conductor.line_section`). The signal layer and each return plane kept (id, role, thickness,
    conductivity); toward the first reference plane one dielectric layer of the resolved distance h, toward the second
    (a stripline's) one of h_top, each named by the layers it replaces (joined by " + ", from the trace outward) and
    carrying the nearest one's material and subtype (the conductor solve reads no material); the mask and the cover
    dropped; the trace's w, w_top or etch, a pair's s and the planes at the drawn line's resolved widths. Layers top to
    bottom: the signal layer, then the first plane's side (one plane); the second plane, its slab, the signal layer, the
    first plane's slab, the first plane (two). Returns the inputs and {equivalent
    layer index: the input's layer index} for the copper layers (a refused dimension's field path is the caller's)."""
    from cuzo.geometry.families import resolve
    from cuzo.geometry.loss import return_planes
    from cuzo.geometry.stackup import validate_stackup
    from cuzo.geometry.structure import validate_structure

    st = validate_structure(structure)
    layers = validate_stackup(stackup)
    r = resolve(layers, st)
    planes = return_planes(st, r, layers)
    L = stackup["layers"]
    i = _layer_index(stackup, st.signal_layer)

    def copper(k: int) -> dict:
        d = L[k]
        return {"id": d["id"], "kind": "copper", "role": d["role"], "thickness": d["thickness"],
                "conductivity": d["conductivity"]}

    def slab(k_plane: int, thickness: float) -> dict:
        ks = range(i + 1, k_plane) if k_plane > i else range(i - 1, k_plane, -1)  # from the trace outward
        di = [L[k] for k in ks if L[k].get("kind") == "dielectric"]
        return {"id": " + ".join(d["id"] for d in di), "kind": "dielectric", "subtype": di[0]["subtype"],
                "thickness": thickness, "material": copy.deepcopy(di[0]["material"])}

    k0 = _layer_index(stackup, r.plane_ids[0])
    if len(r.plane_ids) == 1:
        out = [copper(i), slab(k0, r.h), copper(k0)]
        origin = {0: i, 2: k0}
    else:
        k1 = _layer_index(stackup, r.plane_ids[1])
        out = [copper(k1), slab(k1, r.h_top), copper(i), slab(k0, r.h), copper(k0)]
        origin = {0: k1, 2: i, 4: k0}
    sx = {"schema": "structure-v0", "signal_layer": st.signal_layer, "w": structure["w"],
          "solve": copy.deepcopy(structure["solve"])}
    for key in ("w_top", "etch", "coupled", "s"):
        if key in structure:
            sx[key] = copy.deepcopy(structure[key])
    sx["return_planes"] = {q["layer"]: {"width": q["width"]} for q in planes}
    return {"schema": "stackup-v0", "layers": out}, sx, origin


def section_inputs(stackup: dict, structure: dict, moves: dict[str, float], at: str = "the section") -> tuple[dict, dict]:
    """The inputs of a displaced section for every line the rough path covers: on a core-6 line
    with one dielectric layer between the trace and each plane, `displaced_inputs` itself; on a coated or embedded
    microstrip, or a core-6 line with several dielectric layers on a side, `displaced_inputs` on its core-6 equivalent
    (`equivalent_inputs`), a refused dimension's field path given on the caller's stackup; otherwise
    `displaced_inputs`' own refusal."""
    from cuzo.geometry.families import resolve
    from cuzo.geometry.stackup import validate_stackup
    from cuzo.geometry.structure import validate_structure

    st = validate_structure(structure)
    r = resolve(validate_stackup(stackup), st)
    i = _layer_index(stackup, st.signal_layer)
    step = 1 if _layer_index(stackup, r.plane_ids[0]) > i else -1
    layered = r.family in CORE6 and not _one_slab_each(stackup["layers"], i, step, r.plane_ids)
    if r.family not in EQUIVALENT_FAMILIES and not layered:
        return displaced_inputs(stackup, structure, moves, at)
    su, sx, origin = equivalent_inputs(stackup, structure)
    try:
        return displaced_inputs(su, sx, moves, at)
    except InvalidInputError as exc:
        k = int(exc.path[len("stackup.layers["):exc.path.index("]")])
        raise InvalidInputError(f"stackup.layers[{origin[k]}].roughness", exc.reason) from None


def face_inputs(faces: list[dict], plane_ids: tuple[str, ...], rough: dict[str, FaceRoughness],
                second: str | None = None) -> list[dict]:
    """Per physical face of the drawn section (`conductor_loss.section_faces`, in its order), the input face it is:
    "move", the key of `MOVE_KEYS` that moves it in `displaced_inputs` (the trace's "bottom", "top", "sides";
    "plane_below" for the first reference plane's facing face, "plane_above" for the second's; None for a plane's other
    faces, which are not roughened); "face", the rough face's key "<layer>.<side>" when `parse` gave that face, else None
    (smooth: K = 1). The section draws the first reference plane (``plane_ids[0]``) below the trace and the planes after
    the trace in ``plane_ids``' order (`geometry.conductor.line_section`), so the drawn trace bottom is the face toward the
    first plane, the input's role "trace_bottom", whichever side of the stackup that is (`_roles`). The `ValueError` (the
    drawn plane conductors against ``plane_ids``) is an internal inconsistency only: the section draws one conductor per
    return plane from the same ``plane_ids``, so no user input reaches it. ``second``: a broadside pair's second trace
    layer, drawn as conductor 1; its faces' move keys are "second_bottom", "second_top", "second_sides"."""
    by_role = {f.role: k for k, f in rough.items() if f.role.startswith("trace") and f.layer != second}
    by_role2 = {f.role: k for k, f in rough.items() if f.role.startswith("trace") and f.layer == second}
    by_plane = {f.layer: k for k, f in rough.items() if f.role == "plane_facing"}
    plane_quads = sorted({f["quad"] for f in faces if f["cls"].startswith("plane")})
    ground = {"ground_bottom": "bottom", "ground_top": "top", "ground_gap": "sides"}  # a gcpw ground's faces: the signal
    # layer's; its far end ("ground_end") smooth and unmoved
    if len(plane_quads) != len(plane_ids):
        raise ValueError(f"face_inputs: {len(plane_quads)} plane conductors drawn for {len(plane_ids)} reference planes")
    out = []
    for f in faces:
        cls = f["cls"]
        if cls.startswith("trace") and second is not None and f["cond"] == 1:
            out.append({"move": rgen.SECOND + cls[len("trace_"):], "face": by_role2.get(cls)})
        elif cls.startswith("trace"):
            out.append({"move": cls[len("trace_"):], "face": by_role.get(cls)})
        elif cls in ground:
            out.append({"move": ground[cls], "face": by_role.get("trace_" + ground[cls])})
        elif cls == "plane_facing":
            j = plane_quads.index(f["quad"])
            out.append({"move": "plane_below" if j == 0 else "plane_above", "face": by_plane.get(plane_ids[j])})
        else:
            out.append({"move": None, "face": None})
    return out


def form_p(r_smooth: float, p_faces: list[float], k_faces: list[float]) -> float:
    """Form P on one section: R = R_s·(1 + Σ_i (K_i − 1)·P_i / Σ_j P_j),
    P_i the section's ohmic loss assigned to face i (`conductor_loss` face shares), K_i = Re Z_rough / R_s of that face (1 on
    a smooth face)."""
    return r_smooth * (1 + sum((k - 1) * p for k, p in zip(k_faces, p_faces)) / sum(p_faces))


def solve_section(stackup: dict, structure: dict, moves: dict[str, float], at: str = "the section", **kw) -> dict:
    """The product's smooth conductor call (the shared-mesh axis F-2, the companion estimator E-C, level 0,
    the face shares on) on the displaced section of
    `displaced_inputs`; ``kw`` passes `max_nodes`, `time_s`. A mesh the conductor mesher refuses is re-raised as
    `MeshError` of the same stage, naming the displaced section."""
    from cuzo.conductor_loss import analyze_conductor
    from cuzo.errors import MeshError, mesh_error

    su, sx = displaced_inputs(stackup, structure, moves, at)
    try:
        return analyze_conductor(su, sx, axis="F-2", estimator="E-C", level=0, face_shares=True, **kw)
    except MeshError as exc:
        raise mesh_error(exc.stage, DISPLACED_MESH.format(at=at) + exc.gmsh_message) from exc


# ------------------------------------------------------------------------------------------------ the rough path
# The displaced-face form on three sections in the move, interpolated.
SECTIONS_N = 3
BISECT_STEPS = 200  # the midpoint's bisection: at most this many halvings (each halves [f_a, f_b])
BISECT_TOL_UM = 1e-9  # ... until the parameter lies within this of the midpoint (µm; a numerical tolerance)
THIN_RQ = 5.0  # a moved dimension bounded by faces a and b is "thin" below 5·Rq_a + 5·Rq_b (each profile spans ±5 Rq)
LOW_BAND_T_OVER_DELTA = 3.0  # `low_band`: t/δ ≤ 3 on the trace's drawn thickness
NOT_MONOTONE = ("roughness: the moves are not monotone in frequency over this call's points, so each point was solved on its "
                "own displaced section (no interpolation)")
BISECT_FAILED = "roughness: the midpoint section's frequency could not be found within {n} halvings"
STOPPED = ("conductor loss: the time budget of {budget:g} s ran out after {done} of {n} frequency points of the rough "
           "conductor loss; the remaining points were not computed")


# ------------------------------------------------------------------------------------------------ the corner term
# The displaced-face form over-reads R at a trace's corners, where two graded layers overlap; the corner term ("D2" in
# the result) takes part of the corner zone's excess off: on each section
# R = R_form_P − γ·R_S·Σ_c s(x_c)·(K_c − 1)·(1 − a_c)·zone_c / ΣP, with R_form_P form P, R_S the section's smooth R,
# P its face losses, zone_c the loss within 5·rq of corner c (`conductor_loss.corner_zones`), a_c = (φ/2)/tan(φ/2) with
# φ = π − θ_c the corner's turning angle (θ_c its interior angle), s(x) = 1 − exp(−(x/x_h)²), x = rq/δ with δ the skin depth
# of the face's conductivity. Applied at every corner of a signal trace where two rough faces meet, at every angle; at a
# corner of two rq the smaller rq's K, x and zone radius; no term at a corner with one rough face nor at a return
# plane's corners; the same at every level. L unchanged.
# γ and x_h are fitted constants, calibrated on 204 rows: graded-profile cross-section references of an independent
# field solver on copper (a wide strip, rectangular traces 100 µm wide and 35 or 17.5 µm thick, trapezoidal single
# traces and pairs, rq 0.3 – 3 µm, the drawn faces at the mean surface). The term was adopted after it was read on
# held-out cross-sections that the calibration did not use.
CORNER_GAMMA = 0.6133584018921222  # fitted: calibrated on the 204 graded-profile reference rows (copper, rq 0.3 - 3 um)
CORNER_X_H = 0.9282150113711459  # fitted: calibrated on the 204 graded-profile reference rows (copper, rq 0.3 - 3 um)
CORNER_ZONE_RQ = 5.0  # the zone radius in rq: each profile spans ±5 rq about its mean (as THIN_RQ; the calibrated zone)
CORNER_FITTED_ON = ("calibrated against graded-profile cross-section references computed by an independent field solver "
                    "on copper: "
                    "a wide strip, rectangular traces 100 um wide and 35 or 17.5 um thick, and trapezoidal single traces and "
                    "pairs, at rq 0.3 to 3 um, with the drawn faces at the mean surface")
CORNER_FORM = ("R = R_form_P - gamma * R_smooth * sum over corners of s(x) * (K - 1) * (1 - a) * zone / sum of face losses; "
               "s(x) = 1 - exp(-(x / x_h)^2), x = rq / skin depth; a = (phi / 2) / tan(phi / 2), phi = pi - the corner's "
               "interior angle; zone = the loss within 5 rq of the corner; the resistance only")
CORNER_APPLIED = "two rough faces meet here: the term with the smaller rq's K, x and zone radius"
CORNER_ONE = "one of the two faces is smooth: no term"
CORNER_NONE = "both faces are smooth: no term"
# The flag `corner_low` (set from the reference rows read, its thresholds then lowered for margin against the product's
# own call, which differs from the exact sections by up to 1.6e-3 in R): a point and mode is marked where every drawn corner
# of the trace lies within CORNER_LOW_ANGLE_DEG of a right angle and the term's relative correction (R_form_P − R)/R_form_P
# is at least CORNER_LOW_MEAN with every rough face at its mean surface, or CORNER_LOW_OFF with a rough face off it. On the
# rows read it marks every counted row where the term reads more than 1.5 % below the graded profile.
CORNER_LOW_ANGLE_DEG = 10.0  # a chosen window: the references read have corners at 80.3° and 85.1° inside it, and none
# between 74.1° and 80.3° or between 85.1° and 90°
CORNER_LOW_MEAN = 0.033  # below 0.0363, the smallest correction of a row to mark with every face at its mean surface
CORNER_LOW_OFF = 0.010  # below 0.0112, the correction of the one row to mark with a face off its mean surface
CORNER_LOW_NOTE = ("roughness: at {n} of the {total} points the corner term is large at near-right-angle corners "
                   "('corner_low')")


CORNER_BEYOND = ("roughness: at {n} of the {total} points the corner correction exceeds its calibrated range (a "
                 "relative correction above {read:.4f})")


def beyond_read(correction_rel: float | None) -> bool:
    """True where a point's relative correction exceeds `CORNER_READ_MAX`, the largest read on the references (a
    guard against using the calibrated term silently beyond what it was read on, not a tuned threshold)."""
    return correction_rel is not None and correction_rel > CORNER_READ_MAX


def corner_low(angles_deg: list[float], correction_rel: float | None, off_mean: bool) -> bool:
    """The flag `corner_low` (above): every drawn corner within CORNER_LOW_ANGLE_DEG of 90° and the term's relative
    correction at least CORNER_LOW_OFF (a rough face off its mean surface) or CORNER_LOW_MEAN (every one at it); False where
    no corner carries the term (``correction_rel`` None) or the trace has no corner."""
    if correction_rel is None or not angles_deg:
        return False
    near = all(abs(a - 90.0) <= CORNER_LOW_ANGLE_DEG for a in angles_deg)
    return near and correction_rel >= (CORNER_LOW_OFF if off_mean else CORNER_LOW_MEAN)


SIDE_CLASSED = ("roughness: the trace's sides are drawn at {angle:.1f} degrees to its base, so each side takes the "
                "{face} face's roughness ({used}) instead of the sides' ({given}); draw the sides steeper than 45 degrees or "
                "give them the {face} face's roughness")


def _rough_words(f: FaceRoughness | None) -> str:
    return "smooth" if f is None else f"rq {f.rq_um:g} um, the drawn face {f.level_um:g} um outside the mean surface"


def side_classing(stackup: dict, structure: dict, faces: dict[str, FaceRoughness], section=None) -> list[str]:
    """A warning where a drawn side of the trace is classed as its top or bottom face (`conductor_loss.section_faces`
    classes a face by its inward normal, so a side at 45° or flatter to the base takes the top's or bottom's kind)
    and the caller gave the sides a roughness other than that face's; none where they are the same. ``section``: the
    drawn `LineSection` when the caller holds it."""
    from cuzo import conductor_loss as cl
    ls = section or cl.prepare(stackup, structure)[0]
    by_role = {f.role: f for f in faces.values() if f.role.startswith("trace_")}
    out: list[str] = []
    for fc in cl.section_faces(ls.section):
        a, b = fc["a"], fc["b"]
        if not fc["cls"].startswith("trace_") or fc["cls"] == "trace_sides" or a[1] == b[1]:
            continue
        used, given = by_role.get(fc["cls"]), by_role.get("trace_sides")
        same = (used is None and given is None) or (used is not None and given is not None
                                                     and (used.rq_um, used.level_um) == (given.rq_um, given.level_um))
        if not same:
            ang = math.degrees(math.atan2(abs(b[1] - a[1]), abs(b[0] - a[0])))
            w = SIDE_CLASSED.format(angle=ang, face=fc["cls"][len("trace_"):], used=_rough_words(used),
                                    given=_rough_words(given))
            if w not in out:
                out.append(w)
    return out


def corner_rule(faces: dict[str, FaceRoughness], keys: list[str | None]) -> tuple[str, float, str] | None:
    """The rule at a corner whose two faces are the rough faces ``keys`` (None: smooth): (the face key whose rq is used,
    that rq in µm, its layer), the smaller rq's (on equal rq the first); None where a face is smooth (no term)."""
    if any(k is None for k in keys):
        return None
    k = min(keys, key=lambda x: faces[x].rq_um)
    return k, faces[k].rq_um, faces[k].layer


def corner_pairs(stackup: dict, structure: dict, faces: dict[str, FaceRoughness], plane_ids: tuple[str, ...],
                 section=None, second: str | None = None) -> dict[frozenset, tuple[str, float, str]]:
    """The trace corners of the section ``stackup`` / ``structure`` that carry the term: {frozenset of the corner's two face
    indices (`conductor_loss.section_faces` order): `corner_rule`'s value} where both faces are rough. By the faces
    themselves (`face_inputs`), not by their kinds. ``section``: the `LineSection` when the caller holds it."""
    from cuzo import conductor_loss as cl
    ls = section or cl.prepare(stackup, structure)[0]
    fl = cl.section_faces(ls.section)
    fi = face_inputs(fl, plane_ids, faces, second)
    out = {}
    for c in cl.section_corners(ls.section, fl):
        rule = corner_rule(faces, [fi[i]["face"] for i in c["faces"]])
        if rule is not None:
            out[frozenset(c["faces"])] = rule
    return out


def corner_s(f_hz: float, rq_um: float, sigma: float) -> float:
    """s(x) = 1 − exp(−(x/x_h)²), x = rq/δ (δ the skin depth at ``f_hz`` for ``sigma``; x = 0 at DC)."""
    if f_hz == 0:
        return 0.0
    # μ0 typed as 4e-7·π (not scipy.constants.mu_0, which differs in the tenth digit): the calibration of γ and x_h used it;
    # changing it would move results in the tenth digit, so it is kept
    x = rq_um * 1e-6 / (1 / math.sqrt(math.pi * f_hz * 4e-7 * math.pi * sigma))
    return 1 - math.exp(-(x / CORNER_X_H) ** 2)


def corner_a(theta_deg: float) -> float:
    """a = (φ/2)/tan(φ/2), φ = π − θ (θ the corner's interior angle, degrees); 1 − a weights the corner's zone."""
    phi = math.pi - math.radians(theta_deg)
    return (phi / 2) / math.tan(phi / 2)


def corner_correction(q: dict, corners: list[dict], pairs: dict, ks: dict[str, float], f_hz: float,
                      sigma: dict[str, float]) -> tuple[float, float, dict[str, float]]:
    """On one section's mode ``q`` (its "P" and "Z", the zones of ``corners`` in order): Σ_c s_c (K_c − 1)(1 − a_c) zone_c / ΣP,
    A = Σ_c (1 − a_c) zone_c / ΣP, and s per corner name."""
    tot = sum(q["P"])
    corr, area, s_of = 0.0, 0.0, {}
    for c, z in zip(corners, q["Z"]):
        key, rq, layer = pairs[frozenset(c["faces"])]
        s = corner_s(f_hz, rq, sigma[layer])
        w = (1 - corner_a(c["angle_deg"])) * z / tot
        corr += s * (ks[key] - 1) * w
        area += w
        s_of[c["name"]] = s
    return corr, area, s_of


def corner_record(stackup: dict, structure: dict, faces: dict[str, FaceRoughness], plane_ids: tuple[str, ...],
                  section=None, second: str | None = None) -> dict:
    """`loss_model.roughness.corner_term`: the term, its calibrated constants and where it applies, per corner of the drawn
    section."""
    from cuzo import conductor_loss as cl
    ls = section or cl.prepare(stackup, structure)[0]
    fl = cl.section_faces(ls.section)
    fi = face_inputs(fl, plane_ids, faces, second)
    pairs = corner_pairs(stackup, structure, faces, plane_ids, ls, second)
    rows = []
    for c in cl.section_corners(ls.section, fl):
        keys = [fi[i]["face"] for i in c["faces"]]
        applied = frozenset(c["faces"]) in pairs
        rows.append({"vertex": c["name"], "angle_deg": c["angle_deg"], "faces": keys,
                     "rq_um": [None if k is None else faces[k].rq_um for k in keys],
                     "rq_um_used": pairs[frozenset(c["faces"])][1] if applied else None, "applied": applied,
                     "why": CORNER_APPLIED if applied else CORNER_ONE if any(keys) else CORNER_NONE})
    return {"form": "D2", "expression": CORNER_FORM, "s": "1 - exp(-(x/x_h)^2)", "gamma": CORNER_GAMMA, "x_h": CORNER_X_H,
            "angle_factor": "(phi/2)/tan(phi/2), phi = pi - theta", "zone_radius": "5 rq",
            "fitted": True, "fitted_on": CORNER_FITTED_ON, "corners": rows}


def _move_key(f: FaceRoughness, plane_ids: tuple[str, ...], second: str | None = None) -> str:
    if f.role.startswith("trace_"):
        return (rgen.SECOND if f.layer == second else "") + f.role[len("trace_"):]
    return "plane_below" if f.layer == plane_ids[0] else "plane_above"


def face_moves(faces: dict[str, FaceRoughness], plane_ids: tuple[str, ...], sigma: dict[str, float], f_hz: float,
               second: str | None = None) -> tuple[dict[str, float], dict[str, float]]:
    """At ``f_hz``: the moves (µm, keys `MOVE_KEYS`; 0 on a smooth face) d_i − ℓ_i of the rough faces, and each rough face's K
    (key "<layer>.<side>"), from `roughness_1d.face_values` at its LEVEL (d = 0, K = 1 at DC). ``sigma``: S/m per layer.
    ``second``: a broadside pair's second trace layer, its moves under the keys `roughness_general.SECOND_KEYS`."""
    from cuzo import roughness_1d as r1
    moves = {k: 0.0 for k in (*MOVE_KEYS, *(rgen.SECOND_KEYS if second else ()))}
    ks = {}
    for key, f in faces.items():
        k, d = r1.face_values(f_hz, f.rq_um * 1e-6, sigma[f.layer])
        moves[_move_key(f, plane_ids, second)] = d * 1e6 - f.level_um
        ks[key] = k
    return moves, ks


def _reference(faces: dict[str, FaceRoughness], plane_ids: tuple[str, ...], second: str | None = None) -> str:
    """The parameter's face set: the move key of the largest Rq (the first in `MOVE_KEYS` order on a tie, a broadside
    pair's second trace last)."""
    big = max(f.rq_um for f in faces.values())
    keys = {_move_key(f, plane_ids, second) for f in faces.values() if f.rq_um == big}
    return next(k for k in (*MOVE_KEYS, *rgen.SECOND_KEYS) if k in keys)


def _midpoint_f(param, f_lo: float, f_hi: float) -> float:
    """The frequency where the parameter is the midpoint of its values at f_lo and f_hi (bisection; increasing in f)."""
    from cuzo.errors import SolverError
    target = 0.5 * (param(f_lo) + param(f_hi))
    a, b = f_lo, f_hi
    for _ in range(BISECT_STEPS):
        c = 0.5 * (a + b)
        v = param(c)
        if abs(v - target) <= BISECT_TOL_UM:
            return c
        a, b = (c, b) if v < target else (a, c)
    raise SolverError(BISECT_FAILED.format(n=BISECT_STEPS))


def _lagrange(xs: list[float], ys: list[float], x: float) -> float:
    out = 0.0
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        w = 1.0
        for j, xj in enumerate(xs):
            if j != i:
                w *= (x - xj) / (xi - xj)
        out += w * yi
    return out


def rough_conductor(stackup: dict, structure: dict, faces: dict[str, FaceRoughness], *, max_nodes: int | None = None,
                    time_s: float | None = None, width_check: bool = False, check: bool = False,
                    corner: bool = True, _max_rounds: int | None = None, _whole: bool = False) -> dict:
    """The rough conductor loss: ``faces`` (`parse`) on the drawn line of
    ``stackup`` / ``structure``. Three displaced sections (`displaced_inputs`; the call's lowest point, its highest point and
    the parameter's exact midpoint; one section per point when the call has three or fewer distinct points, or when the
    parameter is not monotone), each the product's smooth call with the face
    shares (`conductor_loss.conductor_steps`), stepped interleaved by frequency under ``time_s`` (the points every section
    completed are reported; ``_max_rounds``: tests stop after that many steps instead of a clock); at each point form P per
    section with each face's K there, and R and L quadratic in the parameter. Beside: the drawn section's call (``smooth``,
    bit for bit a call without roughness); per point the largest of the sections' estimates and truncation terms; the
    width marks of the lowest section; per point the `thin` and `low_band` flags; with ``check`` a fourth section at the
    midpoint of the wider sub-interval and per point |X_cubic − X_quadratic| / |X| (``interp_check``). With ``corner``
    each section's R carries the corner term (above) before
    the interpolation, each mode "corner" (None where no corner carries it; else "A", the angle-weighted zone share, "s" per
    corner, "correction_rel" = (R_form_P − R)/R_form_P, interpolated as R) and "corner_low" (`corner_low`, on the drawn
    corners' angles; a warning counts the points marked) and the result "corner_term" (`corner_record`);
    on by default; ``corner=False`` gives form P alone, without the term. A general line (`geometry.loss.general_line`)
    goes the same way on its whole section, its displaced sections from `roughness_general.moved_line`, its modes the
    excitations of `conductor_loss.general_specs`; ``_whole`` (tests) solves a symmetric pair so."""
    import time

    from threadpoolctl import threadpool_limits

    from cuzo import conductor_loss as cl
    from cuzo.errors import MeshError, mesh_error
    from cuzo.geometry.conductor import conductivities, general_section
    from cuzo.geometry.families import resolve
    from cuzo.geometry.loss import general_line, return_planes, trace_edges
    from cuzo.geometry.stackup import validate_stackup
    from cuzo.geometry.structure import validate_structure

    t0 = time.perf_counter()
    st = validate_structure(structure)
    layers = validate_stackup(stackup)
    r = resolve(layers, st)
    plane_ids = r.plane_ids
    freqs = list(st.frequencies_hz)
    general = _whole or general_line(r)
    second = st.broadside_layer if r.family == "broadside_sl" else None
    to_second = (second,) if second else ()
    copper = (st.signal_layer, *cl.conductor_layers(st, r))
    sigma = {d["id"]: float(d["conductivity"]) for d in stackup["layers"] if d.get("id") in copper}
    ref = _reference(faces, plane_ids, second)
    moves_at = lambda f: face_moves(faces, plane_ids, sigma, f, *to_second)  # noqa: E731
    at = {f: moves_at(f) for f in freqs}
    param = lambda f: (at[f] if f in at else moves_at(f))[0][ref]  # noqa: E731
    distinct = sorted(set(freqs))
    pv = [param(f) for f in distinct]
    monotone = all(b > a for a, b in zip(pv, pv[1:]))
    warnings: list[str] = []
    if len(distinct) <= SECTIONS_N or not monotone:
        if not monotone and len(distinct) > SECTIONS_N:
            warnings.append(NOT_MONOTONE)
        sec_f = distinct
        exact = True
    else:
        f_mid = _midpoint_f(param, distinct[0], distinct[-1])
        sec_f = [distinct[0], f_mid, distinct[-1]]
        exact = False
    if check and not exact:
        lo, mid, hi = (param(f) for f in sec_f)
        a, b = (sec_f[0], sec_f[1]) if mid - lo >= hi - mid else (sec_f[1], sec_f[2])
        sec_f = sorted([*sec_f, _midpoint_f(param, a, b)])
    drawn = cl.prepare(stackup, structure, whole=_whole)[0]
    warnings.extend(side_classing(stackup, structure, faces, drawn))
    sec_moves = [at[f][0] if f in at else moves_at(f)[0] for f in sec_f]
    drawn_is_lowest = all(v == 0.0 for v in sec_moves[0].values())
    line = lambda mv: rgen.moved_line(r, return_planes(st, r, layers), mv, st.signal_layer)  # noqa: E731

    def inputs(mv):
        return (stackup, structure) if general or all(v == 0.0 for v in mv.values()) else section_inputs(stackup, structure, mv)

    def section_of(mv):
        if not general or all(v == 0.0 for v in mv.values()):
            return cl.prepare(*inputs(mv), whole=_whole)[0]
        r2, planes2, dims = line(mv)
        rgen.check(dims, {i: f"stackup.layers[{_layer_index(stackup, i)}].roughness" for i in copper}, DISPLACED_DIMENSION,
                   at="the section")
        return general_section(r2, planes2, conductivities(stackup, st.signal_layer, copper[1:]), st.signal_layer, cl._UM)

    sections = [section_of(mv) for mv in sec_moves]
    pairs_s = [corner_pairs(*inputs(mv), faces, plane_ids, ls, second) if corner else {}
               for mv, ls in zip(sec_moves, sections)]  # per section, by its faces
    radii_s = [{k: CORNER_ZONE_RQ * (v[1] * 1e-6) for k, v in p.items()} or None for p in pairs_s]
    radii = any(radii_s)
    gens = [cl.conductor_steps(*inputs(mv), max_nodes=max_nodes, width_check=width_check and j == 0, corner_radii=radii_s[j],
                               section=sections[j]) for j, mv in enumerate(sec_moves)]
    if not drawn_is_lowest:
        gens.append(cl.conductor_steps(stackup, structure, max_nodes=max_nodes, section=drawn))
    results: list = [None] * len(gens)
    rounds = 0

    def step(j: int, value: float | None = None):
        """One step of section j; a moved section's mesh error re-raised with the rough call's note,
        the drawn section's unchanged."""
        try:
            return next(gens[j]) if value is None else gens[j].send(value)
        except MeshError as exc:
            if j >= len(sec_f) or all(v == 0.0 for v in sec_moves[j].values()):
                raise
            if general:
                note = rgen.ROUGH_SECTION_MESH.format(
                    f_ghz=sec_f[j] / 1e9, moves=", ".join(f"{k} {v:+.3g} µm" for k, v in sec_moves[j].items() if v != 0.0),
                    r_moved=rgen.ratio(line(sec_moves[j])[0]), r_drawn=rgen.ratio(r))
            else:
                note = moved_section_note(stackup, structure, sec_moves[j], sec_f[j])
            raise mesh_error(exc.stage, note + exc.gmsh_message) from exc

    with threadpool_limits(limits=1, user_api="blas"):
        live = list(range(len(gens)))
        for j in live:
            step(j)
        stop = None
        while live:
            rounds += 1
            if stop is None and ((time_s is not None and rounds > 1 and time.perf_counter() - t0 >= time_s)
                                 or (_max_rounds is not None and rounds > _max_rounds)):
                stop = time_s if time_s is not None else 0.0
            for j in list(live):
                try:
                    step(j, stop)
                except StopIteration as done:
                    results[j] = done.value
                    live.remove(j)
    secs = results[:len(sec_f)]
    smooth = secs[0] if drawn_is_lowest else results[-1]
    n_done = min(len(s["points"]) for s in results)
    if n_done < len(freqs):
        warnings.append(STOPPED.format(budget=time_s if time_s is not None else 0.0, done=n_done, n=len(freqs)))
    sec_faces = [face_inputs(cl.section_faces(ls.section), plane_ids, faces, second) for ls in sections]
    sec_par = [mv[ref] for mv in sec_moves]

    def rd(j: int, k: int, mode: str, ks: dict) -> tuple:
        """(R, L) on section j at point k, and with the corner term (R_form_P, A, s per corner); else (R_form_P, None, None)."""
        q = secs[j]["points"][k]["modes"][mode]
        kf = [1.0 if fi["face"] is None else ks[fi["face"]] for fi in sec_faces[j]]
        c0 = form_p(q["R"], q["P"], kf)
        if not radii_s[j]:
            return c0, q["L"], c0, None, None
        corr, area, s_of = corner_correction(q, secs[j]["corners"], pairs_s[j], ks, freqs[k], sigma)
        return c0 - CORNER_GAMMA * q["R"] * corr, q["L"], c0, area, s_of

    ct = corner_record(stackup, structure, faces, plane_ids, drawn, second) if corner else None
    drawn_angles = [c["angle_deg"] for c in ct["corners"] if not c["vertex"].startswith("ground_")] if ct else []  # the
    # trace's corners only

    def flags(mv: dict, f: float) -> dict:
        if not general:
            return flags_at(faces, plane_ids, r, mv, f, sigma[st.signal_layer])
        each = [sigma[st.signal_layer], sigma[second]] if second else [sigma[st.signal_layer]] * len(trace_edges(r))
        return {"thin": rgen.thin(faces, line(mv)[2], plane_ids, second, THIN_RQ),
                "low_band": rgen.low_band(r, each, f, LOW_BAND_T_OVER_DELTA)}

    off_mean = any(f.level_um != 0.0 for f in faces.values())
    n_low = 0
    n_beyond = 0
    points = []
    for k in range(n_done):
        f = freqs[k]
        mv, ks = at[f]
        modes = {}
        for name, q0 in smooth["points"][k]["modes"].items():
            if exact:
                j = sec_f.index(f)
                R, L, C0, A, s_of = rd(j, k, name, ks)
                chk = None
            else:
                three = _three(sec_f, sec_par, check)
                vals = [rd(j, k, name, ks) for j in three]
                xs = [sec_par[j] for j in three]
                R, L = _lagrange(xs, [v[0] for v in vals], mv[ref]), _lagrange(xs, [v[1] for v in vals], mv[ref])
                C0, s_of = R, vals[0][4]
                A = None
                if radii:
                    C0 = _lagrange(xs, [v[2] for v in vals], mv[ref])
                    A = _lagrange(xs, [v[3] for v in vals], mv[ref])
                chk = None
                if check:
                    allv = [rd(j, k, name, ks) for j in range(len(sec_f))]
                    Rc = _lagrange(sec_par, [v[0] for v in allv], mv[ref])
                    Lc = _lagrange(sec_par, [v[1] for v in allv], mv[ref])
                    chk = {"r": abs(Rc - R) / abs(R), "l": abs(Lc - L) / abs(L)}
            ms = [secs[j]["points"][k]["modes"][name] for j in range(len(secs))]
            est = {}
            for e in ("est_R", "est_L"):
                vs = [m.get(e) for m in ms]
                est[e] = None if any(v is None for v in vs) else max(vs)
            tr = {}
            for t_ in ("half_gap_R", "half_gap_L", "trunc_R", "trunc_L"):
                vs = [m.get(t_) for m in ms]
                tr[t_] = None if any(v is None for v in vs) else max(vs)
            low = ms[0]
            modes[name] = {"R": R, "L": L, **est, **tr, "width": low.get("width"), "width_change": low.get("width_change"),
                           "interp_check": chk}
            if corner:
                modes[name]["corner"] = None if not radii else {"A": A, "s": s_of, "correction_rel": (C0 - R) / C0}
                modes[name]["corner_low"] = corner_low(drawn_angles, None if not radii else (C0 - R) / C0, off_mean)
        if any(q.get("corner_low") for q in modes.values()):
            n_low += 1
        if any(beyond_read((q.get("corner") or {}).get("correction_rel")) for q in modes.values()):
            n_beyond += 1
        r_m, l_m = cl.matrices(modes)
        points.append({"f_hz": f, "modes": modes, "r_matrix": r_m, "l_matrix": l_m,
                       "width_checked": secs[0]["points"][k].get("width_checked"),
                       "flags": flags(mv, f),
                       "smooth": smooth["points"][k]})
    bands = None
    if smooth.get("bands") is not None:
        edge = smooth["bands"]["edge_hz"]
        jumps = [s["bands"]["jump"] if s.get("bands") else None for s in secs]
        jump = None
        if all(j is not None for j in jumps) and not exact:
            p_e = param(edge)
            three = _three(sec_f, sec_par, check)
            jump = {m: {x: _lagrange([sec_par[j] for j in three], [jumps[j][m][x] for j in three], p_e) for x in ("R", "L")}
                    for m in jumps[0]}
        elif all(j is not None for j in jumps):
            jump = max(jumps, key=lambda j_: max(abs(v["R"]) for v in j_.values()))
        bands = {"edge_hz": edge, "jump": jump}
    for s in results:
        for w in s["warnings"]:
            if w not in warnings:
                warnings.append(w)
    if n_low:
        warnings.append(CORNER_LOW_NOTE.format(n=n_low, total=n_done))
    if n_beyond:
        warnings.append(CORNER_BEYOND.format(n=n_beyond, total=n_done, read=CORNER_READ_MAX))
    return {"frequencies_hz": freqs, "points": points, "complete": n_done == len(freqs), "bands": bands,
            "warnings": warnings, "smooth": smooth,
            "sections": {"count": len(sec_f), "exact": exact, "parameter": ref,
                         "f_hz": sec_f, "moves_um": sec_moves, "drawn_section_solved": not drawn_is_lowest},
            "interp_check": bool(check and not exact),
            **({"corner_term": ct} if corner else {})}


def _three(sec_f: list[float], sec_par: list[float], check: bool) -> list[int]:
    """The quadratic's three sections: the lowest, the highest and the parameter's midpoint (with ``check`` the fourth
    section lies in one sub-interval; the midpoint is the one whose parameter is nearest the span's middle)."""
    if len(sec_f) == 3:
        return [0, 1, 2]
    mid = 0.5 * (sec_par[0] + sec_par[-1])
    j = min(range(1, len(sec_f) - 1), key=lambda i: abs(sec_par[i] - mid))
    return [0, j, len(sec_f) - 1]


def flags_at(faces: dict[str, FaceRoughness], plane_ids: tuple[str, ...], r, mv: dict[str, float], f_hz: float,
             sigma_s: float) -> dict:
    """Per point: ``thin`` where a moved thickness, top width or gap is below 5·Rq of each face bounding it
    (each profile spans ±5 Rq about its mean, so two facing layers then overlap); ``low_band`` where t/δ ≤ 3 on the trace's
    drawn thickness."""
    rq = {_move_key(f, plane_ids): f.rq_um for f in faces.values()}
    g = lambda k: rq.get(k, 0.0)  # noqa: E731
    t2, w2, wt2 = displaced(r.t, r.w, r.w_top, mv["bottom"], mv["top"], mv["sides"])
    checks = [(t2, g("bottom") + g("top")), ((wt2 if wt2 is not None else w2), 2 * g("sides")),
              (r.h - mv["bottom"] - mv["plane_below"], g("bottom") + g("plane_below"))]
    if r.s is not None:
        checks.append((r.s - (w2 - r.w), 2 * g("sides")))
    if getattr(r, "family", None) == "gcpw":  # the gap between the trace and a ground: the trace's side and the ground's gap face, each the
        # sides' roughness
        checks.append((r.g - (w2 - r.w), 2 * g("sides")))
    if len(plane_ids) > 1 and r.h_top is not None:
        checks.append((r.h_top - mv["top"] - mv["plane_above"], g("top") + g("plane_above")))
    thin = any(rqs > 0 and dim < THIN_RQ * rqs for dim, rqs in checks)
    # μ0 typed as 4e-7·π, as in `corner_s` (kept: a change would move results in the tenth digit)
    delta = math.inf if f_hz == 0 else 1.0 / math.sqrt(math.pi * f_hz * 4e-7 * math.pi * sigma_s)
    return {"thin": thin, "low_band": r.t * 1e-6 / delta <= LOW_BAND_T_OVER_DELTA}
