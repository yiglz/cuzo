"""Synthesis and the tolerance band of the pairs solved whole: a broadside pair, and a pair of two widths.

The target. The forward wave has V = Zc·I, and each target is a quadratic form of the characteristic-impedance matrix,
Z = vᵀ·Zc·v (`extract.general`): Zdiff with v = (1, −1), Zcm with v = (1/2, 1/2), and each trace's own impedance Z11, Z22 with
the unit vectors: the trace's voltage over its current where the other trace carries none.

What moves. A variable or a tolerance changes the caller's input, and every point is resolved and built as `analyze()` does,
so every input rule holds at every point. The solved mesh follows by the line map (`mesh.morph.LineMap`) with its checks;
otherwise the point is analysed afresh. A stripline's side walls follow the plane spacing, an open box keeps its size.

Which way Z moves. Zc = L # C⁻¹, the geometric mean of two positive definite matrices (the solution of Zc·C·Zc = L with
L = μ0ε0·C0⁻¹), which rises with each of them in the Loewner order ([Bhatia] R. Bhatia, *Positive Definite Matrices*,
Princeton Univ. Press, 2007, ch. 4). So where vᵀCv and vᵀC0v rise, or stay, for every v, all four targets fall. The energy
principles of `synth.variables` hold for any conductor voltages v, so its directions hold here for h, h_top, er, g and t.
A trace that grows contains the old one, so Z falls with w and w2. Zdiff rises with s, as for a symmetric pair. No direction is
derived for Zcm, Z11 and Z22 against s, for the distance h_mid between broadside traces, which moves the upper plane too, and for t
of a broadside pair: the search then covers the range both ways.

The derivative. With the conductor potentials Φ held, dC/dp = Φᵀ(∂K/∂p)Φ for the whole matrix (`synth.sensitivity`), and
dZ/dp = ∂Z/∂C : dC/dp + ∂Z/∂C0 : dC0/dp.
"""

import itertools
import logging
import math
import time
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from cuzo.adapt.loop import AdaptSettings, _gate, evaluate_fixed
from cuzo.adapt.truncation import WallBracket
from cuzo.api import (Solved, budget_class, general_kind, microstrip_meshing, phase8_family, resolved_si, solve,
                           stripline_meshing)
from cuzo.errors import InvalidInputError, MeshError, SolverError, UnsupportedStructureError
from cuzo.extract.general import _gradient, zc_matrix
from cuzo.geometry._fields import check_keys, one_of, positive, require_dict
from cuzo.geometry.builder import (BroadsideSI, CoplanarSI, StriplineSI, build_broadside, build_broadside_half,
                                       build_coplanar, build_microstrip, build_stripline)
from cuzo.geometry.families import groove_band, resolve
from cuzo.geometry.stackup import validate_stackup
from cuzo.geometry.structure import validate_structure
from cuzo.mesh.morph import MAX_MOVE, LineMap, TopologyChange, line_move_before_meshing, morph_lines
from cuzo.presets import PRESET_VALUES
from cuzo.synth import tolerance as tol
from cuzo.synth import variables as var
from cuzo.synth.root import (END_STEP, EXPAND, INNER_PRESET, PRODUCT_SEARCH_S, Request, _OutOfTime, _range, _Search, _seed,
                                  _seed_variable, _Unconverged, inner_time_s, search_class)
from cuzo.synth.sensitivity import REL_STEP, dc_dp

logger = logging.getLogger(__name__)

FORMS = {"zdiff": (1.0, -1.0), "zcm": (0.5, 0.5), "z11": (1.0, 0.0), "z22": (0.0, 1.0)}  # v of Z = vᵀ·Zc·v
FIELDS = ("w", "w2", "s", "g", "w_gnd")  # keys that are fields of the structure
VARY = ("w", "w2", "s", "h", "h_mid", "h_top", "t", "g", "er")


def is_whole_pair(r) -> bool:
    """A broadside pair or a pair of two widths."""
    return r.family == "broadside_sl" or (r.w2 is not None and not r.more)


# --- One solved section --------------------------------------------------------------------------------------------


def impedance(name: str, c: np.ndarray, c0: np.ndarray) -> float:
    v = np.array(FORMS[name])
    return float(v @ zc_matrix(c, c0) @ v)


def reported(result: dict, name: str) -> tuple[float, float]:
    """(Z, its relative estimate) of a full result."""
    out, q = result["outputs"], result["quality"]
    est = q["est_error_by_output"]
    if "zc_matrix" in out:
        if name in ("zdiff", "zcm"):
            key = {"zdiff": "z_diff", "zcm": "z_comm"}[name]
            return out[key], est[key]
        k = int(name[1]) - 1
        return out["zc_matrix"][k][k], q["est_error_matrices"]["zc_matrix"][k][k]
    if name == "zdiff":  # two alike traces: the odd and the even mode
        return out["z_diff"], est["z_diff"]
    if name == "zcm":
        return out["z_comm"], est["z_comm"]
    return 0.5 * (out["z_even"] + out["z_odd"]), max(est["z_even"], est["z_odd"])


def resolved(inputs: tuple[dict, dict]):
    return resolve(validate_stackup(inputs[0]), validate_structure({**inputs[1], "solve": {"mode": "analyze"}, "tolerances": None}))


def build(inputs: tuple[dict, dict], kind: str, margin: float, p, split: tuple = ()):
    """The problem `analyze()` solves for ``inputs``: the whole section, or (``kind`` "broadside") the half through both
    traces; ``margin``: an open box's."""
    r = resolved(inputs)
    g = resolved_si(r) if r.family in ("broadside_sl", "cpw", "gcpw") else resolved_si(r, split)
    if isinstance(g, BroadsideSI):
        side = p.side_margin_per_b * g.b
        return build_broadside_half(g, side) if kind == "broadside" else build_broadside(g, side, "neumann")
    if isinstance(g, StriplineSI):
        return build_stripline(g, p.side_margin_per_b * g.b, "neumann")
    return (build_coplanar if isinstance(g, CoplanarSI) else build_microstrip)(g, margin, margin)


def _alike_regions(p0, p1) -> bool:
    return len(p0.dielectrics) == len(p1.dielectrics)


@dataclass(frozen=True)
class Section:
    """A solved section whose mesh moves with its input."""

    inputs: tuple[dict, dict]
    kind: str  # "full", or "broadside": the half holding both traces, whose matrices are half the section's
    margin: float
    mesh: object
    problem: object
    p: object  # preset values
    split: tuple = ()

    @cached_property
    def line_map(self) -> LineMap:
        return LineMap.build(self.mesh, self.problem)

    @property
    def scale(self) -> float:
        return 2.0 if self.kind == "broadside" else 1.0

    def build(self, inputs):
        return build(inputs, self.kind, self.margin, self.p, self.split)

    def z(self, name: str, c, c0) -> float:
        return impedance(name, self.scale * np.asarray(c), self.scale * np.asarray(c0))

    def moved(self, inputs) -> tuple[object, object]:
        """(problem, `Morphed`) of the mesh moved to ``inputs``."""
        problem = self.build(inputs)
        m = morph_lines(self.line_map, problem, problem.length_scale, lambda: None)
        if m.morphed and not _alike_regions(self.problem, problem):
            m = replace(m, morphed=False, reason="topology: the dielectric regions differ in number")
        return problem, m

    def dz(self, name: str, at, dv: float) -> float:
        """dZ/dp; ``at(δ)`` is the input with the parameter moved by δ, ``dv`` the step."""
        ends = [self.build(at(d)) for d in (dv, -dv)]
        try:
            meshes = [self.line_map.move(q, q.length_scale)[0] for q in ends]
        except TopologyChange as exc:
            raise SolverError(f"shape derivative: the cross-section changes its shapes at this point ({exc})") from exc
        if not all(_alike_regions(self.problem, q) for q in ends):
            raise SolverError("shape derivative: the dielectric regions change at this point")
        c, c0, dc, dc0 = (self.scale * m for m in dc_dp(self.mesh, self.problem, list(zip(meshes, ends)), dv, self.p.order))
        f = lambda a, b: np.array([impedance(name, a, b)])  # noqa: E731
        return float(np.sum(_gradient(f, c, c0, 0)[0] * dc) + np.sum(_gradient(f, c, c0, 1)[0] * dc0))


def section_of(solved: Solved, inputs, p, split: tuple = ()) -> Section | None:
    """The section of an analysis, or None where it was solved as two halves (both widths equal at that point)."""
    kind, part = solved.parts[0]
    if kind not in ("full", "broadside"):
        return None
    return Section(inputs, kind, part.margin, part.run.mesh, part.problem, p, split)


# --- What a key moves in the input -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Edit:
    """What one key moves: a structure field, the etch factor, the thickness or the εr of layers, or a mask field."""

    kind: str  # "field" | "etch" | "thickness" | "er" | "mask"
    value: float  # nominal
    ids: tuple[str, ...] = ()
    name: str = ""
    fills: tuple[str, ...] = ()  # er: signal layers whose own fill material moves too
    mask: dict | None = None  # mask: the resolved thicknesses, so that one moves and the others stay


def _one(ids, key: str, where: str, path: str) -> tuple[str, ...]:
    ids = tuple(i for i in ids if i is not None)
    if len(ids) != 1:
        raise InvalidInputError(path, f"{key} names one dielectric slab, and there are {len(ids)} {where} ({', '.join(ids)}): "
                                "give layers.<id>.thickness" if "tolerances" in path else
                                f"{key} names one dielectric slab, and there are {len(ids)} {where} ({', '.join(ids)})")
    return ids


def edit_of(stack, st, r, key: str, path: str) -> Edit:
    """What ``key`` moves on the resolved pair ``r``; InvalidInputError (``path``) where it does not apply."""
    no = lambda why: InvalidInputError(path, why)  # noqa: E731
    layers = {x.id: x for x in stack}
    broadside, coplanar = r.family == "broadside_sl", r.g is not None
    below = (r.substrate_id,) if coplanar else r.ids_below
    signals = [st.signal_layer, *([st.broadside_layer] if broadside else [])]
    thick = lambda ids: Edit("thickness", layers[ids[0]].thickness, tuple(ids))  # noqa: E731

    def er(ids) -> Edit:
        values = {layers[i].material.er for i in ids}
        if len(values) != 1:
            raise no("er needs one εr in all the dielectrics; give er_below, er_above or layers.<id>.er")
        value, = values
        fills = tuple(k for k in signals if not isinstance(layers[k].fill, (str, type(None))) and layers[k].fill.er == value)
        return Edit("er", value, tuple(ids), fills=fills)

    if key in FIELDS:
        value = {"w": r.w, "w2": r.w2, "s": r.s, "g": r.g, "w_gnd": r.w_gnd}[key]
        if key == "w2" and value is None:
            raise no("both traces have the width w; give w2 in the structure to move the second alone")
        if value is None:
            raise no({"s": "a broadside pair has no edge-to-edge gap; h_mid is the distance between its traces",
                      "g": "g applies to cpw and gcpw", "w_gnd": "w_gnd applies to cpw and gcpw with a finite ground width"}[key])
        return Edit("field", value, name=key)
    if key == "etch":
        if st.etch is None:
            raise no("etch applies to a trapezoidal trace only (give structure.etch)")
        return Edit("etch", float(st.etch["value"]))
    if key in ("t", "t2"):
        if key == "t2" and not broadside:
            raise no("t2 is the thickness of a broadside pair's second trace")
        lid = signals[0 if key == "t" else 1]
        if layers[lid].thickness == 0:
            raise no("a zero-thickness trace is an ideal strip and has no thickness to move")
        return thick((lid,))
    if key == "h":
        return thick(_one(below, key, "under the lower trace" if broadside else "under the traces", path))
    if key == "h_mid":
        if not broadside:
            raise no("h_mid is the distance between a broadside pair's traces")
        return thick(_one(r.ids_mid, key, "between the traces", path))
    if key == "h_top":
        if r.h_top is None:
            raise no(f"h_top applies to a stripline; {r.family} has no upper plane")
        return thick(_one(r.ids_above, key, "above the upper trace" if broadside else "above the traces", path))
    every = (*r.ids_below, *(r.ids_mid if broadside else ()), *r.ids_above)
    if key == "er":
        return er(every if r.h_top is not None else below[:1] if r.below is None or coplanar else
                  tuple(i for i, (_, e) in zip(below, r.below) if e == r.er_below))
    if key in ("er_below", "er_above"):
        if r.h_top is None:
            raise no("give er for the substrate")
        return er((r.ids_below if key == "er_below" else r.ids_above)[:1])
    if key.startswith("layers."):
        lid, leaf = key[len("layers."):].rsplit(".", 1)
        if lid not in (every if not coplanar else below):
            raise no(f"'{lid}' is not a dielectric slab of this cross-section")
        return thick((lid,)) if leaf == "thickness" else er((lid,))
    if key in ("cover", "er_cover"):
        if r.family != "embedded_ms":
            raise no(f"{key} applies to embedded microstrip only")
        ids = _one([i for i in r.ids_above if i != r.mask_id], key, "above the traces", path)
        return thick(ids) if key == "cover" else er(ids)
    if r.mask_id is None:
        raise no("the cross-section has no mask")
    if key == "er_mask":
        return Edit("er", layers[r.mask_id].material.er, (r.mask_id,))
    name = tol.MASK_KEYS[key]
    given = dict(layers[r.mask_id].mask)
    if r.mask is not None:
        given = {k: getattr(r.mask, k) for k in tol.MASK_KEYS.values()}
    if not given[name]:
        raise no("a zero thickness has no tolerance")
    return Edit("mask", given[name], (r.mask_id,), name=name, mask=given)


def edited(inputs: tuple[dict, dict], e: Edit, value: float) -> tuple[dict, dict]:
    """``inputs`` with the edit's quantity at ``value``; nothing of the caller's is changed."""
    stackup, structure = inputs
    if e.kind == "field":
        return stackup, {**structure, e.name: value}
    if e.kind == "etch":
        return stackup, {**structure, "etch": {**structure["etch"], "value": value}}
    layers = []
    for x in stackup["layers"]:
        if x["id"] in e.ids:
            x = ({**x, "thickness": value} if e.kind == "thickness" else {**x, "material": {**x["material"], "er": value}}
                 if e.kind == "er" else {**x, **{k: v for k, v in e.mask.items() if x.get(k) is None}, e.name: value})
        if x["id"] in e.fills:
            x = {**x, "fill": {**x["fill"], "er": value}}
        layers.append(x)
    return {**stackup, "layers": layers}, structure


# --- Synthesis --------------------------------------------------------------------------------------------------------


def request(stackup: dict, structure: dict) -> Request | None:
    """The synthesis request of a broadside pair or a pair of two widths; None for every other structure."""
    if not isinstance(structure, dict) or structure.get("widths") is not None:
        return None
    if structure.get("broadside_layer") is None and structure.get("w2") in (None, structure.get("w")):
        return None
    solve_ = require_dict(structure.get("solve"), "structure.solve")
    if solve_.get("mode") != "synthesize":
        raise InvalidInputError("structure.solve.mode", "must be 'synthesize' for synthesize()")
    check_keys(solve_, "structure.solve", {"mode", "target", "vary"}, {"range"})
    target = require_dict(solve_["target"], "structure.solve.target")
    check_keys(target, "structure.solve.target", set(), set(FORMS))
    if len(target) != 1:
        raise InvalidInputError("structure.solve.target", "give exactly one of zdiff, zcm, z11, z22")
    name, = target
    value = positive(target[name], f"structure.solve.target.{name}")
    vary = one_of(solve_["vary"], "structure.solve.vary", VARY)
    path = "structure.solve.vary"
    base = {**structure, "solve": {"mode": "analyze"}}
    tolerances = base.pop("tolerances", None)
    family = base.get("family", "auto")
    if vary in ("h", "h_top") and family in ("sym_sl", "offset_sl"):
        base["family"] = "auto"  # the family of a stripline follows h and h_top
    stack = validate_stackup(stackup)
    st = validate_structure({**base, "tolerances": tolerances})
    r = resolve(stack, replace(st, tolerances=None))
    if base.get("family", "auto") != family and (r.h_top is None or family == "sym_sl"):
        raise InvalidInputError("structure.family", f"{vary} moves one side of the traces only: use 'auto' or 'offset_sl'"
                                if r.h_top is not None else f"'{family}' does not match the stackup (detected '{r.family}')")
    e = edit_of(stack, st, r, vary, path)
    if st.tolerances is not None:
        check_band({k: v for k, v in st.tolerances.items() if k != vary}, (stackup, base), r)
    v = _varied(stack, st, r, vary, name)
    if "range" in solve_:
        lo, hi = _range(solve_["range"], "must be [min, max]" + ("" if vary == "er" else " in µm"))
        if vary == "er" and lo < var.ER_LO:
            raise InvalidInputError("structure.solve.range[0]", "εr must be >= 1")
    else:
        lo, hi = v.lo, v.hi
    warnings, lo_bound, hi_bound = [], None, None

    def boundary(at: float, upper: bool, why: str) -> None:
        """Keep the search one inward step from a geometry boundary."""
        nonlocal lo, hi, lo_bound, hi_bound
        if (hi < at) if upper else (lo > at):
            return
        inner = at / END_STEP if upper else at * END_STEP
        if (lo >= inner) if upper else (hi <= inner):
            raise InvalidInputError("structure.solve.range", f"[{lo:g}, {hi:g}] µm leaves nothing to search: {why}")
        if upper:
            hi, hi_bound = inner, at
        else:
            lo, lo_bound = inner, at
        warnings.append(f"{why}; the search {'ends' if upper else 'starts'} at {vary} = {inner:g} µm (geometry boundary)")

    if st.etch is not None and vary in ("w", "w2") and r.t > 0:
        w_min = 2 * r.t / float(st.etch["value"])
        boundary(w_min, False, f"{vary} must exceed 2t/EF = {w_min:g} µm at the etch factor {st.etch['value']:g}")
    if v.limit is not None:
        boundary(v.limit, True, f"t must stay below {v.limit:g} µm at the etch factor {st.etch['value']:g}")
    if vary == "s" and (gb := groove_band(r)) is not None and lo < gb[1]:  # the wider gaps only
        boundary(gb[1], False, f"the facing mask coatings leave an air groove below 40° for {gb[0]:g} µm < s < {gb[1]:g} µm")
    return Request(name, value, vary, lo, hi, base, r.family, _start_value(r, name, value, v), tolerances,
                   warnings=tuple(warnings), phase8=phase8_family(r), cpw=r.family == "cpw", lo_bound=lo_bound,
                   hi_bound=hi_bound, search_s=SEARCH_S.get(r.family, SEARCH_FACTOR * PRODUCT_SEARCH_S[search_class(r)]),
                   budget_class=budget_class(r), varied=v, pair=PairRequest(e, general_kind(r)), analysis_s=ANALYSIS_S.get(r.family))


# The search budget of these pairs over a symmetric pair's of the same family: the whole section is solved instead of one half
SEARCH_FACTOR = 4.0
# A coplanar pair without a plane has its own times, s: the search at product, and one analysis (of the search at every preset, and the
# final one at product). Measured on drawn pairs: one analysis with a substrate a few µm thick takes 18 s, a whole search up to 49 s.
SEARCH_S = {"cpw": 64.0}
ANALYSIS_S = {"cpw": 24.0}
# The first step from the starting point is at most this factor in the variable, three steps of the bracket search: where Z is nearly flat
# at the starting point, its slope says little about the distance to the target.
FIRST_STEP = EXPAND**3


@dataclass(frozen=True)
class PairRequest:
    edit: Edit
    general: tuple[str, str]  # `api.general_kind`


def _varied(stack, st, r, vary: str, name: str) -> var.Varied:
    """The direction of Z, and the default range."""
    microstrip, broadside = r.h_top is None, r.family == "broadside_sl"
    near = r.h if microstrip else min(r.h, r.h_top)
    far = r.h if microstrip else r.h + r.t + r.h_top + (r.h_mid + (r.t if r.t2 is None else r.t2) if broadside else 0.0)
    if vary in ("w", "w2"):
        return var.Varied(vary, (), (), False, var.RANGE_LO * near, var.RANGE_HI * far)
    if vary == "s":
        return var.Varied(vary, (), (), True if name == "zdiff" else None, var.RANGE_LO * near, var.RANGE_HI * far)
    if vary == "h_mid":
        return var.Varied(vary, (), (), None, var.RANGE_LO * r.w, var.RANGE_HI * r.w)
    if vary == "er":
        return var.Varied(vary, (), (), False, var.ER_LO, var.ER_HI)
    narrow = r if r.w2 is None or r.w2 >= r.w else replace(r, w=r.w2, w_top=r.w_top2)  # its top vanishes first
    v = var.varied(narrow, next(x for x in stack if x.id == st.signal_layer), vary, st.etch)
    return replace(v, rising=None) if broadside and vary == "t" else v


def _start_value(r, name: str, target: float, v: var.Varied) -> float | None:
    """A starting point from the single line's closed forms, None where they do not reach: Zdiff/2, 2·Zcm and Z11, Z22 are
    read as the impedance of one trace. A starting point only; the search measures the slope there."""
    if r.family == "broadside_sl" or v.name in ("s", "h_mid", "t"):
        return None
    z = {"zdiff": target / 2, "zcm": 2 * target}.get(name, target)
    line = replace(r, s=None, w2=None, w_top2=None)
    if v.name in ("w", "w2"):
        return _seed(line, "z0", z, "w")
    return _seed_variable(line, "z0", z, v)


class PairSearch(_Search):
    """The search of `synth.root` with every point the whole section."""

    @property
    def output(self) -> str:
        return self.req.name

    def inputs(self, x: float) -> tuple[dict, dict]:
        return edited((self.stackup, self.req.structure), self.req.pair.edit, x)

    def _analysed(self, x: float) -> tuple[Solved, float, float]:
        kind, family = self.req.pair.general
        default = self.req.analysis_s or inner_time_s(self.req.phase8, self.req.cpw, self.req.budget_class, (kind, family))
        solved = solve(*self.inputs(x), {"preset": INNER_PRESET, "budget": {
            **self.budget, "time_s": min(default * self.inner_scale, self.remaining())}})
        q = solved.result["quality"]
        if not q["converged"]:
            raise _Unconverged(x, "; ".join(q["warnings"]) or "not converged")
        return solved, *reported(solved.result, self.req.name)

    def _set_base(self, x: float, solved: Solved) -> None:
        section = section_of(solved, self.inputs(x), PRESET_VALUES[INNER_PRESET])
        self.base = None if section is None else (x, section)

    def morphed(self, x: float) -> tuple[float, float] | None:
        if self.base is None:
            return None
        self._check_time()
        section = self.base[1]
        problem, m = section.moved(self.inputs(x))
        if not m.morphed:
            logger.info("synthesis: %s = %.6g%s not moved (%s); fresh analysis", self.req.vary, x, self.req.unit, m.reason)
            return None
        p = section.p
        lvl = evaluate_fixed(m.mesh, problem, _settings(p), WallBracket(problem, p.order))
        est = _gate(lvl.est)
        if est > p.err_tol:
            logger.info("synthesis: estimate %.2e on the moved mesh exceeds err_tol %.1e; fresh analysis", est, p.err_tol)
            return None
        self.morphed_count += 1
        return self.record(x, section.z(self.req.name, lvl.c_reported, lvl.c0_reported), est)

    def slope(self) -> float:
        """dZ/d ln x at the base."""
        x0, section = self.base
        return x0 * section.dz(self.req.name, lambda d: self.inputs(x0 + d), REL_STEP * x0)

    def start(self) -> tuple[float, float | None]:
        """(x0, reported start): one Newton step in ln x from the closed form's value or the range's centre, at most a factor of
        `FIRST_STEP`."""
        req = self.req
        x = min(max(req.seed or math.sqrt(req.lo * req.hi), req.lo), req.hi)
        try:
            z, _ = self.fresh(x)
            slope = self.slope() if self.base is not None else 0.0
        except (MeshError, SolverError):
            return x, req.seed
        if slope == 0.0:
            return x, req.seed
        reach = min(math.log(req.hi / req.lo), math.log(FIRST_STEP))
        x1 = x * math.exp(min(max((req.target - z) / slope, -reach), reach))
        return min(max(x1, req.lo), req.hi), x1

    def seed_first(self, x0: float, a: float, b: float) -> bool:
        """Whether x0 is analysed before a and b: when its mesh reaches both."""
        if any(x == x0 for x, _, _ in self.records):
            return False
        p = PRESET_VALUES[INNER_PRESET]
        try:
            r = resolved(self.inputs(x0))
            g = resolved_si(r)
            closed = isinstance(g, (StriplineSI, BroadsideSI))
            margin = (stripline_meshing if closed else microstrip_meshing)(g, p)[0]
            kind = "broadside" if r.family == "broadside_sl" and r.dx == 0 else "full"
            p0 = build(self.inputs(x0), kind, margin, p)
            return all(line_move_before_meshing(p0, build(self.inputs(x), kind, margin, p)) <= MAX_MOVE for x in (a, b))
        except (InvalidInputError, TopologyChange, ValueError):
            return False


def _settings(p) -> AdaptSettings:
    return AdaptSettings(order=p.order, estimator="residual", strategy="bisect", theta=p.theta, safety=p.safety,
                         err_tol=p.err_tol, param_tol=p.param_tol)


# --- The tolerance band ---------------------------------------------------------------------------------------------


def check_band(tolerances: dict[str, tuple[float, float]], inputs: tuple[dict, dict], r) -> dict[str, Edit]:
    """What each tolerance moves; InvalidInputError where one does not apply, where two name the same quantity, or where one
    of the 2ⁿ corners is no valid input. No mesh, no solve."""
    stack = validate_stackup(inputs[0])
    st = validate_structure({**inputs[1], "solve": {"mode": "analyze"}, "tolerances": None})
    if r.family != "broadside_sl":  # the applicability rules of a symmetric pair
        tol.resolve_tolerances({k: v for k, v in tolerances.items() if k != "w2"}, r)
    edits, seen = {}, {}
    for k in tolerances:
        e = edit_of(stack, st, r, k, f"structure.tolerances.{k}")
        what = (e.kind, e.ids, e.name)
        if what in seen:
            raise InvalidInputError(f"structure.tolerances.{k}", f"names the same parameter as {seen[what]}")
        seen[what], edits[k] = k, e
    split = band_split(r, tolerances)
    n0 = len(_regions(r, split))
    for k, e in edits.items():
        if e.kind == "er" and len(_regions(resolved(edited(inputs, e, e.value * (1 + REL_STEP))), split)) != n0:
            raise InvalidInputError(f"structure.tolerances.{k}", "this slab forms one dielectric region with a neighbour of equal "
                                    "εr, so a tolerance on its εr alone is not defined on this cross-section")
    for signs in itertools.product((-1, 1), repeat=len(tolerances)):
        point, values = inputs, {}
        for (k, (minus, plus)), sg in zip(tolerances.items(), signs):
            values[k] = edits[k].value + (plus if sg > 0 else -minus)
            point = edited(point, edits[k], values[k])
        try:
            resolved(point)
        except InvalidInputError as exc:
            corner = ", ".join(f"{k} = {v:g}" for k, v in values.items())
            key = next(iter(tolerances)) if len(tolerances) == 1 else ""
            raise InvalidInputError("structure.tolerances" + (f".{key}" if key else ""),
                                    f"the tolerance corner ({corner}) is no valid input: {exc}") from exc
    return edits


def band_split(r, tolerances) -> tuple:
    """The slab groups the band keeps apart from their equal-εr neighbours (`tolerance.split_groups`)."""
    if r.family == "broadside_sl":
        return ()
    return tol.split_groups(r, {k: v for k, v in tolerances.items() if k != "w2"})


def _regions(r, split) -> tuple:
    g = resolved_si(r) if r.family in ("broadside_sl", "cpw", "gcpw") else resolved_si(r, split)
    if isinstance(g, BroadsideSI):
        return build_broadside(g, g.b, "neumann").dielectrics
    if isinstance(g, StriplineSI):
        return build_stripline(g, g.b, "neumann").dielectrics
    m = 10 * (g.h + g.t)
    return (build_coplanar if isinstance(g, CoplanarSI) else build_microstrip)(g, m, m).dielectrics


@dataclass(frozen=True)
class _State:
    section: Section
    z: float
    changes: dict[str, float]  # from the nominal to the section's input


class PairBand:
    """The evaluations of `synth.tolerance.tolerance_band` for a pair solved whole."""

    def __init__(self, solved: Solved, inputs, edits: dict[str, Edit], p, s: AdaptSettings, name: str, split: tuple,
                 deadline: float | None):
        self.name, self.edits, self.p, self.s, self.split, self.deadline = name, edits, p, s, split, deadline
        structure = {k: v for k, v in inputs[1].items() if k != "tolerances"}  # a corner analysed afresh has no band
        section = section_of(solved, (inputs[0], structure), p, split)
        if section is None:
            raise UnsupportedStructureError("the tolerance band of this pair needs its whole section")
        self.z, self.est = reported(solved.result, name)
        self.settings = {k: v for k, v in solved.result["settings"].items() if k in ("preset", "budget")}
        self.nominal = _State(section, self.z, {})
        self.warnings: list[str] = []
        self.fresh_corners_converged = True
        self.evaluated = 0

    def nominal_value(self, k: str) -> float:
        return self.edits[k].value

    def _at(self, changes: dict[str, float]) -> tuple[dict, dict]:
        point = self.nominal.section.inputs
        for k, d in changes.items():
            point = edited(point, self.edits[k], self.edits[k].value + d)
        return point

    @property
    def quantity(self) -> str:
        return {"zdiff": "z_diff", "zcm": "z_comm"}.get(self.name, self.name)

    def sensitivities(self, st: _State, keys) -> dict[str, float]:
        """∂Z/∂p at ``st``: per µm, per unit etch factor or per unit εr."""
        base, out = st.changes, {}
        for k in keys:
            e = self.edits[k]
            out[k] = st.section.dz(self.name, lambda d, k=k: self._at({**base, k: base.get(k, 0.0) + d}), REL_STEP * e.value)
        return out

    def _check_time(self) -> float | None:
        if self.deadline is None:
            return None
        left = self.deadline - time.perf_counter()
        if left <= 0:
            raise tol._BandOutOfTime
        return left

    def corner(self, changes: dict[str, float]) -> _State:
        """Z at the nominal input changed by ``changes``, on the moved mesh, else afresh with a warning."""
        self._check_time()
        self.evaluated += 1
        inputs, nom = self._at(changes), self.nominal.section
        problem, m = nom.moved(inputs)
        if m.morphed:
            lvl = evaluate_fixed(m.mesh, problem, self.s, WallBracket(problem, self.p.order))
            if _gate(lvl.est) <= self.p.err_tol:
                section = Section(inputs, nom.kind, nom.margin, m.mesh, problem, self.p, self.split)
                return _State(section, section.z(self.name, lvl.c_reported, lvl.c0_reported), changes)
            m = replace(m, morphed=False, reason=f"estimate {_gate(lvl.est):.2e} on the moved mesh exceeds err_tol")
        self._warn(f"a tolerance corner is analysed afresh ({m.reason})")
        left = self._check_time()
        budget = {k: v for k, v in self.settings["budget"].items() if k != "band_time_s" and v is not None}
        if left is not None:
            budget["time_s"] = min(budget.get("time_s", left), left)
        solved = solve(*inputs, {"preset": self.settings["preset"], "budget": budget}, split=self.split)
        q = solved.result["quality"]
        if not q["converged"]:
            self.fresh_corners_converged = False
            corner = ", ".join(f"{k} {'+' if d >= 0 else '−'}{abs(d):g}" for k, d in changes.items())
            self._warn(f"the fresh analysis of the tolerance corner ({corner}) did not converge "
                       f"({'; '.join(q['warnings']) or 'no warning recorded'}); its Z is used in the band")
        section = section_of(solved, inputs, self.p, self.split)
        z = reported(solved.result, self.name)[0]
        if section is None:  # both widths equal at this corner, solved as two halves: the slopes are the nominal's
            return _State(nom, z, {})
        return _State(section, z, changes)

    def _warn(self, text: str) -> None:
        if text not in self.warnings:
            self.warnings.append(text)
        logger.info("tolerance: %s", text)
