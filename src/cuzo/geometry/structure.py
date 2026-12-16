"""Validation of the `structure-v0` input.

Fields are schema-checked here; a combination the families do not support is refused with
UnsupportedStructureError in families.py.
"""

from dataclasses import dataclass
from typing import Any

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import check_keys, join, non_empty_str, number, one_of, positive, require_dict

SCHEMA = "structure-v0"
FAMILIES = ("surface_ms", "coated_ms", "embedded_ms", "sym_sl", "offset_sl", "cpw", "gcpw")
_OPTIONAL = {"family", "coupled", "w_top", "etch", "s", "g", "w_gnd", "reference_above", "reference_below", "solve",
             "tolerances", "return_planes"}
# Lossy mode: the most frequency points one call accepts.
MAX_FREQUENCIES = 1000
TOLERANCE_KEYS = ("w", "t", "h", "h_top", "s", "er", "er_below", "er_above",  # the base parameters
                  "etch",  # the etch factor of a trapezoid
                  "g", "w_gnd",  # cpw / gcpw (w_gnd: a finite gcpw ground only)
                  # the mask, the cover and the slabs: `layers` is {id: {thickness, er}},
                  # flattened to "layers.<id>.thickness" / "layers.<id>.er" (each leaf one parameter)
                  "mask_on_substrate", "mask_on_trace", "mask_on_side", "mask_between_traces", "er_mask",
                  "cover", "er_cover", "layers")
LAYER_LEAVES = ("thickness", "er")
# At most this many tolerance parameters per request: the band's 2^n corner fallback
# is defined for n ≤ 7, so a larger set is refused here, before any evaluation, whatever its sensitivities.
MAX_TOLERANCE_PARAMETERS = 7


@dataclass(frozen=True)
class Structure:
    signal_layer: str
    w: float  # µm, trace bottom width
    family: str = "auto"
    coupled: bool = False
    w_top: float | None = None
    etch: dict | None = None
    s: float | None = None
    g: float | None = None
    w_gnd: float | None = None
    reference_above: str = "auto"  # "auto" | "none" | layer id
    reference_below: str = "auto"
    solve_mode: str = "analyze"
    tolerances: dict[str, tuple[float, float]] | None = None  # key → (minus, plus); applicability: synth.tolerance
    # Lossy mode: the frequency axis (Hz, strictly increasing, from DC) and the
    # return planes' widths ({plane layer id: width µm or None}); both None for a lossless call.
    frequencies_hz: tuple[float, ...] | None = None
    return_planes: dict[str, float | None] | None = None


def _pair(v: Any, path: str) -> tuple[float, float]:
    """A number (symmetric ±) or [minus, plus], each ≥ 0."""
    if isinstance(v, (list, tuple)):
        if len(v) != 2:
            raise InvalidInputError(path, "must be a number or [minus, plus]")
        pair = tuple(number(x, f"{path}[{i}]") for i, x in enumerate(v))
    else:
        pair = (number(v, path),) * 2
    if min(pair) < 0:
        raise InvalidInputError(path, "tolerances must be >= 0")
    return pair


def _tolerances(value: Any) -> dict[str, tuple[float, float]] | None:
    """`structure.tolerances`: a number (symmetric ±) or [minus, plus], each ≥ 0; `layers` is
    {layer id: {"thickness": …, "er": …}}, flattened to "layers.<id>.<leaf>" (each leaf one parameter; whether the id
    is a slab of the cross-section is checked against the stackup, `synth.tolerance.resolve_tolerances`)."""
    if value is None:
        return None
    d = require_dict(value, "structure.tolerances")
    check_keys(d, "structure.tolerances", set(), set(TOLERANCE_KEYS))
    out = {}
    for key in TOLERANCE_KEYS:  # fixed order, so results list the parameters the same way
        if key not in d:
            continue
        path = f"structure.tolerances.{key}"
        if key != "layers":
            out[key] = _pair(d[key], path)
            continue
        layers = require_dict(d[key], path)
        if not layers:
            raise InvalidInputError(path, "give at least one layer")
        for lid, leaves in layers.items():  # the ids in the order given
            lpath = f"{path}.{lid}"
            leaves = require_dict(leaves, lpath)
            check_keys(leaves, lpath, set(), set(LAYER_LEAVES))
            if not leaves:
                raise InvalidInputError(lpath, "give thickness and / or er")
            for leaf in LAYER_LEAVES:
                if leaf in leaves:
                    out[f"layers.{lid}.{leaf}"] = _pair(leaves[leaf], f"{lpath}.{leaf}")
    if not out:
        raise InvalidInputError("structure.tolerances", "give at least one tolerance")
    if len(out) > MAX_TOLERANCE_PARAMETERS:
        raise InvalidInputError("structure.tolerances", f"at most {MAX_TOLERANCE_PARAMETERS} tolerance parameters per "
                                f"request ({len(out)} given; the band's corner fallback is defined for n ≤ "
                                f"{MAX_TOLERANCE_PARAMETERS})")
    return out


def _frequencies(value: Any) -> tuple[float, ...]:
    """`structure.solve.frequencies_hz`: 1 to MAX_FREQUENCIES finite numbers ≥ 0 (Hz; 0 is DC),
    strictly increasing."""
    path = "structure.solve.frequencies_hz"
    if not isinstance(value, list):
        raise InvalidInputError(path, "must be a list of frequencies in Hz")
    if not 1 <= len(value) <= MAX_FREQUENCIES:
        raise InvalidInputError(path, f"must hold 1 to {MAX_FREQUENCIES} frequencies ({len(value)} given)")
    out = []
    for i, v in enumerate(value):
        f = number(v, join(path, i))
        if f < 0:
            raise InvalidInputError(join(path, i), "must be >= 0 Hz")
        if out and f <= out[-1]:
            raise InvalidInputError(join(path, i), "frequencies must be strictly increasing (no duplicates)")
        out.append(f)
    return tuple(out)


def _return_planes(value: Any) -> dict[str, float | None]:
    """`structure.return_planes`: {plane layer id: {"width": µm > 0 or null}}; whether each id is a
    referenced plane, and the width above the conductors' span, is checked against the resolved geometry."""
    path = "structure.return_planes"
    d = require_dict(value, path)
    out = {}
    for lid, spec in d.items():
        p = f"{path}.{lid}"
        spec = require_dict(spec, p)
        check_keys(spec, p, set(), {"width"})
        w = spec.get("width")
        out[lid] = None if w is None else positive(w, f"{p}.width")
    return out


def _optional_positive(d: dict, key: str) -> float | None:
    v = d.get(key)
    return None if v is None else positive(v, join("structure", key))


def validate_structure(structure: Any) -> Structure:
    """Validate a `structure-v0` object. Missing optional fields take their defaults."""
    d = require_dict(structure, "structure")
    check_keys(d, "structure", {"schema", "signal_layer", "w"}, _OPTIONAL)
    if d["schema"] != SCHEMA:
        raise InvalidInputError("structure.schema", f"must be '{SCHEMA}'")

    family = one_of(d.get("family", "auto"), "structure.family", ("auto",) + FAMILIES)
    coupled = d.get("coupled", False)
    if not isinstance(coupled, bool):
        raise InvalidInputError("structure.coupled", "must be true or false")

    etch = d.get("etch")
    if etch is not None:
        etch = require_dict(etch, "structure.etch")
        check_keys(etch, "structure.etch", {"type", "value"}, set())
        one_of(etch["type"], "structure.etch.type", ("etch_factor",))
        positive(etch["value"], "structure.etch.value")
    w_top = _optional_positive(d, "w_top")
    if w_top is not None and etch is not None:
        raise InvalidInputError("structure", "give either w_top or etch, not both")

    s = _optional_positive(d, "s")
    if coupled and s is None:
        raise InvalidInputError("structure.s", "required when coupled is true")
    if not coupled and s is not None:
        raise InvalidInputError("structure.s", "only allowed when coupled is true")

    refs = {}
    for key in ("reference_above", "reference_below"):
        refs[key] = non_empty_str(d.get(key, "auto"), join("structure", key))

    solve = require_dict(d.get("solve", {"mode": "analyze"}), "structure.solve")
    mode = one_of(solve.get("mode"), "structure.solve.mode", ("analyze", "synthesize"))
    frequencies = None
    if mode == "analyze":
        check_keys(solve, "structure.solve", {"mode"}, {"frequencies_hz"})
        if "frequencies_hz" in solve:
            frequencies = _frequencies(solve["frequencies_hz"])
    elif "frequencies_hz" in solve:
        raise InvalidInputError("structure.solve.frequencies_hz", "a lossy call is an analysis; synthesis is lossless")
    tolerances = _tolerances(d.get("tolerances"))
    if frequencies is not None and tolerances is not None:
        raise InvalidInputError("structure.tolerances", "a tolerance band is not available in a lossy call "
                                "(structure.solve.frequencies_hz)")
    return_planes = None
    if "return_planes" in d:
        if frequencies is None:
            raise InvalidInputError("structure.return_planes", "applies only to a lossy call "
                                    "(structure.solve.frequencies_hz)")
        return_planes = _return_planes(d["return_planes"])

    return Structure(
        signal_layer=non_empty_str(d["signal_layer"], "structure.signal_layer"),
        w=positive(d["w"], "structure.w"),
        family=family,
        coupled=coupled,
        w_top=w_top,
        etch=etch,
        s=s,
        g=_optional_positive(d, "g"),
        w_gnd=_optional_positive(d, "w_gnd"),
        reference_above=refs["reference_above"],
        reference_below=refs["reference_below"],
        solve_mode=mode,
        tolerances=tolerances,
        frequencies_hz=frequencies,
        return_planes=return_planes,
    )
