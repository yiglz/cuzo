"""A check of an analysis's inputs that solves nothing: warnings in plain words for values that look like another unit, lie
outside the usual range of boards, or are missing.

A value outside its range that lies inside it when read in another usual unit (a width in mm or mil, a frequency in GHz, a
conductivity in MS/m) gives a "unit" warning, any other one a "range" warning. A "missing" warning names a value that an
analysis replaces by a default or does without."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import plain
from cuzo.geometry.families import resolve
from cuzo.geometry.loss import material_losses
from cuzo.geometry.stackup import validate_stackup
from cuzo.geometry.structure import validate_structure
from cuzo.inputs import completed
from cuzo.laminates import resolve as resolve_library
from cuzo.presets import resolve_settings

SCHEMA = "input-check-v0"
LENGTH_UNITS = (("mm", 1e3), ("mil", 25.4), ("m", 1e6))  # the unit's size in µm (1 mil = 25.4 µm, by definition)
FREQUENCY_UNITS = (("GHz", 1e9), ("MHz", 1e6))
CONDUCTIVITY_UNITS = (("MS/m", 1e6), ("S/cm", 1e2))
COPPER = 5.8e7  # S/m, 100 % IACS (Copper Wire Tables, NBS Handbook 100, National Bureau of Standards, 1966)
# The usual ranges of boards. Chosen: those of w, of the copper's and the dielectric's thickness, of er, of the frequencies and
# of the conductivity (0.1 to 1.1 of pure copper's). The others are the least and the greatest value of the cross-sections
# cuzo is compared with.
RANGES = {
    "w": (25.0, 10000.0, "um", LENGTH_UNITS), "s": (7.0, 2908.8, "um", LENGTH_UNITS), "g": (12.5, 1600.0, "um", LENGTH_UNITS),
    "copper": (0.1, 210.0, "um", LENGTH_UNITS), "dielectric": (10.9, 3200.0, "um", LENGTH_UNITS),
    "mask": (5.0, 30.0, "um", LENGTH_UNITS), "rq": (0.3, 3, "um", (("nm", 1e-3),)), "er": (2.0, 13.0, "", ()),
    "f": (1e6, 1e11, "Hz", FREQUENCY_UNITS), "conductivity": (0.1 * COPPER, 1.1 * COPPER, "S/m", CONDUCTIVITY_UNITS)}
FINE_LINE = 10.0  # um, chosen: the least usual width of a trace whose copper is thinner than the trace is wide
MASK_FIELDS = ("on_substrate", "on_trace", "on_side", "between_traces")


def check_input(stackup: dict, structure: dict, settings: dict | None = None, *, laminates: dict | None = None,
                frequencies_hz: Sequence[float] | None = None) -> dict:
    """Warnings about the inputs of `analyze`, without an analysis.

    Returns ``{"schema": "input-check-v0", "warnings": [{"field", "kind", "text"}, ...]}``; ``kind`` is "unit", "range" or
    "missing", and an empty list means that nothing was found. A warning does not stop `analyze`. Fields that are not
    valid and structures that are not supported raise the errors of `analyze`, except a dielectric's loss model that cannot
    be fitted when a unit warning names the likely cause; its limits on the mesh and on a
    roughness beside the copper's thickness are not checked here."""
    stackup, structure = completed(stackup, structure, frequencies_hz=frequencies_hz)
    settings = plain(settings)
    resolve_settings(settings)
    st = validate_structure(structure)
    stackup, _ = resolve_library(stackup, laminates)
    layers = validate_stackup(stackup)
    r = resolve(layers, st)
    lossy = st.frequencies_hz is not None
    found = [*_lengths(stackup, structure), *_materials(stackup, lossy), *(_loss(stackup, st) if lossy else ())]
    if lossy:
        try:
            material_losses(stackup, layers, st, r)
        except InvalidInputError:
            if not any(kind == "unit" for _, kind, _ in found):  # a wrong unit is the likely cause, and it is named
                raise
    return {"schema": SCHEMA, "warnings": [{"field": f, "kind": k, "text": t} for f, k, t in found]}


def _ranged(x: float | None, name: str, field: str, what: str) -> Iterator[tuple[str, str, str]]:
    """The warning of a value outside its range; none for an absent one and for 0."""
    low, high, unit, others = RANGES[name]
    if x is None or x == 0 or low <= x <= high:
        return
    shown, span = f"{what} is {x:g} {unit}".rstrip(), f"the usual range of boards, {low:g} to {high:g} {unit}".rstrip()
    fits = [u for u, size in others if low <= x * size <= high]
    if fits:
        yield field, "unit", f"{shown}, outside {span}; it looks like a value in {' or '.join(fits)}"
    else:
        yield field, "range", f"{shown}, outside {span}"


def _lengths(stackup: dict, structure: dict) -> Iterator[tuple[str, str, str]]:
    copper = {x["id"]: x["thickness"] for x in stackup["layers"] if x["kind"] == "copper"}
    first = copper[structure["signal_layer"]]
    other = copper.get(structure.get("broadside_layer"), first)  # the second trace's layer

    def width(x: float | None, t: float, field: str, what: str) -> Iterator[tuple[str, str, str]]:
        if x is None or not FINE_LINE <= x < RANGES["w"][0] or t >= x:
            yield from _ranged(x, "w", field, what)
    yield from width(structure.get("w"), first, "structure.w", "the trace's width")
    yield from width(structure.get("w2"), other, "structure.w2", "the second trace's width")
    for i, x in enumerate(structure.get("widths") or ()):
        yield from width(x, first, f"structure.widths[{i}]", "a trace's width")
    for key, what in (("s", "the gap"), ("g", "the gap to the grounds")):
        yield from _ranged(structure.get(key), key, f"structure.{key}", what)
    for i, x in enumerate(structure.get("gaps") or ()):
        yield from _ranged(x, "s", f"structure.gaps[{i}]", "a gap")
    for i, layer in enumerate(stackup["layers"]):
        at = f"stackup.layers[{i}]"
        if layer["kind"] == "mask":
            for key in MASK_FIELDS:
                yield from _ranged(layer.get(key), "mask", f"{at}.{key}", "the mask's thickness")
        else:
            yield from _ranged(layer["thickness"], layer["kind"], f"{at}.thickness", f"the {layer['kind']}'s thickness")


def _materials(stackup: dict, lossy: bool) -> Iterator[tuple[str, str, str]]:
    for i, layer in enumerate(stackup["layers"]):
        key = "fill" if layer["kind"] == "copper" else "material"
        m = layer.get(key)
        if not isinstance(m, dict) or m["er"] == 1:  # air
            continue
        at = f"stackup.layers[{i}].{key}"
        yield from _ranged(m["er"], "er", f"{at}.er", "er")
        if m.get("er_freq") is None:
            yield f"{at}.er_freq", "missing", "er is given without er_freq, the frequency it holds at (Hz)"
        yield from _ranged(m.get("er_freq"), "f", f"{at}.er_freq", "er_freq")
        if m.get("df") is None:
            if lossy:
                yield f"{at}.df", "missing", "no df is given: this dielectric is taken as lossless"
            continue
        if m.get("df_freq") is None:
            yield f"{at}.df_freq", "missing", "df is given without df_freq, the frequency it holds at (Hz)"
        yield from _ranged(m.get("df_freq"), "f", f"{at}.df_freq", "df_freq")


def _loss(stackup: dict, st) -> Iterator[tuple[str, str, str]]:
    yield from _ranged(max(st.frequencies_hz), "f", "structure.solve.frequencies_hz", "the highest frequency")
    copper = {x["id"]: (i, x) for i, x in enumerate(stackup["layers"]) if x["kind"] == "copper"}
    for i, layer in copper.values():
        yield from _ranged(layer.get("conductivity"), "conductivity", f"stackup.layers[{i}].conductivity", "the conductivity")
        rough = layer.get("roughness") if isinstance(layer.get("roughness"), dict) else {}
        for key, x in {"rq": rough.get("rq"), **{f"{k}.rq": v.get("rq") for k, v in rough.items() if isinstance(v, dict)}}.items():
            yield from _ranged(x, "rq", f"stackup.layers[{i}].roughness.{key}", "Rq")
    for lid in (st.signal_layer, st.broadside_layer):
        if lid is None:
            continue
        i, layer = copper[lid]
        if layer.get("conductivity") is None:
            yield f"stackup.layers[{i}].conductivity", "missing", "no conductivity is given: R and the copper's loss are not computed"
        elif layer.get("roughness") is None:
            yield f"stackup.layers[{i}].roughness", "missing", "no roughness is given: the copper is taken as smooth"
