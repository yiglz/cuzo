"""Validation of the `stackup-v0` input.

Lengths stay in µm here; the API converts to SI after the geometry is resolved.
"""

from dataclasses import dataclass
from typing import Any

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import (
    check_keys,
    join,
    non_empty_str,
    number,
    one_of,
    positive,
    require_dict,
)

SCHEMA = "stackup-v0"
_MASK_FIELDS = ("on_substrate", "on_trace", "on_side", "between_traces")
# Optional fields the stackup validation accepts and ignores; a lossy call reads and validates them in its own modules.
_V2_MATERIAL = {"df", "df_freq", "model"}
_V2_COPPER = {"conductivity", "roughness"}


@dataclass(frozen=True)
class Material:
    er: float
    name: str | None = None


@dataclass(frozen=True)
class Layer:
    id: str
    kind: str  # "copper" | "dielectric" | "mask"
    thickness: float | None = None  # µm; None for mask
    role: str | None = None  # copper: "signal" | "plane"
    subtype: str | None = None  # dielectric: "core" | "prepreg" | "other"
    material: Material | None = None
    fill: str | Material | None = None  # copper: "above" | "below" | Material | None (default rule)
    mask: dict[str, float | None] | None = None  # mask thicknesses, µm


def _material(value: Any, path: str) -> Material:
    m = require_dict(value, path)
    check_keys(m, path, {"er"}, {"name", "er_freq"} | _V2_MATERIAL)
    er = number(m["er"], join(path, "er"))
    if er < 1:
        raise InvalidInputError(join(path, "er"), "must be >= 1")
    if "er_freq" in m and m["er_freq"] is not None:
        positive(m["er_freq"], join(path, "er_freq"))
    name = m.get("name")
    if name is not None and not isinstance(name, str):
        raise InvalidInputError(join(path, "name"), "must be a string")
    return Material(er=er, name=name)


def _copper(d: dict, path: str, lid: str) -> Layer:
    check_keys(d, path, {"id", "kind", "role", "thickness"}, {"fill"} | _V2_COPPER)
    role = one_of(d["role"], join(path, "role"), ("signal", "plane"))
    fill_raw = d.get("fill")
    fill: str | Material | None
    if fill_raw is None or fill_raw in ("above", "below"):
        fill = fill_raw
    elif isinstance(fill_raw, dict):
        fill = _material(fill_raw, join(path, "fill"))
    else:
        raise InvalidInputError(join(path, "fill"), "must be 'above', 'below' or a material")
    if role == "signal":  # 0 = zero-thickness trace
        thickness = number(d["thickness"], join(path, "thickness"))
        if thickness < 0:
            raise InvalidInputError(join(path, "thickness"), "must be >= 0")
    else:
        thickness = positive(d["thickness"], join(path, "thickness"))
    return Layer(id=lid, kind="copper", role=role, thickness=thickness, fill=fill)


def _dielectric(d: dict, path: str, lid: str) -> Layer:
    check_keys(d, path, {"id", "kind", "subtype", "thickness", "material"}, set())
    return Layer(
        id=lid,
        kind="dielectric",
        subtype=one_of(d["subtype"], join(path, "subtype"), ("core", "prepreg", "other")),
        thickness=positive(d["thickness"], join(path, "thickness")),
        material=_material(d["material"], join(path, "material")),
    )


def _mask(d: dict, path: str, lid: str) -> Layer:
    check_keys(d, path, {"id", "kind", "material"}, set(_MASK_FIELDS))
    thick: dict[str, float | None] = {}
    for key in _MASK_FIELDS:
        v = d.get(key)
        if v is not None:
            v = number(v, join(path, key))
            if v < 0:
                raise InvalidInputError(join(path, key), "must be >= 0 or null")
        thick[key] = v
    return Layer(id=lid, kind="mask", material=_material(d["material"], join(path, "material")), mask=thick)


def validate_stackup(stackup: Any) -> tuple[Layer, ...]:
    """Validate a `stackup-v0` object and return its layers, top to bottom.

    Rules: unique ids; no two copper slabs adjacent; masks only
    at the ends; thicknesses > 0 (mask thicknesses null or >= 0); er >= 1; no unknown fields.
    """
    s = require_dict(stackup, "stackup")
    check_keys(s, "stackup", {"schema", "layers"}, {"name"})
    if s["schema"] != SCHEMA:
        raise InvalidInputError("stackup.schema", f"must be '{SCHEMA}'")
    raw = s["layers"]
    if not isinstance(raw, list) or not raw:
        raise InvalidInputError("stackup.layers", "must be a non-empty list")

    layers: list[Layer] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        path = join("stackup.layers", i)
        d = require_dict(item, path)
        lid = non_empty_str(d.get("id"), join(path, "id"))
        if lid in seen:
            raise InvalidInputError(join(path, "id"), f"duplicate id '{lid}'")
        seen.add(lid)
        kind = one_of(d.get("kind"), join(path, "kind"), ("copper", "dielectric", "mask"))
        builder = {"copper": _copper, "dielectric": _dielectric, "mask": _mask}[kind]
        layers.append(builder(d, path, lid))

    for i, layer in enumerate(layers):
        path = join("stackup.layers", i)
        if layer.kind == "mask" and 0 < i < len(layers) - 1:
            raise InvalidInputError(path, "a mask layer may only be the first or the last layer")
        if layer.kind == "copper" and i > 0 and layers[i - 1].kind == "copper":
            raise InvalidInputError(path, "two copper layers are adjacent")
    return tuple(layers)
