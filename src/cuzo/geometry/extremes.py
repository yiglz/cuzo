"""Which input value of a call lies far from the others: the field an error names when a cross-section cannot be meshed or
solved because its lengths, or its copper's conductivity, are orders of magnitude apart."""

from __future__ import annotations

import math
import statistics
from typing import NamedTuple

FAR = 1e4  # times the typical length: gmsh's own tolerances fail near 1e6 times, and no smaller ratio has failed
MAGNITUDE = 1e100  # um and 1/um: beyond it the squares of lengths leave the floating-point range
SIGMA = (1.0, 1e10)  # S/m: metals lie between 1e5 and 1e8 S/m


class Field(NamedTuple):
    path: str
    value: float
    typical: float  # the geometric median of the call's lengths, um
    ratio: float  # >= 1: how far the value lies from it


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0


def lengths(stackup: dict, structure: dict) -> dict[str, float]:
    """Every positive length of the call (um) by its field path."""
    out = {}
    for i, d in enumerate(stackup.get("layers", ())):
        for key in ("thickness", "on_substrate", "on_trace", "on_side", "between_traces"):
            if _number(d.get(key)):
                out[f"stackup.layers[{i}].{key}"] = float(d[key])
    for key in ("w", "w_top", "w2", "s", "g", "w_gnd"):
        if _number(structure.get(key)):
            out[f"structure.{key}"] = float(structure[key])
    for key in ("widths", "gaps"):
        for i, v in enumerate(structure.get(key) or ()):
            if _number(v):
                out[f"structure.{key}[{i}]"] = float(v)
    return out


def farthest_length(stackup: dict, structure: dict) -> Field | None:
    """The length farthest from the call's typical one, on a logarithmic scale."""
    logs = {p: math.log(v) for p, v in lengths(stackup, structure).items()}
    if not logs:
        return None
    mid = statistics.median(logs.values())
    path = max(logs, key=lambda p: abs(logs[p] - mid))
    gap = abs(logs[path] - mid)
    return Field(path, math.exp(logs[path]), math.exp(mid), math.exp(gap) if gap < 700.0 else math.inf)


def extreme_length(stackup: dict, structure: dict) -> Field | None:
    """`farthest_length` where it lies `FAR` from the others, or where the lengths themselves are beyond `MAGNITUDE`."""
    f = farthest_length(stackup, structure)
    if f is None or not (f.ratio >= FAR or not 1.0 / MAGNITUDE <= f.value <= MAGNITUDE):
        return None
    return f


def extreme_conductivity(stackup: dict) -> tuple[str, float] | None:
    """(field path, value) of the copper layer whose conductivity lies farthest outside `SIGMA`, None when all lie in it."""
    far = {}
    for i, d in enumerate(stackup.get("layers", ())):
        v = d.get("conductivity")
        if _number(v) and not SIGMA[0] <= v <= SIGMA[1]:
            far[f"stackup.layers[{i}].conductivity"] = float(v)
    path = max(far, key=lambda p: abs(math.log(far[p]) - math.log(5.8e7)), default=None)
    return None if path is None else (path, far[path])
