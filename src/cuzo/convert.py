"""Converters between `result-v0` and `result-v1`.

- `to_v0(result_v1)` returns the `lossless` block: the `result-v0` of the same request without the lossy structure
  fields (a lossy call runs that analysis first, so the block is bit-identical to the v0 call's result).
- `to_v1(result_v0)` wraps a v0 result: `lossless` = that result, no frequency points.

So `to_v0(to_v1(r)) == r` for every v0 result. Both return new objects; the input is not changed.
"""

from __future__ import annotations

import copy

from cuzo.errors import InvalidInputError


def to_v0(result: dict) -> dict:
    """The `result-v0` inside a `result-v1` (its `lossless` block)."""
    if not isinstance(result, dict) or result.get("schema") != "result-v1":
        raise InvalidInputError("result.schema", "must be 'result-v1'")
    return copy.deepcopy(result["lossless"])


def to_v1(result: dict) -> dict:
    """A `result-v1` with no frequency points around a `result-v0`."""
    if not isinstance(result, dict) or result.get("schema") != "result-v0":
        raise InvalidInputError("result.schema", "must be 'result-v0'")
    v0 = copy.deepcopy(result)
    o = v0["outputs"]
    quality = copy.deepcopy(v0["quality"])
    quality["quasi_tem_limit_hz"] = None
    return {
        "schema": "result-v1",
        "input_hash": v0["input_hash"],
        "family": v0["family"],
        "coupled": v0["coupled"],
        "n_conductors": 2 if o.get("c_matrix") is not None else 1,
        "geometry_resolved": {**copy.deepcopy(v0["geometry_resolved"]), "return_planes": []},
        "lossless": v0,
        "frequencies_hz": [],
        "points": [],
        "loss_model": None,
        "quality": quality,
        "solver_version": v0["solver_version"],
        "settings": copy.deepcopy(v0["settings"]),
    }
