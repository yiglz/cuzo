"""Canonical input hash.

The hash is computed on the inputs *after* settings defaults are filled in, so an
omitted setting and its explicit default give the same hash.
"""

import hashlib
import json
import math
from typing import Any

from cuzo.errors import InvalidInputError

# Version of the canonicalisation rules. Changing a rule changes every hash, so bump it.
HASH_FORMAT = "input-hash-v0"

# Largest integer that converts to float exactly (2**53).
_MAX_EXACT_INT = 2**53


def _normalise(value: Any, path: str) -> Any:
    """Return a JSON-ready copy of ``value`` with numbers in canonical form."""
    # bool is a subclass of int, so it must be handled first.
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        if abs(value) > _MAX_EXACT_INT:
            raise InvalidInputError(path, "integer too large to represent exactly")
        value = float(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise InvalidInputError(path, "number must be finite")
        return 0.0 if value == 0.0 else value  # folds -0.0 into 0.0
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise InvalidInputError(path, f"key {key!r} is not a string")
            out[key] = _normalise(item, f"{path}.{key}" if path else key)
        return out
    if isinstance(value, (list, tuple)):
        return [_normalise(item, f"{path}[{i}]") for i, item in enumerate(value)]
    raise InvalidInputError(path, f"unsupported type {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Serialise ``value`` canonically.

    Rules: keys sorted; no whitespace; every number written as the shortest
    round-trip float (so ``1`` and ``1.0`` are equal); ``-0.0`` written as ``0.0``;
    NaN and infinity rejected; non-ASCII text kept as UTF-8.
    """
    return json.dumps(
        _normalise(value, ""),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def input_hash(stackup: dict, structure: dict, settings: dict) -> str:
    """SHA-256 (hex) of the canonical stackup, structure and resolved settings.

    ``settings`` must already have the preset defaults filled in. Schema strings are
    part of the inputs, so a schema change changes the hash.
    """
    payload = {
        "format": HASH_FORMAT,
        "stackup": stackup,
        "structure": structure,
        "settings": settings,
    }
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
