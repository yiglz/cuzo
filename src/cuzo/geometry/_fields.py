"""Small field checks shared by the schema validators. Every failure raises InvalidInputError."""

import math
from typing import Any

import numpy as np

from cuzo.errors import InvalidInputError


def plain(value: Any) -> Any:
    """``value`` with numpy numbers as Python numbers and with tuples and numpy arrays as lists, at every depth; the same
    object where it holds none."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [plain(v) for v in value]
    if isinstance(value, list):
        out = [plain(v) for v in value]
        return value if all(a is b for a, b in zip(out, value)) else out
    if isinstance(value, dict):
        d = {k: plain(v) for k, v in value.items()}
        return value if all(d[k] is v for k, v in value.items()) else d
    return value


def python_numbers(value: Any) -> Any:
    """A copy of the nested dictionaries and lists of ``value`` with numpy numbers as Python numbers of the same value."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: python_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(python_numbers(v) for v in value)
    return value


def require_dict(value: Any, path: str) -> dict:
    if not isinstance(value, dict):
        raise InvalidInputError(path, "must be an object")
    return value


def check_keys(obj: dict, path: str, required: set[str], optional: set[str]) -> None:
    missing = required - obj.keys()
    if missing:
        raise InvalidInputError(path, f"missing field(s): {', '.join(sorted(missing))}")
    unknown = obj.keys() - required - optional
    if unknown:
        raise InvalidInputError(path, f"unknown field(s): {', '.join(sorted(unknown))}")


def number(value: Any, path: str) -> float:
    """A finite real number (bool is rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidInputError(path, "must be a number")
    if not math.isfinite(value):
        raise InvalidInputError(path, "must be finite")
    return float(value)


def positive(value: Any, path: str) -> float:
    x = number(value, path)
    if x <= 0:
        raise InvalidInputError(path, "must be > 0")
    return x


def non_empty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise InvalidInputError(path, "must be a non-empty string")
    return value


def one_of(value: Any, path: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise InvalidInputError(path, f"must be one of {', '.join(allowed)}")
    return value


def join(path: str, key: str | int) -> str:
    return f"{path}[{key}]" if isinstance(key, int) else (f"{path}.{key}" if path else key)
