"""The check that every line file passes before it is written: the numbers are those of a passive, reciprocal line.

- `lines`: the solved points of a result, before a file is made from them.
- `tables`: R, L, G and C at a file's frequencies, interpolated ones among them, or at infinite frequency.
- `network`: a Touchstone file's S-parameters, as printed.

A line without sources stores and loses energy: L and C are symmetric and positive definite, R and G symmetric and
positive semidefinite. Its S is symmetric, and the power it takes in, a†a − b†b with b = S·a, is not negative for any
incident waves a: no singular value of S is above 1.

**The limits.** Symmetry: `SAME` of the largest entry. Eigenvalues of R and G: not below −`ROUNDING` of the largest entry.
Singular values of S: a passive network has none above 1. A file prints 13 significant digits, so each real and imaginary
part is off by at most 5e-13, an entry by √2·5e-13 and a matrix of m ports, whose norm is at most m times its largest
entry, by m·√2·5e-13; the limit is 1 plus that."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from cuzo.errors import InvalidInputError

SAME = 1e-6  # chosen: below any error estimate that an analysis states, above the rounding of its matrices
ROUNDING = 1e-12  # chosen: above the rounding of a double-precision matrix of up to four lines, some 1e-15
PRINTED = 5e-13  # half a unit of the 13th significant digit, the last one printed, for a number of size 1
QUANTITIES = ("r", "l", "g", "c")
STORES, LOSES = ("l", "c"), ("r", "g")


def _refuse(path: str, why: str) -> None:
    raise InvalidInputError(path, why)


def _finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def lines(result: dict) -> None:
    """Refuse a result whose frequencies, matrices or estimates no file can hold, with the field's path and the reason."""
    n, before = result["n_conductors"], None
    for i, p in enumerate(result["points"]):
        at, f = f"result.points[{i}]", p["f_hz"]
        if not _finite(f):
            _refuse(f"{at}.f_hz", "must be a finite number")
        if f < 0:
            _refuse(f"{at}.f_hz", "must not be negative")
        if before is not None and f <= before:
            _refuse(f"{at}.f_hz", "the frequencies must be strictly increasing")
        before = f
        for k in QUANTITIES:
            m = p[f"{k}_matrix"]
            if m is not None:  # R of a line without conductor loss
                matrix(m, n, k, f"{at}.{k}_matrix")
        for name, m in p["modes"].items() if isinstance(p["modes"], dict) else ():
            for k in QUANTITIES:
                x = m.get(k)
                if x is not None:
                    matrix([[x]], 1, k, f"{at}.modes.{name}.{k}")
        _estimates(p, at)


def matrix(m: Any, n: int, key: str, path: str) -> None:
    """One matrix of R, L, G or C: N × N finite numbers, symmetric, and positive definite or semidefinite."""
    rows = m.tolist() if isinstance(m, np.ndarray) else m
    if not isinstance(rows, (list, tuple)) or len(rows) != n or any(not isinstance(r, (list, tuple)) or len(r) != n for r in rows):
        _refuse(path, f"must have one row per trace and as many columns: {n} by {n}")
    if not all(_finite(x) for r in rows for x in r):
        _refuse(path, "every entry must be a finite number")
    a = np.array(rows, dtype=float)
    top = float(np.abs(a).max())
    if float(np.abs(a - a.T).max()) > SAME * top:
        _refuse(path, "must be symmetric: a line without sources is reciprocal")
    low = float(np.linalg.eigvalsh(0.5 * (a + a.T))[0])
    if key in STORES and low <= 0.0:
        _refuse(path, f"must be positive definite: {key.upper()} of a passive line stores energy for every excitation")
    if key in LOSES and low < -ROUNDING * top:
        _refuse(path, f"must be positive semidefinite: {key.upper()} of a passive line loses energy for every excitation")


def _estimates(p: dict, at: str) -> None:
    """The relative estimates of a point's R, L, G and C: present, and finite and not negative or null."""
    general = isinstance(p["modes"], list)
    blocks = [(f"{at}.est", p)] if general else [(f"{at}.modes.{k}.est", m) for k, m in p["modes"].items()]
    for path, holder in blocks:
        if not isinstance(holder.get("est"), dict):
            _refuse(path, "missing")
        _numbers({k: v for k, v in holder["est"].items() if k.split("_")[0] in QUANTITIES}, path)
    if p.get("rl_est") is not None:
        _numbers({k: v for k, v in p["rl_est"].items() if k in ("r", "l")}, f"{at}.rl_est")


def _numbers(x: Any, path: str) -> None:
    if isinstance(x, dict):
        for k, v in x.items():
            _numbers(v, f"{path}.{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            _numbers(v, f"{path}[{i}]")
    elif x is not None and not _finite(x):
        _refuse(path, "an estimate must be a finite number or null")
    elif x is not None and x < 0:
        _refuse(path, "an estimate must not be negative")


def tables(f_hz: list[float], mats: dict[str, Any], n: int) -> None:
    """The matrices of a file at its frequencies; ``mats`` holds a list of N × N matrices per quantity, or None."""
    for k in QUANTITIES:
        for f, m in zip(f_hz, () if mats.get(k) is None else mats[k]):
            matrix(m if isinstance(m, np.ndarray) else np.asarray(m, dtype=float), n, k, f"{k.upper()} at {f:g} Hz")


def network(f_hz: list[float], s: np.ndarray) -> None:
    """S of a file at its frequencies, on the numbers as printed."""
    ports = s.shape[1]
    limit = 1.0 + ports * math.sqrt(2.0) * PRINTED
    printed = np.array([[float(f"{v:.12e}") for v in (z.real, z.imag)] for z in s.ravel()])
    p = (printed[:, 0] + 1j * printed[:, 1]).reshape(s.shape)
    for f, m in zip(f_hz, p):
        if not np.isfinite(m).all():
            _refuse(f"S at {f:g} Hz", "every entry must be a finite number")
        if float(np.abs(m - m.T).max()) > SAME:
            _refuse(f"S at {f:g} Hz", "must be symmetric: a line without sources is reciprocal")
        top = float(np.linalg.norm(m, 2))
        if top > limit:
            _refuse(f"S at {f:g} Hz", f"is not passive: its largest singular value is 1 + {top - 1.0:.2g}, above 1 + {limit - 1.0:.2g}")
