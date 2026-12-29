"""Line files for circuit simulators, written from a `result-v1` of a single line, a symmetric pair or a general line of N
conductors.

- `write_touchstone(result, length, path)`: the S-parameters of a line of a given length, single-ended (Touchstone 1.x)
  or, for a pair, mixed-mode (Touchstone 2.1). `s_parameters` returns the same numbers with an estimate of each entry.
- `write_w_element(result, path)`: R, L, G and C over frequency as a W-element table (IBIS-ISS 1.0).
- `write_csv(result, path)`: R, L, G and C over frequency with their estimates, as a table for any reader.

`touchstone`, `w_element` and `csv_table` return the texts. With ``frequencies_hz`` a file holds those frequencies, the
values between solved points from `cuzo.grid`. The module reads a result and solves nothing.

**S-parameters of a uniform line** (from the telegrapher's equations [Paul]). With Z_s = R + jωL and Y = G + jωC per
metre, length ℓ, a = Z_s·ℓ, b = Y·ℓ and x = γℓ = √(ab), the line's chain matrix is
    [[cosh x, a·sinh(x)/x], [b·sinh(x)/x, cosh x]].
Between two ports of the real reference resistance Z0 it gives, with q = (1 − e^(−2x))/(2x) and
D = 1 + e^(−2x) + (a/Z0 + b·Z0)·q (numerator and denominator multiplied by e^(−x)),
    S11 = S22 = (a/Z0 − b·Z0)·q / D,   S21 = S12 = 2·e^(−x) / D.
Re x ≥ 0, so no term overflows on a long line. At x = 0, q = 1: at f = 0 with G = 0 the line is the series resistance
R·ℓ, S11 = r/(2 + r) and S21 = 2/(2 + r) with r = R·ℓ/Z0.

**A symmetric pair** is two such lines, its odd and even modes, each with its own R, L, G, C per trace and the port
resistance Z0. Ports 1 and 2 are traces 1 and 2 at one end, ports 3 and 4 the same traces at the other end:
    S11 = (E11 + O11)/2,  S21 = (E11 − O11)/2,  S31 = (E21 + O21)/2,  S41 = (E21 − O21)/2,
the rest by symmetry. In mixed mode, with the differential reference 2·Z0 and the common reference Z0/2, the waves are
(a_i ∓ a_j)/√2, so the differential S is O, the common S is E, and the conversion between them is zero.

**A general line** (a pair of two different traces, three or four traces, a broadside pair whose traces are not alike, and
a pair whose matrices are not those of its two modes) is written from its R, L, G and C matrices at its solved points:
S of 2N ports by `cuzo.export_general`, a pair's mixed mode with its conversion terms, the tables with every entry of
the lower triangle. Interpolation between solved points (``frequencies_hz``) joins modes, and is given for one line and
a symmetric pair.

**The estimate of an S entry** is absolute. The errors |δa| = ℓ·|(e_R·R, ω·e_L·L)| and |δb| = ℓ·|(e_G·G, ω·e_C·C)|, with
e the relative estimate plus the interpolation's added part of each quantity, pass through the derivatives:
|δS| = |∂S/∂a|·|δa| + |∂S/∂b|·|δb|. It grows with the length. On a line of many wavelengths the errors of L and C
shift the ripple of S, and the derivatives at the computed values can vanish where S still moves; so the largest
|δS| is taken over nine equal steps of L and C together, from −e to +e. A pair's single-ended entry takes half the sum
of its two modes'.

[Paul] C. R. Paul, Analysis of Multiconductor Transmission Lines, 2nd ed., Wiley-IEEE Press, 2008.
Formats: Touchstone File Format Specification, Version 2.1, IBIS Open Forum, 2024; IBIS Interconnect SPICE Subcircuit
Specification (IBIS-ISS), Version 1.0, IBIS Open Forum, 2011.
"""

from __future__ import annotations

import logging
import re
import textwrap
from collections.abc import Iterable
from os import PathLike
from pathlib import Path

import numpy as np

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import positive
from cuzo.grid import FILE_KEYS, NO_C_LIMIT, NO_LIMIT, QUANTITIES, check_fields, frequency_grid, frequency_list, maxwell
from cuzo import export_general as eg
from cuzo import file_check

logger = logging.getLogger(__name__)

_UM = 1e-6  # m per µm (SI definition of the micrometre)
STEPS = np.linspace(-1.0, 1.0, 9)  # chosen: the shares of L's and C's errors at which S's derivatives are taken
SAME_MATRIX = 1e-9  # chosen: of a matrix's largest entry; above the rounding of a result, below any estimate
PORTS = {"single": ["1", "2"], "pair": ["1", "2", "3", "4"], "mixed": ["D1,2", "D3,4", "C1,2", "C3,4"]}
EDGE_SHARE = 1e-6  # relative: a requested frequency that is a solved point
ISS_LINE = 1024  # characters: the longest line of an IBIS-ISS file (Version 1.0, "Input File Guidelines")
UNITS = {"r": "ohm_per_m", "l": "h_per_m", "g": "s_per_m", "c": "f_per_m"}

NO_POINTS = "holds no frequency points; analyze() gives them with structure.solve.frequencies_hz"
NOT_A_LINE = "must be a single line's or a symmetric pair's"
NOT_A_PAIR = "applies to a pair; this result is a single line's"
GENERAL_GRID = ("lies between the solved points of a line of several different traces, which is written at its solved "
                "frequencies; give frequencies the result holds")
NOT_COMPUTED = "was not computed: the time budget ended before it; raise settings.budget.time_s"
NO_R = ("has no R: the analysis computed no conductor loss (loss_model.conductor gives the reason); allow_zero_r=True "
        "writes the file with R = 0")
NO_DC = "holds no point at f = 0, which a W-element table needs; include f = 0"
NO_TABLE = "{why}, and a W-element table needs it; write_touchstone and write_csv write this line"
BAD_NAME = "must start with a letter and hold letters, digits and underscores only"


# ------------------------------------------------------------------------------------------- S of a line
def _terms(f_hz: np.ndarray, r: np.ndarray, l_pul: np.ndarray, g: np.ndarray, c: np.ndarray, length_m: float,
           z_ref: float) -> tuple[np.ndarray, ...]:
    """a/Z0, b·Z0, e^(−x), q and D of the module docstring."""
    omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    a = (np.asarray(r) + 1j * omega * np.asarray(l_pul)) * length_m
    b = (np.asarray(g) + 1j * omega * np.asarray(c)) * length_m
    x = np.sqrt(a) * np.sqrt(b)  # a and b lie in the closed first quadrant: Re x >= 0 and Im x >= 0
    zero = x == 0.0
    q = np.where(zero, 1.0, -np.expm1(-2.0 * x) / np.where(zero, 1.0, 2.0 * x))
    series, shunt = a / z_ref, b * z_ref
    return series, shunt, np.exp(-x), q, 1.0 + np.exp(-2.0 * x) + (series + shunt) * q


def line_s(f_hz: np.ndarray, r: np.ndarray, l_pul: np.ndarray, g: np.ndarray, c: np.ndarray, length_m: float,
           z_ref: float) -> tuple[np.ndarray, np.ndarray]:
    """S11 (= S22) and S21 (= S12) of a uniform line at each frequency, by the module docstring's formulas. R, L, G and C
    per metre (SI), the length in m, the reference resistance in ohm."""
    series, shunt, decay, q, d = _terms(f_hz, r, l_pul, g, c, length_m, z_ref)
    return (series - shunt) * q / d, 2.0 * decay / d


def line_s_estimates(f_hz: np.ndarray, r: np.ndarray, l_pul: np.ndarray, g: np.ndarray, c: np.ndarray, length_m: float,
                     z_ref: float, relative: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The absolute estimates of S11 and S21 from the ``relative`` ones of r, l, g and c (module docstring).

    With A = a/Z0, B = b·Z0, w = AB = x², s = sinh(x)/x, Δ = 2·cosh x + (A + B)·s and t = ds/dw = (cosh x − s)/(2w):
        ∂Δ/∂A = B·(s + (A + B)·t) + s,   S21 = 2/Δ,   S11 = (A − B)·s/Δ,
    and the same for B with A and B exchanged; every factor is formed with e^(−x)."""
    parts = [_first_order(f_hz, r, l_pul * (1.0 + t * relative["l"]), g, c * (1.0 + t * relative["c"]), length_m, z_ref,
                          relative) for t in STEPS]
    return tuple(np.max([p[k] for p in parts], axis=0) for k in (0, 1))


def _first_order(f_hz: np.ndarray, r: np.ndarray, l_pul: np.ndarray, g: np.ndarray, c: np.ndarray, length_m: float,
                 z_ref: float, relative: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """|∂S/∂a|·|δa| + |∂S/∂b|·|δb| of S11 and S21, by the formulas of `line_s_estimates`."""
    series, shunt, decay, q, d = _terms(f_hz, r, l_pul, g, c, length_m, z_ref)
    w = series * shunt
    small = np.abs(w) < 1e-2  # there the quotient loses digits; the series' next term is below 1e-15
    t = np.where(small, decay * (1 / 6 + w * (1 / 60 + w * (1 / 1680 + w / 90720))),
                 (0.5 * (1.0 + decay ** 2) - q) / np.where(small, 1.0, 2.0 * w))
    total, difference = series + shunt, series - shunt
    omega = 2.0 * np.pi * np.asarray(f_hz, dtype=float)
    error_a = np.hypot(relative["r"] * np.abs(r), omega * relative["l"] * np.abs(l_pul)) * length_m / z_ref
    error_b = np.hypot(relative["g"] * np.abs(g), omega * relative["c"] * np.abs(c)) * length_m * z_ref
    s11, s21 = np.zeros(len(omega)), np.zeros(len(omega))
    for own, other, sign, error in ((series, shunt, 1.0, error_a), (shunt, series, -1.0, error_b)):
        slope = other * (q + total * t) + q  # of D, by a/Z0 or b·Z0
        s21 = s21 + np.abs(2.0 * decay * slope / d ** 2) * error
        s11 = s11 + np.abs((sign * q + difference * other * t) / d - difference * q * slope / d ** 2) * error
    return s11, s21


# ------------------------------------------------------------------------------------------- the result's values
def _checked(result: dict, allow_zero_r: bool) -> bool:
    """Whether R = 0 is put in for a result without R; refuses what a file cannot be written from."""
    if not isinstance(result, dict) or result.get("schema") not in ("result-v0", "result-v1"):
        raise InvalidInputError("result.schema", "must be 'result-v1'")
    points = result.get("points")
    if not points:
        raise InvalidInputError("result", NO_POINTS)
    check_fields(result, FILE_KEYS)
    if isinstance(points[0]["modes"], list):
        n = result["n_conductors"]
        if n not in (2, 3, 4) or any(len(p["modes"]) != n for p in points):
            raise InvalidInputError("result", NOT_A_LINE)
    elif set(points[0]["modes"]) != {1: {"single"}, 2: {"odd", "even"}}.get(result["n_conductors"]):
        raise InvalidInputError("result", NOT_A_LINE)
    for i, p in enumerate(points):
        if p["l_matrix"] is None:
            raise InvalidInputError(f"result.points[{i}]", NOT_COMPUTED)
        if p["r_matrix"] is None and not allow_zero_r:
            raise InvalidInputError(f"result.points[{i}]", NO_R)
    file_check.lines(result)
    return points[0]["r_matrix"] is None


def _general(result: dict) -> bool:
    """Whether a checked result is written from its matrices: a general line, or a pair with a point whose R, L, G or C
    matrix is not that of its odd and even modes (X11 = X22 = (X_e + X_o)/2, X12 = (X_e − X_o)/2) within 1e-9 of its
    largest entry."""
    points = result["points"]
    if isinstance(points[0]["modes"], list):
        return True
    for p in points if result["n_conductors"] == 2 else ():
        for k in QUANTITIES:
            given, (odd, even) = p[f"{k}_matrix"], (p["modes"][name].get(k) for name in ("odd", "even"))
            if given is None or odd is None or even is None:
                continue
            given, own = np.asarray(given, dtype=float), maxwell(odd, even)
            if given.shape != (2, 2) or not (np.abs(given - own) <= SAME_MATRIX * np.abs(own).max()).all():
                return True
    return False


def _grid(result: dict, frequencies_hz: Iterable[float] | None) -> dict:
    return frequency_grid(result, [p["f_hz"] for p in result["points"]] if frequencies_hz is None else frequencies_hz)


def _largest(parts: dict, zero_r: bool) -> str:
    """The largest relative part of each quantity over the frequencies, as text."""
    out = []
    for key in ("l", "g", "c") if zero_r else QUANTITIES:
        v = parts[key]
        missing = v is None or any(x is None for x in v)
        out.append(f"{key.upper()} {'not available' if missing else format(max(v), '.1e')}")
    return ", ".join(out)


def _head(result: dict, grid: dict, zero_r: bool, interpolated: bool) -> list[str]:
    """What every file states about its values: the estimates, the interpolation, the mesh change, R = 0 and the points
    that did not converge."""
    modes = [("" if name == "single" else f" ({name} mode)", m) for name, m in grid["modes"].items()]
    head = [f"largest relative estimates{of}: {_largest(m['est'], zero_r)}" for of, m in modes]
    if interpolated:
        counts = f"{sum(grid['solved'])} of {len(grid['f_hz'])} points solved (marked), the others interpolated; "
        head += [f"{counts if not i else ''}largest relative added parts{of}: {_largest(m['added'], zero_r)}"
                 for i, (of, m) in enumerate(modes)]
    edge, f = grid["band_edge"], grid["f_hz"]
    if edge is not None and edge["jump"] is not None and f[0] <= edge["edge_hz"] < f[-1]:
        jumps = "; ".join(f"{'' if name == 'single' else name + ' mode '}R {j['r']:.1e}, L {j['l']:.1e}"
                          for name, j in edge["jump"].items())
        head.append(f"R and L step just above {edge['edge_hz']:g} Hz, where the mesh changes: {jumps} (relative)")
    if zero_r:
        head.append("R = 0: the analysis computed no conductor loss")
    open_points = [repr(float(p["f_hz"])) for p in result["points"] if not p["converged"]]
    if open_points:
        head.append(f"not converged at (Hz): {', '.join(open_points)}")
    return head


def _modes_s(grid: dict, length_m: float, z0: float) -> dict[str, tuple[np.ndarray, ...]]:
    """Per mode S11, S21 and their estimates, NaN where an estimate that enters is not available."""
    f = np.array(grid["f_hz"])
    out = {}
    for name, m in grid["modes"].items():
        rows = [np.zeros(len(f)) if m[k] is None else np.array(m[k]) for k in QUANTITIES]
        if m["r"] is None or any(m["est"][k] is None for k in QUANTITIES):  # a missing R has no estimate either
            est = (np.full(len(f), np.nan),) * 2
        else:
            est = line_s_estimates(f, *rows, length_m, z0, {k: np.array(m["est"][k]) + np.array(m["added"][k])
                                                            for k in QUANTITIES})
        out[name] = (*line_s(f, *rows, length_m, z0), *est)
    return out


def _network(modes: dict[str, tuple[np.ndarray, ...]], mixed_mode: bool) -> tuple[np.ndarray, np.ndarray]:
    """S and its estimates, (n, N, N), in the order of `PORTS`."""
    def two_ends(s11: np.ndarray, s21: np.ndarray) -> np.ndarray:
        return np.stack([np.stack([s11, s21], -1), np.stack([s21, s11], -1)], -2)

    if "single" in modes:
        m = modes["single"]
        return two_ends(m[0], m[1]), two_ends(m[2], m[3])
    o, e = modes["odd"], modes["even"]
    if mixed_mode:
        s, est = (np.zeros((len(o[0]), 4, 4), dtype=t) for t in (complex, float))
        for k, m in ((slice(0, 2), o), (slice(2, 4), e)):
            s[:, k, k], est[:, k, k] = two_ends(m[0], m[1]), two_ends(m[2], m[3])
        return s, est

    def ends(near: np.ndarray, far: np.ndarray) -> np.ndarray:
        return np.concatenate([np.concatenate([near, far], -1), np.concatenate([far, near], -1)], -2)
    half = [0.5 * (o[k] + e[k]) for k in (2, 3)]
    return (ends(maxwell(o[0], e[0]), maxwell(o[1], e[1])),
            ends(*(np.stack([np.stack([h, h], -1), np.stack([h, h], -1)], -2) for h in half)))


def _s_parameters(result: dict, length: float, z_ref: float, mixed_mode: bool, allow_zero_r: bool,
                  frequencies_hz: Iterable[float] | None) -> tuple[dict, bool, list[str], np.ndarray, np.ndarray]:
    length_m = positive(length, "length") * _UM
    z0 = positive(z_ref, "z_ref")
    zero_r = _checked(result, allow_zero_r)
    if mixed_mode and result["n_conductors"] != 2:
        raise InvalidInputError("mixed_mode", NOT_A_PAIR)
    if _general(result):
        out = _general_s(result, length_m, z0, mixed_mode, zero_r, frequencies_hz)
        file_check.network(out[0]["f_hz"], out[3])
        return out
    grid = _grid(result, frequencies_hz)
    file_check.tables(grid["f_hz"], grid["matrices"], result["n_conductors"])
    s, est = _network(_modes_s(grid, length_m, z0), mixed_mode)
    file_check.network(grid["f_hz"], s)
    return grid, zero_r, PORTS["mixed" if mixed_mode else "single" if s.shape[1] == 2 else "pair"], s, est


def s_parameters(result: dict, length: float, *, z_ref: float = 50.0, mixed_mode: bool = False, allow_zero_r: bool = False,
                 frequencies_hz: Iterable[float] | None = None) -> dict:
    """The S-parameters that `touchstone` writes for the same arguments, with an estimate of each entry.

    Returned: ``f_hz`` and ``solved`` per frequency; ``ports``, the order of rows and columns (in mixed mode "D1,2" is the
    differential port formed of ports 1 and 2, "C1,2" the common one); ``z_ref``; ``s``, one matrix of [re, im] per
    frequency; ``est``, the absolute estimate of every entry per frequency, null at all of them when an estimate of R, L,
    G or C is missing at a solved point."""
    grid, _, ports, s, est = _s_parameters(result, length, z_ref, mixed_mode, allow_zero_r, frequencies_hz)
    return {"f_hz": grid["f_hz"], "solved": grid["solved"], "ports": list(ports), "z_ref": float(z_ref),
            "s": np.stack([s.real, s.imag], -1).tolist(),
            "est": est.tolist() if np.isfinite(est).all() else [None] * len(est)}


# ------------------------------------------------------------------------------------------- Touchstone
def _title(result: dict, what: str) -> str:
    return f"cuzo {result['solver_version']}: {what}"


def touchstone(result: dict, length: float, *, z_ref: float = 50.0, mixed_mode: bool = False, allow_zero_r: bool = False,
               frequencies_hz: Iterable[float] | None = None) -> str:
    """The text of a Touchstone file: the S-parameters of a line of ``length`` (µm) at the result's frequencies, or at
    ``frequencies_hz``. A single line gives 2 ports, a pair 4: ports 1 and 2 are traces 1 and 2 at one end, 3 and 4 the
    same traces at the other end.

    ``result``: a `result-v1` from `analyze()` with `structure.solve.frequencies_hz`.
    ``z_ref``: the reference resistance of every single-ended port (ohm).
    ``mixed_mode``: a pair's differential and common S-parameters in a Version 2.1 file, in the order D1,2 D3,4 C1,2 C3,4;
    the differential reference is 2·``z_ref``, the common one ``z_ref``/2. Otherwise the file is of Version 1.x.
    ``allow_zero_r``: a result without conductor loss is written with R = 0, and the file says so; without it such a
    result is refused.
    ``frequencies_hz``: the file's frequencies (Hz), f = 0 and from 10 kHz to the result's highest point. Each one that is
    not a solved point is interpolated (`cuzo.grid.frequency_grid`); the result must then hold the frequencies of
    `cuzo.grid.solve_frequencies`.

    The comments give the version, the input's hash, the largest relative estimates of R, L, G and C and the largest
    estimates of S, the step of R and L where the mesh changes, the points that did not converge and, with
    ``frequencies_hz``, the largest part that the interpolation adds; the solved points are then marked."""
    return _touchstone(result, length, z_ref, mixed_mode, allow_zero_r, frequencies_hz)


def _version_2(ports: int, points: int, z0: float) -> list[str]:
    """The lines before the data of a single-ended Version 2.0 file, which states its number of ports
    (Touchstone File Format Specification, Version 2.0, IBIS Open Forum, 2009)."""
    order = ["[Two-Port Data Order] 21_12"] if ports == 2 else []
    return ["[Version] 2.0", f"# Hz S RI R {z0!r}", f"[Number of Ports] {ports}", *order, f"[Number of Frequencies] {points}",
             "[Reference] " + " ".join([repr(z0)] * ports), "[Network Data]"]


def _touchstone(result: dict, length: float, z_ref: float, mixed_mode: bool, allow_zero_r: bool,
                frequencies_hz: Iterable[float] | None, version_2: bool = False) -> str:
    """`touchstone`'s text; with ``version_2`` a single-ended file is written in Version 2.0."""
    grid, zero_r, ports, s, est = _s_parameters(result, length, z_ref, mixed_mode, allow_zero_r, frequencies_hz)
    if grid.get("general"):
        return _general_touchstone(result, length, float(z_ref), mixed_mode, grid, zero_r, ports, s, est, version_2)
    z0, f, n = float(z_ref), grid["f_hz"], len(ports)
    of, where = (("a uniform line", "ports 1 and 2 are the line's two ends") if n == 2 else
                 ("a uniform symmetric pair", "ports 1 and 2 are traces 1 and 2 at one end, 3 and 4 the same at the other"))
    head = [_title(result, f"{'mixed-mode ' if mixed_mode else ''}S-parameters of {of}"),
            f"family {result['family']}, length {float(length)!r} um; {where}",
            f"input {result['input_hash']}", *_head(result, grid, zero_r, frequencies_hz is not None)]
    named = ({"S11": (0, 0), "S21": (1, 0)} if n == 2 else
             {"SDD11": (0, 0), "SDD21": (1, 0), "SCC11": (2, 2), "SCC21": (3, 2)} if mixed_mode else
             {"S11": (0, 0), "S21": (1, 0), "S31": (2, 0), "S41": (3, 0)})
    largest = ", ".join(f"{k} {est[:, i, j].max():.1e}" for k, (i, j) in named.items())
    head.append(f"largest estimates of S (absolute): {largest if np.isfinite(est).all() else 'not available'}")
    if mixed_mode:
        head.append(f"differential reference {2 * z0!r} ohm, common reference {z0 / 2!r} ohm; no conversion between the "
                    "modes: the pair is symmetric")
    lines = [f"! {h}" for h in head]
    if mixed_mode:
        lines += ["[Version] 2.1", f"# Hz S RI R {z0!r}", "[Number of Ports] 4", f"[Number of Frequencies] {len(f)}",
                  "[Reference] " + " ".join([repr(z0)] * 4), f"[Mixed-Mode Order] {' '.join(ports)}", "[Network Data]"]
    else:
        lines += [*(_version_2(n, len(f), z0) if version_2 else [f"# Hz S RI R {z0!r}"]),
                  "! f S11 S21 S12 S22 (real, imaginary)" if n == 2 else
                  "! f and the rows S1j, S2j, S3j, S4j, j = 1 to 4 (real, imaginary)"]
    # a 2-port's four values stand on one line in the order S11 S21 S12 S22, a 4-port's rows on one line each
    blocks = s.transpose(0, 2, 1).reshape(len(f), 1, 4) if n == 2 else s
    for fi, rows, solved in zip(f, blocks, grid["solved"]):
        for i, row in enumerate(rows):
            lines.append(" ".join([*([] if i else [repr(float(fi))]), *(f"{v:.12e}" for z in row for v in (z.real, z.imag)),
                                   *(["! solved"] if solved and not i and frequencies_hz is not None else [])]))
    if mixed_mode or version_2:
        lines.append("[End]")
    logger.debug("touchstone: %d ports, %d points, length %g um", n, len(f), length)
    return "\n".join(lines) + "\n"


def _write(path: str | PathLike[str], text: str) -> Path:
    out = Path(path)
    out.write_text(text, encoding="ascii", newline="\n")
    return out


def write_touchstone(result: dict, length: float, path: str | PathLike[str], *, z_ref: float = 50.0,
                     mixed_mode: bool = False, allow_zero_r: bool = False,
                     frequencies_hz: Iterable[float] | None = None) -> Path:
    """Write `touchstone`'s text to ``path``, whose name ends in ``.s2p`` for a single line, in ``.s4p`` for a pair, or in
    ``.ts``, and return the path. A ``.ts`` file states its number of ports: it is of Version 2.0, or 2.1 with
    ``mixed_mode``. An existing file is replaced; nothing is written when the result is refused."""
    n = result.get("n_conductors") if isinstance(result, dict) else None
    suffix = f".s{2 * n}p" if n in (2, 3, 4) else ".s2p"
    if Path(path).suffix.lower() not in (suffix, ".ts"):
        raise InvalidInputError("path", f"must end in {suffix}, the extension of a {suffix[2]}-port Touchstone file, or in .ts")
    return _write(path, _touchstone(result, length, z_ref, mixed_mode, allow_zero_r, frequencies_hz,
                                    version_2=Path(path).suffix.lower() == ".ts" and not mixed_mode))


# ------------------------------------------------------------------------------------------- tables of R, L, G, C
def _infinity(result: dict, grid: dict, key: str) -> tuple[np.ndarray, str]:
    """The matrix of L or C at infinite frequency and its modes' estimates as text; refused where none is stated."""
    values = {name: m[key] for name, m in grid["infinity"].items()}
    if any(v is None for v in values.values()):
        why = next(n for n in grid["notes"] if (n == NO_LIMIT) == (key == "l"))
        raise InvalidInputError("result", NO_TABLE.format(why=why))
    parts = [None if v["est"] is None else v["est"] + v["added"] for v in values.values()]
    text = f"{key.upper()} not available" if None in parts else f"{key.upper()} {max(parts):.1e}"
    v = {name: np.array([x["value"]]) for name, x in values.items()}
    return (v["single"][:, None, None] if "single" in v else maxwell(v["odd"], v["even"])), text


def _mutual(grid: dict, zero_r: bool) -> list[str]:
    """The largest estimates of a pair's mutual entries, as a line of text."""
    if "single" in grid["modes"]:
        return []
    est = {k: v if v is None else [m[0][1] for m in v] for k, v in grid["matrices"]["est"].items()}
    return [f"largest relative estimates of the mutual entries (row 1, column 2): {_largest(est, zero_r)}"]


def _table_text(lines: list[str]) -> str:
    """The lines of a W-element file, a line longer than the format's 1024 characters (IBIS-ISS 1.0, "Input File Guidelines") split
    into comment or continuation lines of its own kind."""
    out = []
    for x in lines:
        out += [x] if len(x) <= ISS_LINE else [x[:2] + y for y in textwrap.wrap(x[2:], ISS_LINE - 2, break_long_words=False,
                                                                                break_on_hyphens=False)]
    return "\n".join(out) + "\n"


def w_element(result: dict, *, name: str = "line", allow_zero_r: bool = False,
              frequencies_hz: Iterable[float] | None = None) -> str:
    """The text of a W-element table: a `.MODEL` ``name`` of type W with MODELTYPE=TABLE and one SP model each for L, C, R
    and G per metre, for a netlist's `Wxxx … N=1 (or 2) L=<length in m> TABLEMODEL=name`.

    The matrices are in Maxwellian form (a pair's C12 is negative; G12 is positive where the lossy dielectric lies beside
    the plane and a low-loss one beside the traces), their lower triangle row by row; the
    frequencies are listed (SPACING=POI) and linear interpolation is asked for. ``allow_zero_r`` writes a
    result without conductor loss without an R table, which means R = 0; ``frequencies_hz`` as for `touchstone`.

    The table holds f = 0 and L and C at infinite frequency: the lossless L, and the dielectric model's limit of C. A line
    with roughness is refused, since its L has no stated limit."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,255}", name):
        raise InvalidInputError("name", BAD_NAME)
    zero_r = _checked(result, allow_zero_r)
    if _general(result):
        return _general_w_element(result, name, zero_r, frequencies_hz)
    grid = _grid(result, frequencies_hz)
    if grid["f_hz"][0] != 0.0:
        raise InvalidInputError("result" if frequencies_hz is None else "frequencies_hz", NO_DC)
    limits = {k: _infinity(result, grid, k) for k in ("l", "c")}
    n = result["n_conductors"]
    file_check.tables(grid["f_hz"], grid["matrices"], n)
    for k in limits:
        file_check.matrix(limits[k][0][0], n, k, f"{k.upper()} at infinite frequency")
    low = [(i, j) for i in range(n) for j in range(i + 1)]
    nodes = " ".join([*(f"in{i + 1}" for i in range(n)), "ref", *(f"out{i + 1}" for i in range(n)), "ref"])
    top = f"{grid['f_hz'][-1]:g} Hz"
    head = [_title(result, "R, L, G and C per metre as a W-element table (IBIS-ISS 1.0)"),
            f"family {result['family']}; use: Wxxx {nodes} N={n} L=<length in m> TABLEMODEL={name}",
            f"input {result['input_hash']}", *_head(result, grid, zero_r, False), *_mutual(grid, zero_r),
            "L at infinite frequency is the lossless L, C the dielectric model's limit; relative estimates: "
            f"{limits['l'][1]}, {limits['c'][1]}",
            f"above {top} {'G keeps its' if zero_r else 'R and G keep their'} last value{'' if zero_r else 's'}"]
    if n == 2:
        head.append("matrices in Maxwellian form, the lower triangle row by row: 11, 21, 22")
    if frequencies_hz is not None:
        added = [f"{'' if k == 'single' else k + ' mode '}{_largest(m['added'], zero_r)}" for k, m in grid["modes"].items()]
        head.append(f"{sum(grid['solved'])} of {len(grid['f_hz'])} points solved, the others interpolated; largest relative "
                    f"added parts: {'; '.join(added)}")
    tables = [k for k in ("l", "c", "r", "g") if not (k == "r" and zero_r)]
    lines = [*(f"* {h}" for h in head), f".MODEL {name} W MODELTYPE=TABLE N={n}",
             "+ " + " ".join(f"{k.upper()}MODEL={name}_{k}" for k in tables)]

    def entries(m: np.ndarray) -> str:
        return " ".join(f"{m[i][j]:.12e}" for i, j in low)
    for k in tables:
        lines.append(f".MODEL {name}_{k} sp N={n} SPACING=POI VALTYPE=REAL")
        if k in limits:
            lines.append(f"+ INFINITY={entries(limits[k][0][0])}")
        lines.append(f"+ INTERPOLATION=LINEAR{'' if k in limits else ' EXTRAPOLATION=STEP'}")
        lines.append(f"+ DATA=({len(grid['f_hz'])}")
        lines += [f"+ {float(f)!r} {entries(m)}" for f, m in zip(grid["f_hz"], grid["matrices"][k])]
        lines.append("+ )")
    logger.debug("w_element: %d conductors, %d points", n, len(grid["f_hz"]))
    return _table_text(lines)


def write_w_element(result: dict, path: str | PathLike[str], *, name: str = "line", allow_zero_r: bool = False,
                    frequencies_hz: Iterable[float] | None = None) -> Path:
    """Write `w_element`'s text to ``path`` and return the path. An existing file is replaced; nothing is written when the
    result is refused."""
    return _write(path, w_element(result, name=name, allow_zero_r=allow_zero_r, frequencies_hz=frequencies_hz))


def csv_table(result: dict, *, allow_zero_r: bool = False, frequencies_hz: Iterable[float] | None = None) -> str:
    """The text of a CSV table: comment lines that start with `#`, one line of column names, one line per frequency.

    Columns: ``f_hz``; ``solved`` (1 for a solved point, 0 for an interpolated one); R, L, G and C per metre, as
    ``r11_ohm_per_m``, ``l11_h_per_m``, ``g11_s_per_m``, ``c11_f_per_m``, and for a pair the same with ``12`` (the
    matrices are symmetric, 22 = 11 and 21 = 12, in Maxwellian form); per entry its relative estimate ``est_r11`` … and
    the relative part ``added_r11`` … that the interpolation adds, empty where not available. The arguments are those of
    `touchstone`. A general line has a column for every entry of the lower triangle, 11, 12, …, 22, … in that order."""
    zero_r = _checked(result, allow_zero_r)
    if _general(result):
        return _general_csv(result, zero_r, frequencies_hz)
    grid = _grid(result, frequencies_hz)
    file_check.tables(grid["f_hz"], grid["matrices"], result["n_conductors"])
    entries = [(q, 0, j) for j in range(result["n_conductors"]) for q in QUANTITIES]
    m = grid["matrices"]
    head = [_title(result, "R, L, G and C per metre"), f"family {result['family']}", f"input {result['input_hash']}",
            *_head(result, grid, zero_r, frequencies_hz is not None), *_mutual(grid, zero_r)]
    names = [f"{q}1{j + 1}" for q, _, j in entries]
    columns = ["f_hz", "solved", *(f"{x}_{UNITS[x[0]]}" for x in names), *(f"est_{x}" for x in names),
               *(f"added_{x}" for x in names)]

    def cells(part: dict, i: int, missing: str) -> list[str]:
        values = [None if part[q] is None else part[q][i][a][b] for q, a, b in entries]
        return [missing if v is None else f"{v:.12e}" for v in values]
    lines = [f"# {h}" for h in head] + [",".join(columns)]
    for i, (f, solved) in enumerate(zip(grid["f_hz"], grid["solved"])):
        lines.append(",".join([repr(float(f)), str(int(solved)), *cells(m, i, f"{0.0:.12e}"), *cells(m["est"], i, ""),
                               *cells(m["added"], i, "")]))
    logger.debug("csv_table: %d conductors, %d points", result["n_conductors"], len(grid["f_hz"]))
    return "\n".join(lines) + "\n"


def write_csv(result: dict, path: str | PathLike[str], *, allow_zero_r: bool = False,
              frequencies_hz: Iterable[float] | None = None) -> Path:
    """Write `csv_table`'s text to ``path`` and return the path. An existing file is replaced; nothing is written when the
    result is refused."""
    return _write(path, csv_table(result, allow_zero_r=allow_zero_r, frequencies_hz=frequencies_hz))


# ------------------------------------------------------------------------------------------- a general line
def _entry_est(p: dict, key: str, x: np.ndarray, zero_r: bool) -> np.ndarray | None:
    """A point's absolute estimate of every entry of R, L, G or C (``key``), None where a nonzero entry has none.

    A general line's point: R and L from `rl_est` (without conductor loss L from `est.l_matrix`, R = 0 exactly), G and C
    from `est`. A pair's point: R and L from `rl_est`, else and for G and C by its modes' sum rule,
    |δX11| = |δX12| ≤ ½(e_o·|X_o| + e_e·|X_e|)."""
    n = len(x)
    if key == "r" and zero_r:
        return np.zeros((n, n))
    rel = None
    if key in ("r", "l") and p.get("rl_est") is not None:
        rel = p["rl_est"][key]
    elif isinstance(p["modes"], list):
        rel = (p.get("est") or {}).get(f"{key}_matrix")
    else:
        o, e = p["modes"]["odd"], p["modes"]["even"]
        eo, ee = (m.get("est", {}).get(key) for m in (o, e))
        if eo is not None and ee is not None and o.get(key) is not None and e.get(key) is not None:
            d = 0.5 * (eo * abs(o[key]) + ee * abs(e[key]))
            return np.full((2, 2), d)
    if rel is None:
        return None
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if rel[i][j] is None:
                if x[i, j] != 0.0:
                    return None
                continue
            out[i, j] = rel[i][j] * abs(x[i, j])
    return out


def _general_points(result: dict, zero_r: bool, frequencies_hz: Iterable[float] | None) -> list[dict]:
    """The solved points the files hold (all, or those ``frequencies_hz`` names), each with its matrices and their
    absolute estimates."""
    points = result["points"]
    if frequencies_hz is not None:
        q = [float(positive(x, f"frequencies_hz[{i}]") if x else 0.0) for i, x in enumerate(frequency_list(frequencies_hz))]
        if not q or any(b <= a for a, b in zip(q, q[1:])):
            raise InvalidInputError("frequencies_hz", "must hold at least one frequency, strictly increasing")
        f = [p["f_hz"] for p in points]
        chosen = []
        for i, x in enumerate(q):
            k = next((k for k, y in enumerate(f) if abs(y - x) <= EDGE_SHARE * max(abs(x), 1.0)), None)
            if k is None:
                raise InvalidInputError(f"frequencies_hz[{i}]", GENERAL_GRID)
            chosen.append(points[k])
        points = chosen
    out = []
    for p in points:
        n = len(p["c_matrix"])
        mats = {k: (np.zeros((n, n)) if k == "r" and p["r_matrix"] is None else np.asarray(p[f"{k}_matrix"], float))
                for k in QUANTITIES}
        out.append({"f_hz": float(p["f_hz"]), "mats": mats, "point": p,
                    "est": {k: _entry_est(p, k, mats[k], zero_r) for k in QUANTITIES}})
    return out


def _general_head(result: dict, pts: list[dict], zero_r: bool) -> list[str]:
    """What every file of a general line states: per matrix its largest absolute estimate over its largest entry, the
    mesh change, R = 0 and the points that did not converge. The header uses the matrix's largest entry, not each entry,
    since an entry that crosses zero (a mutual resistance) has a large relative estimate where its absolute one is small;
    the per-entry estimates are in the CSV table."""
    parts = []
    for k in ("l", "g", "c") if zero_r else QUANTITIES:
        rel = []
        for x in pts:
            e, m = x["est"][k], x["mats"][k]
            if e is None:
                rel = None
                break
            top = float(np.abs(m).max())
            if top > 0.0:
                rel.append(float(np.max(e)) / top)
        parts.append(f"{k.upper()} {'not available' if rel is None else format(max(rel, default=0.0), '.1e')}")
    head = [f"largest estimates of each matrix relative to its largest entry: {', '.join(parts)}"]
    edge, f = result.get("conductor_bands"), [x["f_hz"] for x in pts]
    if edge is not None and edge.get("jump") is not None and f[0] <= edge["edge_hz"] < f[-1]:
        jr = max(j["r"] for j in edge["jump"].values())
        jl = max(j["l"] for j in edge["jump"].values())
        head.append(f"R and L step just above {edge['edge_hz']:g} Hz, where the mesh changes: largest R {jr:.1e}, "
                    f"L {jl:.1e} (relative)")
    if zero_r:
        head.append("R = 0: the analysis computed no conductor loss")
    open_points = [repr(x["f_hz"]) for x in pts if not x["point"]["converged"]]
    if open_points:
        head.append(f"not converged at (Hz): {', '.join(open_points)}")
    return head


def _general_s(result: dict, length_m: float, z0: float, mixed_mode: bool, zero_r: bool,
               frequencies_hz: Iterable[float] | None) -> tuple[dict, bool, list[str], np.ndarray, np.ndarray]:
    pts = _general_points(result, zero_r, frequencies_hz)
    n = result["n_conductors"]
    s = np.array([eg.network(x["f_hz"], x["mats"], length_m, z0, mixed_mode) for x in pts])
    est = np.array([eg.network_estimate(x["f_hz"], x["mats"], x["est"], length_m, z0, mixed_mode) for x in pts])
    grid = {"general": True, "f_hz": [x["f_hz"] for x in pts], "solved": [True] * len(pts), "points": pts}
    ports = PORTS["mixed"] if mixed_mode else [str(k) for k in range(1, 2 * n + 1)]
    return grid, zero_r, ports, s, est


def _general_touchstone(result: dict, length: float, z0: float, mixed_mode: bool, grid: dict, zero_r: bool,
                        ports: list[str], s: np.ndarray, est: np.ndarray, version_2: bool = False) -> str:
    """`touchstone` of a general line: 2N ports, Version 1.x or 2.0 (rows of at most four values per line), or a pair's
    mixed mode in Version 2.1 with the conversion terms."""
    n, f, m = result["n_conductors"], grid["f_hz"], len(ports)
    head = [_title(result, f"{'mixed-mode ' if mixed_mode else ''}S-parameters of a uniform line of {n} conductors"),
            f"family {result['family']}, length {float(length)!r} um; ports 1 to {n} are traces 1 to {n} at one end, "
            f"{n + 1} to {2 * n} the same at the other",
            f"input {result['input_hash']}", *_general_head(result, grid["points"], zero_r),
            f"largest estimate of any S entry (absolute): {format(est.max(), '.1e') if np.isfinite(est).all() else 'not available'}"]
    if mixed_mode:
        head.append(f"differential reference {2 * z0!r} ohm, common reference {z0 / 2!r} ohm; the conversion terms between "
                    "the modes are given: the traces differ")
    lines = [f"! {h}" for h in head]
    if mixed_mode:
        lines += ["[Version] 2.1", f"# Hz S RI R {z0!r}", "[Number of Ports] 4", f"[Number of Frequencies] {len(f)}",
                  "[Reference] " + " ".join([repr(z0)] * 4), f"[Mixed-Mode Order] {' '.join(ports)}", "[Network Data]"]
    else:
        lines += [*(_version_2(m, len(f), z0) if version_2 else [f"# Hz S RI R {z0!r}"]),
                  f"! f and the rows S1j to S{m}j, j = 1 to {m} (real, imaginary), at most four values per line"]
    for fi, rows in zip(f, s):
        first = True
        for row in rows:
            for c0 in range(0, m, 4):
                lines.append(" ".join([*([repr(float(fi))] if first else []),
                                       *(f"{v:.12e}" for z in row[c0:c0 + 4] for v in (z.real, z.imag))]))
                first = False
    if mixed_mode or version_2:
        lines.append("[End]")
    logger.debug("touchstone: %d ports, %d points, length %g um (general line)", m, len(f), length)
    return "\n".join(lines) + "\n"


def _general_limits(result: dict, pts: list[dict]) -> dict[str, tuple[np.ndarray, str]]:
    """L and C at infinite frequency of a general line: L the lossless L, C the dielectric model's limit per entry
    (`cuzo.grid`); each with its largest absolute estimate over the matrix's largest entry as text, as `_general_head`
    states them: an entry of two traces far apart is thousands of times smaller than the diagonal, and its own relative
    estimate says little about the matrix. Refused where none is stated."""
    from cuzo import grid as gr

    p0 = result["points"][0]
    if (p0.get("smooth") if isinstance(p0["modes"], list) else any(m.get("smooth") for m in p0["modes"].values())):
        raise InvalidInputError("result", NO_TABLE.format(why=NO_LIMIT))
    n = result["n_conductors"]
    lossless = result["lossless"]
    l_inf = np.asarray(lossless["outputs"]["l_matrix"], float)
    q = lossless["quality"]
    if isinstance(p0["modes"], list):
        rel = q["est_error_matrices"]["l_matrix"]
        parts = [0.0 if x == 0.0 else None if e is None else e * abs(x) for xs, es in zip(l_inf, rel) for x, e in zip(xs, es)]
    else:  # each entry within half the sum of the two modes' absolute estimates
        o, e = l_inf[0, 0] - l_inf[0, 1], l_inf[0, 0] + l_inf[0, 1]
        rel = [q["est_error_by_output"].get(f"eps_eff_{k}") for k in ("odd", "even")]
        parts = [None if None in rel else 0.5 * (rel[0] * abs(o) + rel[1] * abs(e))]
    l_text = "L not available" if None in parts else f"L {max(parts) / np.abs(l_inf).max():.1e}"
    bands = sorted({(d["f1_hz"], d["f2_hz"]) for d in result["loss_model"]["dielectric"].values()
                    if d["model"] == "wideband_debye"})
    f = np.array([x["f_hz"] for x in pts])
    c = np.array([x["mats"]["c"] for x in pts])
    if not bands:
        c_inf, c_abs = c[-1], pts[-1]["est"]["c"]
        c_abs = None if c_abs is None else float(np.max(c_abs))
    else:
        all_f = np.array([p["f_hz"] for p in result["points"]], dtype=float)
        needed = gr.solve_frequencies(all_f[-1]) if all_f[-1] > 0.0 else [0.0, gr.EDGE_HZ]
        missing = [x for x in needed if not np.isclose(all_f, x, rtol=gr.SAME, atol=0.0).any()]
        if missing or len(f) != len(all_f):
            raise InvalidInputError("result", NO_TABLE.format(why=NO_C_LIMIT.format(n=len(needed), top=all_f[-1], rough="")))
        c_inf, c_abs = np.zeros((n, n)), 0.0
        for i in range(n):
            for j in range(i, n):
                e = None if pts[-1]["est"]["c"] is None else np.array([x["est"]["c"][i, j] / abs(x["mats"]["c"][i, j])
                                                                       for x in pts])
                v = gr._c_at_infinity(bands, f, c[:, i, j], e)
                c_inf[i, j] = c_inf[j, i] = v["value"]
                c_abs = None if c_abs is None or v["est"] is None else max(c_abs, (v["est"] + v["added"]) * abs(v["value"]))
    c_text = "C not available" if c_abs is None else f"C {c_abs / np.abs(c_inf).max():.1e}"
    return {"l": (l_inf, l_text), "c": (c_inf, c_text)}


def _general_w_element(result: dict, name: str, zero_r: bool, frequencies_hz: Iterable[float] | None) -> str:
    """`w_element` of a general line: N × N tables, the lower triangle row by row."""
    pts = _general_points(result, zero_r, frequencies_hz)
    if pts[0]["f_hz"] != 0.0:
        raise InvalidInputError("result" if frequencies_hz is None else "frequencies_hz", NO_DC)
    limits = _general_limits(result, pts)
    n = result["n_conductors"]
    for k in limits:
        file_check.matrix(limits[k][0], n, k, f"{k.upper()} at infinite frequency")
    low = [(i, j) for i in range(n) for j in range(i + 1)]
    nodes = " ".join([*(f"in{i + 1}" for i in range(n)), "ref", *(f"out{i + 1}" for i in range(n)), "ref"])
    top = f"{pts[-1]['f_hz']:g} Hz"
    head = [_title(result, "R, L, G and C per metre as a W-element table (IBIS-ISS 1.0)"),
            f"family {result['family']}; use: Wxxx {nodes} N={n} L=<length in m> TABLEMODEL={name}",
            f"input {result['input_hash']}", *_general_head(result, pts, zero_r),
            "L at infinite frequency is the lossless L, C the dielectric model's limit; estimates relative to each matrix's "
            f"largest entry: {limits['l'][1]}, {limits['c'][1]}",
            f"above {top} {'G keeps its' if zero_r else 'R and G keep their'} last value{'' if zero_r else 's'}",
            "matrices in Maxwellian form, the lower triangle row by row: " + ", ".join(f"{i + 1}{j + 1}" for i, j in low)]
    tables = [k for k in ("l", "c", "r", "g") if not (k == "r" and zero_r)]
    lines = [*(f"* {h}" for h in head), f".MODEL {name} W MODELTYPE=TABLE N={n}",
             "+ " + " ".join(f"{k.upper()}MODEL={name}_{k}" for k in tables)]

    def entries(m: np.ndarray) -> str:
        return " ".join(f"{m[i][j]:.12e}" for i, j in low)
    for k in tables:
        lines.append(f".MODEL {name}_{k} sp N={n} SPACING=POI VALTYPE=REAL")
        if k in limits:
            lines.append(f"+ INFINITY={entries(limits[k][0])}")
        lines.append(f"+ INTERPOLATION=LINEAR{'' if k in limits else ' EXTRAPOLATION=STEP'}")
        lines.append(f"+ DATA=({len(pts)}")
        lines += [f"+ {x['f_hz']!r} {entries(x['mats'][k])}" for x in pts]
        lines.append("+ )")
    logger.debug("w_element: %d conductors, %d points (general line)", n, len(pts))
    return _table_text(lines)


def _general_csv(result: dict, zero_r: bool, frequencies_hz: Iterable[float] | None) -> str:
    """`csv_table` of a general line: every entry i ≤ j, with its relative estimate; `added` 0 (solved points only)."""
    pts = _general_points(result, zero_r, frequencies_hz)
    n = result["n_conductors"]
    entries = [(q, i, j) for i in range(n) for j in range(i, n) for q in QUANTITIES]
    names = [f"{q}{i + 1}{j + 1}" for q, i, j in entries]
    head = [_title(result, "R, L, G and C per metre"), f"family {result['family']}", f"input {result['input_hash']}",
            *_general_head(result, pts, zero_r)]
    columns = ["f_hz", "solved", *(f"{x}_{UNITS[x[0]]}" for x in names), *(f"est_{x}" for x in names),
               *(f"added_{x}" for x in names)]
    lines = [f"# {h}" for h in head] + [",".join(columns)]
    for x in pts:
        values = [f"{x['mats'][q][i, j]:.12e}" for q, i, j in entries]
        est = []
        for q, i, j in entries:
            e, v = x["est"][q], x["mats"][q][i, j]
            est.append("" if e is None or v == 0.0 else f"{e[i, j] / abs(v):.12e}")
        lines.append(",".join([repr(x["f_hz"]), "1", *values, *est, *([f"{0.0:.12e}"] * len(entries))]))
    logger.debug("csv_table: %d conductors, %d points (general line)", n, len(pts))
    return "\n".join(lines) + "\n"
