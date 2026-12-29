"""R, L, G and C of a line between the solved frequency points of a `result-v1`.

`solve_frequencies(f_max_hz, rough)` lists the frequencies to solve; `frequency_grid(result, frequencies_hz)` gives each
mode's R, L, G and C at the caller's frequencies from a result that holds them. A solved point keeps its own values. The
module reads a result and solves nothing.

**R and L.** On one mesh the discrete magnetoquasistatic problem is linear in jω with real symmetric matrices, so a mode's
impedance is an expansion in the decay modes of the eddy currents, R + jωL = R0 + jωL∞ + Σ r_k·jωτ_k/(1 + jωτ_k) with
r_k ≥ 0. With x = ωτ_k:
    R = R0 + Σ r_k·x²/(1 + x²),   L = L∞ + Σ r_k·τ_k/(1 + x²).
The weights are fitted to the solved R and L together, on fixed τ_k, by non-negative least squares; what the fit leaves at
the solved points is interpolated, so the solved points are met. Roughness is not part of that problem: a rough line is
the drawn (smooth) section's curve times the interpolated ratio of the two, which needs more solved points.

**The band edge.** A call with points below and above 100 MHz solves them on two meshes. Each band is built from its own
points; nothing joins them, so R and L step at the edge by the jump the result states.

**Both wall conditions.** Where a call solves them at some points only, those points report the mean of the two. At f = 0
L is taken back to the flux-free value for the fit (the flux-free wall raises L); at the others the half-gap is added to
the added part.

**C and G/ω.** Constant with constant materials. With wideband Debye materials ε′ = ε∞ + Δε·A(f) and ε″ = Δε·B(f), and C
is a smooth function of ε′: C is expanded in A and A², G/ω = Σ ε″·∂C/∂ε′ in B and A·B, and the rest is interpolated.

**The added part.** Each solved point is left out in turn and predicted from the others of its band. The added part between
two solved points is a quarter of the larger of their errors, and never below a twelfth of the smaller of their estimates.
Both shares are chosen: leaving a point out doubles the gap, and an error that falls with the gap's square is then a quarter.

**The range.** f = 0 and from 10 kHz to the highest solved point. Below 10 kHz a rough line's R moves as √f while its estimate
falls as f², so no interpolation stays within a share of it.

**Infinite frequency.** C is its expansion at A = 0. L of smooth conductors tends to the lossless L, since the current
retreats to the surface. With roughness no limit of L is stated.

**A pair's matrices.** X11 = X22 = (X_e + X_o)/2 and X12 = X21 = (X_e − X_o)/2 for X = R, L, G, C, so to first order
|δX11|, |δX12| ≤ ½(e_o·|X_o| + e_e·|X_e|) with the modes' relative estimates e, reported relative to the entry. The mutual
entry is a difference of two values, so its relative estimate grows as the coupling falls.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.optimize import nnls

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import number, positive
from cuzo.geometry.loss import debye_ab

logger = logging.getLogger(__name__)

Curve = Callable[[np.ndarray], np.ndarray]  # frequencies -> one row per quantity

QUANTITIES = ("r", "l", "g", "c")
LOWEST_HZ = 1e4  # between f = 0 and here no value is given
EDGE_HZ = 1e8  # where a call with points on both sides changes the mesh
LOWEST_TOP_HZ = 5.623e8  # the lowest end of a list that passes the edge: the upper band needs points to be fitted
CORNERS_HZ = (10.0, 1e12)  # the range of the corner frequencies 1/(2πτ_k)
PER_DECADE = 16  # corner frequencies per decade
SMOOTHING = 1e-5  # the weight of the second differences of the r_k, beside relative errors of R and L
ROUGH_AXIS_HZ = 1e6  # the ratio's axis goes as √f below and as ln f above
GAP_SHARE = 1.0 / 4.0  # chosen: of a left-out point's error
FLOOR_SHARE = 1.0 / 12.0  # chosen: of the estimate
SAME = 1e-6  # relative: two frequencies that are the same point

NO_C_LIMIT = ("C at infinite frequency is stated only for a result that holds the {n} frequencies of "
              "cuzo.grid.solve_frequencies({top:g}{rough})")
NO_LIMIT = "L has no stated limit at infinite frequency on a line with roughness"
TOO_FEW = ("has no solved point at {f:g} Hz, which a frequency grid needs; solve the {n} frequencies of "
           "cuzo.grid.solve_frequencies({top:g}{rough}) and any others you want")
TOO_LOW = "lies between f = 0 and 10 kHz, where no value is interpolated; give 0 or a frequency from 10 kHz"
OUTSIDE = "lies outside the solved points ({lo:g} to {hi:g} Hz)"


def solve_frequencies(f_max_hz: float, rough: bool = False) -> list[float]:
    """The frequencies (Hz) to solve for a grid up to ``f_max_hz``, for `structure.solve.frequencies_hz`: f = 0, 1 kHz
    and 3.162 kHz, four per decade from 10 kHz, eight from 1 MHz to 100 MHz, two more next to 100 MHz, and the end; for a
    line with roughness (``rough``) eight per decade from 100 kHz to 10 GHz. The list ends at 100 MHz at least, and at 562.3 MHz at least when
    it passes 100 MHz."""
    top = max(positive(f_max_hz, "f_max_hz"), EDGE_HZ)
    if top > EDGE_HZ:
        top = max(top, LOWEST_TOP_HZ)
    f = [10.0 ** (k / 4) for k in range(16, 4 * math.ceil(math.log10(top)) + 1)]
    f += [10.0 ** (k / 8) for k in (range(41, 80, 2) if rough else range(49, 64, 2))]
    f = {float(f"{x:.4g}") for x in (0.0, 1e3, 3.162e3, *f, 1.01e8, 1.334e8)}
    return [x for x in sorted(f) if x < top * (1.0 - SAME)] + [top]


# ------------------------------------------------------------------------------------------------ the curves
def _rest(x: np.ndarray, y: np.ndarray) -> Curve:
    """A monotone cubic through (x, y), constant beyond the ends."""
    if len(x) < 2:
        return lambda q: np.full(len(q), y[0])
    p = PchipInterpolator(x, y)
    return lambda q: p(np.clip(q, x[0], x[-1]))


def _log_axis(f: np.ndarray) -> np.ndarray:
    return np.arcsinh(f / 1e6)


def _root_axis(f: np.ndarray) -> np.ndarray:
    return np.arcsinh(np.sqrt(f / ROUGH_AXIS_HZ))


def _impedance(f: np.ndarray, r: np.ndarray, l_pul: np.ndarray) -> Curve:
    """R and L by the expansion in decay modes (module docstring)."""
    corner = np.logspace(*np.log10(CORNERS_HZ), int(PER_DECADE * math.log10(CORNERS_HZ[1] / CORNERS_HZ[0])) + 1)
    n, tau = len(corner), 1.0 / (2.0 * np.pi * corner)
    scale = r.min() * np.sqrt(corner / f[f > 0.0].min()).clip(1e-3)  # R grows about as √f: weights of one size

    def terms(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = 2.0 * np.pi * q[:, None] * tau
        return x * x / (1.0 + x * x) * scale, tau / (1.0 + x * x) * scale

    a, b = terms(f)
    one, zero = np.ones((len(f), 1)), np.zeros((len(f), 1))
    second = np.zeros((n - 2, n + 2))
    for k, v in enumerate((1.0, -2.0, 1.0)):
        second[np.arange(n - 2), np.arange(n - 2) + 2 + k] = SMOOTHING * v
    l0 = l_pul.min()
    w, _ = nnls(np.vstack([np.hstack([one, zero, a]) / r[:, None], np.hstack([zero, one * l0, b]) / l_pul[:, None],
                           second]), np.concatenate([np.ones(2 * len(f)), np.zeros(n - 2)]), maxiter=100 * n)

    def fit(q: np.ndarray) -> np.ndarray:
        a, b = terms(q)
        return np.stack([w[0] + a @ w[2:], w[1] * l0 + b @ w[2:]])

    left = np.stack([r, l_pul]) / fit(f)
    rests = [_rest(_log_axis(f), y) for y in left]
    return lambda q: fit(q) * np.stack([p(_log_axis(q)) for p in rests])


def _ratio(f: np.ndarray, r: np.ndarray, l_pul: np.ndarray, r_s: np.ndarray, l_s: np.ndarray) -> Curve:
    """A rough line's R and L: the drawn section's curves times the interpolated ratio."""
    smooth = _impedance(f, r_s, l_s)
    spline = CubicSpline(_root_axis(f), np.stack([r / r_s, l_pul / l_s]), axis=1)
    return lambda q: smooth(q) * spline(_root_axis(q))


def _expansion(bands: list[tuple[float, float]], of_g: bool, constant: bool = True) -> Callable[..., Curve]:
    """The builder of C (in 1, A, A²) or G/ω (in 1, B, A·B) per relaxation band (f1, f2), the rest interpolated.
    ``constant``: whether the 1 is there (for G/ω, when a material with a constant loss tangent is)."""
    def basis(q: np.ndarray) -> np.ndarray:
        ab = np.array([[debye_ab(x, *b) for b in bands] for x in q]).reshape(len(q), len(bands), 2)
        a, b = ab[:, :, 0], ab[:, :, 1]
        return np.hstack([*([np.ones((len(q), 1))] if constant else []), *((b, a * b) if of_g else (a, a * a))])

    def build(f: np.ndarray, y: np.ndarray) -> Curve:
        if not y.any():  # no dielectric loss
            return lambda q: np.zeros((1, len(q)))
        x = basis(f)
        s = np.linalg.lstsq(x / y[:, None], np.ones(len(f)), rcond=1e-12)[0]
        rest = _rest(_log_axis(f), y / (x @ s))
        return lambda q: (s[0] * rest(np.array([_log_axis(f[-1])])) if np.isinf(q).all()
                          else basis(q) @ s * rest(_log_axis(q)))[None]
    return build


def _left_out(build: Callable[..., Curve], f: np.ndarray, y: list[np.ndarray]) -> np.ndarray:
    """Per quantity and solved point, the relative error of its value predicted without it; an end point takes its
    neighbour's."""
    n = min(len(y), 2)
    e = np.zeros((n, len(f)))
    for i in range(1, len(f) - 1):
        k = np.arange(len(f)) != i
        got = build(f[k], *(v[k] for v in y))(f[i:i + 1])
        e[:, i] = [abs(got[j, 0] / y[j][i] - 1.0) if y[j][i] else 0.0 for j in range(n)]
    e[:, 0], e[:, -1] = e[:, 1], e[:, -2]
    return e


def _neighbours(f: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    i = np.clip(np.searchsorted(f, q), 1, len(f) - 1)
    return i - 1, i


def _larger(f: np.ndarray, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    a, b = _neighbours(f, q)
    return np.maximum(v[a], v[b])


def _between(build: Callable[..., Curve], y: list[np.ndarray], f: np.ndarray, q: np.ndarray,
             est: list[np.ndarray | None], gap: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Values and added parts at ``q``."""
    value = build(f, *y)(q)
    added = GAP_SHARE * np.stack([_larger(f, q, e) for e in _left_out(build, f, y)])
    for j, e in enumerate(est):
        if e is not None:
            added[j] = np.maximum(added[j], FLOOR_SHARE * -_larger(f, q, -e))
        if gap is not None:
            added[j] += _larger(f, q, gap[j])
    return value, added


# ------------------------------------------------------------------------------------------------ the grid
GRID_KEYS = ("n_conductors", "loss_model", "lossless")  # of the result, for a grid
FILE_KEYS = (*GRID_KEYS, "family", "input_hash", "solver_version")  # and for a file's header
POINT_KEYS = ("f_hz", "modes", "r_matrix", "l_matrix", "g_matrix", "c_matrix", "converged")


def frequency_list(frequencies_hz: Iterable[float]) -> list[float]:
    """The caller's frequencies as a list; refused where they are none."""
    if isinstance(frequencies_hz, (str, bytes)) or not isinstance(frequencies_hz, Iterable):
        raise InvalidInputError("frequencies_hz", "must be a list of frequencies in Hz")
    return list(frequencies_hz)


def check_fields(result: dict, keys: tuple[str, ...]) -> None:
    """Refuses a result with one of ``keys`` missing, or a point with a field missing that a grid or a file is made of."""
    def refuse(path: str, key: str) -> None:
        raise InvalidInputError(path, f"is incomplete: '{key}' is missing; give the result as analyze() returned it")

    for key in keys:
        if key not in result:
            refuse("result", key)
    for i, p in enumerate(result["points"]):
        path = f"result.points[{i}]"
        for key in POINT_KEYS:
            if not isinstance(p, dict) or key not in p:
                refuse(path, key)
        if isinstance(p["modes"], dict):
            for name, m in p["modes"].items():
                for key in ("l", "g", "c", "est", *(("r", "trunc") if p["r_matrix"] is not None else ())):
                    if not isinstance(m, dict) or key not in m:
                        refuse(f"{path}.modes.{name}", key)
        elif p["r_matrix"] is not None and "rl_est" not in p:
            refuse(path, "rl_est")


def _checked(result: dict, frequencies_hz: Iterable[float]) -> tuple[list[dict], np.ndarray, np.ndarray, str | None]:
    """The result's points, their frequencies and the grid, checked; and, for a result without the listed points, the note
    that C has no limit."""
    if not isinstance(result, dict) or result.get("schema") != "result-v1":
        raise InvalidInputError("result.schema", "must be 'result-v1'")
    if not result.get("points"):
        raise InvalidInputError("result", "holds no frequency points; analyze() gives them with structure.solve.frequencies_hz")
    check_fields(result, GRID_KEYS)
    points = result["points"]
    q = np.array([number(x, f"frequencies_hz[{i}]") for i, x in enumerate(frequency_list(frequencies_hz))])
    if not len(q):
        raise InvalidInputError("frequencies_hz", "must hold at least one frequency")
    if (np.diff(q) <= 0.0).any():
        raise InvalidInputError("frequencies_hz", "must be strictly increasing")
    f = np.array([p["f_hz"] for p in points], dtype=float)
    for i, x in enumerate(q):
        if not f[0] <= x <= f[-1]:
            raise InvalidInputError(f"frequencies_hz[{i}]", OUTSIDE.format(lo=f[0], hi=f[-1]))
        if 0.0 < x < LOWEST_HZ and x not in f:
            raise InvalidInputError(f"frequencies_hz[{i}]", TOO_LOW)
    for i, p in enumerate(points):
        if p["l_matrix"] is None:
            raise InvalidInputError(f"result.points[{i}]", "was not computed: the time budget ended before it; raise "
                                                           "settings.budget.time_s")
    rough = any(m.get("smooth") for m in points[0]["modes"].values())
    needed = solve_frequencies(f[-1], rough) if f[-1] > 0.0 else [0.0, EDGE_HZ]
    missing = [x for x in needed if not np.isclose(f, x, rtol=SAME, atol=0.0).any()]
    if not missing:
        return points, f, q, None
    call = {"n": len(needed), "top": f[-1], "rough": ", rough=True" * rough}
    if not np.isin(q, f).all():
        raise InvalidInputError("result", TOO_FEW.format(f=missing[0], **call))
    return points, f, q, NO_C_LIMIT.format(**call)


def _column(modes: list[dict], key: str) -> np.ndarray:
    return np.array([m[key] for m in modes], dtype=float)


def _estimate(modes: list[dict], key: str) -> np.ndarray | None:
    e = [m["est"].get(key) for m in modes]
    return None if any(x is None for x in e) else np.array(e, dtype=float)


def frequency_grid(result: dict, frequencies_hz: Iterable[float]) -> dict:
    """R, L, G and C per mode at ``frequencies_hz`` (Hz, strictly increasing, within the solved points).

    ``result``: a `result-v1` that holds every frequency of `solve_frequencies` up to its highest point (more are
    welcome; with roughness its ``rough=True``); a grid of solved points alone needs none of them. Returned:
      - ``f_hz`` and ``solved`` (whether the point is a solved one), one entry per frequency;
      - ``modes.<mode>``: ``r``, ``l``, ``g``, ``c`` (SI per metre; ``r`` null without conductor loss), and per quantity
        ``est`` (a solved point's own relative estimate, else the larger of its two neighbours') and ``added`` (the
        relative part that the interpolation adds; 0 at a solved point);
      - ``matrices``: ``r``, ``l``, ``g``, ``c`` as one N × N matrix per frequency, in Maxwellian form, with ``est`` and
        ``added`` per entry (null where a mode's is null or the entry is 0);
      - ``band_edge``: the frequency where R and L change the mesh and each mode's relative jump there, or null;
      - ``infinity.<mode>``: ``l`` and ``c`` at infinite frequency as ``value``, ``est``, ``added``; ``l`` null with
        roughness, ``c`` with wideband Debye materials when listed frequencies are missing, the reason in ``notes``.
    Raises `InvalidInputError` for a result that does not hold the needed points, and for a frequency outside them."""
    points, f, q, few = _checked(result, frequencies_hz)
    new = ~np.isin(q, f)
    at = {x: i for i, x in enumerate(f)}
    bands = sorted({(d["f1_hz"], d["f2_hz"]) for d in result["loss_model"]["dielectric"].values()
                    if d["model"] == "wideband_debye"})
    constant = not bands or any(d["model"] == "constant" and d["df"] > 0.0
                                for d in result["loss_model"]["dielectric"].values())
    edge = result.get("conductor_bands")
    out = {"f_hz": q.tolist(), "solved": (~new).tolist(), "modes": {},
           "band_edge": None if edge is None else {"edge_hz": edge["edge_hz"], "jump": edge["jump"]},
           "infinity": {}, "notes": [few] if few and bands else []}
    omega = 2.0 * np.pi * q
    for name in points[0]["modes"]:
        modes = [p["modes"][name] for p in points]
        has_r = modes[0].get("r") is not None
        rough = bool(modes[0].get("smooth"))
        solved = {"r": _column(modes, "r") if has_r else None, "l": _column(modes, "l"), "c": _column(modes, "c"),
                  "g": np.divide(_column(modes, "g"), 2.0 * np.pi * f, out=np.zeros(len(f)), where=f > 0.0)}
        est = {k: _estimate(modes, k) for k in QUANTITIES}
        value = {k: np.zeros(len(q)) for k in QUANTITIES}
        added = {k: np.zeros(len(q)) for k in QUANTITIES}

        if has_r:
            some_walls = any(m["trunc"]["kind"] == "joint_term" for m in modes)
            own = np.array([some_walls and m["trunc"]["kind"] == "own_half_gap" for m in modes])
            to_free = 1.0 + np.where(own & (f == 0.0), [m["trunc"]["l"] for m in modes], 0.0)
            gap = [np.where(own & (f > 0.0), [m["trunc"][k] for m in modes], 0.0) for k in ("r", "l")]
            y = [solved["r"], solved["l"] * to_free]
            if rough:
                y_s = [_column([m["smooth"] for m in modes], "r"), _column([m["smooth"] for m in modes], "l") * to_free]
                build, y = _ratio, y + y_s
            else:
                build = _impedance
            sides = [(f > -1.0, q > -1.0)] if edge is None else [(f <= EDGE_HZ, q <= EDGE_HZ), (f > EDGE_HZ, q > EDGE_HZ)]
            for k, t in sides:
                t = t & new
                if t.any():
                    v, a = _between(build, [x[k] for x in y], f[k], q[t],
                                    [None if est[x] is None else est[x][k] for x in ("r", "l")], [g[k] for g in gap])
                    for j, x in enumerate(("r", "l")):
                        value[x][t], added[x][t] = v[j], a[j]
        else:  # the lossless L, the same at every point
            value["l"][new] = solved["l"][0]
        for x, k in (("c", f > -1.0), ("g", f > 0.0)):  # G/ω is not known at f = 0
            if new.any():
                v, a = _between(_expansion(bands, x == "g", constant or x == "c"), [solved[x][k]], f[k], q[new],
                                [None if est[x] is None else est[x][k]])
                value[x][new], added[x][new] = v[0], a[0]

        mode = {k: value[k] for k in QUANTITIES}
        mode["g"] = value["g"] * omega
        lo, hi = _neighbours(f, q)
        stated = {}
        for k in QUANTITIES:
            e = est[k]
            stated[k] = None if e is None else np.where(new, np.maximum(e[lo], e[hi]), 0.0)
            for i in np.flatnonzero(~new):  # a solved point: its own numbers, unchanged
                m = modes[at[q[i]]]
                if m.get(k) is not None:
                    mode[k][i] = m[k]
                if e is not None:
                    stated[k][i] = e[at[q[i]]]
        out["modes"][name] = {
            **{k: None if k == "r" and not has_r else mode[k].tolist() for k in QUANTITIES},
            "est": {k: None if stated[k] is None else stated[k].tolist() for k in QUANTITIES},
            "added": {k: None if k == "r" and not has_r else added[k].tolist() for k in QUANTITIES}}
        out["infinity"][name] = {"l": None if rough else _l_at_infinity(result, name),
                                 "c": None if few and bands else _c_at_infinity(bands, f, solved["c"], est["c"])}
        if rough and NO_LIMIT not in out["notes"]:
            out["notes"].append(NO_LIMIT)
    out["matrices"] = _matrices(out["modes"], [None if n else points[at[x]] for x, n in zip(q, new)])
    logger.debug("frequency_grid: %d points, %d solved", len(q), int((~new).sum()))
    return out


def maxwell(odd: np.ndarray, even: np.ndarray) -> np.ndarray:
    """A symmetric pair's 2 × 2 matrices from its mode values, the matrix axes last."""
    own, mutual = 0.5 * (np.asarray(even) + odd), 0.5 * (np.asarray(even) - odd)
    return np.stack([np.stack([own, mutual], -1), np.stack([mutual, own], -1)], -2)


def _matrices(modes: dict, solved: list[dict | None]) -> dict:
    """The matrices of R, L, G and C per frequency and the relative parts of their entries (module docstring); a solved
    point (``solved``, else None) keeps the result's own matrices."""
    if "single" in modes:
        m = modes["single"]

        def wrap(v: dict) -> dict:
            return {k: None if v[k] is None else [[[x]] for x in v[k]] for k in QUANTITIES}
        return {**wrap(m), "est": wrap(m["est"]), "added": wrap(m["added"])}
    out: dict = {"est": {}, "added": {}}
    o, e = modes["odd"], modes["even"]
    for k in QUANTITIES:
        if o[k] is None:
            out[k] = out["est"][k] = out["added"][k] = None
            continue
        x = maxwell(np.array(o[k]), np.array(e[k]))
        for part in ("est", "added"):
            if o[part][k] is None or e[part][k] is None:
                out[part][k] = None
                continue
            error = 0.5 * (np.array(o[part][k]) * np.abs(o[k]) + np.array(e[part][k]) * np.abs(e[k]))
            out[part][k] = [[[0.0 if d == 0.0 else None if v == 0.0 else float(d / abs(v)) for v in row] for row in m]
                            for d, m in zip(error, x)]
        out[k] = [m.tolist() if p is None else p[f"{k}_matrix"] for m, p in zip(x, solved)]
    return out


def _c_at_infinity(bands: list[tuple[float, float]], f: np.ndarray, c: np.ndarray, est: np.ndarray | None) -> dict:
    """C at infinite frequency; the added part is the change when the highest solved point is left out, with the floor."""
    if not bands:
        return {"value": float(c[-1]), "est": None if est is None else float(est[-1]), "added": 0.0}
    build, inf = _expansion(bands, False), np.array([math.inf])
    v = float(build(f, c)(inf)[0, 0])
    e = None if est is None else float(est[-1])
    added = abs(float(build(f[:-1], c[:-1])(inf)[0, 0]) / v - 1.0)
    return {"value": v, "est": e, "added": max(added, 0.0 if e is None else FLOOR_SHARE * e)}


def _l_at_infinity(result: dict, name: str) -> dict:
    """The lossless L of the mode; its estimate is εeff's, which holds C0's and C's."""
    o, q = result["lossless"]["outputs"], result["lossless"]["quality"]["est_error_by_output"]
    if name == "single":
        v, e = o["l_pul"], q.get("eps_eff")
    else:
        m = o["l_matrix"]
        v, e = m[0][0] + (m[0][1] if name == "even" else -m[0][1]), q.get(f"eps_eff_{name}")
    return {"value": float(v), "est": None if e is None else float(e), "added": 0.0}
