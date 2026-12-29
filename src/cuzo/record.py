"""A result's record: the inputs of a call with its result, saved so that anyone can solve it again and compare.

    r = cuzo.analyze(stackup, structure)
    cuzo.record.save(cuzo.record.make(r, stackup, structure), "line.json")
    cuzo.record.verify(cuzo.record.load("line.json"))["answer"]

`make` builds the record of a result of `analyze` or `synthesize`: the inputs as given, the result, the versions, the
thread setting and a SHA-256 of them all. `load` and `verify` refuse a record whose contents do not match that number.
`verify` solves the inputs again and answers:

- "identical": every number, warning and flag is equal. The same version on the same machine gives this.
- "within_estimates": every compared value lies within the sum of the two results' error estimates. Another machine can
  build another mesh, and its last digits then differ.
- "different": a value lies outside, or the geometry, the family, the settings or a convergence flag differs.
- "not_verifiable": the recorded result did not converge, so its estimates bound nothing. Nothing is solved."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
from collections.abc import Iterator, Sequence
from importlib import metadata
from os import PathLike
from pathlib import Path

from scipy.constants import c as C_LIGHT

from cuzo import schema
from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import check_keys, plain, require_dict
from cuzo.hashing import input_hash
from cuzo.inputs import completed
from cuzo.laminates import resolve as resolve_library
from cuzo.laminates import with_entries

SCHEMA, ANSWER = "record-v0", "verification-v0"
IDENTICAL, WITHIN, DIFFERENT, NOT_VERIFIABLE = "identical", "within_estimates", "different", "not_verifiable"
CALLS = ("analyze", "synthesize")
_FIELDS = {"schema", "call", "inputs", "result", "environment", "sha256"}
_INPUTS = {"stackup", "structure", "settings", "laminates"}
PACKAGES = ("numpy", "scipy", "gmsh")
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
ROUNDING = 1e-12  # relative: two equal values with no estimate of their own, up to double-precision rounding


def make(result: dict, stackup: dict, structure: dict, settings: dict | None = None, *, laminates: dict | None = None,
         frequencies_hz: Sequence[float] | None = None, target: dict | None = None, vary: str | None = None,
         range: Sequence[float] | None = None) -> dict:
    """The record of ``result``, which `analyze` or `synthesize` returned for the other arguments. Refused when they are not
    the inputs that the result's ``input_hash`` names. The record holds the inputs with ``schema`` and `structure.solve`
    filled in."""
    stackup, structure = completed(stackup, structure, frequencies_hz=frequencies_hz, target=target, vary=vary, range=range)
    result, stackup, structure, settings = (plain(copy.deepcopy(x)) for x in (result, stackup, structure, settings))
    schema.check(result)
    if result["schema"] not in (schema.RESULT, schema.LOSSY):
        raise InvalidInputError("result", "must be a result of analyze() or synthesize()")
    used = _used(stackup, laminates)
    given = with_entries(stackup, resolve_library(stackup, used)[1])
    if input_hash(given, structure, result["settings"]) != result["input_hash"]:
        raise InvalidInputError("result.input_hash", "is not the hash of these inputs: this result belongs to another call")
    out = {"schema": SCHEMA, "call": "analyze" if result.get("synthesis") is None else "synthesize",
           "inputs": {"stackup": stackup, "structure": structure, "settings": settings, "laminates": used}, "result": result,
           "environment": {"cuzo": result["solver_version"], "python": platform.python_version(),
                           "system": f"{platform.system()} {platform.machine()}",
                           **{k: metadata.version(k) for k in PACKAGES}, "threads": {k: os.environ.get(k) for k in THREADS}}}
    out = json.loads(json.dumps(out))  # what a file gives back: lists for tuples
    return {**out, "sha256": _digest(out)}


def _used(stackup: dict, laminates: dict | None) -> dict | None:
    """The laminate record with only the constructions and documents that the stackup names."""
    refs = resolve_library(stackup, laminates)[1]
    if not refs:
        return None
    products: dict = {}
    for ref in refs.values():
        source = laminates["products"][ref["product"]]
        products.setdefault(ref["product"], {**source, "constructions": {}})["constructions"][ref["construction"]] = ref["entry"]
    documents = {c["document"]: laminates["documents"][c["document"]] for p in products.values() for c in p["constructions"].values()}
    return copy.deepcopy({"version": laminates["version"], "documents": documents, "products": products})


def _digest(record: dict) -> str:
    body = {k: v for k, v in record.items() if k != "sha256"}
    try:
        text = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError("record", f"holds a value that is not a finite number or plain data: {exc}") from exc
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _check(record: dict) -> None:
    check_keys(require_dict(record, "record"), "record", _FIELDS, set())
    if record["schema"] != SCHEMA:
        raise InvalidInputError("record.schema", f"must be {SCHEMA!r}")
    if record["sha256"] != _digest(record):
        raise InvalidInputError("record.sha256", "does not match the record's contents: the record was altered")
    if record["call"] not in CALLS:
        raise InvalidInputError("record.call", f"must be one of {', '.join(CALLS)}")
    check_keys(require_dict(record["inputs"], "record.inputs"), "record.inputs", _INPUTS, set())
    schema.check(record["result"])


def save(record: dict, path: str | PathLike[str]) -> Path:
    """Write a record as JSON and return the path. An existing file is replaced."""
    _check(record)
    out = Path(path)
    out.write_text(json.dumps(record, indent=1, ensure_ascii=True) + "\n", encoding="ascii", newline="\n")
    return out


def load(path: str | PathLike[str]) -> dict:
    """Read a record. Raises InvalidInputError for a file that is not one, and for one whose contents were altered."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise InvalidInputError("record", f"cannot be read: {exc}") from exc
    _check(record)
    return record


def verify(record: dict) -> dict:
    """Solve a record's inputs again and compare. Returns ``{"schema": "verification-v0", "answer", "reasons",
    "not_compared", "recorded_version", "version"}``: ``reasons`` says in words what made the answer "different" or
    "not_verifiable"; ``not_compared`` names the values that carry no estimate, when the answer is "within_estimates" or
    "different"."""
    from cuzo import __version__, analyze, synthesize

    _check(record)
    old, inputs = record["result"], record["inputs"]

    def answer(what: str, reasons: list[str] = [], left: list[str] = []) -> dict:  # noqa: B006  (never changed)
        return {"schema": ANSWER, "answer": what, "reasons": list(reasons), "not_compared": list(left),
                "recorded_version": old["solver_version"], "version": __version__}
    if not old["quality"]["converged"] or (old.get("synthesis") or {}).get("converged") is False:
        return answer(NOT_VERIFIABLE, ["the recorded result did not converge, so it cannot be verified; solve it with a "
                                       "larger settings.budget.time_s and record that result"])
    args = (inputs["stackup"], inputs["structure"], inputs["settings"])
    run = analyze if record["call"] == "analyze" else synthesize
    new = json.loads(json.dumps(plain(run(*args, laminates=inputs["laminates"]))))
    if _same(old, new):
        return answer(IDENTICAL)
    reasons = []
    if record["call"] == "synthesize":
        new, reasons = _at_the_value(old, new, args)
    more, left = _compare(old, new)
    reasons += more
    return answer(DIFFERENT if reasons else WITHIN, reasons, left)


def _same(old: dict, new: dict) -> bool:
    """Equal in every field but the version's."""
    a, b = ({**x, "solver_version": None} for x in (old, new))
    if "lossless" in a and "lossless" in b:
        a["lossless"], b["lossless"] = ({**x["lossless"], "solver_version": None} for x in (a, b))
    return a == b


def _at_the_value(old: dict, new: dict, args: tuple) -> tuple[dict, list[str]]:
    """A synthesis finds its value to the search's tolerance on its own mesh, so two of them differ in the value and in all
    that follows from it. The recorded line itself is analysed instead: the recorded value put into the inputs."""
    from cuzo.synth.sweep import sweep

    found = old["synthesis"]
    if not new["synthesis"]["converged"]:
        return new, ["synthesis.converged: true in the record, false now"]
    stackup, structure, settings = args
    entry = sweep(stackup, {k: v for k, v in structure.items() if k != "solve"}, {found["varied"]: [found["value"]]},
                  settings)["entries"][0]
    if entry["status"] != "done":
        return new, [f"the recorded line cannot be analysed: {entry['error']['message']}"]
    return json.loads(json.dumps(plain(entry["result"]))), []


# ------------------------------------------------------------------------------------------------- the comparison
def _compare(old: dict, new: dict) -> tuple[list[str], list[str]]:
    """What differs beyond the estimates, in words, and the names of the values without one."""
    out = [f"{k}: {old.get(k)!r} in the record, {new.get(k)!r} now" for k in ("schema", "family", "coupled")
           if old.get(k) != new.get(k)]
    if old["settings"] != new["settings"] and old.get("synthesis") is None:
        out.append("settings: the defaults filled in differ")
    fixed = ({k: v for k, v in x["geometry_resolved"].items() if k != "w_gnd_final"} for x in (old, new))
    if not _close(*fixed):
        out.append("geometry_resolved: the resolved cross-section differs")
    if not new["quality"]["converged"]:
        out.append("quality.converged: true in the record, false now")
    if out:
        return out, []
    before, now, left = dict(_values(old)), dict(_values(new)), []
    if before.keys() != now.keys():
        return [f"{k}: not in both results" for k in sorted(before.keys() ^ now.keys())], []
    for k, (a, ea) in before.items():
        b, eb = now[k]
        if a == b:
            continue
        if ea is None or eb is None:
            left.append(k)
        elif not abs(complex(*a) - complex(*b) if isinstance(a, list) else a - b) <= ea + eb:
            out.append(f"{k}: {_shown(a)} in the record, {_shown(b)} now, beyond the two estimates' sum {ea + eb:.3g}")
    return out, left


def _shown(x: float | list) -> str:
    return " + j".join(f"{v:.9g}" for v in x) if isinstance(x, list) else f"{x:.9g}"


def _close(a: object, b: object) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_close, a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=ROUNDING)
    return a == b


Value = tuple[str, tuple[float | list, float | None]]


def _rel(x: float | list | None, e: float | None) -> tuple | None:
    """A value with its relative estimate made absolute; None where the result has no value."""
    if x is None:
        return None
    return x, None if e is None else abs(complex(*x) if isinstance(x, list) else x) * e


def _named(path: str, pairs: dict[str, tuple | None]) -> Iterator[Value]:
    for k, v in pairs.items():
        if v is not None:
            yield f"{path}.{k}", v


def _matrix(path: str, m: list | None, est: list | None, relative: bool = True) -> Iterator[Value]:
    for i, row in enumerate(m or ()):
        for j, x in enumerate(row):
            e = None if est is None else est[i][j]
            yield f"{path}[{i}][{j}]", _rel(x, 0.0 if e is None and est is not None and x == 0 else e) if relative else (x, e)


def _of_modes(odd: tuple[float, float | None], even: tuple[float, float | None]) -> list:
    """The estimates of a pair's 2 × 2 matrix from its modes: X11 = (Xe + Xo)/2 and X12 = (Xe − Xo)/2, each within half the
    sum of the modes' absolute estimates."""
    if odd[1] is None or even[1] is None:
        return [[None] * 2] * 2
    return [[0.5 * (abs(odd[0]) * odd[1] + abs(even[0]) * even[1])] * 2] * 2


def _values(r: dict) -> Iterator[Value]:
    """Every value of a result with its absolute estimate, None where none is stated."""
    if r["schema"] == schema.RESULT:
        yield from _lossless(r)
        return
    yield from ((f"lossless.{k}", v) for k, v in _lossless(r["lossless"]))
    for i, p in enumerate(r["points"]):
        yield from _point(f"points[{i}]", p)


def _lossless(r: dict) -> Iterator[Value]:
    """Z0 = 1/(c·√(C·C0)) and eps_eff = C/C0, so that C = √eps_eff/(c·Z0), L = Z0·√eps_eff/c, C0 = 1/(c·Z0·√eps_eff) and the
    delay √eps_eff/c: relative estimates e_Z + e_eps/2, the same, the same, and e_eps/2."""
    o, est = r["outputs"], r["quality"]["est_error_by_output"]
    yield from _named("outputs", {k: _rel(o.get(k), e) for k, e in est.items()})
    if o["z0"] is not None:
        half = 0.5 * est["eps_eff"]
        yield from _named("outputs", {**{k: _rel(o[k], est["z0"] + half) for k in ("c_pul", "c0_pul", "l_pul")},
                                      **{k: _rel(o[k], half) for k in ("delay_s_per_m", "delay_ps_per_mm")}})
    elif o["z_odd"] is not None:
        for key, value in (("c_matrix", lambda z, e: math.sqrt(e) / z), ("l_matrix", lambda z, e: math.sqrt(e) * z)):
            modes = [(value(o[f"z_{m}"], o[f"eps_eff_{m}"]) / C_LIGHT, est[f"z_{m}"] + 0.5 * est[f"eps_eff_{m}"])
                     for m in ("odd", "even")]
            yield from _matrix(f"outputs.{key}", o[key], _of_modes(*modes), relative=False)
    else:
        q = r["quality"]
        for key in ("c_matrix", "l_matrix", "zc_matrix"):
            yield from _matrix(f"outputs.{key}", o[key], q["est_error_matrices"][key])
        for k in ("s_per_m", "ps_per_mm"):
            yield f"outputs.skew_{k}", (o[f"skew_{k}"], q["est_error_skew"][k])
        for i, m in enumerate(o["modes"]):
            e = est[f"eps_eff_{i + 1}"]
            yield from _named(f"outputs.modes[{i}]", {"eps_eff": _rel(m["eps_eff"], e), "delay_s_per_m": _rel(m["delay_s_per_m"], 0.5 * e)})
            for key, rel in (("voltages", False), ("z_line", True)):
                given = q["est_error_matrices"][key][i]
                for j, x in enumerate(m[key] or ()):
                    if x is not None:
                        a = None if given is None else given[j]
                        yield f"outputs.modes[{i}].{key}[{j}]", _rel(x, a) if rel else (x, a)
    if "tolerance" in r:
        t = r["tolerance"]
        yield "tolerance.nominal", _rel(t["nominal"], t["est_error"])
        for k in ("min", "max"):
            yield f"tolerance.band.{k}", _rel(t["band"][k], t["est_error"])
        for name in ("sensitivities", "contributions"):
            for k, v in t[name].items():
                for j, x in enumerate(v if isinstance(v, list) else [v]):
                    yield f"tolerance.{name}.{k}[{j}]", (x, None)


def _point(at: str, p: dict) -> Iterator[Value]:
    if isinstance(p["modes"], list):
        yield from _general_point(at, p, p)
        if p.get("smooth") is not None:
            yield from _general_point(f"{at}.smooth", p["smooth"], p["smooth"])
        return
    modes = p["modes"]
    for name, m in modes.items():
        yield from _mode(f"{at}.modes.{name}", m)
        if m.get("smooth") is not None:
            yield from _mode(f"{at}.modes.{name}.smooth", m["smooth"])
    est = {k: {n: (m.get(k), m["est"].get(k)) for n, m in modes.items()} for k in ("r", "l", "g", "c")}
    for k, by in est.items():
        m = p[f"{k}_matrix"]
        if m is not None:
            if "single" in by:
                yield from _matrix(f"{at}.{k}_matrix", m, [[by["single"][1]]])
            else:
                yield from _matrix(f"{at}.{k}_matrix", m, _of_modes(by["odd"], by["even"]), relative=False)
    for key, name in (("z_diff", "odd"), ("z_comm", "even")):
        if p[key] is not None:
            yield f"{at}.{key}", _rel(p[key], modes[name]["est"]["z"])


def _mode(at: str, m: dict) -> Iterator[Value]:
    """A mode's values: beta = ω·√eps_eff/c has half eps_eff's relative estimate; the parts of the loss budget have none."""
    e = m["est"]
    half = None if e.get("eps_eff") is None else 0.5 * e["eps_eff"]
    yield from _named(at, {**{k: _rel(m.get(k), e.get(k)) for k in ("r", "l", "g", "c", "z", "eps_eff")},
                           "alpha_np_per_m": _rel(m["alpha_np_per_m"], e.get("alpha")), "beta_rad_per_m": _rel(m["beta_rad_per_m"], half)})
    yield from _budget(at, m, e.get("alpha"))


def _budget(at: str, m: dict, e: float | None) -> Iterator[Value]:
    if m.get("loss_budget") is not None:
        yield from _named(f"{at}.loss_budget", {k: _rel(x, e if k.startswith("total") else None) for k, x in m["loss_budget"].items()})


def _general_point(at: str, p: dict, est: dict) -> Iterator[Value]:
    of_rl = est.get("rl_est") or {}
    for k in ("r", "l", "g", "c", "zc"):
        given = of_rl.get(k) if k in ("r", "l") and of_rl else est["est"].get(f"{k}_matrix")
        yield from _matrix(f"{at}.{k}_matrix", p.get(f"{k}_matrix"), given)
    yield from _named(at, {k: _rel(p.get(k), est["est"].get(k)) for k in ("z_diff", "z_comm")})
    for i, m in enumerate(p["modes"]):
        e = m["est"]
        half = None if e.get("eps_eff") is None else 0.5 * e["eps_eff"]
        yield from _named(f"{at}.modes[{i}]", {"alpha_np_per_m": _rel(m["alpha_np_per_m"], e["alpha"]), "eps_eff": _rel(m["eps_eff"], e["eps_eff"]),
                                               "beta_rad_per_m": _rel(m["beta_rad_per_m"], half)})
        yield from _budget(f"{at}.modes[{i}]", m, e["alpha"])
