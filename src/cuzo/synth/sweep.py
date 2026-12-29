"""`sweep`: `analyze()` at every value of one input, or at every pair of values of two.

Each point is one separate `analyze()` call on the caller's input with the point's values written into it, so its result is
that call's, bit for bit. The points run one after another and share nothing. The names and what they move are those of
`synthesize()`'s `vary` (`variables`); a value is written as given, and everything else of the input stays.
"""

import itertools
import logging
import time
from collections.abc import Sequence

from cuzo.api import analyze
from cuzo.errors import InvalidInputError, NativeMeshError
from cuzo.geometry._fields import check_keys, number, plain, positive, require_dict
from cuzo.geometry.families import resolve
from cuzo.geometry.stackup import validate_stackup
from cuzo.geometry.structure import validate_structure
from cuzo.inputs import completed
from cuzo.laminates import resolve as resolve_library
from cuzo.mesh import prepare
from cuzo.presets import resolve_settings
from cuzo.synth.variables import VARIABLES, Moved, inputs_at, moved

logger = logging.getLogger(__name__)

SCHEMA = "sweep-v0"
NAMES = ("w", "s", *VARIABLES)


def sweep(stackup: dict, structure: dict, vary: dict, settings: dict | None = None, *, laminates: dict | None = None,
          time_s: float | None = None, frequencies_hz: Sequence[float] | None = None) -> dict:
    """Analyse the line at every value of one input, or at every pair of values of two.

    ``vary``: one or two of w, s, g, h, h_top, t (µm) and er, each with its list of values, as ``{"h": [80, 100, 120]}``.
    With two, the first one named moves slowest. The value the input holds for a varied quantity is not used.
    ``time_s``: a time budget for the whole sweep (s), read before each point; a point that has started runs to its end
    under its own ``settings.budget``. The other arguments are `analyze()`'s, ``frequencies_hz`` included, for every point.

    Returns ``{"schema", "vary", "entries", "warnings"}`` with one entry per point, in order: ``values``; ``status``, "done",
    "failed" or "not_run"; ``result``, what `analyze()` returns for that input, else None; ``error``, the ``type`` and
    ``message`` of what it raised, else None. A failing point does not end the sweep. The points the time budget leaves
    out are "not_run", and so are those after a native fault of the mesh generator, which can damage later results of the
    process; a warning then says so.

    Raises InvalidInputError for ``vary``, ``time_s`` or ``settings``, and where a name has no meaning on this line."""
    prepare()
    start = time.perf_counter()
    stackup, structure = completed(stackup, structure, frequencies_hz=frequencies_hz)
    vary, settings = plain(vary), plain(settings)
    check_keys(require_dict(vary, "vary"), "vary", set(), set(NAMES))
    if not 1 <= len(vary) <= 2:
        raise InvalidInputError("vary", f"name one or two of {', '.join(NAMES)}")
    for name, values in vary.items():
        if not isinstance(values, (list, tuple)) or not values:
            raise InvalidInputError(f"vary.{name}", "must be a non-empty list of numbers")
        for i, v in enumerate(values):
            number(v, f"vary.{name}[{i}]")
    if time_s is not None:
        positive(time_s, "time_s")
    resolve_settings(settings)
    moves = _moves(stackup, structure, vary, laminates)
    points = [dict(zip(vary, values)) for values in itertools.product(*vary.values())]
    entries, warnings, stop = [], [], None
    for i, values in enumerate(points):
        if stop is None and time_s is not None and time.perf_counter() - start >= time_s:
            stop = f"the time budget of the sweep ({time_s:g} s) ended"
        if stop is not None:
            entries.append({"values": values, "status": "not_run", "result": None, "error": None})
            continue
        st, su = stackup, structure
        for name, x in values.items():
            st, su = inputs_at(st, su, moves[name], x)
        result = error = None
        try:
            result = analyze(st, su, settings, laminates=laminates)
        except Exception as exc:  # every failure is the point's own: the other points keep their results
            error = {"type": type(exc).__name__, "message": str(exc)}
            logger.warning("sweep: the point %s failed: %s: %s", values, error["type"], exc)
            if isinstance(exc, NativeMeshError):
                stop = "a native fault of the mesh generator can damage later results of this process; restart it"
        entries.append({"values": values, "status": "failed" if result is None else "done", "result": result, "error": error})
    left = sum(e["status"] == "not_run" for e in entries)
    if left:
        warnings.append(f"{left} of {len(points)} points were not run: {stop}")
        logger.warning("sweep: %s", warnings[-1])
    logger.debug("sweep: %d points over %s, %.3f s", len(points), ", ".join(vary), time.perf_counter() - start)
    return {"schema": SCHEMA, "vary": {k: list(v) for k, v in vary.items()}, "entries": entries, "warnings": warnings}


def _moves(stackup: dict, structure: dict, vary: dict, laminates: dict | None) -> dict[str, Moved]:
    """What each name moves in the caller's input. h, h_top, t and er name layers, found on the resolved cross-section; a
    varied w, s or g then takes the first of its values that resolves."""
    out = {name: Moved(name) for name in vary}
    layered = [name for name in vary if name in VARIABLES and name != "g"]
    if not layered:
        return out
    layers = validate_stackup(resolve_library(stackup, laminates)[0])
    other = next((name for name in vary if name not in layered), None)
    tries = [{}] if other is None else [{other: x} for x in vary[other]]
    for k, given in enumerate(tries):
        try:
            st = validate_structure({**require_dict(structure, "structure"), **given})
            r = resolve(layers, st)
            break
        except InvalidInputError:
            if k == len(tries) - 1:
                raise
    signal = next(x for x in layers if x.id == st.signal_layer)
    return {**out, **{name: moved(r, signal, name, f"vary.{name}") for name in layered}}
