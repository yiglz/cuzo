"""The inputs of a public call, completed: what the short form of a call leaves out is filled in, so that the short and the
long form are the same call, with the same input hash."""

from typing import Any

from cuzo.errors import InvalidInputError
from cuzo.geometry import stackup as _stackup
from cuzo.geometry import structure as _structure
from cuzo.geometry._fields import plain, require_dict

FREQUENCIES = "frequencies_hz"  # the name of an analysis; every other one belongs to a synthesis


def completed(stackup: Any, structure: Any, **names: Any) -> tuple[Any, Any]:
    """(stackup, structure) as plain Python data, the caller's objects unchanged. A missing ``schema`` is the current version.
    ``names`` are the keys of `structure.solve` that the caller gave to the call instead (None: not given): `frequencies_hz`
    of an analysis, or `target`, `vary` and `range` of a synthesis. Raises InvalidInputError for a key given in both places
    and for a name that does not belong to the mode of `structure.solve`."""
    stackup, structure = plain(stackup), plain(structure)
    if isinstance(stackup, dict) and "schema" not in stackup:
        stackup = {"schema": _stackup.SCHEMA, **stackup}
    if isinstance(structure, dict) and "schema" not in structure:
        structure = {"schema": _structure.SCHEMA, **structure}
    given = {k: plain(v) for k, v in names.items() if v is not None}
    if not given:
        return stackup, structure
    if FREQUENCIES in given and len(given) > 1:
        raise InvalidInputError(FREQUENCIES, "belongs to an analysis; a synthesis has no frequencies")
    mode = "analyze" if FREQUENCIES in given else "synthesize"
    solve = require_dict(require_dict(structure, "structure").get("solve", {}), "structure.solve")
    if solve.get("mode", mode) != mode:
        raise InvalidInputError("structure.solve.mode", f"must be '{mode}' with {', '.join(given)} given to the call")
    twice = next((k for k in given if k in solve), None)
    if twice is not None:
        raise InvalidInputError(f"structure.solve.{twice}", "is given twice, here and to the call; give it once")
    return stackup, {**structure, "solve": {"mode": mode, **solve, **given}}
