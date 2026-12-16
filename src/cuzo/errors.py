"""Error types of cuzo.

A budget that runs out is not an error: the result carries ``converged = false``.
"""


class CuzoError(Exception):
    """Base class of every error raised by cuzo."""


class InvalidInputError(CuzoError):
    """A schema or value is invalid. Carries the field path and the reason."""

    def __init__(self, path: str, reason: str) -> None:
        self.path = path
        self.reason = reason
        super().__init__(f"{path}: {reason}" if path else reason)


class NodeLimitError(InvalidInputError):
    """A mesh whose projected node count exceeds the node limit is not generated. Raised on
    ``settings.budget.max_nodes`` for an initial mesh above the limit, before any result exists; the open-box search
    turns it into the last result with ``converged = false`` for a grown box."""

    def __init__(self, reason: str, projected: int) -> None:
        self.projected = projected
        super().__init__("settings.budget.max_nodes", reason)


class UnsupportedStructureError(CuzoError):
    """The structure is valid but not supported (e.g. coplanar with planes on both sides)."""


class TargetUnreachableError(CuzoError):
    """A synthesis target lies outside the reachable range."""

    def __init__(self, message: str, reachable: tuple[float, float] | None = None) -> None:
        self.reachable = reachable
        if reachable is not None:
            message = f"{message} (reachable range: {reachable[0]:g} to {reachable[1]:g})"
        super().__init__(message)


class MeshError(CuzoError):
    """Mesh generation failed. Carries the stage and the gmsh message."""

    def __init__(self, stage: str, message: str) -> None:
        self.stage = stage
        self.gmsh_message = message
        super().__init__(f"mesh stage '{stage}': {message}")


class NativeMeshError(MeshError):
    """A native fault inside gmsh (its message holds "access violation").
    A `MeshError` subclass, so every existing handler still catches it. After it, process memory may be corrupted:
    restart the process; until then later results in that process are not protected."""


def mesh_error(stage: str, message: str) -> MeshError:
    """`NativeMeshError` when ``message`` holds "access violation" (case-insensitive), else `MeshError`."""
    return (NativeMeshError if "access violation" in message.lower() else MeshError)(stage, message)


class SolverError(CuzoError):
    """The linear solve failed (singular matrix, NaN)."""


class SolverBusyError(CuzoError):
    """Another solve holds the process-wide gmsh guard (gmsh has global state: one solve at a time per process)."""
