"""Process-wide gmsh guard.

gmsh keeps global state, so at most one gmsh session (initialize ... finalize) runs
per process. A second caller waits for the first to finish, or raises
``SolverBusyError`` once its timeout runs out. Sessions never interleave.

The lock and its owner are the only global mutable state allowed in cuzo.
"""

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from types import ModuleType

from cuzo.errors import MeshError, SolverBusyError
from cuzo.mesh import native_env

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_owner: int | None = None  # thread ident of the current session, None when free


def prepare() -> None:
    """Load the native libraries a solve needs, before the caller starts its time budget's clock.

    The first import of gmsh loads its shared library from disk, and the first import of the compiled mesh-size
    callback (`cuzo.mesh.slot_numba`) compiles it or reads its on-disk cache. In a fresh installation these take
    longer than a whole small analysis level, so a call that met them inside its budget would stop earlier than the
    same call made later. Python's module cache keeps both modules, so every later call returns here at once.
    A failure is left to the call that needs the module (the gmsh session raises `MeshError` for gmsh).
    """
    t0 = time.perf_counter()
    try:
        import gmsh  # noqa: F401  (the shared library; the session imports it again from the module cache)
    except (ImportError, OSError):  # OSError: a shared library is missing; the session reports it
        pass
    try:
        from cuzo.mesh import slot_numba  # noqa: F401  (compiled at its first import, cached on disk)
    except Exception as exc:  # the mesher reports it when a mesh needs the callback
        logger.debug("mesh-size callback not loaded: %s", exc)
    logger.debug("native libraries loaded in %.3f s", time.perf_counter() - t0)


@contextmanager
def gmsh_session(timeout_s: float | None = None) -> Iterator[ModuleType]:
    """Run one gmsh session under the process-wide lock and yield the gmsh module.

    Args:
        timeout_s: how long to wait for another session to finish. ``None`` waits
            without limit (calls run one after the other).

    Raises:
        SolverBusyError: the lock was not free within ``timeout_s``, or the calling
            thread already holds a session (a nested session would deadlock).
        MeshError: gmsh failed to import (e.g. a missing shared library) or to initialize.
    """
    global _owner
    if timeout_s is not None and timeout_s < 0:
        raise ValueError("timeout_s must be >= 0 or None")
    me = threading.get_ident()
    if _owner == me:
        raise SolverBusyError("nested gmsh session in the same thread")

    t0 = time.perf_counter()
    acquired = _LOCK.acquire(timeout=-1 if timeout_s is None else timeout_s)
    if not acquired:
        raise SolverBusyError(
            f"another solve is running in this process; waited {timeout_s:g} s "
            "(run parallel solves in separate processes)"
        )
    _owner = me
    try:
        logger.debug("gmsh guard acquired after %.3f s", time.perf_counter() - t0)
        try:
            import gmsh  # imported lazily: only this package touches gmsh
        except (ImportError, OSError) as exc:  # OSError: a shared library is missing
            raise MeshError("import", str(exc)) from exc
        env_before = native_env.snapshot()
        try:
            # interruptible=False: gmsh would otherwise install a SIGINT handler,
            # which Python allows only in the main thread.
            gmsh.initialize(interruptible=False)
        except Exception as exc:
            native_env.restore(env_before)
            raise MeshError("initialize", str(exc)) from exc
        # gmsh.initialize changes the native PATH / PYTHONPATH of the process (on
        # Windows it also cuts PATH short): undo it at once, so the caller's child processes
        # see the environment they had before.
        native_env.restore(env_before)
        try:
            yield gmsh
        finally:
            gmsh.finalize()
            native_env.restore(env_before)
    finally:
        _owner = None
        _LOCK.release()
        logger.debug("gmsh guard released")
