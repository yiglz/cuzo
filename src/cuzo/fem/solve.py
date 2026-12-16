"""Dirichlet problems of the electrostatic FEM.

Unknowns split into free (f) and fixed (d) DOFs; K_ff φ_f = −K_fd φ_d. One sparse LU
factorisation (SuperLU, through scipy) serves every right-hand side. ``unit_potentials`` puts each
signal net in turn at 1 V with every other net, ground included, at 0 V.
"""

import logging
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from cuzo.errors import SolverError
from cuzo.mesh.base import GROUND

logger = logging.getLogger(__name__)


def solve_dirichlet(k: sp.csc_matrix, fixed: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Solve K φ = 0 on the free DOFs with φ[fixed] = values (n_fixed, n_rhs); return φ (n, n_rhs)."""
    n = k.shape[0]
    free_mask = np.ones(n, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    if free.size == 0:
        raise SolverError("no free nodes")
    # A connected part with no fixed DOF has no unique potential; SuperLU does not always
    # report the resulting singular matrix, so check the matrix graph instead.
    n_parts, part = connected_components(k, directed=False)
    if n_parts > 1 and np.setdiff1d(np.arange(n_parts), part[fixed]).size:
        raise SolverError("a part of the domain touches no conductor (floating potential)")

    phi = np.zeros((n, values.shape[1]))
    phi[fixed] = values
    t0 = time.perf_counter()
    k_ff = k[free][:, free].tocsc()
    rhs = -(k[free][:, fixed] @ values)
    try:
        lu = splu(k_ff)
        phi[free] = lu.solve(np.asarray(rhs))
    except RuntimeError as exc:  # SuperLU reports a singular matrix this way
        raise SolverError(f"factorisation failed: {exc}") from exc
    except (MemoryError, SystemError) as exc:  # SuperLU out of memory surfaces as SystemError from gstrf
        raise SolverError(f"factorisation out of memory at {free.size} unknowns: {exc!r}") from exc
    if not np.all(np.isfinite(phi)):
        raise SolverError("solution is not finite")
    logger.debug("solve: %d unknowns, %d right-hand sides in %.3f s", free.size, values.shape[1], time.perf_counter() - t0)
    return phi


def unit_potentials(k: sp.csc_matrix, dirichlet: dict[int, np.ndarray]) -> tuple[list[int], np.ndarray]:
    """Solve for each signal net at 1 V; return (signal nets, φ of shape (n, n_signal))."""
    if GROUND not in dirichlet or len(dirichlet[GROUND]) == 0:
        raise SolverError("no ground nodes")
    signals = sorted(net for net in dirichlet if net != GROUND)
    if not signals:
        raise SolverError("no signal net")
    nets = sorted(dirichlet)
    fixed = np.concatenate([dirichlet[net] for net in nets])
    owner = np.concatenate([np.full(len(dirichlet[net]), net) for net in nets])
    values = (owner[:, None] == np.array(signals)[None, :]).astype(float)
    return signals, solve_dirichlet(k, fixed, values)
