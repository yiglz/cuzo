"""Dirichlet problems of the electrostatic FEM.

Unknowns split into free (f) and fixed (d) DOFs; K_ff φ_f = −K_fd φ_d. One sparse LU
factorisation (SuperLU, through scipy) serves every right-hand side. ``unit_potentials`` puts each
signal net in turn at 1 V with every other net, ground included, at 0 V. ``unit_potentials_each``
does so for several matrices on one mesh (εr, then εr = 1): their sparsity pattern is the same, so
the column ordering of the first factorisation serves the others.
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


def _factor_solve(k_ff: sp.csc_matrix, rhs: np.ndarray, columns: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(x, the column ordering used) of K_ff x = rhs. ``columns``: the ordering of an earlier factorisation of a matrix
    with the same pattern; the columns are put in that order and SuperLU keeps it (NATURAL), which skips the ordering
    step. It is the ordering SuperLU would compute again (COLAMD reads the pattern alone), so x is the same, bit for bit."""
    if columns is None:
        lu = splu(k_ff)
        return lu.solve(rhs), np.argsort(lu.perm_c)
    y = splu(k_ff[:, columns], permc_spec="NATURAL").solve(rhs)
    x = np.empty_like(y)
    x[columns] = y
    return x, columns


def solve_dirichlet(k: sp.csc_matrix, fixed: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Solve K φ = 0 on the free DOFs with φ[fixed] = values (n_fixed, n_rhs); return φ (n, n_rhs)."""
    return _solve_each([k], fixed, values)[0]


def _same_pattern(a: sp.csc_matrix, b: sp.csc_matrix) -> bool:
    return a.nnz == b.nnz and np.array_equal(a.indptr, b.indptr) and np.array_equal(a.indices, b.indices)


def _solve_each(ks: list[sp.csc_matrix], fixed: np.ndarray, values: np.ndarray) -> list[np.ndarray]:
    """``solve_dirichlet`` for each matrix; one with the first's pattern takes the first's column ordering."""
    out, columns, first = [], None, None
    for k in ks:
        reuse = first is not None and _same_pattern(first, k)
        phi, used = _solve_one(k, fixed, values, columns if reuse else None)
        if first is None:
            first, columns = k, used
        out.append(phi)
    return out


def _solve_one(k: sp.csc_matrix, fixed: np.ndarray, values: np.ndarray,
               columns: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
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
        phi[free], columns = _factor_solve(k_ff, np.asarray(rhs), columns)
    except RuntimeError as exc:  # SuperLU reports a singular matrix this way
        raise SolverError(f"factorisation failed: {exc}") from exc
    except (MemoryError, SystemError) as exc:  # SuperLU out of memory surfaces as SystemError from gstrf
        raise SolverError(f"factorisation out of memory at {free.size} unknowns: {exc!r}") from exc
    if not np.all(np.isfinite(phi)):
        raise SolverError("solution is not finite")
    logger.debug("solve: %d unknowns, %d right-hand sides in %.3f s", free.size, values.shape[1], time.perf_counter() - t0)
    return phi, columns


def unit_potentials(k: sp.csc_matrix, dirichlet: dict[int, np.ndarray]) -> tuple[list[int], np.ndarray]:
    """Solve for each signal net at 1 V; return (signal nets, φ of shape (n, n_signal))."""
    signals, (phi,) = unit_potentials_each([k], dirichlet)
    return signals, phi


def unit_potentials_each(ks: list[sp.csc_matrix], dirichlet: dict[int, np.ndarray]) -> tuple[list[int], list[np.ndarray]]:
    """``unit_potentials`` of each matrix of one mesh; return (signal nets, one φ per matrix)."""
    if GROUND not in dirichlet or len(dirichlet[GROUND]) == 0:
        raise SolverError("no ground nodes")
    signals = sorted(net for net in dirichlet if net != GROUND)
    if not signals:
        raise SolverError("no signal net")
    nets = sorted(dirichlet)
    fixed = np.concatenate([dirichlet[net] for net in nets])
    owner = np.concatenate([np.full(len(dirichlet[net]), net) for net in nets])
    values = (owner[:, None] == np.array(signals)[None, :]).astype(float)
    return signals, _solve_each(ks, fixed, values)
