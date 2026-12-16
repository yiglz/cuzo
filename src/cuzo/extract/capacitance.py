"""Maxwell capacitance matrix from unit-potential solutions, energy form.

C_ij = a(φ_i, φ_j) = ∫ ε0 εr ∇φ_i·∇φ_j dA = φ_iᵀ K φ_j, where K is assembled with
κ = ε0 εr and φ_i is the solution with net i at 1 V and all other nets at 0 V.
Sources: P. P. Silvester, R. L. Ferrari, *Finite Elements for Electrical Engineers*, 3rd ed.,
Cambridge Univ. Press, 1996; C. R. Paul, *Analysis of Multiconductor Transmission Lines*, 2nd ed.,
Wiley–IEEE Press, 2008 [Paul].
In 2D the integral is unchanged by a uniform scaling of all lengths, so a K built on the
dimensionless mesh (all lengths divided by a reference length) gives C directly in F/m.

A Maxwell matrix is symmetric and positive definite, with positive diagonal and
non-positive off-diagonal entries ([Paul]); a result that is not raises SolverError.
"""

import numpy as np
import scipy.sparse as sp

from cuzo.errors import SolverError

SYMMETRY_TOL = 1e-9  # |Cij − Cji| / |Cii|, the largest relative asymmetry accepted


def check_maxwell(c: np.ndarray) -> None:
    """Raise SolverError unless ``c`` is a valid Maxwell capacitance matrix."""
    if not np.all(np.isfinite(c)) or np.any(np.diag(c) <= 0):
        raise SolverError("capacitance matrix has a non-positive or non-finite diagonal")
    diag = np.abs(np.diag(c))
    asym = np.abs(c - c.T) / np.minimum.outer(diag, diag)
    if asym.max() >= SYMMETRY_TOL:
        raise SolverError(f"capacitance matrix is not symmetric (relative asymmetry {asym.max():.1e})")
    off = c[~np.eye(len(c), dtype=bool)]
    if np.any(off > SYMMETRY_TOL * diag.max()):
        raise SolverError("capacitance matrix has a positive off-diagonal entry")
    try:
        np.linalg.cholesky(0.5 * (c + c.T))
    except np.linalg.LinAlgError as exc:
        raise SolverError("capacitance matrix is not positive definite") from exc


def maxwell_matrix(k: sp.spmatrix, phi: np.ndarray) -> np.ndarray:
    """Return C = Φᵀ K Φ (n_signal × n_signal, F/m when K carries ε0 εr), checked."""
    c = phi.T @ (k @ phi)
    check_maxwell(c)
    return c
