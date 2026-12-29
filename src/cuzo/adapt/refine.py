"""Marking and refinement.

Marking: Dörfler (bulk) marking (W. Dörfler, "A convergent adaptive algorithm for Poisson's equation", SIAM J. Numer.
Anal. 33(3) (1996) 1106–1124), the smallest set of elements (as in J. M. Cascón, C. Kreuzer, R. H. Nochetto,
K. G. Siebert, "Quasi-optimal convergence rate for an adaptive finite element method", SIAM J. Numer. Anal. 46(5)
(2008) 2524–2550; Augsburg Univ. preprint 009/2007 eq. (2.8), Assumption 6.6(b)) whose squared indicators carry at
least a fraction θ of the total: Σ_marked η² ≥ θ Σ η². Dörfler writes θ_D² for our θ, so θ = 0.6 is
θ_D = √0.6 ≈ 0.775.

Refinement: newest-vertex bisection of the marked elements (mesh/bisect.py), once or, with ``bisections`` > 1, their
descendants again. `strategy` is a checked one-value argument.
"""

from dataclasses import replace

import numpy as np

from cuzo.mesh.base import Mesh, MeshSettings, Problem2D
from cuzo.mesh.bisect import bisect


def dorfler_mark(eta2: np.ndarray, theta: float) -> np.ndarray:
    """Boolean mask of the smallest set with Σ η² ≥ θ · total (largest indicators first)."""
    if not 0 < theta <= 1:
        raise ValueError("theta must be in (0, 1]")
    order = np.argsort(eta2)[::-1]
    cum = np.cumsum(eta2[order])
    count = int(np.searchsorted(cum, theta * cum[-1]) + 1)
    marked = np.zeros(len(eta2), dtype=bool)
    marked[order[: min(count, len(eta2))]] = True
    return marked


def refine(strategy: str, mesh: Mesh, marked: np.ndarray, problem: Problem2D, settings: MeshSettings,
           bisections: int = 1) -> Mesh:
    if strategy != "bisect":
        raise ValueError(f"unknown refinement strategy '{strategy}'")
    if bisections < 1:
        raise ValueError("bisections must be at least 1")
    for _ in range(bisections - 1):  # bisect with the element numbers in place of the regions: each child knows its parent
        numbered = bisect(replace(mesh, region=np.arange(len(mesh.triangles))), marked)
        mesh, marked = replace(numbered, region=mesh.region[numbered.region]), marked[numbered.region]
    return bisect(mesh, marked)
