"""Side-wall truncation estimate for closed structures.

The artificial side walls are bracketed on the final mesh: the adaptive solution uses
flux-free (Neumann) walls; one more solve holds the same walls at ground (Dirichlet).
Dirichlet walls add capacitance and Neumann walls remove it, so the true value lies
between the two. The reported capacitance is their midpoint and the truncation part of
the error estimate is half their difference.
"""

from dataclasses import dataclass, replace

import numpy as np
import scipy.sparse as sp
from scipy.constants import epsilon_0

from cuzo.errors import MeshError
from cuzo.extract.capacitance import maxwell_matrix
from cuzo.fem.solve import unit_potentials_each
from cuzo.fem.space import function_space, stiffness_matrix
from cuzo.mesh.base import GROUND, Mesh, Problem2D

def grounded_walls(mesh: Mesh, sides: tuple[str, ...] = ("left", "right")) -> Mesh:
    """The same mesh with the given outer sides (the artificial walls) added to the ground net."""
    walls = [mesh.side_edges[s] for s in sides if s in mesh.side_edges]
    if not walls:
        raise MeshError("bracket", "mesh has no side walls to bracket")
    edges = dict(mesh.dirichlet_edges)
    edges[GROUND] = np.vstack([edges.get(GROUND, np.zeros((0, 2), dtype=np.int64)), *walls])
    return replace(mesh, dirichlet_edges=edges)


def dirichlet_wall_capacitances(mesh: Mesh, problem: Problem2D, order: int,
                                ks: list[sp.csc_matrix] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(C, C0) with grounded side walls, on ``mesh``. ``ks``: the stiffness matrices of ``mesh`` for εr and for εr = 1,
    when the caller has assembled them: the wall condition changes the fixed nodes only, not the matrices."""
    m = grounded_walls(mesh, problem.walls)
    space = function_space(m, order)
    if ks is None:
        er = np.array([d.er for d in problem.dielectrics])[m.region]
        ks = [stiffness_matrix(space, kappa) for kappa in (epsilon_0 * er, epsilon_0 * np.ones_like(er))]
    _, phis = unit_potentials_each(ks, space.dirichlet)  # one sparsity pattern: the second takes the first's ordering
    c, c0 = (maxwell_matrix(k, phi) for k, phi in zip(ks, phis))
    return c, c0


@dataclass(frozen=True)
class WallBracket:
    """The side-wall bracket of ``problem`` as the adaptive loop calls it: (C, C0) with grounded side walls on a mesh,
    from the level's own stiffness matrices when they are given."""

    problem: Problem2D
    order: int

    def __call__(self, mesh: Mesh, ks: list[sp.csc_matrix] | None = None) -> tuple[np.ndarray, np.ndarray]:
        return dirichlet_wall_capacitances(mesh, self.problem, self.order, ks)
