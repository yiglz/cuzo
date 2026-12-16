"""Side-wall truncation estimate for closed structures.

The artificial side walls are bracketed on the final mesh: the adaptive solution uses
flux-free (Neumann) walls; one more solve holds the same walls at ground (Dirichlet).
Dirichlet walls add capacitance and Neumann walls remove it, so the true value lies
between the two. The reported capacitance is their midpoint and the truncation part of
the error estimate is half their difference.
"""

from dataclasses import replace

import numpy as np
from scipy.constants import epsilon_0

from cuzo.errors import MeshError
from cuzo.extract.capacitance import maxwell_matrix
from cuzo.fem.solve import unit_potentials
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


def dirichlet_wall_capacitances(mesh: Mesh, problem: Problem2D, order: int) -> tuple[np.ndarray, np.ndarray]:
    """(C, C0) with grounded side walls, on ``mesh``."""
    m = grounded_walls(mesh, problem.walls)
    space = function_space(m, order)
    er = np.array([d.er for d in problem.dielectrics])[m.region]
    out = []
    for kappa in (epsilon_0 * er, epsilon_0 * np.ones_like(er)):
        k = stiffness_matrix(space, kappa)
        _, phi = unit_potentials(k, space.dirichlet)
        out.append(maxwell_matrix(k, phi))
    return out[0], out[1]
