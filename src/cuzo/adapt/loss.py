"""Dielectric loss on a solved mesh.

G_ij/ω = Σ_k tan δ_k · a_k(φ_i, φ_j): the quasi-static first-order (perturbational) shunt conductance per unit length
divided by ω, with a_k(u, v) = ∫_k ε0 εr ∇u·∇v the electrostatic bilinear form restricted to region k and φ_i the
unit solutions (potential 1 on conductor i, 0 on the others). Because a(·,·) is linear in each region's permittivity,
Σ_k tan δ_k a_k(φ_i, φ_j) = φ_iᵀ K(ε0 εr tan δ) φ_j: one stiffness assembly with κ = ε0·εr·tan δ per element. The
identity ε_k ∂C_ij/∂ε_k = a_k(φ_i, φ_j) holds for the discrete Galerkin problem too. The step follows directly from
the electrostatic problem and needs no literature source.

Both side-wall conditions are evaluated on the same mesh, as the capacitance bracket does (`truncation.py`): the
reported G is their midpoint, as the reported C.
"""

import numpy as np
from scipy.constants import epsilon_0

from cuzo.adapt.truncation import grounded_walls
from cuzo.extract.capacitance import maxwell_matrix
from cuzo.fem.solve import unit_potentials
from cuzo.fem.space import function_space, stiffness_matrix
from cuzo.mesh.base import Mesh, Problem2D


def loss_matrices(mesh: Mesh, problem: Problem2D, order: int, tan_region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(C, G/ω) on ``mesh`` (F/m, S·s/m): the Maxwell matrix and G/ω, with ``tan_region`` the tan δ of each region of
    ``problem.dielectrics``."""
    space = function_space(mesh, order)
    er = np.array([d.er for d in problem.dielectrics])[mesh.region]
    tan = np.asarray(tan_region, dtype=float)[mesh.region]
    k = stiffness_matrix(space, epsilon_0 * er)
    _, phi = unit_potentials(k, space.dirichlet)
    c = maxwell_matrix(k, phi)
    k_loss = stiffness_matrix(space, epsilon_0 * er * tan)
    return c, phi.T @ (k_loss @ phi)


def bracketed_loss(mesh: Mesh, problem: Problem2D, order: int, tan_region: np.ndarray
                   ) -> dict[str, np.ndarray]:
    """C and G/ω with the outer walls as solved (Neumann) and grounded (the Dirichlet bracket), and G/ω's midpoint.
    A problem without artificial walls (a closed outer boundary) has no bracket: both entries are the one value."""
    c_n, g_n = loss_matrices(mesh, problem, order, tan_region)
    if any(s in mesh.side_edges for s in problem.walls):
        c_d, g_d = loss_matrices(grounded_walls(mesh, problem.walls), problem, order, tan_region)
    else:
        c_d, g_d = c_n, g_n
    return {"c_n": c_n, "g_n": g_n, "c_d": c_d, "g_d": g_d, "g": 0.5 * (g_n + g_d)}
