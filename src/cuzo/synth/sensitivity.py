"""Discrete shape derivative of a line impedance on a fixed mesh.

With the conductor potentials fixed, the discrete energy W = ½·uᵀKu is stationary in the free unknowns (the
free-node equations of the Galerkin solution), so its derivative with respect to a geometry parameter p is
dW/dp = ½·uᵀ(∂K/∂p)·u with u held (the derivative of the discrete variational
principle: [HCK] E. J. Haug, K. K. Choi, V. Komkov, *Design Sensitivity Analysis of Structural Systems*, Academic
Press, 1986, § 1.2 "Static Response Design Sensitivity"). With unit potential C = 2W = uᵀKu, so
dC/dp = uᵀ(∂K/∂p)·u and no extra solve is needed. ∂K/∂p is the derivative of the assembled stiffness along the
node velocity field of the mesh morph (`mesh.morph`), taken here as a central difference of K over the morph
with a relative step of 1e-6 (K is a smooth function of the vertex positions; this derivative agrees with
central differences of Z on the same morphed mesh to 6e-6 … 2.5e-4, the O(δ²) term of the difference).

The reported value is the midpoint of the Neumann and Dirichlet side-wall results, so both solutions are
differentiated and the derivative of the midpoint C and C0 is used. Z ∝ (C·C0)^(−1/2) for a line half and
for the odd half of a pair (Zdiff = 2·Zodd), so d ln Z/dp = −½·(dC/C + dC0/C0).

A relative permittivity enters K linearly: K = Σ_regions εr,i·K_i, so for a parameter that adds δ to the εr of a
set of regions, ∂K/∂p = Σ_(moved regions) K_i (the stiffness with ε0 on those regions only, zero elsewhere), and
C0 does not depend on it (dC0 = 0): `dlnz_der`, exact, no difference step.
"""

from collections.abc import Callable

import numpy as np
from scipy.constants import epsilon_0

from cuzo.adapt.truncation import grounded_walls
from cuzo.fem.solve import unit_potentials
from cuzo.fem.space import function_space, stiffness_matrix
from cuzo.mesh.base import Mesh, Problem2D

REL_STEP = 1e-6  # relative step of the central difference of K over the morph (a numerical step size)


def dlnz_dp(mesh: Mesh, problem: Problem2D, moved: Callable[[float], Mesh], dv: float, order: int) -> float:
    """d ln Z / dp on ``mesh`` (the solved mesh of ``problem``), for a line half or the odd half of a pair.

    ``moved(δ)`` returns ``mesh`` morphed to the geometry with p + δ (same topology); ``dv`` is the step δ in the
    units of p, normally ``REL_STEP``·p. Returns the derivative per unit of p.
    """
    er = np.array([d.er for d in problem.dielectrics])
    meshes = [moved(dv), moved(-dv)]
    caps, dcaps = [], []
    for walls in (False, True):  # Neumann side walls, then grounded (the bracket)
        m = grounded_walls(mesh, problem.walls) if walls else mesh
        space = function_space(m, order)
        moved_spaces = []
        for mm in meshes:
            mw = grounded_walls(mm, problem.walls) if walls else mm
            moved_spaces.append((function_space(mw, order), mw.region))
        for tab in (er, np.ones_like(er)):
            k = stiffness_matrix(space, epsilon_0 * tab[m.region])
            _, phi = unit_potentials(k, space.dirichlet)
            u = phi[:, 0]
            kp, km = (stiffness_matrix(sp, epsilon_0 * tab[reg]) for sp, reg in moved_spaces)
            caps.append(float(u @ (k @ u)))
            dcaps.append(float(u @ ((kp - km) @ u)) / (2 * dv))
    cn, c0n, cd, c0d = caps
    dcn, dc0n, dcd, dc0d = dcaps
    c, c0, dc, dc0 = 0.5 * (cn + cd), 0.5 * (c0n + c0d), 0.5 * (dcn + dcd), 0.5 * (dc0n + dc0d)
    return -0.5 * (dc / c + dc0 / c0)


def dc_dp(mesh: Mesh, problem: Problem2D, ends: list[tuple[Mesh, Problem2D]], dv: float,
          order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(C, C0, dC/dp, dC0/dp), the matrices over the signal nets on ``mesh``, midpoints of the two wall solves. ``ends``: the
    mesh and the problem at p + ``dv`` and p − ``dv``, of the same topology; each problem brings its own εr."""
    tables = [np.array([d.er for d in q.dielectrics]) for q in (problem, ends[0][1], ends[1][1])]
    out = [0.0, 0.0, 0.0, 0.0]
    for walls in (False, True):
        ms = [grounded_walls(m, problem.walls) if walls else m for m in (mesh, ends[0][0], ends[1][0])]
        spaces = [function_space(m, order) for m in ms]
        for i, vacuum in enumerate((False, True)):
            k, kp, km = (stiffness_matrix(sp, epsilon_0 * (np.ones_like(tab) if vacuum else tab)[m.region])
                         for sp, m, tab in zip(spaces, ms, tables))
            _, phi = unit_potentials(k, spaces[0].dirichlet)
            out[i] = out[i] + 0.5 * (phi.T @ (k @ phi))
            out[i + 2] = out[i + 2] + 0.5 * (phi.T @ ((kp - km) @ phi)) / (2 * dv)
    return tuple(out)


def dlnz_der(mesh: Mesh, problem: Problem2D, moved_regions: np.ndarray, order: int) -> float:
    """d ln Z / dp for a parameter that adds 1 to the εr of the dielectrics flagged in ``moved_regions`` (one flag
    per ``problem.dielectrics`` entry), on ``mesh``; per unit εr."""
    er = np.array([d.er for d in problem.dielectrics])
    caps, dcaps = [], []
    for walls in (False, True):
        m = grounded_walls(mesh, problem.walls) if walls else mesh
        space = function_space(m, order)
        k = stiffness_matrix(space, epsilon_0 * er[m.region])
        _, phi = unit_potentials(k, space.dirichlet)
        u = phi[:, 0]
        caps.append(float(u @ (k @ u)))
        dcaps.append(float(u @ (stiffness_matrix(space, epsilon_0 * moved_regions[m.region].astype(float)) @ u)))
    return -0.5 * sum(dcaps) / sum(caps)  # midpoint: (½Σ dC)/(½Σ C); C0 does not depend on εr
