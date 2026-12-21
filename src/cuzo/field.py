"""`field_map`: the potential and the electric field of each mode on the final mesh of its analysis.

The analysis solves one symmetry half of the cross-section, x ≥ 0, per mode and reports C as the midpoint of two solves on
its final mesh: with the artificial side walls flux-free (φ_N) and grounded (φ_D). The map is made of the same two solves.

**The potential** is their mean, φ = (φ_N + φ_D)/2, and the wall part their half-difference, ψ = (φ_D − φ_N)/2. A wall acts
as a mirror image of the line, of the same sign for a flux-free wall and of the opposite sign for a grounded one, so the
first image cancels in the mean.

**The energy.** With a(u, v) = ∫ ε0 εr ∇u·∇v over the half and 1 V on the trace, C_N = a(φ_N, φ_N) and C_D = a(φ_D, φ_D).
By the parallelogram law a(φ, φ) + a(ψ, ψ) = (C_N + C_D)/2, the capacitance the analysis reports for the half: a pair's
mode capacitance C11 ∓ C12, half of a single line's C.

**The field** is E = −∇φ. On a straight-sided second-order triangle it is linear, so its values at the three vertices hold
it exactly; it is not continuous from one triangle to the next.
"""

import logging

import numpy as np
from scipy.constants import epsilon_0

from cuzo.adapt.truncation import grounded_walls
from cuzo.api import analyze
from cuzo.errors import InvalidInputError, UnsupportedStructureError
from cuzo.fem.elements import p1_gradients, p2_gradients_at
from cuzo.fem.solve import unit_potentials
from cuzo.fem.space import function_space, stiffness_matrix
from cuzo.geometry.structure import validate_structure

logger = logging.getLogger(__name__)

SCHEMA = "field-map-v0"
_UM = 1e-6  # m per µm (SI definition of the micrometre)
MODES = {"line": ("single", "even"), "odd": ("odd", "odd"), "even": ("even", "even")}  # part: (mode, symmetry about x = 0)


def field_map(stackup: dict, structure: dict, settings: dict | None = None) -> dict:
    """Analyse the line and return its result with the potential and the electric field of each mode.

    The arguments are `analyze()`'s, for a lossless call. Returns ``{"schema", "result", "modes"}``: ``result`` is what
    `analyze()` returns, ``modes`` holds "single", or "odd" and "even", each with numpy arrays on its own final mesh:

    - ``nodes`` (n, 2): x and y in µm, the triangles' vertices first, then the midpoints of their edges. x = 0 is the line's
      centre, y = 0 the top face of the plane below the trace (of a cpw, the substrate's bottom);
    - ``triangles`` (m, 6): node numbers, the three vertices, then the midpoints opposite the first, second and third;
    - ``er`` (m): the relative permittivity of each triangle;
    - ``potential`` (n): in volts, for 1 V on the trace at x > 0 (a single line's trace) and every ground at 0 V;
    - ``wall_part`` (n): half the difference between the solves with grounded and with flux-free side walls (V): what the
      artificial walls leave open;
    - ``field`` (m, 3, 2): Ex and Ey in V/m at the three vertices of each triangle;
    - ``symmetry``: the map covers x ≥ 0; at −x the potential is the same ("even") or the opposite ("odd").

    The two solves per mode on the final mesh come after the analysis and are outside its time budget. Raises what
    `analyze()` raises, and InvalidInputError for a structure with ``solve.frequencies_hz``."""
    st = validate_structure(structure)
    if st.frequencies_hz is not None:
        raise InvalidInputError("structure.solve.frequencies_hz", "field_map takes a lossless call; leave the frequencies out")
    if st.broadside_layer is not None:
        raise UnsupportedStructureError("field_map of a broadside pair is not supported yet")
    if st.w2 is not None and st.w2 != st.w and not st.more:
        raise UnsupportedStructureError("field_map of a pair of two widths is not supported yet")
    if st.more:
        raise UnsupportedStructureError("field_map of three or four lines is not supported yet")
    solved: list = []
    result = analyze(stackup, structure, settings, _sink=solved)
    modes = {}
    for kind, part in solved[-1].parts:
        name, symmetry = MODES[kind]
        modes[name] = {**_half(part), "symmetry": symmetry}
    logger.debug("field_map: %s", ", ".join(f"{k} {len(m['nodes'])} nodes" for k, m in modes.items()))
    return {"schema": SCHEMA, "result": result, "modes": modes}


def _half(part) -> dict:
    """The map of one solved symmetry half."""
    mesh, problem = part.run.mesh, part.problem
    er = np.array([d.er for d in problem.dielectrics])[mesh.region]
    space = function_space(mesh, 2)
    k = stiffness_matrix(space, epsilon_0 * er)
    free, grounded = (unit_potentials(k, function_space(m, 2).dirichlet)[1][:, 0]
                      for m in (mesh, grounded_walls(mesh, problem.walls)))
    phi = 0.5 * (free + grounded)
    dlam, _ = p1_gradients(mesh.nodes * mesh.length_scale, mesh.triangles)
    field = np.stack([-np.einsum("ea,ead->ed", phi[space.elements], p2_gradients_at(dlam, lam)) for lam in np.eye(3)], 1)
    return {"nodes": space.nodes * (mesh.length_scale / _UM), "triangles": space.elements, "er": er, "potential": phi,
            "wall_part": 0.5 * (grounded - free), "field": field}
