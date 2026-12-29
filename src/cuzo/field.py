"""`field_map`: the potential and the electric field of each mode on the final mesh of its analysis.

The analysis of one line or a symmetric pair solves one symmetry half of the cross-section, x ≥ 0, per mode; that of a
broadside pair, a pair of two widths and three or four traces solves the whole section (a broadside pair centred on x = 0
the half x ≥ 0 through both traces) with 1 V on each trace in turn. Both report C as the midpoint of two solves on the
final mesh: with the artificial side walls flux-free (φ_N) and grounded (φ_D). The map is made of the same two solves.

**The potential** is their mean, φ = (φ_N + φ_D)/2, and the wall part their half-difference, ψ = (φ_D − φ_N)/2. A wall acts
as a mirror image of the line, of the same sign for a flux-free wall and of the opposite sign for a grounded one, so the
first image cancels in the mean.

**The energy.** With a(u, v) = ∫ ε0 εr ∇u·∇v over the half and 1 V on the trace, C_N = a(φ_N, φ_N) and C_D = a(φ_D, φ_D).
By the parallelogram law a(φ, φ) + a(ψ, ψ) = (C_N + C_D)/2, the capacitance the analysis reports for the half: a pair's
mode capacitance C11 ∓ C12, half of a single line's C. With φ_j for 1 V on trace j the same law gives the Maxwell
matrix of the section solved, C_jk = a(φ_j, φ_k) + a(ψ_j, ψ_k), and by superposition trace voltages v_j have the potential Σ v_j φ_j.

**The field** is E = −∇φ. On a straight-sided second-order triangle it is linear, so its values at the three vertices hold
it exactly; it is not continuous from one triangle to the next.
"""

import logging

import numpy as np
from scipy.constants import epsilon_0

from cuzo.adapt.truncation import grounded_walls
from cuzo.api import analyze
from cuzo.errors import InvalidInputError
from cuzo.fem.elements import p1_gradients, p2_gradients_at
from cuzo.fem.solve import unit_potentials
from cuzo.fem.space import function_space, stiffness_matrix
from cuzo.geometry._fields import plain
from cuzo.geometry.structure import validate_structure
from cuzo.inputs import completed

logger = logging.getLogger(__name__)

SCHEMA = "field-map-v0"
_UM = 1e-6  # m per µm (SI definition of the micrometre)
MODES = {"line": ("single", "even"), "odd": ("odd", "odd"), "even": ("even", "even")}  # part: (mode, symmetry about x = 0)


def field_map(stackup: dict, structure: dict, settings: dict | None = None) -> dict:
    """Analyse the line and return its result with the potential and the electric field of each mode.

    The arguments are `analyze()`'s, for a lossless call (``schema`` may be left out). Returns
    ``{"schema", "result", "modes"}``: ``result`` is what `analyze()` returns, ``modes`` holds "single", or "odd" and "even", each with numpy arrays on its own final mesh. A
    broadside pair, a pair of two widths and three or four traces have one map per trace instead, "line_1", "line_2", … in
    the matrices' order, all on one mesh; trace voltages v_k give the potential and the field Σ v_k·line_k:

    - ``nodes`` (n, 2): x and y in µm, the triangles' vertices first, then the midpoints of their edges. x = 0 is the line's
      centre, y = 0 the top face of the plane below the trace (of a cpw, the substrate's bottom); a whole section's x = 0 is
      its geometry's, `result["geometry_resolved"]`;
    - ``triangles`` (m, 6): node numbers, the three vertices, then the midpoints opposite the first, second and third;
    - ``er`` (m): the relative permittivity of each triangle;
    - ``potential`` (n): in volts, for 1 V on the trace at x > 0 (a single line's trace), of "line_k" 1 V on trace k and 0 V
      on the others, and every ground at 0 V;
    - ``wall_part`` (n): half the difference between the solves with grounded and with flux-free side walls (V): what the
      artificial walls leave open;
    - ``field`` (m, 3, 2): Ex and Ey in V/m at the three vertices of each triangle;
    - ``symmetry``: the map covers x ≥ 0; at −x the potential is the same ("even") or the opposite ("odd"). None: the map
      covers the whole section.

    Accuracy, for zero-thickness strips between two planes b apart, a single one up to 1.6·b wide or a broadside pair 0.1·b
    to 1.0·b wide and 0.15·b to 0.75·b apart: at `fine`, farther than 0.1·b from the strips' edges, the potential of each
    map is within 1e-3 V of the exact one per volt on its trace.

    The two solves per mode on the final mesh come after the analysis and are outside its time budget. Raises what
    `analyze()` raises, and InvalidInputError for a structure with ``solve.frequencies_hz``."""
    (stackup, structure), settings = completed(stackup, structure), plain(settings)
    st = validate_structure(structure)
    if st.frequencies_hz is not None:
        raise InvalidInputError("structure.solve.frequencies_hz", "field_map takes a lossless call; leave the frequencies out")
    solved: list = []
    result = analyze(stackup, structure, settings, _sink=solved)
    modes = {}
    for kind, part in solved[-1].parts:
        if kind in MODES:
            name, symmetry = MODES[kind]
            modes[name] = {**_maps(part)[0], "symmetry": symmetry}
        else:  # both traces of a broadside pair centred on x = 0 in the half x ≥ 0, else the whole section
            symmetry = "even" if kind == "broadside" else None
            modes.update({f"line_{k + 1}": {**m, "symmetry": symmetry} for k, m in enumerate(_maps(part))})
    logger.debug("field_map: %s", ", ".join(f"{k} {len(m['nodes'])} nodes" for k, m in modes.items()))
    return {"schema": SCHEMA, "result": result, "modes": modes}


def _maps(part) -> list[dict]:
    """The maps of one solved part, one per signal net: a symmetry half's one, a whole section's in the nets' order."""
    mesh, problem = part.run.mesh, part.problem
    er = np.array([d.er for d in problem.dielectrics])[mesh.region]
    space = function_space(mesh, 2)
    k = stiffness_matrix(space, epsilon_0 * er)
    free, grounded = (unit_potentials(k, function_space(m, 2).dirichlet)[1] for m in (mesh, grounded_walls(mesh, problem.walls)))
    dlam, _ = p1_gradients(mesh.nodes * mesh.length_scale, mesh.triangles)
    nodes = space.nodes * (mesh.length_scale / _UM)
    out = []
    for f, g in zip(free.T, grounded.T):
        phi = 0.5 * (f + g)
        field = np.stack([-np.einsum("ea,ead->ed", phi[space.elements], p2_gradients_at(dlam, lam)) for lam in np.eye(3)], 1)
        out.append({"nodes": nodes, "triangles": space.elements, "er": er, "potential": phi, "wall_part": 0.5 * (g - f), "field": field})
    return out
