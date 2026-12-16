"""Open boundaries by a growing bracketed box.

The open structure is truncated to a box whose artificial walls (``Problem2D.walls``) are
bracketed by the adaptive loop: Neumann walls remove capacitance, grounded walls add it, the
reported C is the midpoint and half the gap is the truncation part of the estimate.
When that part alone reaches ``trunc_fraction`` × ``err_tol``, refinement cannot help, so the
box margin grows by ``growth`` and the problem is solved again from a new initial mesh.

Budgets: the remaining time is passed to each run, and the adaptive loop inside a box already
checks its budget before every level (the first level always runs). So before a new box only the
parts that must run before that loop can stop are projected: the box's initial mesh, its first
level and the reserved bracket solve,
t = t_mesh · g^1.5 + (1 + reserve_solves) · t_level1 · g^1.9 with g = ``growth``, from the last
box's measured times. Exponents: the largest observed log2 box-to-box growth ratio, rounded up
to one decimal, measured over 165 box-to-box steps with generous budgets (17 surface-microstrip
cases, an HDI pair and the largest open boxes the product reaches): meshing up to 1.42,
first-level solve up to 1.89; the largest product box meshes in 0.152 s. With them the
projection is ≥ the actual cost on every measured step (smallest ratio 1.27), so it stays an
upper bound.
An initial mesh above ``max_nodes`` for
a grown box ends the search with the last result (``converged = False`` and a warning) instead
of exceeding it. Pre-mesh projection: before box k > 1 is meshed, its node count is
projected from box k − 1's first attempt (``projected_box_nodes``); above the limit, or when a mesh retry
would exceed it (``NodeLimitError`` from the mesher), the box is not generated and the search ends the same way.
``max_boxes`` caps the number of boxes when no budget is set.
"""

import logging
import math
import time
from collections.abc import Callable
from dataclasses import replace

from cuzo.adapt.loop import AdaptResult, AdaptSettings, _gate, adapt, node_limit
from cuzo.adapt.truncation import dirichlet_wall_capacitances
from cuzo.errors import InvalidInputError, NodeLimitError
from cuzo.mesh.base import MeshSettings, Problem2D, projected_box_nodes
from cuzo.mesh.gmsh_backend import GmshMesher, MeshCache

logger = logging.getLogger(__name__)

_MESH_GROWTH = 1.5  # exponent of the initial-mesh time in the margin ratio (measured; module docstring)
_SOLVE_GROWTH = 1.9  # exponent of the first-level solve time per box (measured; not loop.py's level projection)

# --- The jump schedule (preset `open_schedule = "jump"`, default off) ----------------------------------------------
# After a box whose half-gap h reaches f·err_tol (it grows, as in the default schedule), the next margin is R·growth^j
# with j = max(1, ⌈log_growth((h / (f·err_tol))^(1/p))⌉), p = 2: a ground-referenced line carries no net charge, so its
# far field is at most a 2-D dipole and the field energy outside R, which the bracket gap measures, falls as R^−2
# (J. D. Jackson, Classical Electrodynamics, 3rd ed., Wiley, 1999, ch. 2: the 2-D multipole expansion); higher
# multipoles fall faster. The margins stay on the lattice margin0·growth^n, so a box's initial mesh is the one the
# default schedule builds at that box; the estimate (the half-gap) and the convergence test are unchanged.
JUMP_DECAY_P = 2.0
# Projections of a jump of j doublings, measured on a tuning set of 24 cases × 3 runs (339 / 213 / 87 steps for
# j = 1 / 2 / 3; largest mesh 0.905 s) by the rule of the one-step exponents (the largest observed log2 ratio per
# doubling, rounded up to one decimal; the node ratio over j steps rounded up). j = 1 keeps the one-step values (no
# one-step step exceeds them). With these, the projection is ≥ the actual cost on every measured step (smallest ratio
# 1.047 for j = 2, 1.206 for j = 3; nodes 1.026, 1.013). A jump without measured values (j > 3) is treated as not
# fitting.
JUMP_MESH_EXP: dict[int, float] = {1: _MESH_GROWTH, 2: 1.1, 3: 1.0}
JUMP_SOLVE_EXP: dict[int, float] = {1: _SOLVE_GROWTH, 2: 1.1, 3: 1.1}
JUMP_NODE_RATIO: dict[int, float] = {2: 3.8, 3: 6.9}
JUMP_MAX_MEASURED = 3


def jump_doublings(halfgap: float, threshold: float, growth: float = 2.0, p: float = JUMP_DECAY_P) -> int:
    """Number j ≥ 1 of growth steps for the next box: the smallest j with halfgap·growth^(−p·j) < threshold."""
    if halfgap <= threshold:
        return 1
    return max(1, math.ceil(math.log(halfgap / threshold) / (p * math.log(growth))))


def jump_projected_time(mesh_s: float, level1_s: float, reserve_solves: float, growth: float, j: int) -> float:
    """Projection of the next box's meshing, first level and reserved bracket solve for a jump of j steps."""
    g = growth**j
    return mesh_s * g**JUMP_MESH_EXP[j] + (1 + reserve_solves) * level1_s * g**JUMP_SOLVE_EXP[j]


def jump_projected_nodes(first_nodes: int, j: int) -> int:
    """Projection of the next box's first-attempt node count for a jump of j steps."""
    if j == 1:
        return projected_box_nodes(first_nodes)
    return math.ceil(first_nodes * JUMP_NODE_RATIO[j])


def choose_jump(j: int, fits: Callable[[int], bool]) -> int | None:
    """The budget fallback: the largest j' in [1, j] whose projected box fits the remaining budget and the node limit;
    None when none fits (the search stops as in the default schedule)."""
    for jj in range(j, 0, -1):
        if fits(jj):
            return jj
    return None


def adapt_growing(make_problem: Callable[[float], Problem2D], make_initial: Callable[[float], MeshSettings],
                  margin0: float, growth: float, s: AdaptSettings, order: int,
                  max_boxes: int, jump: bool = False,
                  mesh_cache: MeshCache | None = None) -> tuple[AdaptResult, Problem2D, float, list[str]]:
    """Return (run, problem, margin, warnings) for the last box solved. ``jump``: the jump schedule.
    ``mesh_cache``: the analysis's `MeshCache`: a box meshed for the other symmetry mode is
    reused; the time projection reads the time that mesh took when it was generated (`Mesh.reused_s`)."""
    if growth <= 1 or margin0 <= 0 or max_boxes < 1:
        raise ValueError("need margin0 > 0, growth > 1 and max_boxes >= 1")
    if jump:
        return _adapt_jumping(make_problem, make_initial, margin0, growth, s, order, max_boxes, mesh_cache)
    t_start = time.perf_counter()
    margin, last, warnings = margin0, None, []
    max_nodes, limit_name = node_limit(s)
    first_nodes = None  # first-attempt node count of the last meshed box (pre-mesh projection)
    for box in range(max_boxes):
        problem = make_problem(margin)
        initial = make_initial(margin)
        if first_nodes is not None and (projected := projected_box_nodes(first_nodes)) > max_nodes:
            warnings.append(f"{limit_name} ({max_nodes}) would be exceeded by a larger box (projected initial mesh "
                            f"≈ {projected} nodes; not generated). A larger settings.budget.max_nodes lets the box grow")
            return (*last, warnings)
        t_box = time.perf_counter()
        try:  # meshed here to measure it; adapt() checks it as before
            mesh = GmshMesher().mesh(problem, initial, max_nodes,
                                     "limit" if s.max_nodes is not None else limit_name, cache=mesh_cache)
        except NodeLimitError as exc:
            if last is None:
                raise
            warnings.append(f"{limit_name} ({max_nodes}) would be exceeded by a larger box ({exc.reason})")
            return (*last, warnings)
        first_nodes = mesh.first_nodes
        mesh_s = max(time.perf_counter() - t_box, mesh.reused_s)  # a reused mesh: its generation time
        # Every mesh retry of every box is reported with its box index; adapt() then gets the mesh
        # without them, so the final box's retries are not reported twice.
        warnings += [f"open box {box + 1}: {w}" for w in mesh.warnings]
        mesh = replace(mesh, warnings=())
        elapsed = time.perf_counter() - t_start  # includes this box's meshing, as when adapt() meshed
        remaining = None if s.time_s is None else s.time_s - elapsed
        try:
            run = adapt(problem, initial, replace(s, time_s=remaining), mesh=mesh,
                        bracket=lambda m, p=problem: dirichlet_wall_capacitances(m, p, order))
        except InvalidInputError:
            if last is None:
                raise
            warnings.append(f"{limit_name} ({max_nodes}) would be exceeded by a larger box")
            return (*last, warnings)
        box_s = time.perf_counter() - t_box
        logger.debug("box %d: margin %.3e m, %d levels, stop %s, %.3f s (mesh %.3f s)", box, margin, len(run.levels),
                     run.stop, box_s, mesh_s)
        if run.stop != "truncation":
            return run, problem, margin, warnings
        last = (run, problem, margin)
        if s.time_s is not None:
            projected = (mesh_s * growth**_MESH_GROWTH
                         + (1 + s.reserve_solves) * run.levels[0].solve_s * growth**_SOLVE_GROWTH)
            if time.perf_counter() - t_start + projected > s.time_s:
                warnings.append(f"time budget ({s.time_s:g} s) would be exceeded by a larger box")
                return (*last, warnings)
        margin *= growth
    warnings.append(f"box limit ({max_boxes}) reached before the truncation estimate met the tolerance")
    return (*last, warnings)


def _adapt_jumping(make_problem: Callable[[float], Problem2D], make_initial: Callable[[float], MeshSettings],
                   margin0: float, growth: float, s: AdaptSettings, order: int,
                   max_boxes: int, mesh_cache: MeshCache | None = None) -> tuple[AdaptResult, Problem2D, float, list[str]]:
    """`adapt_growing` with the jump schedule: each box is meshed and solved exactly as in the default schedule (fresh
    initial mesh, per-box retry warnings, the node guards, the remaining budget); only the step to the next box is
    growth^j with j from `jump_doublings`, reduced by `choose_jump` to the largest step whose time and node
    projections fit. Each box's log line also names its lattice index n (margin0·growth^n)."""
    t_start = time.perf_counter()
    margin, last, warnings = margin0, None, []
    max_nodes, limit_name = node_limit(s)
    lattice = 0
    for box in range(max_boxes):
        problem = make_problem(margin)
        initial = make_initial(margin)
        t_box = time.perf_counter()
        try:
            mesh = GmshMesher().mesh(problem, initial, max_nodes, "limit" if s.max_nodes is not None else limit_name,
                                     cache=mesh_cache)
        except NodeLimitError as exc:
            if last is None:
                raise
            warnings.append(f"{limit_name} ({max_nodes}) would be exceeded by a larger box ({exc.reason})")
            return (*last, warnings)
        first_nodes = mesh.first_nodes
        mesh_s = max(time.perf_counter() - t_box, mesh.reused_s)  # a reused mesh: its generation time
        warnings += [f"open box {box + 1}: {w}" for w in mesh.warnings]
        mesh = replace(mesh, warnings=())
        elapsed = time.perf_counter() - t_start
        remaining = None if s.time_s is None else s.time_s - elapsed
        try:
            run = adapt(problem, initial, replace(s, time_s=remaining), mesh=mesh,
                        bracket=lambda m, p=problem: dirichlet_wall_capacitances(m, p, order))
        except InvalidInputError:
            if last is None:
                raise
            warnings.append(f"{limit_name} ({max_nodes}) would be exceeded by a larger box")
            return (*last, warnings)
        box_s = time.perf_counter() - t_box
        logger.debug("box %d: margin %.3e m, %d levels, stop %s, %.3f s (mesh %.3f s) lattice %d", box, margin,
                     len(run.levels), run.stop, box_s, mesh_s, lattice)
        if run.stop != "truncation":
            return run, problem, margin, warnings
        last = (run, problem, margin)
        j = jump_doublings(_gate(run.levels[-1].trunc), s.trunc_fraction * s.err_tol, growth)
        level1_s = run.levels[0].solve_s

        def fits(jj: int) -> bool:
            if jj > JUMP_MAX_MEASURED or jump_projected_nodes(first_nodes, jj) > max_nodes:
                return False
            return s.time_s is None or (time.perf_counter() - t_start
                                        + jump_projected_time(mesh_s, level1_s, s.reserve_solves, growth, jj) <= s.time_s)

        chosen = choose_jump(j, fits)
        if chosen is None:  # as the default schedule: the one-step box does not fit; say which projection stopped it
            if jump_projected_nodes(first_nodes, 1) > max_nodes:
                warnings.append(f"{limit_name} ({max_nodes}) would be exceeded by a larger box (projected initial mesh "
                                f"≈ {jump_projected_nodes(first_nodes, 1)} nodes; not generated). A larger "
                                f"settings.budget.max_nodes lets the box grow")
            else:
                warnings.append(f"time budget ({s.time_s:g} s) would be exceeded by a larger box")
            return (*last, warnings)
        if chosen < j:
            logger.debug("box %d: jump of %d steps reduced to %d to fit the budget", box, j, chosen)
        margin *= growth**chosen
        lattice += chosen
    warnings.append(f"box limit ({max_boxes}) reached before the truncation estimate met the tolerance")
    return (*last, warnings)

