"""Adaptive loop: mesh → solve (εr and εr = 1) → estimate → mark → refine.

Per level: P1/P2 solves for C and C0 on the same mesh; error indicators for both; the
relative error estimate of each output quantity, from the capacitance estimates
δC/C ≈ (F·Σ η_C² + Σ g_C)/C (F: safety factor, calibrated by measurement; g: the
curved-boundary geometry term, estimator.geometry_indicators, used without F):
- Z0 = 1/(c0 √(C·C0)): est = ½ (δC/C + δC0/C0);
- εeff = C/C0: est = δC/C + δC0/C0 (a bound: the two errors partly cancel).
For a symmetric pair the same holds per mode (odd, even), from the modal solutions
φ1 ∓ φ2; the tolerances apply to the larger of est(Zodd) and est(Zeven).
Truncation (closed structures): when a ``bracket`` function is given,
a level whose discretisation estimate already meets ``err_tol`` is also solved with the side
walls grounded; the reported C is the midpoint of the two and half their gap is added to the
estimate. Convergence is decided on this **total** estimate: converged
when the change of Z0 from the previous level is below ``param_tol`` and the total est(Z0) is
below ``err_tol``. If the truncation part alone reaches ``err_tol``, refinement cannot help:
stop with ``converged = False`` and a warning. Otherwise stop with ``converged = False`` and a
warning when a budget would be exceeded. The time budget is checked before each refinement with
the projected cost of the next level, t_next = t_last · (n_next / n_last)^1.5, the
growth of a sparse direct solve on 2D meshes with nested-dissection ordering ([George]: A. George,
"Nested dissection of a regular finite element mesh", SIAM J. Numer. Anal. 10(2) (1973) 345–363,
O(N^1.5) work on regular grids; [LRT]: R. J. Lipton, D. J. Rose, R. E. Tarjan, "Generalized nested
dissection", SIAM J. Numer. Anal. 16(2) (1979) 346–358, planar meshes, O(N log N) fill, O(N^1.5) work,
as stated in its abstract). 1.5 is an asymptotic upper bound for the factorisation, so the projection
is conservative.
"""

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.constants import epsilon_0

from cuzo.adapt.estimator import geometry_indicators, residual_geometry, residual_indicators
from cuzo.adapt.refine import dorfler_mark, refine
from cuzo.adapt.truncation import WallBracket
from cuzo.errors import InvalidInputError
from cuzo.extract.capacitance import maxwell_matrix
from cuzo.fem.elements import p2_stiffness_geometry
from cuzo.fem.solve import unit_potentials_each
from cuzo.fem.space import function_space, stiffness_matrix
from cuzo.mesh.base import Mesh, MeshSettings, Problem2D
from cuzo.mesh.gmsh_backend import GmshMesher, MeshCache

logger = logging.getLogger(__name__)

_SOLVE_GROWTH = 1.5  # exponent of the projected solve time ([George], [LRT]; an upper bound)
# Node limit when the caller sets none: ≈ 800 k P2 DOFs, ≈ 3.4 GB peak, extrapolated from 2.2 GB measured at
# 542 k DOFs. Without a limit, an unbudgeted refinement runs until the sparse direct solver runs out of memory.
NODE_CEILING = 200_000


@dataclass(frozen=True)
class AdaptSettings:
    # Defaults: residual estimator, newest-vertex bisection, θ = 0.6, F = 1/21.5. `estimator` and `strategy` are
    # checked one-value fields.
    order: int = 2
    estimator: str = "residual"  # the only one; another raises InvalidInputError("adapt.estimator")
    strategy: str = "bisect"  # the only one; another raises ValueError in `refine`
    theta: float = 0.6  # Dörfler fraction
    # F: estimate = F · raw estimate; calibrated on zero-thickness stripline tuning cases, whose smallest
    # effectivity was 21.58.
    safety: float = 1 / 21.5
    err_tol: float | None = None  # relative, on Z0; None: never converged by error (study runs)
    param_tol: float | None = None
    max_iterations: int | None = None
    max_nodes: int | None = None
    time_s: float | None = None
    reserve_solves: float = 0.0  # time kept for extra solves on the final mesh, in units of a level's solve time
    trunc_fraction: float = 1.0  # stop as 'domain too small' when truncation alone reaches this × err_tol
    # On a mesh of at least ``large_nodes`` nodes (None: never) mark with ``large_theta`` and bisect the marked elements
    # ``large_bisections`` times: where most of the error sits in a few elements of a large mesh, a level costs the
    # whole mesh's solve and θ refines only those few, so fewer levels reach the tolerance.
    large_nodes: int | None = None
    large_theta: float = 0.6
    large_bisections: int = 1


@dataclass
class Level:
    nodes: int
    dofs: int
    c: np.ndarray  # Maxwell matrix with εr (F/m)
    c0: np.ndarray  # with εr = 1
    eta2_c: float  # raw Σ η² of the first mode (line, or odd), εr problem
    eta2_c0: float
    est: dict[str, float]  # relative estimate per output quantity (with safety factor)
    elapsed_s: float  # since the start of the loop
    solve_s: float  # this level's assembly + solves + estimate
    geom_c: float = 0.0  # curved-boundary term Σ g (F/m), not scaled by F
    geom_c0: float = 0.0
    c_walls: np.ndarray | None = None  # with the side walls grounded (bracket), when computed
    c0_walls: np.ndarray | None = None
    est_disc: dict[str, float] | None = None  # discretisation part only (est is the total)
    trunc: dict[str, float] | None = None  # truncation part (relative), when bracketed
    rel_disc: dict[str, tuple[float, float]] | None = None  # per mode: (δC/C, δC0/C0), discretisation
    trunc_halfgap: dict[str, float] | None = None  # the half-gap part, kept when a truncation hook replaces it
    trunc_source: str = "half-gap"  # which truncation estimate ``trunc`` holds
    rel_trunc: dict[str, tuple[float, float]] | None = None  # per mode: (δC/C, δC0/C0), truncation part
    rel_trunc_halfgap: dict[str, tuple[float, float]] | None = None  # the half-gap's, kept when a hook replaces it
    # stiffness matrices (εr, εr = 1) for the bracket; the loop takes them off the level at once
    matrices: list[sp.csc_matrix] | None = field(default=None, repr=False)

    @property
    def rel_total(self) -> dict[str, tuple[float, float]]:
        """Per mode (δC/C, δC0/C0): discretisation + truncation part, the terms the output estimates are made of
        (also used for the estimate of the mutual terms)."""
        t = self.rel_trunc or {}
        return {m: (d + t.get(m, (0.0, 0.0))[0], d0 + t.get(m, (0.0, 0.0))[1]) for m, (d, d0) in self.rel_disc.items()}

    @property
    def c_reported(self) -> np.ndarray:
        return self.c if self.c_walls is None else 0.5 * (self.c + self.c_walls)

    @property
    def c0_reported(self) -> np.ndarray:
        return self.c0 if self.c0_walls is None else 0.5 * (self.c0 + self.c0_walls)


@dataclass
class AdaptResult:
    levels: list[Level]
    mesh: Mesh
    converged: bool
    warnings: list[str] = field(default_factory=list)
    stop: str = ""  # why the loop stopped: converged | truncation | iterations | nodes | time


# Excitation patterns per number of signal nets: a single line, the odd and even modes of
# a pair, or each trace alone (the others grounded) for three or four traces. A modal solution φ_m = Σ w_i φ_i has
# energy wᵀCw = |w|²·C_mode, so the capacitance error identity holds per mode with C_mode = wᵀCw/|w|².
MODES = {
    1: (("line", np.array([1.0])),),
    2: (("odd", np.array([1.0, -1.0])), ("even", np.array([1.0, 1.0]))),
    **{n: tuple((f"line_{i + 1}", np.eye(n)[i]) for i in range(n)) for n in (3, 4)},
}


def mode_capacitances(c: np.ndarray) -> dict[str, float]:
    return {name: float(w @ c @ w / (w @ w)) for name, w in MODES[len(c)]}


def _estimates(rel: dict[str, tuple[float, float]]) -> dict[str, float]:
    """Output estimates from relative capacitance errors (δC/C, δC0/C0) per mode.

    Pair delays: delay_m = √εeff_m / c0, so to first order δdelay/delay = ½ δεeff/εeff,
    and their estimate is half that of the mode's εeff (the same in s/m and ps/mm).
    """
    if "line" in rel:
        r, r0 = rel["line"]
        return {"z0": 0.5 * (r + r0), "eps_eff": r + r0}
    if "odd" not in rel:  # three or four traces: each trace alone, its impedance and εeff
        return {k: v for name, (r, r0) in rel.items() for k, v in ((f"z_{name}", 0.5 * (r + r0)), (f"eps_eff_{name}", r + r0))}
    (ro, r0o), (re, r0e) = rel["odd"], rel["even"]
    eps_o, eps_e = ro + r0o, re + r0e
    return {"z_odd": 0.5 * (ro + r0o), "z_even": 0.5 * (re + r0e), "z_diff": 0.5 * (ro + r0o), "z_comm": 0.5 * (re + r0e),
            "eps_eff_odd": eps_o, "eps_eff_even": eps_e,
            "delay_odd_s_per_m": 0.5 * eps_o, "delay_odd_ps_per_mm": 0.5 * eps_o,
            "delay_even_s_per_m": 0.5 * eps_e, "delay_even_ps_per_mm": 0.5 * eps_e}


def _level(mesh: Mesh, er: np.ndarray, s: AdaptSettings) -> tuple[Level, np.ndarray]:
    t0 = time.perf_counter()
    space = function_space(mesh, s.order)
    # Mesh-only parts of the residual estimator, once per level for both problems and all modes
    # (bit-identical to computing them in each call).
    if s.estimator != "residual":  # the only estimator; the field stays checked
        raise InvalidInputError("adapt.estimator", f"unknown estimator '{s.estimator}'")
    geo = residual_geometry(space, mesh)
    # κ-free P2 element geometry, once per level for both problems (bit-identical).
    elem_geo = p2_stiffness_geometry(space.nodes[: space.n_vertices], space.vertices) if space.order == 2 else None
    per_problem = []  # for εr, then εr = 1
    kappas = (epsilon_0 * er, epsilon_0 * np.ones_like(er))
    ks = [stiffness_matrix(space, kappa, elem_geo) for kappa in kappas]
    _, phis = unit_potentials_each(ks, space.dirichlet)  # one sparsity pattern: the second takes the first's ordering
    for kappa, k, phi in zip(kappas, ks, phis):
        c = maxwell_matrix(k, phi)
        modes = {}
        for name, w in MODES[c.shape[0]]:
            phi_m = phi @ w
            eta2 = residual_indicators(space, phi_m, kappa, mesh, geo)
            geom = geometry_indicators(space, phi_m, kappa, mesh)
            energy = float(w @ c @ w)  # = |w|² · C_mode
            modes[name] = ((s.safety * eta2 + geom) / energy, float(eta2.sum()), float(geom.sum()))
        per_problem.append((c, modes))
    (c, m_c), (c0, m_c0) = per_problem
    rel = {name: (m_c[name][0].sum(), m_c0[name][0].sum()) for name in m_c}
    marker = sum(m_c[name][0] + m_c0[name][0] for name in m_c)  # relative contributions, all modes
    first = next(iter(m_c))
    lvl = Level(len(mesh.nodes), len(space.nodes), c, c0, m_c[first][1], m_c0[first][1], _estimates(rel), 0.0,
                time.perf_counter() - t0, m_c[first][2], m_c0[first][2], rel_disc=rel, matrices=ks)
    return lvl, marker


def z0_of(level: Level) -> float:
    """Z0 of the Galerkin solution (Neumann walls), used for the change between levels."""
    from scipy.constants import c as c_light

    return 1.0 / (c_light * np.sqrt(level.c[0, 0] * level.c0[0, 0]))


def modal_z(level: Level) -> dict[str, float]:
    """Impedance of each mode of the Galerkin solution: 1/(c0·√(C_m·C0_m))."""
    from scipy.constants import c as c_light

    cm, c0m = mode_capacitances(level.c), mode_capacitances(level.c0)
    return {k: 1.0 / (c_light * np.sqrt(cm[k] * c0m[k])) for k in cm}


def apply_bracket(level: Level, c_walls: np.ndarray, c0_walls: np.ndarray) -> None:
    """Add the side-wall bracket to ``level``: midpoint capacitances, total estimate."""
    level.c_walls, level.c0_walls = c_walls, c0_walls
    n, n0 = mode_capacitances(level.c), mode_capacitances(level.c0)
    d, d0 = mode_capacitances(c_walls), mode_capacitances(c0_walls)
    trunc = {k: (abs(d[k] - n[k]) / (d[k] + n[k]), abs(d0[k] - n0[k]) / (d0[k] + n0[k])) for k in n}  # half gap / midpoint
    level.est_disc = dict(level.est) if level.est_disc is None else level.est_disc
    level.trunc = _estimates(trunc)
    level.rel_trunc = trunc
    level.est = {k: level.est_disc[k] + level.trunc[k] for k in level.est_disc}


Bracket = Callable[[Mesh], tuple[np.ndarray, np.ndarray]]


def _bracket(level: Level, mesh: Mesh, bracket: Bracket, ks: list[sp.csc_matrix]) -> None:
    """Bracket ``level`` on its mesh; a `WallBracket` takes the level's matrices ``ks`` instead of assembling them again."""
    walls = bracket(mesh, ks) if isinstance(bracket, WallBracket) else bracket(mesh)
    apply_bracket(level, *walls)


def evaluate_fixed(mesh: Mesh, problem: Problem2D, s: AdaptSettings, bracket: Bracket) -> Level:
    """One level on a fixed mesh (no refinement), bracketed: the reported C and C0 and the total estimate as
    the adaptive loop computes them on its last level. Used by synthesis on morphed meshes."""
    lvl, _ = _level(mesh, np.array([d.er for d in problem.dielectrics])[mesh.region], s)
    ks, lvl.matrices = lvl.matrices, None
    _bracket(lvl, mesh, bracket, ks)
    return lvl


def node_limit(s: AdaptSettings) -> tuple[int, str]:
    """(limit, its name in warnings): the caller's max_nodes, else the default ceiling."""
    if s.max_nodes is not None:
        return s.max_nodes, "node budget"
    return NODE_CEILING, "default node ceiling"


def _gate(est: dict[str, float]) -> float:
    """The estimate the tolerances apply to: Z0, the larger of Zodd and Zeven for a pair, or for three or four traces
    the largest impedance estimate of a trace alone."""
    if "z0" in est:
        return est["z0"]
    if "z_odd" in est:
        return max(est["z_odd"], est["z_even"])
    return max(v for k, v in est.items() if k.startswith("z_line_"))


TruncationHook = Callable[[Level], tuple[dict[str, tuple[float, float]] | None, str]]


def replace_truncation(level: Level, rel: dict[str, tuple[float, float]], source: str) -> None:
    """Replace the truncation part of a bracketed level by relative capacitance errors ``rel``
    (per mode: (δC/C, δC0/C0)), converted to output estimates like the half-gap."""
    level.trunc_halfgap = level.trunc_halfgap if level.trunc_halfgap is not None else dict(level.trunc)
    level.rel_trunc_halfgap = level.rel_trunc_halfgap if level.rel_trunc_halfgap is not None else level.rel_trunc
    level.trunc = _estimates(rel)
    level.rel_trunc = dict(rel)
    level.est = {k: level.est_disc[k] + level.trunc[k] for k in level.est_disc}
    level.trunc_source = source


def adapt(problem: Problem2D, initial: MeshSettings, s: AdaptSettings, mesh: Mesh | None = None,
          bracket: Bracket | None = None,
          truncation: TruncationHook | None = None, mesh_cache: MeshCache | None = None) -> AdaptResult:
    """Run the adaptive loop on ``problem`` (a single line or a symmetric pair) from an initial gmsh mesh.

    ``mesh_cache``: the analysis's `MeshCache`: the initial mesh of the other symmetry mode
    is reused when the problems differ only in their outer conditions.

    ``bracket(mesh)`` returns (C, C0) with the side walls grounded (adapt/truncation.py); a `WallBracket` is given the
    level's matrices.
    ``truncation(level)``, called on each bracketed level, may replace the half-gap by another
    truncation estimate: it returns (relative capacitance errors per mode, or None to keep the half-gap;
    the name of the estimate used). Without it the loop uses the half-gap.
    """
    t_start = time.perf_counter()
    max_nodes, limit_name = node_limit(s)
    # a retry projected above the limit is not generated: the budget error below, raised earlier
    mesh = mesh if mesh is not None else GmshMesher().mesh(
        problem, initial, max_nodes, "limit" if s.max_nodes is not None else limit_name, cache=mesh_cache)
    if len(mesh.nodes) > max_nodes:
        # No level has run, so there is no estimate to return.
        raise InvalidInputError("settings.budget.max_nodes",
                                f"the initial mesh has {len(mesh.nodes)} nodes, above the "
                                f"{'limit' if s.max_nodes is not None else limit_name} of {max_nodes}")
    er_table = np.array([d.er for d in problem.dielectrics])
    levels: list[Level] = []
    warnings: list[str] = list(mesh.warnings)  # e.g. the generic mesh retry
    refine_s, growth = 0.0, 1.0  # last refinement time and node growth per level
    stop = ""
    while True:
        lvl, marker = _level(mesh, er_table[mesh.region], s)
        ks, lvl.matrices = lvl.matrices, None
        lvl.elapsed_s = time.perf_counter() - t_start
        levels.append(lvl)
        logger.debug("adapt level %d: %d nodes, %d dofs, est %.2e, %.3f s",
                     len(levels), lvl.nodes, lvl.dofs, _gate(lvl.est), lvl.solve_s)
        if s.time_s is not None and len(levels) == 1 and lvl.elapsed_s > s.time_s:
            # The first level always runs; report the overrun instead of refining further.
            if s.time_s > 0:
                warnings.append(f"time budget ({s.time_s:g} s) exceeded on the first level "
                                f"(measured {lvl.elapsed_s:.3f} s)")
            else:  # the caller's budget was already used up (by earlier boxes or modes) when this run started
                warnings.append(f"time budget already used up before this run (overrun {-s.time_s:.3f} s); "
                                f"the first level ran anyway and exceeded it (measured {lvl.elapsed_s:.3f} s)")
            return AdaptResult(levels, mesh, False, warnings, "time")
        if bracket is not None and s.err_tol is not None and _gate(lvl.est) <= s.err_tol:
            _bracket(lvl, mesh, bracket, ks)
            if truncation is not None:
                rel, source = truncation(lvl)
                if rel is not None:
                    replace_truncation(lvl, rel, source)
                else:
                    lvl.trunc_source = source
            if _gate(lvl.trunc) >= s.trunc_fraction * s.err_tol:
                warnings.append(f"side-wall truncation estimate ({_gate(lvl.trunc):.1e}) alone reaches "
                                f"{s.trunc_fraction:g} x the tolerance ({s.err_tol:.1e}); the domain is too small")
                return AdaptResult(levels, mesh, False, warnings, "truncation")
        ks = None  # freed before the next level's factorisations
        if len(levels) >= 2 and s.err_tol is not None and s.param_tol is not None:
            z_new, z_old = modal_z(levels[-1]), modal_z(levels[-2])
            change = max(abs(z_new[k] - z_old[k]) / z_new[k] for k in z_new)
            bracketed = bracket is None or lvl.c_walls is not None
            if bracketed and change < s.param_tol and _gate(lvl.est) <= s.err_tol:
                return AdaptResult(levels, mesh, True, warnings, "converged")
        if s.max_iterations is not None and len(levels) >= s.max_iterations:
            warnings.append(f"iteration budget ({s.max_iterations}) reached before convergence")
            stop = "iterations"
            break
        # Before refining: will the next refinement plus the next level's solve fit? The
        # refinement scales with the node count, the solve with its 1.5 power; growth is the
        # last level's node ratio.
        if s.time_s is not None:
            projected = refine_s * growth + (1 + s.reserve_solves) * lvl.solve_s * growth**_SOLVE_GROWTH
            if time.perf_counter() - t_start + projected > s.time_s:
                warnings.append(f"time budget ({s.time_s:g} s) would be exceeded by the next level")
                stop = "time"
                break
        t_ref = time.perf_counter()
        large = s.large_nodes is not None and lvl.nodes >= s.large_nodes
        new = refine(s.strategy, mesh, dorfler_mark(marker, s.large_theta if large else s.theta), problem, initial,
                     s.large_bisections if large else 1)
        refine_s = time.perf_counter() - t_ref
        growth = len(new.nodes) / lvl.nodes
        if len(new.nodes) > max_nodes:
            warnings.append(f"{limit_name} ({max_nodes}) would be exceeded by the next level ({len(new.nodes)} nodes)")
            stop = "nodes"
            break
        if s.time_s is not None:  # after refining, with the actual node count
            projected = (1 + s.reserve_solves) * lvl.solve_s * growth**_SOLVE_GROWTH
            if time.perf_counter() - t_start + projected > s.time_s:
                warnings.append(f"time budget ({s.time_s:g} s) would be exceeded by the next level")
                stop = "time"
                break
        logger.debug("refine (%s): %d -> %d nodes in %.3f s", s.strategy, lvl.nodes, len(new.nodes), refine_s)
        mesh = new
    return AdaptResult(levels, mesh, False, warnings, stop)
