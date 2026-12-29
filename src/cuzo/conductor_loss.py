r"""Conductor loss: R(f) and L(f) per mode by the interior magnetoquasistatic solve of the conductors (`fem.mqs`).

This module computes R and L of a lossy call's line from the product's geometry, mesher and solve.
`lossy.conductor_part` calls it for every lossy `analyze()` call with conductivities; its R, L and estimates fill
`result-v1`'s points.

**What it does per call:**
* validates the inputs: a lossy request (`structure.solve.frequencies_hz`), a supported family (core-6, coated or
  embedded microstrip, gcpw with a finite ground width; `geometry.conductor.FAMILIES`), the conductivity of the signal
  layer and of every return plane (required, no default);
* builds the half cross-section (`geometry.conductor`), the conductors in metres: this function holds the conductor
  path's one µm → m conversion (`_UM`), as `api.py` does for the lossless analysis;
* meshes it (`mesh.conductor`) on one of two frequency axes: **F-2**, one union mesh designed for the highest point's
  skin depth, or **F-1**, one mesh per point. **The product's call (F-2, E-C) uses two meshes** when the call has points
  below and above `BAND_EDGE_HZ` (100 MHz): the low mesh (the edge's own union design) for the points up to the edge,
  the high mesh (the whole call's) above it; the edge is solved on both and the relative jump of each mode's R and L
  between them (flux-free values) is returned (``bands``). An edge that is not a point of the call is an **auxiliary
  point** (flux-free, level 0 and companion, on both meshes; not reported). Otherwise one mesh: the design of the
  highest point, but of `BAND_EDGE_HZ` when the highest point lies between DC and the edge (the low mesh of a call on
  two meshes; `mesh_top`);
* per point and mode solves with the outer box flux-free (∂A/∂n = 0) and with A = 0, the two bounds of the open line's L
  (as for C in the electrostatic analysis): the reported value is their midpoint, its half-gap the truncation part.
  **The three-point wall set:** when the call holds DC, 1 MHz and 100 MHz, both walls are solved at those points only
  and the flux-free value is reported elsewhere; the truncation term of every point is 1.1 × the largest half-gap of R
  and L over the three (per mode). A call on two meshes that lacks some of the three has them as auxiliary points (the
  low mesh, both walls, level 0 only: they give the half-gaps) when that saves solves (`both_walls_at`). Otherwise both
  walls at every point;
* per mode, on the symmetry half: a single line drives its half trace with i = 1 A and the half plane
  with −i, ∂A/∂n = 0 on the symmetry line; a pair's even mode drives its trace with 1 A and the half plane with −1 A,
  ∂A/∂n = 0 on the symmetry line; its odd mode drives its trace with 1 A, A = 0 on the symmetry line and U = 0 on the
  plane (odd symmetry). Mode impedances: Z_odd = Z11 − Z12, Z_even = Z11 + Z12 (= (P_half + jωW_half) / 1 A²); the
  single line's Z = (P_half + jωW_half) / (2 i²). The pair's matrices R = [[(R_e + R_o)/2, (R_e − R_o)/2], …] and L
  alike;
* the estimates: **E-C, the companion estimate, the product's**:
  two level −1 companions of the level-0 mesh (`mesh.conductor.mesh_companion`, `mesh_even_companion`), solved like
  level 0 (the same walls, every mode): raw(X) = the larger |X_0 − X_c| / |X_0| of the two on the reported values.
  One alone can miss an error: contributions of opposite sign cancel in its difference, and the first leaves some cells
  in a conductor's middle as they are. est(X) = F_X · the largest raw(X) over the point, its two neighbours in the same
  mesh's list and every point of that list within a factor `ENVELOPE_RATIO` of its frequency (DC alone; the high mesh's
  list starts with its own solve of the edge, the low mesh's ends with an auxiliary edge) (`r_envelope`), because the
  difference can change sign, and so be small, at a single point. `COMPANION_F` **F_R = 0.758, F_L = 0.588**, calibrated
  on 40 development cases at 12 frequency points from DC to 40 GHz (the 12-point grid below). A mesh one of whose
  companions cannot be built (gmsh, or the bound on a conductor's largest angle), or which was accepted only at a retry
  of other sizes, returns its points' values with the estimates null and a warning. A companion's field angle refuses
  nothing: below 10° the points keep their estimates and the call warns (`COMPANION_ANGLE_WARNING`), naming the angle. No floor is set; the estimates were
  checked on unseen cases with companion angles 1.72 – 9.79° and largest field angles up to 169.1°, with few cases below
  5° and at 10 GHz and above, none below 1.72°. Two companions per mesh of the product's call; F-1: two per point. Level
  0 only.
  **Support**: where a point f of the product's call has no other point of its mesh's list at a factor 2 to 10/3 below
  it (f >= 2 MHz) or above it (2 f up to the mesh's design frequency), the missing points are added as auxiliary points
  on the same mesh (`support_points`; flux-free, level 0 and companions, not reported) and enter the envelopes. None on
  the 12-point grid. When the time budget stops the call before a point's support is solved, a warning names the point.
  **E-R**, the residual estimate (`adapt.mqs_estimator`, raw, F_RL = 1) on the flux-free solve, and **E-2L**, the
  two-level estimate (the value at level L + 1 with est = |x_{L+1} − x_L| / (r − 1), r = 2), are kept for studies; the
  product's call does not evaluate E-R.

**A general line** (a pair of two widths, three or four traces, a broadside pair; `geometry.conductor.general_section`):
the whole section, no symmetry line. Per box condition one solve per trace k: I_k = 1 A, every other trace 0 A, the
return conductor −1 A; Z_jk = U_j − U_return of solve k (the series impedance per unit length), its diagonal P + jωW
of solve k, symmetric to round-off (the average of Z and Zᵀ is taken); R = Re Z, L = Im Z / ω, and at DC L_jk = A_jᵀKA_k
from the real potentials. From Z every excitation w ∈ {e_k} ∪ {e_j ± e_k} gives a mode X_w = wᵀXw / wᵀw (`ModeSpec`
with ``weights``; for two traces e_1 − e_2 and e_1 + e_2 are named odd and even), so the walls' midpoint, half-gaps,
the joint term and E-C's companion estimate with its envelope apply per mode unchanged; `matrices`,
`matrix_estimates` and `matrix_truncation` take the entries back by X_jk = (X_{e_j+e_k} − X_{e_j−e_k}) / 2 and the
pair's sum rule. The face shares (and the corner zones) of a mode are the losses of its combined solution Σ w_k·sol_k,
wᵀQw / wᵀw with Q_jk = σ·area/12 · Re(w̄_jᵀ M w_k) per triangle. E-R is not defined there.

**The return-width mark, on request** (``width_check``; off by default because of its time cost; off, every point reads
`not_checked`): after the estimates, the product's call solves its points again, from the lowest upward, on the section
with every return plane's width doubled (`prepare_wide`; the same mesh design rules, walls and level 0; no companion:
the wide solve takes the narrow one's estimates, est_2W = est_W), marks R and L per mode (`width_marks`) and stops at
the first point where no mode's R or L changes by more than `WIDTH_TOL`; the points above read `not_checked`; a 2W mesh
that cannot be built, or whose nodes exceed the node limit, stops it the same way, from the first point that needs it,
with a warning. Its time is returned apart (`width_s`, `width_mesh_s`; each point's 2W solves also in its `wall_s`).
**The coplanar ground's width mark**: on a line with
coplanar grounds (gcpw) and with ``width_check``, after the return-width mark, the same rule on the section with every
coplanar ground's width doubled outward and the plane unchanged (`prepare_wide_ground`): per mode `ground_width`
(`depends_on_ground_width`, `ground_width_dependence_not_resolved`, `not_flagged`, `not_checked`) and
`ground_width_change`, per point `ground_width_checked`, its own stop (a wider-ground mesh that cannot be built stops it
as for the return planes) and its time apart (`ground_width_s`, `ground_width_mesh_s`); not run (every point
`not_checked`, with a warning) where the doubled ground would pass the plane's end. Absent on other lines.

**BLAS threads**: the whole call runs with the BLAS libraries limited to one thread
(`threadpoolctl.threadpool_limits(1, user_api="blas")`), restored on return. At the default threads (8 on the
development PC) the sparse factorisation took 2.69 × as long, with the values equal to round-off; the timings of the
product's call are measured with one thread. The limit is process-wide while it holds, which agrees with one solve at a
time per process. OpenMP is not touched.

**Limits**: every mesh against a node limit (``max_nodes``, else `NODE_CEILING`): a level above the call's lower level
is projected first and not built when the projection exceeds it (`NodeLimitError`), and every built mesh above it raises
`InvalidInputError` (a widened mesh of the width checks above it stops that check instead); a time budget ``time_s`` (no
default: none) checked before each point (an auxiliary one too) after the call's first, after which the points done are
returned with ``complete`` false (when a point of the call is missing) and a warning (``complete`` is true when every
point was computed; it is named apart from `result-v1`'s accuracy flag ``converged``; `lossy.py` maps a point not
computed to ``converged`` false).

**Timers:** ``wall_s`` of the call; ``mesh_s`` the sum of every mesh's own time; ``shared_mesh_s`` (F-2) the shared
meshes and their assembly, built before the point loop; a point's ``wall_s`` its own solves (and, with F-1, its own
meshes and their assembly). The points' times, ``shared_mesh_s`` and, in a call with auxiliary points, their
``auxiliary["wall_s"]`` add up to the call's wall less the input checks and the summary.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
from scipy.constants import mu_0
from threadpoolctl import threadpool_limits

from cuzo.adapt.mqs_estimator import eta2, relative
from cuzo.errors import InvalidInputError, NodeLimitError, UnsupportedStructureError
from cuzo.fem.mqs import assemble, solve
from cuzo.geometry.conductor import LineSection, check_thickness, conductivities, general_section, line_section
from cuzo.geometry.families import resolve
from cuzo.geometry.loss import return_planes
from cuzo.geometry.stackup import validate_stackup
from cuzo.geometry.structure import validate_structure
from cuzo.errors import MeshError
from cuzo.mesh.conductor import (COMPANION_MIN_ANGLE_DEG, N_FAR, ConductorMesh, Design, design_for, design_union,
                                      mesh_companion, mesh_even_companion, mesh_section, refuse_above, with_aids)

logger = logging.getLogger(__name__)

_UM = 1e-6  # m per µm: the conductor path's one unit conversion
AXES = ("F-2", "F-1")
WALLS = ("neumann", "dirichlet")  # both box conditions: the midpoint is reported, the half-gap is its truncation part
FLUX_FREE = ("neumann",)  # the flux-free wall alone (the points outside the three-point wall set)
# The two-mesh split of the product's call: points up to the edge are solved on the mesh of the edge's skin depth,
# points above on the call's highest point's; the edge on both, as an auxiliary point when it is not a point of the
# call. The edge lies at 100 MHz; an edge at 1 GHz left the estimates' coverage below 90 %.
BAND_EDGE_HZ = 1e8
# The three-point wall set: both walls at these points only (`both_walls_at`); the truncation term TRUNC_FACTOR × their
# joint half-gap. On the 40 development cases, solved with both walls at every point, the largest ratio of a point's
# wall movement to the joint half-gap was 1.069 on the 12-point grid and 1.072 on 24 log-spaced points off it, both
# below 1.1.
WALL_SET_HZ = (0.0, 1e6, 1e8)
TRUNC_FACTOR = 1.1
# The envelope takes every point of the same mesh's list within this frequency ratio: the largest ratio between
# neighbouring points of the 12-point grid (DC, 1, 3, 10, 30, 100, 300 MHz, 1, 3, 10, 20, 40 GHz) inside one mesh (3 to
# 10), so on the grid the window is the two list neighbours; the tolerance is for points given as decimal numbers.
ENVELOPE_RATIO = 10.0 / 3.0
ENVELOPE_REL_TOL = 1e-9
# Support of the estimates: a point is asked for another point of its mesh's list at a factor SUPPORT_RATIO_MIN to
# ENVELOPE_RATIO below and above it; both are the smallest and largest ratio between neighbouring points of the 12-point
# grid inside one mesh. Below is not asked under 2 MHz: 1 MHz is the grid's lowest point.
SUPPORT_RATIO_MIN = 2.0
SUPPORT_LOWEST_HZ = 2e6
ESTIMATORS = ("E-C", "E-R", "E-2L")
# E-C's factors (est(X) = F_X · the raw's envelope), **calibrated** on the first companion's raw, L's without the
# envelope, on 40 development cases at the 12-point grid's points against finer meshes (F-1, levels 0–2, both walls): 1.1 (a design margin) × the
# largest error / raw over the comparisons of the quantity whose error is at least the reference's own uncertainty,
# pooled over families, modes and bands. R: 0.6887 (a coupled surface microstrip, odd mode, 300 MHz); L: 0.5343 (a
# single trapezoidal offset stripline, 300 MHz). With the second companion and L's envelope the same rule on the same
# cases needs 0.628 and 0.582: the factors stand.
COMPANION_F = {"R": 0.7575811261249529, "L": 0.5877697274677075}
# Whether COMPANION_F is calibrated for the estimate as it is now.
COMPANION_CALIBRATED = True
# One mesh across the call's frequencies (the setting one_mesh): E-C's factors for that call, **calibrated** by the rule
# of the two-mesh factors (1.1 × the largest error / raw over the comparisons whose error is at least the reference's
# uncertainty; a comparison whose error and raw estimate are both below 1e-9, round-off, sets none) against
# finite-element R and L of six lines (single and coupled microstrip and stripline, rectangular and trapezoidal traces),
# DC – 40 GHz (fitted), rounded up. R: 0.48248 (a single stripline, 300 kHz); L: 0.74997 (a coupled stripline, odd
# mode, DC). With the second companion and L's envelope the same rule needs 0.4823 and 0.734.
ONE_MESH_F = {"R": 0.4825, "L": 0.750}
ONE_MESH_CALIBRATED = True
COMPANION_WARNING = ("conductor loss: the error estimate's coarse companion mesh could not be built ({why}); R and L of "
                     "the points solved with it are reported without estimates")
# A companion whose field region's smallest angle lies below COMPANION_MIN_ANGLE_DEG is used, with this warning once per
# such mesh; the module docstring states the angles on which such estimates were checked.
COMPANION_ANGLE_WARNING = ("conductor loss: the error estimate's companion mesh has a smallest field angle of "
                           "{angle:.2f}°, below {bound:g}°; R and L of the points solved with it carry their estimates")
RETRY_WARNING = ("conductor loss: a conductor mesh needed a retry (its field region was meshed coarser or finer than "
                 "designed, for its angles); R and L of the points solved on it are reported without estimates")
SUPPORT_WARNING = ("conductor loss: the time budget of {budget:g} s ran out before the error estimate's extra frequency "
                   "points were solved; the estimates of R at {points} Hz rest on fewer points")
# The return-width mark: each point of the product's call, from the lowest upward, is solved again with every return
# plane's width doubled (WIDTH_FACTOR); R or L is marked where it changes by more than WIDTH_TOL (a relative change of
# 1 %) and by more than the two solves' estimates (est_2W = est_W), "not resolved" where only by more than WIDTH_TOL;
# the check stops at the first point where no mode's R or L changes by more than WIDTH_TOL, on the assumption that the
# dependence falls as f rises.
WIDTH_FACTOR = 2.0
WIDTH_TOL = 1e-2
WIDTH_DEPENDS, WIDTH_NOT_RESOLVED, WIDTH_NOT_FLAGGED, WIDTH_NOT_CHECKED = (
    "depends_on_return_width", "width_dependence_not_resolved", "not_flagged", "not_checked")
WIDTH_WARNING = ("conductor loss: the time budget ran out during the return-width check; the points from {f:g} Hz up are "
                 "marked not_checked")
# The coplanar ground's width mark: on a line with coplanar grounds (gcpw), the same rule as the return-width mark with
# every coplanar ground's width doubled outward (WIDTH_FACTOR; its gap-facing face kept) and the return plane unchanged,
# after the return-width mark and with its own marks, fields and stop; on request with it (``width_check``). Where the
# doubled ground would reach beyond the plane's end the check is not run: every point reads not_checked, with
# GROUND_BEYOND_WARNING. Its fields are absent on a line without coplanar grounds.
GROUND_DEPENDS, GROUND_NOT_RESOLVED = "depends_on_ground_width", "ground_width_dependence_not_resolved"
# A widened section whose mesh cannot be built: the check stops there and the points from the first one that needs that
# mesh up read not_checked, with a self-contained warning; the call that computes without the check never raises because
# of it. An inconsistent piece assignment (stage "conductor") stays an error, as for the companion.
WIDTH_MESH_WARNING = ("conductor loss: the return-width check stopped at {f:g} Hz, since the conductor-loss mesh of the "
                      "section with every return plane twice as wide could not be used ({why}); the points from {f:g} Hz "
                      "up are marked not_checked")
# The node limit on a widened mesh: the check stops there as for a mesh that cannot be built; an
# optional check never turns a call that computes into an error. Its reason in the warning:
WIDE_NODES_WHY = "its mesh has {n} nodes, above the node limit {limit}"
GROUND_MESH_WARNING = ("conductor loss: the coplanar-ground-width check stopped at {f:g} Hz, since the conductor-loss mesh "
                       "of the section with every coplanar ground twice as wide could not be used ({why}); the points "
                       "from {f:g} Hz up are marked not_checked")
GROUND_WARNING = ("conductor loss: the time budget ran out during the coplanar-ground-width check; the points from {f:g} "
                  "Hz up are marked not_checked")
GROUND_BEYOND_WARNING = ("conductor loss: the coplanar-ground-width check was not run, since a coplanar ground of twice "
                         "its width ({w2:g} µm) would reach beyond the end of the return plane ({W:g} µm wide); every "
                         "point's ground_width marks read not_checked")
# The node limit of every conductor mesh when the caller sets none: the product's default node ceiling (200 000
# vertices). It lies below gmsh's failure size (meshes expected at ≥ 364 000 nodes); the largest conductor meshes
# measured, 327 199 nodes, peaked at 1.23 GB, so the limit is not set by memory here.
NODE_CEILING = 200_000
# Level L + 1 projected as 4 × level L's nodes before it is built: the level definition (every interval halved,
# mesh.conductor's docstring); measured 3.39–4.11 on 104 level pairs, so a projection can fall short by
# about 3 %; every mesh's own count is checked after it is built.
LEVEL_NODE_RATIO = 4


@dataclass(frozen=True)
class ModeSpec:
    name: str
    currents: dict[int, float | None]
    odd: bool  # A = 0 on the symmetry line
    i2: float  # Σ|I|² of the full line per unit drive in the half (Z = (P_half + jωW_half) / i2)
    weights: tuple[float, ...] | None = None  # a general line: the excitation w over the traces (X_w = wᵀXw / wᵀw)


def skin_depth(f_hz: float, sigma: float) -> float:
    """δ = 1 / √(π f μ0 σ) (m); inf at DC."""
    return math.inf if f_hz == 0 else 1.0 / math.sqrt(math.pi * f_hz * mu_0 * sigma)


def conductor_layers(st, r) -> tuple[str, ...]:
    """The copper layers besides the signal layer whose conductivity the solve needs: a broadside pair's second trace
    layer, then the return planes."""
    return (*((st.broadside_layer,) if r.family == "broadside_sl" else ()), *r.plane_ids)


def prepare(stackup: dict, structure: dict, whole: bool = False) -> tuple[LineSection, tuple[float, ...]]:
    """The line's section and the call's frequencies. ``whole``: a symmetric pair drawn whole, as a general line."""
    st = validate_structure(structure)
    if not st.frequencies_hz:
        raise InvalidInputError("structure.solve.frequencies_hz", "conductor loss needs a lossy request")
    layers = validate_stackup(stackup)
    r = resolve(layers, st)
    planes = return_planes(st, r, layers)
    sig = conductivities(stackup, st.signal_layer, conductor_layers(st, r))
    check_thickness(stackup, (st.signal_layer, *conductor_layers(st, r)))
    draw = general_section if whole else line_section
    return draw(r, planes, sig, st.signal_layer, _UM), tuple(st.frequencies_hz)


def prepare_wide(stackup: dict, structure: dict, factor: float = WIDTH_FACTOR) -> LineSection:
    """`prepare`'s section with every return plane's width (as the product resolves it: given or by the default rule)
    multiplied by ``factor``; the box follows its rule from the new width. Nothing else changes (the return-width
    mark)."""
    st = validate_structure(structure)
    layers = validate_stackup(stackup)
    r = resolve(layers, st)
    planes = [{**q, "width": factor * q["width"]} for q in return_planes(st, r, layers)]
    sig = conductivities(stackup, st.signal_layer, conductor_layers(st, r))
    return line_section(r, planes, sig, st.signal_layer, _UM)


def prepare_wide_ground(stackup: dict, structure: dict,
                        factor: float = WIDTH_FACTOR) -> tuple[LineSection | None, str | None]:
    """`prepare`'s section of a line with coplanar grounds with every coplanar ground's width ``w_gnd`` multiplied by
    ``factor`` outward (its gap-facing face kept), the return plane as `prepare` resolves it for the given ``w_gnd``
    (its width and the box unchanged); nothing else changes (the ground-width mark). (None, the warning) where the wider
    ground's outer edge would reach beyond the plane's end."""
    st = validate_structure(structure)
    layers = validate_stackup(stackup)
    r = resolve(layers, st)
    planes = return_planes(st, r, layers)
    w2 = factor * r.w_gnd
    outer = (r.s / 2 + r.w if r.s is not None else r.w / 2) + r.g + w2  # µm, from the symmetry line
    width = min(p["width"] for p in planes)
    if outer > width / 2:
        return None, GROUND_BEYOND_WARNING.format(w2=w2, W=width)
    sig = conductivities(stackup, st.signal_layer, r.plane_ids)
    return line_section(replace(r, w_gnd=w2), planes, sig, st.signal_layer, _UM), None


def width_marks(change: float, est_w: float | None, est_2w: float | None,
                names: tuple[str, str] = (WIDTH_DEPENDS, WIDTH_NOT_RESOLVED)) -> str:
    """The width mark of one quantity at one checked point: change = |x_2W − x_W| / |x_W|, est the two solves'
    relative estimates (None: missing, then a change above WIDTH_TOL cannot be told from the mesh error). ``names``: the
    mark's "depends" and "not resolved" values (the plane's by default; the ground's `GROUND_DEPENDS`,
    `GROUND_NOT_RESOLVED`)."""
    if change <= WIDTH_TOL:
        return WIDTH_NOT_FLAGGED
    if est_w is None or est_2w is None or change <= est_w + est_2w:
        return names[1]
    return names[0]


def general_specs(n: int) -> list[ModeSpec]:
    """A general line's excitation modes: each trace alone (line_k), and each pair of traces in phase and in
    antiphase (j+k, j-k; for two traces even and odd), 1-based."""
    def unit(*pairs):
        w = [0.0] * n
        for k, v in pairs:
            w[k] = v
        return tuple(w)

    out = [ModeSpec(f"line_{k + 1}", {}, False, 1.0, unit((k, 1.0))) for k in range(n)]
    for j in range(n):
        for k in range(j + 1, n):
            plus, minus = (("even", "odd") if n == 2 else (f"{j + 1}+{k + 1}", f"{j + 1}-{k + 1}"))
            out += [ModeSpec(plus, {}, False, 1.0, unit((j, 1.0), (k, 1.0))),
                    ModeSpec(minus, {}, False, 1.0, unit((j, 1.0), (k, -1.0)))]
    return out


def pair_names(n: int, j: int, k: int) -> tuple[str, str]:
    """The in-phase and antiphase excitation modes of traces j < k (0-based)."""
    return ("even", "odd") if n == 2 else (f"{j + 1}+{k + 1}", f"{j + 1}-{k + 1}")


def mode_specs(ls: LineSection) -> list[ModeSpec]:
    if ls.general:
        return general_specs(ls.n)
    if ls.pair:
        return [ModeSpec("odd", {0: 1.0, 1: None}, True, 1.0), ModeSpec("even", {0: 1.0, 1: -1.0}, False, 1.0)]
    return [ModeSpec("single", {0: 1.0, 1: -1.0}, False, 2.0)]


def design_at(ls: LineSection, f_hz: float) -> Design:
    return design_for(skin_depth(f_hz, max(ls.sigma.values())), ls.d_min, ls.box_half_side / N_FAR)


def design_all(ls: LineSection, freqs: tuple[float, ...]) -> Design:
    d = skin_depth(max(freqs), max(ls.sigma.values()))
    if not math.isfinite(d):
        return design_at(ls, 0.0)
    return design_union(d, ls.d_min, ls.box_half_side / N_FAR)


def solve_point(ls: LineSection, mesh: ConductorMesh, asm, f_hz: float, specs: list[ModeSpec],
                with_er: bool = True, walls: tuple[str, ...] = WALLS, faces: dict | None = None) -> dict:
    """Every mode at one frequency on one mesh: the box conditions in ``walls``, E-R on the flux-free one. Both walls:
    the midpoint and the half-gap. The flux-free wall alone (`FLUX_FREE`): its values as R and L, and no half-gap
    (None: R_dirichlet, L_dirichlet, half_gap and trunc). ``faces`` (`face_geometry` of this mesh, the face
    shares): per mode also "P", each face's loss, the mean over the walls solved; None: not computed. With its "zones"
    (`corner_zones`, the corner term) per mode also "Z", each zoned corner's loss, the mean over the walls solved."""
    t0 = time.perf_counter()
    omega = 2.0 * math.pi * f_hz
    corner = int(mesh.box_nodes[np.argmax(mesh.p[mesh.box_nodes, 0] + mesh.p[mesh.box_nodes, 1])])
    if ls.general:
        return _solve_general(ls, mesh, asm, omega, specs, walls, faces, corner, t0)
    out = {}
    er_s = 0.0
    for sp_ in specs:
        vals = {}
        p_walls = []
        z_walls = []
        for wall in walls:
            fixed = []
            if sp_.odd:
                fixed.append(mesh.sym_nodes)
            if wall == "dirichlet":
                fixed.append(mesh.box_nodes)
            dirichlet = np.unique(np.concatenate(fixed)) if fixed else None
            sol = solve(asm, omega, sp_.currents, dirichlet=dirichlet, pin=None if dirichlet is not None else corner)
            r, l = sol.power / sp_.i2, sol.energy / sp_.i2
            v = {"R": r, "L": l, "indicator": sol.indicator}
            if faces is not None:
                p_walls.append(face_losses(asm, faces, sol, omega, sp_.i2))
                if faces.get("zones") is not None:
                    z_walls.append(zone_losses(asm, faces, sol, omega, sp_.i2))
            if wall == "neumann" and with_er:
                te = time.perf_counter()
                e2 = eta2(asm, sol, dirichlet)
                er_s += time.perf_counter() - te
                v["eta2"] = e2
                v["est_R"], v["est_L"] = relative(e2 / sp_.i2, omega, r, l, 1.0)
            vals[wall] = v
        n, d = vals["neumann"], vals.get("dirichlet")
        two = d is not None
        gap = {k: abs(n[k] - d[k]) / (n[k] + d[k]) if two else None for k in ("R", "L")}
        out[sp_.name] = {
            "R": 0.5 * (n["R"] + d["R"]) if two else n["R"], "L": 0.5 * (n["L"] + d["L"]) if two else n["L"],
            "trunc_R": gap["R"], "trunc_L": gap["L"], "half_gap_R": gap["R"], "half_gap_L": gap["L"],
            "R_neumann": n["R"], "L_neumann": n["L"],
            "R_dirichlet": d["R"] if two else None, "L_dirichlet": d["L"] if two else None,
            "indicator": max(n["indicator"], d["indicator"]) if two else n["indicator"],
            **({"est_R_ER": n["est_R"], "est_L_ER": n["est_L"]} if with_er else {}),
            **({"P": np.mean(p_walls, axis=0).tolist()} if faces is not None else {}),
            **({"Z": np.mean(z_walls, axis=0).tolist()} if z_walls else {}),
        }
    out["_solve_s"] = time.perf_counter() - t0  # both walls, every mode, E-R included
    out["_er_s"] = er_s  # of which E-R
    return out


def general_matrices(ls: LineSection, asm, omega: float, dirichlet: np.ndarray | None, corner: int,
                     faces: dict | None = None) -> tuple[np.ndarray, np.ndarray, float, dict[str, np.ndarray]]:
    """A general line's R and L (n × n, per unit length) under one box condition from its n unit-current solves, the
    largest indicator of the solves and, with ``faces`` (`face_geometry`), the losses per face "P" and per corner zone
    "Z" as bilinear forms (faces × n × n; `_bilinear_losses`)."""
    n = ls.n
    sols = []
    for k in range(n):
        cur = {j: (1.0 if j == k else 0.0) for j in range(n)}
        cur[n] = -1.0
        sols.append(solve(asm, omega, cur, dirichlet=dirichlet, pin=None if dirichlet is not None else corner))
    z = np.array([[sols[k].U[j] - sols[k].U[n] for k in range(n)] for j in range(n)])
    for k in range(n):  # the diagonal from the energy identity, U_k − U_n = P + jωW of solve k
        z[k, k] = sols[k].power + 1j * omega * sols[k].energy
    z = 0.5 * (z + z.T)
    if omega > 0:
        r, l = z.real, z.imag / omega
    else:  # DC: the co-energy's bilinear form of the real potentials
        a = np.array([np.real(s.A) for s in sols])
        r = z.real
        l = a @ (asm.K @ a.T)
        l = 0.5 * (l + l.T)
    shares = {}
    if faces is not None:
        q = _bilinear_losses(asm, faces, sols, omega)
        shares["P"] = np.array([[np.bincount(faces["eface"], q[:, j, k], faces["n"]) for k in range(n)]
                                for j in range(n)]).transpose(2, 0, 1)
        if faces.get("zones") is not None:
            shares["Z"] = np.array([q[m].sum(axis=0) for m in faces["zones"]])
    return r, l, max(s.indicator for s in sols), shares


def _solve_general(ls: LineSection, mesh, asm, omega: float, specs: list[ModeSpec], walls: tuple[str, ...],
                   faces: dict | None, corner: int, t0: float) -> dict:
    """`solve_point` of a general line: the unit-current solves per wall, then every excitation mode from R and L."""
    per_wall = {wall: general_matrices(ls, asm, omega, mesh.box_nodes if wall == "dirichlet" else None, corner, faces)
                for wall in walls}
    out = {}
    for sp_ in specs:
        w = np.array(sp_.weights)
        vals = {wall: {"R": float(w @ r @ w / (w @ w)), "L": float(w @ l @ w / (w @ w)), "indicator": ind}
                for wall, (r, l, ind, _) in per_wall.items()}
        n, d = vals["neumann"], vals.get("dirichlet")
        two = d is not None
        gap = {k: abs(n[k] - d[k]) / (n[k] + d[k]) if two else None for k in ("R", "L")}
        out[sp_.name] = {
            "R": 0.5 * (n["R"] + d["R"]) if two else n["R"], "L": 0.5 * (n["L"] + d["L"]) if two else n["L"],
            "trunc_R": gap["R"], "trunc_L": gap["L"], "half_gap_R": gap["R"], "half_gap_L": gap["L"],
            "R_neumann": n["R"], "L_neumann": n["L"],
            "R_dirichlet": d["R"] if two else None, "L_dirichlet": d["L"] if two else None,
            "indicator": max(n["indicator"], d["indicator"]) if two else n["indicator"],
            "est_R_ER": None, "est_L_ER": None,
            **{key: np.mean([np.einsum("ijk,j,k->i", v[3][key], w, w) / (w @ w) for v in per_wall.values()],
                            axis=0).tolist() for key in next(iter(per_wall.values()))[3]},
        }
    out["_solve_s"] = time.perf_counter() - t0
    out["_er_s"] = 0.0
    return out


# ------------------------------------------------------------------------------------------------ the face shares
# The section's ohmic loss assigned to its physical faces, the P_i of form P (`roughness.form_p`), the mean over the
# walls solved. Each conductor triangle's loss goes to the nearest physical face of its own
# conductor (distance from its centroid to the face's segment), so a corner region is split by the bisector.

def section_grounds(sec) -> set[int]:
    """The positions in ``sec.conductors`` of a coplanar line's grounds: a conductor that is not a signal trace and
    whose height range overlaps the traces' (it lies on the signal layer; a return plane lies beyond a dielectric
    layer)."""
    ys = [p[1] for q in sec.conductors if q.signal for p in q.vertices]
    lo, hi = min(ys), max(ys)
    return {j for j, q in enumerate(sec.conductors)
            if not q.signal and min(p[1] for p in q.vertices) < hi and max(p[1] for p in q.vertices) > lo}


def section_faces(sec) -> list[dict]:
    """The section's physical faces in order (conductor by conductor as the section lists them; edges k = 0 … 3 that are
    physical faces): the conductor index, its position in the section's list ("quad"), the end points (m) and the face's
    kind: a signal conductor's "trace_bottom", "trace_top" or "trace_sides" by its inward normal; a coplanar ground's
    (`section_grounds`) "ground_bottom" or "ground_top" by its inward normal as a trace's, else "ground_end" (its far
    end: the face whose middle lies farthest from the traces' centre across the section) or "ground_gap" (its face
    toward the trace); another conductor's "plane_facing" (its outward normal points at the traces' centre and it is
    that conductor's face nearest it) or "plane_other"."""
    sig = [q for q in sec.conductors if q.signal]
    c = np.mean([np.mean(np.asarray(q.vertices, dtype=float), axis=0) for q in sig], axis=0)
    grounds = section_grounds(sec)
    out = []
    for j, q in enumerate(sec.conductors):
        v = np.asarray(q.vertices, dtype=float)
        d = np.roll(v, -1, axis=0) - v
        n_in = np.stack([-d[:, 1], d[:, 0]], axis=1)
        n_in = n_in / np.linalg.norm(n_in, axis=1)[:, None]
        far = None
        if j in grounds:
            far = max((kk for kk in range(4) if q.physical[kk]),
                      key=lambda kk: abs((v[kk][0] + v[(kk + 1) % 4][0]) / 2 - c[0]))
        for k in range(4):
            if not q.physical[k]:
                continue
            a, b = v[k], v[(k + 1) % 4]
            n = n_in[k]
            if q.signal:
                cls = ("trace_bottom" if n[1] > 0 else "trace_top") if abs(n[1]) >= abs(n[0]) else "trace_sides"
            elif j in grounds:
                cls = (("ground_bottom" if n[1] > 0 else "ground_top") if abs(n[1]) >= abs(n[0])
                       else "ground_end" if k == far else "ground_gap")
            else:
                mid = (a + b) / 2
                dist = {kk: float(np.linalg.norm((v[kk] + v[(kk + 1) % 4]) / 2 - c)) for kk in range(4) if q.physical[kk]}
                cls = "plane_facing" if (-n) @ (c - mid) > 0 and k == min(dist, key=dist.get) else "plane_other"
            out.append({"cond": int(q.index), "quad": j, "a": a, "b": b, "cls": cls})
    return out


def _seg_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    tt = np.clip(((pts - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return np.linalg.norm(pts - (a + tt[:, None] * ab), axis=1)


def face_geometry(asm, faces: list[dict]) -> dict:
    """Each conductor triangle's face: the nearest physical face of its own conductor (centroid to segment)."""
    cw = np.flatnonzero(asm.region >= 0)
    cen = asm.p[asm.t[cw]].mean(axis=1)
    dist = np.stack([_seg_dist(cen, f["a"], f["b"]) for f in faces], axis=1)
    own = np.stack([asm.region[cw] == f["cond"] for f in faces], axis=1)
    dist[~own] = np.inf
    return {"cw": cw, "eface": np.argmin(dist, axis=1), "n": len(faces), "fquad": np.array([f["quad"] for f in faces])}


def _element_losses(asm, geo: dict, sol, omega: float) -> np.ndarray:
    """Each conductor triangle's ohmic loss (W/m at the solve's drive): σ·area/12 · Re(w̄ᵀ M w), w = −jωA + U at its
    nodes, M = 1 + I (the P1 mass matrix × 12 / area)."""
    cw = geo["cw"]
    reg = asm.region[cw]
    lut = np.zeros(int(reg.max()) + 1, dtype=complex)  # U by conductor region (a lookup table, no per-triangle loop)
    for k, u in sol.U.items():
        if 0 <= k < len(lut):
            lut[k] = u
    u_el = lut[reg]
    wv = -1j * omega * sol.A[asm.t[cw]] + u_el[:, None]
    me = (np.ones((3, 3)) + np.eye(3))[None]
    return asm.sigma_el[cw] * asm.area[cw] / 12 * np.real(np.einsum("ei,eij,ej->e", np.conj(wv), me, wv))


def _bilinear_losses(asm, geo: dict, sols: list, omega: float) -> np.ndarray:
    """`_element_losses` of every real combination Σ w_k·sols_k as a form: per conductor triangle the symmetric n × n
    matrix Q with loss wᵀQw, Q_jk = σ·area/12 · Re(w̄_jᵀ M w_k)."""
    cw = geo["cw"]
    reg = asm.region[cw]
    wv = np.empty((len(sols), len(cw), 3), dtype=complex)
    for i, sol in enumerate(sols):
        lut = np.zeros(int(reg.max()) + 1, dtype=complex)
        for k, u in sol.U.items():
            if 0 <= k < len(lut):
                lut[k] = u
        wv[i] = -1j * omega * sol.A[asm.t[cw]] + lut[reg][:, None]
    mw = wv + wv.sum(axis=2, keepdims=True)  # M·w with M = 1 + I
    q = np.real(np.einsum("jei,kei->ejk", np.conj(wv), mw))
    return (asm.sigma_el[cw] * asm.area[cw] / 12)[:, None, None] * q


def face_losses(asm, geo: dict, sol, omega: float, i2: float) -> np.ndarray:
    """Per face, the ohmic loss of its conductor triangles per unit drive (W/m per A², as R) (`_element_losses`)."""
    return np.bincount(geo["eface"], _element_losses(asm, geo, sol, omega) / i2, geo["n"])


# ------------------------------------------------------------------------------------------------ the corner zones
# The loss near each corner of a signal trace, for the rough path's corner term (`roughness`). A conductor triangle
# belongs to the zone of a corner when it lies in that corner's trace, that corner is the trace's nearest corner to its
# centroid, and its centroid lies within the zone radius of the corner; the loss per triangle is the face shares'
# (`_element_losses`). The zones are built as in the study that fitted the corner term's constants, so the fitted values
# apply to them.

def section_corners(sec, faces: list[dict]) -> list[dict]:
    """The signal traces' corners: each vertex where two physical faces of one signal conductor meet (``faces`` as
    `section_faces` gives them); and a coplanar ground's two corners beside the gap, where its gap face meets its top
    and bottom faces, named "ground_bottom_gap" and "ground_top_gap" (none at its far end). Per corner: the conductor
    ("cond"), the vertex (m, "xy"), the two faces' indices in ``faces`` ("faces") and kinds ("cls"), the interior angle
    θ (degrees; atan2(|u × v|, u · v), u and v along the two faces away from the vertex), and a name: "bottom" or "top"
    (the vertex below or above the trace's centre; the section draws the first reference plane below the trace) with
    "outer" for the trace's corner farthest from the axis and "inner" for the other. A whole section names them by
    trace and side, "line_1_bottom_left" …, and the grounds' "ground_left_bottom_gap" …. By position and faces, not by
    the faces' kinds (at a 45° side the kind is "trace_top" or "trace_bottom")."""
    out = []
    sig = [q for q in sec.conductors if q.signal]
    whole = not sec.symmetric
    for q in sig:
        v = np.asarray(q.vertices, dtype=float)
        yc = float(np.mean(v[:, 1]))
        idx = {}
        for i, f in enumerate(faces):
            if f["cond"] == int(q.index):
                k = next(k for k in range(4) if np.array_equal(v[k], f["a"]) and np.array_equal(v[(k + 1) % 4], f["b"]))
                idx[k] = i
        here = []
        for k in range(4):
            km = (k - 1) % 4
            if km in idx and k in idx:
                u, w = v[km] - v[k], v[(k + 1) % 4] - v[k]
                ang = math.degrees(math.atan2(abs(u[0] * w[1] - u[1] * w[0]), u[0] * w[0] + u[1] * w[1]))
                ia, ib = idx[km], idx[k]
                cls = [faces[ia]["cls"], faces[ib]["cls"]]
                here.append({"cond": int(q.index), "xy": [float(v[k][0]), float(v[k][1])], "faces": [ia, ib], "cls": cls,
                             "angle_deg": ang, "bt": "bottom" if v[k][1] < yc else "top"})
        for bt in ("bottom", "top"):
            cs = sorted((c for c in here if c["bt"] == bt), key=lambda c: c["xy"][0] if whole else abs(c["xy"][0]))
            for j, c in enumerate(cs):
                if whole:
                    c["name"] = f"line_{c['cond'] + 1}_{bt}_{'left' if j == 0 else 'right'}"
                    continue
                c["name"] = f"{bt}_{'outer' if j == len(cs) - 1 else 'inner' if j == 0 else f'middle{j}'}"
                if len(sig) > 1:
                    c["name"] = f"c{c['cond']}_{c['name']}"
        out += [{k: c[k] for k in ("name", "cond", "xy", "faces", "cls", "angle_deg")} for c in here]
    for j in sorted(section_grounds(sec)):
        q = sec.conductors[j]
        v = np.asarray(q.vertices, dtype=float)
        yc = float(np.mean(v[:, 1]))
        idx = {}
        for i, f in enumerate(faces):
            if f["quad"] == j:
                k = next(k for k in range(4) if np.array_equal(v[k], f["a"]) and np.array_equal(v[(k + 1) % 4], f["b"]))
                idx[k] = i
        for k in range(4):
            km = (k - 1) % 4
            if km in idx and k in idx and "ground_end" not in (faces[idx[km]]["cls"], faces[idx[k]]["cls"]):
                u, w = v[km] - v[k], v[(k + 1) % 4] - v[k]
                ang = math.degrees(math.atan2(abs(u[0] * w[1] - u[1] * w[0]), u[0] * w[0] + u[1] * w[1]))
                ia, ib = idx[km], idx[k]
                side = ("left_" if v[k][0] < min(p[0] for s in sig for p in s.vertices) else "right_") if whole else ""
                out.append({"name": f"ground_{side}{'bottom' if v[k][1] < yc else 'top'}_gap", "cond": int(q.index),
                            "xy": [float(v[k][0]), float(v[k][1])], "faces": [ia, ib],
                            "cls": [faces[ia]["cls"], faces[ib]["cls"]], "angle_deg": ang})
    return out


def corner_zones(asm, geo: dict, corners: list[dict], radii: list[float | None]) -> list[np.ndarray]:
    """Per corner with a radius (``radii`` aligned with ``corners``; None: no zone), the mask over `face_geometry`'s
    conductor triangles of its zone (see above)."""
    cw = geo["cw"]
    cen = asm.p[asm.t[cw]].mean(axis=1)
    reg = asm.region[cw]
    fq = geo["fquad"]
    quad = [int(fq[c["faces"][0]]) for c in corners]  # a corner's conductor in the section's list (a ground and the
    # plane share a conductor index: the zones are per ground)
    near: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for cond, qd in sorted({(c["cond"], quad[i]) for i, c in enumerate(corners)}):
        idx = [i for i, c in enumerate(corners) if c["cond"] == cond and quad[i] == qd]
        dist = np.stack([np.hypot(cen[:, 0] - corners[i]["xy"][0], cen[:, 1] - corners[i]["xy"][1]) for i in idx], axis=1)
        nearest = np.argmin(dist, axis=1)
        own = (reg == cond) & (fq[geo["eface"]] == qd)
        for j, i in enumerate(idx):
            near[i] = (own & (nearest == j), dist[:, j])
    return [(near[i][1] <= r) & near[i][0] for i, r in enumerate(radii) if r is not None]


def zone_losses(asm, geo: dict, sol, omega: float, i2: float) -> np.ndarray:
    """Per zone of ``geo["zones"]``, the ohmic loss of its triangles per unit drive (as `face_losses`)."""
    pe = _element_losses(asm, geo, sol, omega) / i2
    return np.array([pe[m].sum() for m in geo["zones"]])


def _general_n(modes: dict) -> int:
    return sum(1 for k in modes if k.startswith("line_"))


def matrices(modes: dict) -> tuple[list, list]:
    if "line_1" in modes:  # a general line: X_kk from line_k, X_jk = (X_{j+k} − X_{j−k}) / 2
        n = _general_n(modes)
        out = []
        for q in ("R", "L"):
            x = [[0.0] * n for _ in range(n)]
            for k in range(n):
                x[k][k] = modes[f"line_{k + 1}"][q]
            for j in range(n):
                for k in range(j + 1, n):
                    p, m = pair_names(n, j, k)
                    x[j][k] = x[k][j] = 0.5 * (modes[p][q] - modes[m][q])
            out.append(x)
        return out[0], out[1]
    if "single" in modes:
        m = modes["single"]
        return [[m["R"]]], [[m["L"]]]
    o, e = modes["odd"], modes["even"]
    return ([[0.5 * (e["R"] + o["R"]), 0.5 * (e["R"] - o["R"])], [0.5 * (e["R"] - o["R"]), 0.5 * (e["R"] + o["R"])]],
            [[0.5 * (e["L"] + o["L"]), 0.5 * (e["L"] - o["L"])], [0.5 * (e["L"] - o["L"]), 0.5 * (e["L"] + o["L"])]])


def matrix_estimates(modes: dict) -> tuple[list, list]:
    """Relative estimates of every R and L matrix entry from the per-mode estimates by the sum rule: a pair's
    X11 = (X_e + X_o)/2 and X12 = (X_e − X_o)/2 (X = R or L), so |δX11|, |δX12| ≤ ½(e_e·|X_e| + e_o·|X_o|), reported
    relative to |X11| and |X12| (the construction of the capacitance's mutual-term estimate,
    `extract.modal.mutual_estimate`). A single line's one entry carries its mode's estimate. None where X12 = 0 (no
    coupling resolved) or a mode's estimate is None. First order; not a bound."""
    def rel(num: float | None, x: float) -> float | None:
        return None if num is None or x == 0.0 else num / abs(x)

    if "line_1" in modes:
        return _general_rel(modes, "est")
    if "single" in modes:
        m = modes["single"]
        return [[m["est_R"]]], [[m["est_L"]]]
    o, e = modes["odd"], modes["even"]
    out = []
    for q in ("R", "L"):
        eo, ee = o[f"est_{q}"], e[f"est_{q}"]
        num = None if eo is None or ee is None else 0.5 * (eo * abs(o[q]) + ee * abs(e[q]))
        x11, x12 = 0.5 * (e[q] + o[q]), 0.5 * (e[q] - o[q])
        out.append([[rel(num, x11), rel(num, x12)], [rel(num, x12), rel(num, x11)]])
    return out[0], out[1]


def _general_rel(modes: dict, kind: str) -> tuple[list, list]:
    """A general line's per-entry relative terms (``kind`` "est": the estimates, "trunc": the box-truncation terms)
    from its excitation modes': |δX_kk| ≤ e_k·|X_kk|, |δX_jk| ≤ ½(e_+·|X_+| + e_−·|X_−|), relative to |X_jk|; None
    where a mode's term is None or the entry is 0."""
    n = _general_n(modes)
    out = []
    for q in ("R", "L"):
        def term(name):
            m = modes[name]
            v = m.get(f"{kind}_{q}")
            return None if v is None else v * abs(m[q])

        x = [[None] * n for _ in range(n)]
        for k in range(n):
            m = modes[f"line_{k + 1}"]
            x[k][k] = m.get(f"{kind}_{q}")
        for j in range(n):
            for k in range(j + 1, n):
                p, mn = pair_names(n, j, k)
                a, b = term(p), term(mn)
                xjk = 0.5 * (modes[p][q] - modes[mn][q])
                x[j][k] = x[k][j] = None if a is None or b is None or xjk == 0.0 else 0.5 * (a + b) / abs(xjk)
        out.append(x)
    return out[0], out[1]


def matrix_truncation(modes: dict) -> tuple[list, list] | None:
    """A general line's per-entry box-truncation terms (relative), from its modes' (the point's own half-gap or the
    joint term, as `lossy.truncation` reads them), by the sum rule of `_general_rel`; None for other lines."""
    if "line_1" not in modes:
        return None
    m = {k: {**v, "trc_R": v.get("half_gap_R") if v.get("half_gap_R") is not None else v.get("trunc_R"),
             "trc_L": v.get("half_gap_L") if v.get("half_gap_L") is not None else v.get("trunc_L")}
         for k, v in modes.items()}
    return _general_rel(m, "trc")


def analyze_conductor(stackup: dict, structure: dict, *, axis: str = "F-2", estimator: str = "E-C",
                      level: int = 0, max_nodes: int | None = None, time_s: float | None = None,
                      width_check: bool = False, face_shares: bool = False, one_mesh: bool = False) -> dict:
    """R and L per point and mode (module docstring). ``axis`` F-2 or F-1; ``estimator`` E-C (the companion estimate,
    the product's, level 0 only), E-R (the residual estimate) or E-2L (the two-level estimate; both for studies);
    ``level`` the mesh level (0 the product's); ``max_nodes`` the node limit of every mesh (None: `NODE_CEILING`);
    ``time_s`` the call's time budget (None: none), checked before each point (auxiliary ones too) after the call's
    first; ``width_check`` the return-width mark of the product's call, **off by default** because of its time cost
    (off, every point's marks read `not_checked` and no 2W solve runs); ``face_shares`` (the rough call's sections;
    **off by default**, so a call without it is unchanged): each reported point's mode also carries "P", its loss per
    physical face (`section_faces` order, in the result's "faces"); ``one_mesh`` every point of the product's call on
    the mesh of its highest point (no band edge), with the one-mesh factors `ONE_MESH_F`."""
    if axis not in AXES:
        raise InvalidInputError("axis", f"must be one of {AXES}")
    if estimator not in ESTIMATORS:
        raise InvalidInputError("estimator", f"must be one of {ESTIMATORS}")
    if estimator == "E-C" and level != 0:
        raise InvalidInputError("level", "the companion estimate is defined at level 0")
    if max_nodes is not None and (isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes <= 0):
        raise InvalidInputError("settings.budget.max_nodes", "must be a positive integer")
    if time_s is not None and (isinstance(time_s, bool) or not isinstance(time_s, (int, float))
                               or not math.isfinite(time_s) or time_s <= 0):
        raise InvalidInputError("settings.budget.time_s", "must be a finite number > 0 (s)")
    if not isinstance(width_check, bool):
        raise InvalidInputError("settings.width_check", "must be true or false")
    if not isinstance(face_shares, bool):
        raise InvalidInputError("face_shares", "must be true or false")
    if not isinstance(one_mesh, bool):
        raise InvalidInputError("settings.one_mesh", "must be true or false")
    with threadpool_limits(limits=1, user_api="blas"):
        return _analyze(stackup, structure, axis, estimator, level,
                        NODE_CEILING if max_nodes is None else max_nodes, time_s, width_check, face_shares, one_mesh)


class _WideNodes(Exception):
    """A widened section's mesh above the node limit: internal to the width checks, which read it as a mesh
    that cannot be used; never raised out of `analyze_conductor`."""


def _above_limit(level: int, nodes: int, limit: int) -> InvalidInputError:
    return InvalidInputError("settings.budget.max_nodes",
                             f"the conductor mesh at level {level} has {nodes} nodes, above the node limit {limit}")


def _mesh_within(sec, design: Design, level: int, limit: int) -> ConductorMesh:
    """`mesh_section`, its second attempt only within the node ``limit``: when that mesh, or its structured nodes alone, are
    above it, the retries of other sizes follow, whose coarser mesh may be within it. When they fail too, the error is
    the node limit's, with the second attempt's node count, since a higher limit lets the call go on."""
    over = None
    try:
        refuse_above(with_aids(sec, design), design, level, limit)
    except InvalidInputError as exc:
        over, sec = exc, replace(sec, aids=False)
    try:
        m = mesh_section(sec, design, level)
        if m.aided is not None and len(m.p) > limit:
            over = _above_limit(level, len(m.p), limit)
            m = mesh_section(replace(sec, aids=False), design, level)
    except MeshError as exc:
        if over is None or exc.stage != "quality":
            raise
        raise over from exc
    return m


def _why(exc: Exception) -> str:
    """The reason a widened mesh is not available, for the width checks' warnings."""
    return exc.gmsh_message if isinstance(exc, MeshError) else str(exc)


def band_edge(freqs: tuple[float, ...], one_mesh: bool = False) -> float | None:
    """The two-mesh split's edge: `BAND_EDGE_HZ` when the call has points below and
    above it, else None (one mesh; always for a call that asks for one mesh)."""
    return BAND_EDGE_HZ if not one_mesh and freqs[0] < BAND_EDGE_HZ < freqs[-1] else None


def both_walls_at(freqs: tuple[float, ...], one_mesh: bool = False) -> tuple[float, ...] | None:
    """The three-point wall set: the points solved with both walls (`WALL_SET_HZ`), else None (both walls at every
    point). (i) the call holds all three; (ii) the call is on two meshes and m > 6 − k, m its points and k those of the
    three among them: the missing ones are then auxiliary points and m + 6 − k level-0 wall solves replace 2m."""
    k = sum(f in freqs for f in WALL_SET_HZ)
    if k == len(WALL_SET_HZ) or (band_edge(freqs, one_mesh) is not None and len(freqs) > 2 * len(WALL_SET_HZ) - k):
        return WALL_SET_HZ
    return None


def auxiliary_points(freqs: tuple[float, ...], one_mesh: bool = False) -> tuple[float, ...]:
    """The points solved beside the call's own and not reported, ascending: the three-point wall set's missing ones and
    the band edge. All lie on the low mesh; none for a call that holds DC, 1 MHz and 100 MHz."""
    aux = set(both_walls_at(freqs, one_mesh) or ())
    edge = band_edge(freqs, one_mesh)
    if edge is not None:
        aux.add(edge)
    return tuple(sorted(aux - set(freqs)))


def mesh_top(freqs: tuple[float, ...]) -> float:
    """The frequency whose skin depth designs the product's one (or high) mesh: the call's highest point, but the band
    edge for a call wholly below it, DC alone apart."""
    top = max(freqs)
    return BAND_EDGE_HZ if 0.0 < top < BAND_EDGE_HZ else top


def support_gaps(f: float, members: Iterable[float], top: float) -> list[tuple[float, float]]:
    """The frequency intervals in which a point is missing for f (> 0) to be supported, ``members`` the frequencies of
    its mesh's list (DC not), ``top`` the mesh's design frequency."""
    tol = 1.0 + ENVELOPE_REL_TOL
    gaps = []
    if f >= SUPPORT_LOWEST_HZ and not any(f / (ENVELOPE_RATIO * tol) <= g <= f / SUPPORT_RATIO_MIN * tol for g in members):
        gaps.append((f / ENVELOPE_RATIO, f / SUPPORT_RATIO_MIN))
    if SUPPORT_RATIO_MIN * f <= top * tol and not any(SUPPORT_RATIO_MIN * f / tol <= g <= ENVELOPE_RATIO * f * tol
                                                      for g in members):
        gaps.append((SUPPORT_RATIO_MIN * f, min(ENVELOPE_RATIO * f, top)))
    return gaps


def support_points(freqs: tuple[float, ...], one_mesh: bool = False) -> dict[str, tuple[float, ...]]:
    """The auxiliary support points of the product's call per mesh ("low" / "full", only meshes that need any),
    ascending: the intervals of `support_gaps` over the call's points of the mesh, taken from the lowest upper end, each
    served by its upper end unless a point already chosen lies in it. {} for a call on the 12-point grid."""
    edge, tol = band_edge(freqs, one_mesh), 1.0 + ENVELOPE_REL_TOL
    pos = [f for f in freqs if f > 0.0]
    if edge is None:
        lists = {"full": (pos, pos, mesh_top(freqs))}
    else:
        low, high = [f for f in pos if f <= edge], [f for f in pos if f > edge]
        lists = {"low": (low, [*low, edge], edge), "full": (high, [edge, *high], max(freqs))}
    out = {}
    for mesh, (pts, members, top) in lists.items():
        chosen: list[float] = []
        for lo, hi in sorted((g for f in pts for g in support_gaps(f, members, top)), key=lambda g: g[1]):
            if not chosen or lo > chosen[-1] * tol:
                chosen.append(hi)
        if chosen:
            out[mesh] = tuple(chosen)
    return out


def neighbour_envelope(freqs: list[float], raw: list[float]) -> list[float]:
    """Per point the largest ``raw`` over the point and its two neighbours in the list; DC is its own and no other
    point's neighbour (R's estimate)."""
    out = []
    for i, f in enumerate(freqs):
        if f == 0.0:
            out.append(raw[i])
        else:
            out.append(max(raw[j] for j in (i - 1, i, i + 1) if 0 <= j < len(freqs) and freqs[j] != 0.0))
    return out


def distance_envelope(freqs: list[float], raw: list[float]) -> list[float]:
    """Per point the largest ``raw`` over every point of the list within a factor `ENVELOPE_RATIO` of its frequency; DC
    is its own and no other point's neighbour."""
    lim = ENVELOPE_RATIO * (1.0 + ENVELOPE_REL_TOL)
    return [x if f == 0.0 else max(y for g, y in zip(freqs, raw, strict=True) if g != 0.0 and max(f, g) <= lim * min(f, g))
            for f, x in zip(freqs, raw, strict=True)]


def r_envelope(freqs: list[float], raw: list[float]) -> list[float]:
    """The envelope of R's or L's raw: the larger of the neighbours' and the distance's, so never below the first;
    on the 12-point grid the two are the same."""
    return [max(a, b) for a, b in zip(neighbour_envelope(freqs, raw), distance_envelope(freqs, raw), strict=True)]


def _product_estimates(points: list[dict], mesh_of: list[str], edge: float | None, low_edge: dict | None,
                       high_edge: dict | None, no_est: set[str], support: dict, factors: dict | None = None) -> None:
    """E-C's estimates of the product's call, written into the points' modes: est(X) = F_X · the
    envelope of raw_X, per mode and within one mesh's list: the low mesh's points, with an auxiliary edge (``low_edge``)
    as the last; the high mesh's own solve of the edge (``high_edge``) and its points; on both the auxiliary support
    points (``support`` {"R" or "L": {mesh: {f: {mode: raw}}}}). ``mesh_of`` each point's mesh ("low" or "full");
    ``no_est`` the meshes without estimates; ``factors`` F_R and F_L (None: `COMPANION_F`)."""
    f_x = COMPANION_F if factors is None else factors
    for mesh in ("low", "full"):
        pts = [p for p, name in zip(points, mesh_of, strict=True) if name == mesh]
        for m in (pts[0]["modes"] if pts else ()):
            if mesh in no_est:
                for p in pts:
                    p["modes"][m].update(est_R=None, est_L=None, env_R=None, env_L=None)
                continue
            for x in ("R", "L"):
                raw = {p["f_hz"]: p["modes"][m][f"raw_{x}"] for p in pts}
                if mesh == "full" and edge is not None and high_edge is not None:
                    raw[edge] = high_edge[m][f"raw_{x}"]
                if mesh == "low" and low_edge is not None:
                    raw[edge] = low_edge[m][f"raw_{x}"]
                raw.update({f: v[m] for f, v in support[x].get(mesh, {}).items()})
                fs = sorted(raw)
                env = dict(zip(fs, r_envelope(fs, [raw[f] for f in fs]), strict=True))
                for p in pts:
                    e = env[p["f_hz"]]
                    p["modes"][m].update({f"env_{x}": e, f"est_{x}": f_x[x] * e})


def _unsupported(points: list[dict], mesh_of: list[str], freqs: tuple[float, ...], edge: float | None, low_edge: dict | None,
                 high_edge: dict | None, support: dict) -> list[float]:
    """The points with an R estimate whose support the call, stopped by its time budget, did not solve."""
    out = []
    for mesh in ("low", "full"):
        pts = [p for p, name in zip(points, mesh_of, strict=True) if name == mesh and p["f_hz"] > 0.0]
        members = [p["f_hz"] for p in pts] + list(support.get(mesh, {}))
        if edge is not None and (low_edge if mesh == "low" else high_edge) is not None:
            members.append(edge)
        top = edge if mesh == "low" else mesh_top(freqs)
        out += [p["f_hz"] for p in pts if any(q["est_R"] is not None for q in p["modes"].values())
                and support_gaps(p["f_hz"], members, top)]
    return sorted(out)


def _truncation_term(points: list[dict], wall_set: tuple[float, ...], aux_gaps: dict) -> None:
    """The three-point wall set's truncation term: per mode TRUNC_FACTOR × the largest half-gap of R and L over the
    set's points (``aux_gaps`` those of its auxiliary points, {f: {mode: {"R", "L"}}}), as trunc_R and trunc_L at every
    point of the call; left as it is (None at the flux-free points) when the time budget stopped the call before the set
    was complete."""
    for m in (points[0]["modes"] if points else ()):
        gaps = {p["f_hz"]: {k: p["modes"][m][f"half_gap_{k}"] for k in ("R", "L")} for p in points if p["f_hz"] in wall_set}
        gaps.update({f: g[m] for f, g in aux_gaps.items()})
        if len(gaps) < len(wall_set):
            continue
        term = TRUNC_FACTOR * max(g[k] for g in gaps.values() for k in ("R", "L"))
        for p in points:
            p["modes"][m].update(trunc_R=term, trunc_L=term)


def _analyze(stackup: dict, structure: dict, axis: str, estimator: str, level: int, limit: int,
             time_s: float | None, width_check: bool = False, face_shares: bool = False, one_mesh: bool = False) -> dict:
    """The call, run to its end: `_steps` drained."""
    g = _steps(stackup, structure, axis, estimator, level, limit, time_s, width_check, face_shares, one_mesh=one_mesh)
    while True:
        try:
            next(g)
        except StopIteration as done:
            return done.value


def conductor_steps(stackup: dict, structure: dict, *, max_nodes: int | None = None, width_check: bool = False,
                    corner_radii: dict | None = None, section: LineSection | None = None):
    """The product's conductor call (F-2, E-C, level 0, the face shares on) as a generator (the rough path's sections
    interleaved by frequency): each `next` solves one step of the point loop (a call point or an auxiliary point, in
    frequency order) and yields ``(f_hz, kind)``; sending a number instead stops the loop there as a time budget of that
    many seconds would (its warning names that number); the generator's return value (`StopIteration.value`) is
    `analyze_conductor`'s result. No time budget of its own; the caller holds BLAS to one thread (as `analyze_conductor`
    does). Inputs validated as `analyze_conductor` validates them. ``corner_radii`` (the rough path's corner term;
    internal): {frozenset of a corner's two face indices (`section_faces` order): zone radius (m)}; each signal-trace
    corner (`section_corners`) whose two faces are a key is zoned, and the result then carries "corners"
    (`section_corners`' entries of the zoned corners, with "radius_m") and per point and mode "Z" in their order; None
    (the default): none. ``section``: the section to solve in place of the inputs' own (a general line's displaced
    section)."""
    if max_nodes is not None and (isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes <= 0):
        raise InvalidInputError("settings.budget.max_nodes", "must be a positive integer")
    if not isinstance(width_check, bool):
        raise InvalidInputError("settings.width_check", "must be true or false")
    return _steps(stackup, structure, "F-2", "E-C", 0, NODE_CEILING if max_nodes is None else max_nodes, None,
                  width_check, True, corner_radii, section=section)


def _steps(stackup: dict, structure: dict, axis: str, estimator: str, level: int, limit: int,
           time_s: float | None, width_check: bool = False, face_shares: bool = False, corner_radii: dict | None = None,
           one_mesh: bool = False, section: LineSection | None = None):
    t0 = time.perf_counter()
    ls, freqs = prepare(stackup, structure)
    if section is not None:
        ls = section
    faces = section_faces(ls.section) if face_shares else None
    zoned, all_corners, all_radii = None, [], []
    if faces is not None and corner_radii:  # every corner takes part in "nearest"; the keyed ones are zoned
        all_corners = section_corners(ls.section, faces)
        all_radii = [corner_radii.get(frozenset(c["faces"])) for c in all_corners]
        zoned = [dict(c, radius_m=r) for c, r in zip(all_corners, all_radii) if r is not None]
    face_geo: dict = {}

    def faces_of(key, lev):  # the face geometry of a mesh, once (the face shares; None when off)
        if faces is None:
            return None
        if (key, lev) not in face_geo:
            g = face_geometry(mesh_for(key, lev)[1], faces)
            if zoned:
                g["zones"] = corner_zones(mesh_for(key, lev)[1], g, all_corners, all_radii)
            face_geo[(key, lev)] = g
        return face_geo[(key, lev)]

    specs = mode_specs(ls)
    product = axis == "F-2" and estimator == "E-C"
    levels = (level, level + 1) if estimator == "E-2L" else (level,)
    edge = band_edge(freqs, one_mesh) if product else None
    wall_set = both_walls_at(freqs, one_mesh) if product else None
    aux = auxiliary_points(freqs, one_mesh) if product else ()
    sup = support_points(freqs, one_mesh) if product else {}
    meshes: dict = {}
    mesh_s = 0.0

    def design_of(key):  # a mesh key: None the call's one (or high) mesh, "low" the low band's, a frequency F-1's
        if key is None:
            return design_all(ls, (mesh_top(freqs),) if product else freqs)
        return design_all(ls, (edge,)) if key == "low" else design_at(ls, key)

    def mesh_for(key, lev: int):
        nonlocal mesh_s
        k = (key, lev)
        if k not in meshes:
            lower = meshes.get((key, lev - 1))
            if lower is not None and LEVEL_NODE_RATIO * len(lower[0].p) > limit:  # not generated (over the limit)
                projected = int(LEVEL_NODE_RATIO * len(lower[0].p))
                raise NodeLimitError(f"the conductor mesh at level {lev} is projected at {projected} nodes (4 × the "
                                     f"{len(lower[0].p)} of level {lev - 1}), above the node limit {limit}", projected)
            refuse_above(ls.section, design_of(key), lev, limit)
            m = _mesh_within(ls.section, design_of(key), lev, limit)
            if len(m.p) > limit:
                raise _above_limit(lev, len(m.p), limit)
            meshes[k] = (m, assemble(m.p, m.t, m.region, ls.sigma))
            mesh_s += m.mesh_s
        return meshes[k]

    companions: dict = {}
    warnings: list[str] = []
    retried: set = set()

    def companion_for(key):
        """E-C's companions of this design ([(mesh, assembly)], two, or one where both have the same lists), or None when
        one cannot be built (a warning)."""
        nonlocal mesh_s
        if key not in companions:
            try:
                sec, d = mesh_for(key, level)[0].aided or ls.section, design_of(key)
                cs = [c for c in (mesh_companion(sec, d), mesh_even_companion(sec, d)) if c is not None]
            except MeshError as exc:
                if exc.stage == "conductor":  # an inconsistent piece assignment is an error, never a missing estimate
                    raise
                companions[key] = None
                warnings.append(COMPANION_WARNING.format(why=exc.gmsh_message))
            else:
                companions[key] = [(c, assemble(c.p, c.t, c.region, ls.sigma)) for c in cs]
                mesh_s += sum(c.mesh_s for c in cs)
                angle = min(c.min_angle_field_deg for c in cs)
                if angle < COMPANION_MIN_ANGLE_DEG:  # used, with a warning
                    warnings.append(COMPANION_ANGLE_WARNING.format(angle=angle,
                                                                   bound=COMPANION_MIN_ANGLE_DEG))
        return companions[key]

    def no_estimate(key) -> bool:
        """The mesh's points carry no estimates: its companion is missing, or its level-0 mesh was accepted at a retry of
        other sizes (such a mesh's estimate was about a factor 2 low; a warning, once per mesh)."""
        m = mesh_for(key, level)[0]
        if m.attempts > 1 and m.aided is None and key not in retried:
            retried.add(key)
            warnings.append(RETRY_WARNING)
        return companion_for(key) is None or key in retried

    def solve_e_c(key, f: float, walls: tuple[str, ...], x: dict) -> dict:
        """Per mode the raw differences |x_0 − x_c| / |x_0| of R and L, the larger over the companions (None without)."""
        ca = companion_for(key)
        if ca is None:
            return {s.name: {"raw_R": None, "raw_L": None} for s in specs}
        cs = [solve_point(ls, m, a, f, specs, with_er=False, walls=walls) for m, a in ca]
        return {s.name: {f"raw_{k}": max(abs(x[s.name][k] - c[s.name][k]) / abs(x[s.name][k]) for c in cs)
                         for k in ("R", "L")} for s in specs}

    def flux_free(key, f: float, x: dict) -> dict:
        """An auxiliary point by the flux-free wall: per mode its values (of the level-0 solve ``x``) and raws."""
        ff = {s.name: {"R": x[s.name]["R_neumann"], "L": x[s.name]["L_neumann"]} for s in specs}
        rr = solve_e_c(key, f, FLUX_FREE, ff)
        return {n: {"R_neumann": v["R"], "L_neumann": v["L"], **rr[n]} for n, v in ff.items()}

    def edge_on_high() -> dict:
        m, a = mesh_for(None, level)
        return flux_free(None, edge, solve_point(ls, m, a, edge, specs, with_er=False, walls=FLUX_FREE))

    shared_mesh_s = 0.0
    if axis == "F-2":  # the shared meshes before the point loop, so that no point's time contains them
        ts = time.perf_counter()
        for key in (("low", None) if edge is not None else (None,)):
            for lev in levels:
                mesh_for(key, lev)
            if estimator == "E-C":
                companion_for(key)
        shared_mesh_s = time.perf_counter() - ts
    points: list[dict] = []
    mesh_of: list[str] = []
    high_edge: dict | None = None
    low_edge: dict | None = None  # of an auxiliary edge only
    aux_gaps: dict = {}
    support: dict = {"R": {}, "L": {}}  # {mesh: {f: {mode: raw}}} of the support points solved
    aux_s = 0.0
    stopped = False
    budget_s = time_s  # the budget a stop's warnings name (a stop sent to the steps names its own)
    # the auxiliary points in frequency order with the call's own; one point per mesh and frequency
    steps = sorted([*((f, 0, "own") for f in freqs), *((f, 1, "low") for f in {*aux, *sup.get("low", ())}),
                    *((f, 2, "full") for f in sup.get("full", ()))])
    for f, _, kind in steps:
        cmd = yield (f, kind)  # a step; a number sent stops the loop as that budget would
        if cmd is not None:
            budget_s = float(cmd)
            stopped = True
            if len(points) < len(freqs):
                warnings.append(f"conductor loss: the time budget of {budget_s:g} s ran out after {len(points)} of {len(freqs)} "
                                f"frequency points; the remaining points were not computed")
            break
        if time_s is not None and points and time.perf_counter() - t0 >= time_s:
            stopped = True
            if len(points) < len(freqs):
                warnings.append(f"conductor loss: the time budget of {time_s:g} s ran out after {len(points)} of {len(freqs)} "
                                f"frequency points; the remaining points were not computed")
            break
        tp = time.perf_counter()
        # not reported: the wall set's half-gaps (low mesh, both walls, level 0), the edge, support points (flux-free)
        if kind != "own":
            key, of_set = "low" if kind == "low" else None, kind == "low" and f in aux
            supports = f in sup.get(kind, ())
            if supports and not of_set and companion_for(key) is None:
                continue  # no estimate on this mesh (its warning says so)
            in_set = of_set and wall_set is not None and f in wall_set
            m, a = mesh_for(key, level)
            x = solve_point(ls, m, a, f, specs, with_er=False, walls=WALLS if in_set else FLUX_FREE)
            if in_set:
                aux_gaps[f] = {s.name: {k: x[s.name][f"half_gap_{k}"] for k in ("R", "L")} for s in specs}
            if of_set and f == edge:
                low_edge, high_edge = flux_free("low", f, x), edge_on_high()
            if supports:
                raws = flux_free(key, f, x)
                for k in ("R", "L"):
                    support[k].setdefault(kind, {})[f] = {n: v[f"raw_{k}"] for n, v in raws.items()}
            aux_s += time.perf_counter() - tp
            continue
        key = f if axis == "F-1" else "low" if edge is not None and f <= edge else None
        walls = WALLS if wall_set is None or f in wall_set else FLUX_FREE
        per_level = []
        for lev in levels:
            m, a = mesh_for(key, lev)
            per_level.append(solve_point(ls, m, a, f, specs, with_er=(estimator == "E-R"), walls=walls,
                                         faces=faces_of(key, lev)))
        raws = solve_e_c(key, f, walls, per_level[-1]) if estimator == "E-C" else {}
        modes = {}
        for sp_ in specs:
            x = per_level[-1][sp_.name]
            q = {k: v for k, v in x.items()}
            if estimator == "E-C":
                q.update(raws[sp_.name])
                if not product:  # F-1: each point its own mesh, no neighbour
                    for k in ("R", "L"):
                        q[f"est_{k}"] = None if no_estimate(key) else COMPANION_F[k] * q[f"raw_{k}"]
            elif estimator == "E-2L":
                x0 = per_level[0][sp_.name]
                q["est_R"] = abs(x["R"] - x0["R"]) / abs(x["R"])
                q["est_L"] = abs(x["L"] - x0["L"]) / abs(x["L"])
            else:
                q["est_R"], q["est_L"] = x["est_R_ER"], x["est_L_ER"]
            modes[sp_.name] = q
        if edge is not None and f == edge:  # the edge on the high mesh too, flux-free
            high_edge = edge_on_high()
        r_m, l_m = matrices(modes)
        mesh_of.append("low" if key == "low" else "full")
        points.append({"f_hz": f, "modes": modes, "r_matrix": r_m, "l_matrix": l_m,
                       "wall_s": time.perf_counter() - tp})  # F-1: its own meshes included, once
    bands = None
    if product:
        keys = (("low", "low"), ("full", None)) if edge is not None else (("full", None),)
        no_est = {name for name, key in keys if no_estimate(key)}
        _product_estimates(points, mesh_of, edge, low_edge, high_edge, no_est, support,
                           ONE_MESH_F if one_mesh else None)
        if stopped:
            names = _unsupported(points, mesh_of, freqs, edge, low_edge, high_edge, support["R"])
            if names:
                warnings.append(SUPPORT_WARNING.format(budget=budget_s, points=", ".join(f"{f:g}" for f in names)))
        if wall_set is not None:
            _truncation_term(points, wall_set, aux_gaps)
    width_s = width_mesh_s = 0.0
    width_meshes: dict = {}
    if product:  # the return-width mark: after the estimates, which it reads
        ls2: LineSection | None = None
        wide: dict = {}

        def wide_mesh(key):  # the 2W section's level-0 mesh of the W mesh ``key``, by the same design
            # rules (no companion: see below)
            nonlocal ls2, width_mesh_s
            if key not in wide:
                tm = time.perf_counter()
                if ls2 is None:
                    ls2 = prepare_wide(stackup, structure)
                d = design_all(ls2, (mesh_top(freqs),)) if key is None else design_all(ls2, (edge,))
                try:
                    m = _mesh_within(ls2.section, d, level, limit)
                except (MeshError, InvalidInputError) as exc:
                    width_mesh_s += time.perf_counter() - tm
                    if isinstance(exc, InvalidInputError):  # above the node limit: a mesh that cannot be used
                        raise _WideNodes(exc.reason) from exc
                    raise
                if len(m.p) > limit:  # read as a mesh that cannot be used
                    width_mesh_s += time.perf_counter() - tm
                    raise _WideNodes(WIDE_NODES_WHY.format(n=len(m.p), limit=limit))
                wide[key] = ((m, assemble(m.p, m.t, m.region, ls2.sigma)), m.attempts > 1)
                width_meshes["low" if key == "low" else "full"] = {"nodes": len(m.p), "attempts": m.attempts}
                width_mesh_s += time.perf_counter() - tm
            return wide[key]

        going = width_check  # off by default: every point not_checked, no 2W solve
        for p, name in zip(points, mesh_of, strict=True):
            if going and time_s is not None and time.perf_counter() - t0 >= time_s:
                going = False
                warnings.append(WIDTH_WARNING.format(f=p["f_hz"]))
            if going:
                try:
                    wide_mesh("low" if name == "low" else None)
                except (MeshError, _WideNodes) as exc:
                    if isinstance(exc, MeshError) and exc.stage == "conductor":  # an error, never a mark
                        raise
                    going = False
                    warnings.append(WIDTH_MESH_WARNING.format(f=p["f_hz"], why=_why(exc)))
            if not going:
                p["width_checked"], p["width_s"] = False, 0.0
                for q in p["modes"].values():
                    q["width"] = {"r": WIDTH_NOT_CHECKED, "l": WIDTH_NOT_CHECKED}
                    q["width_change"] = None
                continue
            tp = time.perf_counter()
            key = "low" if name == "low" else None
            f = p["f_hz"]
            walls = WALLS if wall_set is None or f in wall_set else FLUX_FREE
            (m2, a2), retried2 = wide_mesh(key)
            x2 = solve_point(ls2, m2, a2, f, specs, with_er=False, walls=walls)
            above = False
            for s in specs:
                q, marks, changes = p["modes"][s.name], {}, {}
                for k in ("R", "L"):
                    xw, xx = q[k], x2[s.name][k]
                    change = abs(xx - xw) / abs(xw)
                    # The 2W solve at level 0 only, without a companion, est_2W taken as est_W, because the W and 2W
                    # meshes follow the same design rules; none when the 2W mesh was not accepted at its first attempt
                    e2 = None if retried2 else q[f"est_{k}"]
                    marks[k.lower()] = width_marks(change, q[f"est_{k}"], e2)
                    changes[k.lower()] = change
                    above = above or change > WIDTH_TOL
                q["width"], q["width_change"] = marks, changes
            dt = time.perf_counter() - tp
            p["width_checked"], p["width_s"] = True, dt
            p["wall_s"] += dt  # the point's own 2W solves; the 2W meshes in width_mesh_s, as the shared meshes
            width_s += dt
            going = above
    gw_s = gw_mesh_s = 0.0
    gw_meshes: dict = {}
    coplanar = product and ls.coplanar
    if coplanar:  # the coplanar ground's width mark: the return-width rule on the wider-ground section
        ls3: LineSection | None = None
        wide3: dict = {}

        def ground_mesh(key):  # the wider-ground section's level-0 mesh of the mesh ``key``, by the same design rules
            nonlocal gw_mesh_s
            if key not in wide3:
                tm = time.perf_counter()
                d = design_all(ls3, (mesh_top(freqs),)) if key is None else design_all(ls3, (edge,))
                try:
                    m = _mesh_within(ls3.section, d, level, limit)
                except (MeshError, InvalidInputError) as exc:
                    gw_mesh_s += time.perf_counter() - tm
                    if isinstance(exc, InvalidInputError):  # above the node limit: a mesh that cannot be used
                        raise _WideNodes(exc.reason) from exc
                    raise
                if len(m.p) > limit:  # read as a mesh that cannot be used
                    gw_mesh_s += time.perf_counter() - tm
                    raise _WideNodes(WIDE_NODES_WHY.format(n=len(m.p), limit=limit))
                wide3[key] = ((m, assemble(m.p, m.t, m.region, ls3.sigma)), m.attempts > 1)
                gw_meshes["low" if key == "low" else "full"] = {"nodes": len(m.p), "attempts": m.attempts}
                gw_mesh_s += time.perf_counter() - tm
            return wide3[key]

        going = width_check  # off by default, with the return-width mark
        if going:
            tm = time.perf_counter()
            ls3, beyond = prepare_wide_ground(stackup, structure)
            gw_mesh_s += time.perf_counter() - tm
            if ls3 is None:  # the doubled ground would pass the plane's end
                going = False
                warnings.append(beyond)
        for p, name in zip(points, mesh_of, strict=True):
            if going and time_s is not None and time.perf_counter() - t0 >= time_s:
                going = False
                warnings.append(GROUND_WARNING.format(f=p["f_hz"]))
            if going:
                try:
                    ground_mesh("low" if name == "low" else None)
                except (MeshError, _WideNodes) as exc:
                    if isinstance(exc, MeshError) and exc.stage == "conductor":  # an error, never a mark
                        raise
                    going = False
                    warnings.append(GROUND_MESH_WARNING.format(f=p["f_hz"], why=_why(exc)))
            if not going:
                p["ground_width_checked"], p["ground_width_s"] = False, 0.0
                for q in p["modes"].values():
                    q["ground_width"] = {"r": WIDTH_NOT_CHECKED, "l": WIDTH_NOT_CHECKED}
                    q["ground_width_change"] = None
                continue
            tp = time.perf_counter()
            key = "low" if name == "low" else None
            f = p["f_hz"]
            walls = WALLS if wall_set is None or f in wall_set else FLUX_FREE
            (m3, a3), retried3 = ground_mesh(key)
            x3 = solve_point(ls3, m3, a3, f, specs, with_er=False, walls=walls)
            above = False
            for s in specs:
                q, marks, changes = p["modes"][s.name], {}, {}
                for k in ("R", "L"):
                    xw, xx = q[k], x3[s.name][k]
                    change = abs(xx - xw) / abs(xw)
                    e3 = None if retried3 else q[f"est_{k}"]  # est taken from the narrow solve, as for the plane
                    marks[k.lower()] = width_marks(change, q[f"est_{k}"], e3, (GROUND_DEPENDS, GROUND_NOT_RESOLVED))
                    changes[k.lower()] = change
                    above = above or change > WIDTH_TOL
                q["ground_width"], q["ground_width_change"] = marks, changes
            dt = time.perf_counter() - tp
            p["ground_width_checked"], p["ground_width_s"] = True, dt
            p["wall_s"] += dt
            gw_s += dt
            going = above
    if edge is not None:
        jump = None
        low = low_edge if edge in aux else next((p["modes"] for p in points if p["f_hz"] == edge), None)
        if low is not None and high_edge is not None:  # flux-free values on both meshes, like for like
            jump = {m: {k: abs(low[m][f"{k}_neumann"] - h[f"{k}_neumann"]) / abs(h[f"{k}_neumann"])
                        for k in ("R", "L")} for m, h in high_edge.items()}
        bands = {"edge_hz": edge, "jump": jump, "high_edge": high_edge, **({"low_edge": low_edge} if edge in aux else {})}
    info = {k: {"nodes": len(m.p), "triangles": len(m.t), "min_angle_field_deg": m.min_angle_field_deg,
                "max_angle_deg": m.max_angle_deg, "triangles_per_conductor": m.triangles_per_conductor,
                "layers": m.layers, "mesh_s": m.mesh_s, "attempts": m.attempts}
            for k, (m, _) in meshes.items()}
    for k, ca in companions.items():
        for name, (c, _) in zip(("companion", "even companion"), ca or ()):
            info[(k, name)] = {"nodes": len(c.p), "triangles": len(c.t),
                               "min_angle_field_deg": c.min_angle_field_deg, "max_angle_deg": c.max_angle_deg,
                               "triangles_per_conductor": c.triangles_per_conductor, "layers": c.layers,
                               "mesh_s": c.mesh_s, "attempts": c.attempts}
    for m, _ in meshes.values():
        warnings += m.warnings
    logger.debug("analyze_conductor: %d points, %s, %s, %.3f s", len(points), axis, estimator, time.perf_counter() - t0)
    return {"frequencies_hz": list(freqs), "points": points, "axis": axis, "estimator": estimator, "level": level,
            "meshes": {f"{k[0]}|{k[1]}": v for k, v in info.items()}, "mesh_s": mesh_s,
            "shared_mesh_s": shared_mesh_s, "wall_s": time.perf_counter() - t0, "warnings": warnings, "pair": ls.pair,
            "complete": len(points) == len(freqs), "bands": bands, **({"one_mesh": True} if one_mesh else {}),
            **({"faces": [{"cond": f["cond"], "cls": f["cls"]} for f in faces]} if faces is not None else {}),
            **({"corners": zoned} if zoned else {}),
            **({"width_s": width_mesh_s + width_s, "width_mesh_s": width_mesh_s, "width_meshes": width_meshes}
               if product else {}),
            **({"ground_width_s": gw_mesh_s + gw_s, "ground_width_mesh_s": gw_mesh_s, "ground_width_meshes": gw_meshes}
               if coplanar else {}),
            **({"auxiliary": {"frequencies_hz": list(aux), "half_gaps": aux_gaps, "wall_s": aux_s,
                              **({"support_hz": {k: list(v) for k, v in sup.items()}, "support_raw_R": support["R"],
                                  "support_raw_L": support["L"]} if sup else {})}}
               if aux or sup else {})}
