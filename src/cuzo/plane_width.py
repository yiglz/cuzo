"""What a return plane narrower than the default rule's does to C, C0 and G of a lossy call.

The lossless analysis takes every plane as wide; R and L are those of the width given. In a line without dielectrics
L_ext·C0 = 1/c² for any conductors (L_ext the inductance outside them, [Paul] ch. 3), so L tells what C0 is with the narrow
plane: at a frequency where the current stays at the surfaces,
    L_ext(W) = C0⁻¹/c² + L(W) − L(W_default),   C0(W) = L_ext(W)⁻¹/c²,
the two L from the conductor solve; what lies inside the conductors cancels in the difference. C and G are taken to change
by C0's share. The change is an error of the reported values, so it is added to their estimates.

**The bound** says where no solve is needed. The trace's charges in the wide-plane case, put before the narrow plane, have
at least the energy of the true ones (Thomson: [PS] G. Pólya, G. Szegő, *Isoperimetric Inequalities in Mathematical
Physics*, Princeton Univ. Press, 1951, ch. II), so 1/C0 rises by at most the largest rise of the potential that a line
charge at a trace makes at a trace. The traces in phase see the largest change, and the bound is theirs. With m the distance
from the conductors' outer edge to the plane's, y the height of the trace's top above the plane, b the distance of two planes
and C0 the capacitance of all traces together:
- one plane: a line charge at the height y over the middle of a strip of the half-width a, mapped to the outside of a circle
  (z = (a/2)(u + 1/u)), has the potential ln(2y·√(1 + (y/a)²)/ρ)/(2πε0) at its radius ρ, against ln(2y/ρ)/(2πε0) over a
  wide plane. Every charge has at least the strip a = m under it, so the rise is at most ln(1 + (y/m)²)/(4πε0);
- two planes: cutting the field off with a flux-free wall at the planes' ends lowers the energy below that of the narrow
  planes. A line charge between two planes makes at most ln coth(πx/(2b))/(2πε0) at the distance x, and every image in the
  walls is 2m, 4m, … away: with q = e^(−2πm/b) the rise is at most ln((1 + q)/(1 − q))/((1 − q)·πε0).
Coplanar grounds carry charge of the other sign beside the trace, at most as much as the trace: the charges' sum in absolute
value doubles at most, the energy grows fourfold.

[Paul] C. R. Paul, Analysis of Multiconductor Transmission Lines, 2nd ed., Wiley-IEEE Press, 2008.
"""

from __future__ import annotations

import copy
import logging
import math

import numpy as np
from scipy.constants import c as C_LIGHT, epsilon_0 as EPS0
from threadpoolctl import threadpool_limits

from cuzo.errors import CuzoError
from cuzo.geometry.loss import default_plane_width, plane_distance

logger = logging.getLogger(__name__)

SKIP_BELOW = 1e-3  # relative: a smaller change leaves every value, estimate and warning as it is
WIDTH_HZ = 1e10  # where L(W) − L(W_default) is taken: the skin depth of copper is 0.66 µm there
ANY_SIGMA = 5.8e7  # S/m, copper: for a call without conductivity; the difference of the two L does not depend on it
WARNING = ("structure.return_planes: {planes}, where the default width is {default:g} um. C and G are those of a wide plane, "
           "and {how} changes them by {change:.2g} %; this is part of the estimates of C, C0, G, alpha, Z, eps_eff and delay")


def narrow(planes: list[dict], r) -> list[dict]:
    """The planes given narrower than the default rule's width."""
    return [p for p in planes if p["width_source"] == "given" and p["width"] < default_plane_width(r)[1]]


def change_bound(r, planes: list[dict], c0: np.ndarray) -> float:
    """The largest relative change of C0 by the planes' widths (module docstring); ``c0`` in F/m."""
    span = default_plane_width(r)[0]
    m = 0.5 * (min(p["width"] for p in planes) - span)
    total = float(np.sum(c0)) * (4.0 if r.g is not None else 1.0)
    if len(planes) == 1:
        rise = math.log1p(((r.h + r.t) / m) ** 2) / (4.0 * math.pi)
    else:
        q = math.exp(-2.0 * math.pi * m / plane_distance(r))
        rise = (math.log1p(q) - math.log1p(-q)) / ((1.0 - q) * math.pi) if q < 1.0 else math.inf
    return total / EPS0 * rise


def _inductance(stackup: dict, structure: dict, limit: int) -> np.ndarray:
    """L (H/m, one row per trace) at `WIDTH_HZ`, on one mesh designed for it."""
    from cuzo import conductor_loss as cl

    ls, _ = cl.prepare(stackup, structure)
    design = cl.design_all(ls, (WIDTH_HZ,))
    cl.refuse_above(ls.section, design, 0, limit)
    mesh = cl._mesh_within(ls.section, design, 0, limit)
    asm = cl.assemble(mesh.p, mesh.t, mesh.region, ls.sigma)
    x = cl.solve_point(ls, mesh, asm, WIDTH_HZ, cl.mode_specs(ls), with_er=False)
    return np.array(cl.matrices({k: v for k, v in x.items() if not k.startswith("_")})[1], dtype=float)


def measured_c0(stackup: dict, structure: dict, c0: np.ndarray, limit: int) -> np.ndarray:
    """C0 (F/m) with the planes as wide as given, from L at `WIDTH_HZ` with them and with the default ones."""
    su = {**stackup, "layers": [{**d, "conductivity": d.get("conductivity") or ANY_SIGMA} if d.get("kind") == "copper" else d
                                for d in stackup["layers"]]}
    given = copy.deepcopy(structure)
    wide = {k: v for k, v in given.items() if k != "return_planes"}
    with threadpool_limits(limits=1, user_api="blas"):
        rise = _inductance(su, given, limit) - _inductance(su, wide, limit)
    return np.linalg.inv(np.linalg.inv(c0) + C_LIGHT ** 2 * rise)


def width_change(stackup: dict, structure: dict, r, planes: list[dict], c0: np.ndarray, names: list[str], weights: np.ndarray,
                 limit: int, in_time: bool) -> tuple[dict[str, float], dict, str] | None:
    """The relative change of C0 by the planes' widths per excitation (``names``, the columns of ``weights``), its record and
    its warning; None where it stays below `SKIP_BELOW`. The bound stands in where the solve is not possible or the time
    budget is spent (``in_time`` False)."""
    few = narrow(planes, r)
    if not few:
        return None
    bound = change_bound(r, planes, c0)
    if bound < SKIP_BELOW:
        return None
    change, kind = dict.fromkeys(names, bound), "bound"
    if in_time:
        try:
            own = measured_c0(stackup, structure, c0, limit)
            of = [(float(w @ c0 @ w), float(w @ own @ w)) for w in weights.T]
            if all(math.isfinite(b) and b > 0.0 for _, b in of):
                change, kind = {n: min(abs(a / b - 1.0), bound) for n, (a, b) in zip(names, of)}, "measured"
        except CuzoError as exc:  # no mesh of one of the two sections: the bound
            logger.debug("plane width: not measured (%s)", exc)
    top = max(change.values())
    logger.debug("plane width: change %.2e (%s), bound %.2e", top, kind, bound)
    if top < SKIP_BELOW:
        return None
    default = default_plane_width(r)[1]
    named = " and ".join(f"plane '{p['layer']}' is {p['width']:g} um wide" for p in few)
    how = "this width" if kind == "measured" else "this width at most"
    return change, {"change": change, "kind": kind, "default_width": default}, WARNING.format(
        planes=named, default=default, how=how, change=100.0 * top)
