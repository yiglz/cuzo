"""The magnetoquasistatic cross-section of a line for conductor loss.

From the resolved geometry (`families.ResolvedStripline`, µm) and the return planes (`loss.return_planes`, µm), the
conductors as convex quadrilaterals in metres, on the symmetry half x ≥ 0 (every supported line is symmetric about
x = 0: a single trace centred, a pair mirrored), in the outer box.

* **Conductors:** the trace(s) (base w on its bottom face, top w_top, thickness t; conductor 0 in the half) and the
  return plane(s) (W wide, centred, the stackup's copper thickness; conductor 1, a stripline's two planes one
  conductor). Edge order of every quadrilateral: bottom, right, top, left (counter-clockwise from the bottom-left).
* **Along-face rule inputs** (`mesh.conductor`): a trace's faces are capped at h_in; a plane's long faces carry the
  projections of the trace's bottom corners as feature points and grow up to the box's far size (marked by a cap of
  0); a plane's ends are capped at h_in.
* **The box** (the chosen outer boundary of the conductor solve): a square of half-side R = 4W centred at x = 0 and
  halfway between the lowest and the highest conductor surface; its half for the symmetry half.

The conductivity (S/m) is required on the signal layer and every return plane's layer (`conductivity`); it has no
default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from cuzo.errors import InvalidInputError, UnsupportedStructureError
from cuzo.geometry.families import ResolvedStripline
from cuzo.mesh.conductor import N_FAR, Quad, Section

# The families whose conductor section the solve builds. coated_ms and embedded_ms: the conductor solve treats the
# magnetoquasistatic field with μ0 everywhere, so the dielectrics (mask, cover, slabs) do not enter it and the section
# is that of the uncoated, uncovered line with the same conductors. Layered lines resolve to surface_ms / sym_sl /
# offset_sl. gcpw: with a finite `w_gnd` only; the coplanar grounds and the plane are one conductor of several pieces
# with one voltage gradient.
FAMILIES = ("surface_ms", "sym_sl", "offset_sl", "coated_ms", "embedded_ms", "gcpw")
WIDE_GROUND = ("conductor loss needs a finite coplanar ground width (structure.w_gnd): with grounds that reach the box's "
               "walls, R and L have no finite limit")
UNEQUAL_NET = "conductor loss: coplanar grounds and a plane of different conductivity are not supported yet"
BOX_PER_WIDTH = 4.0  # R = 4W: the chosen half-side of the outer box per plane width W


@dataclass(frozen=True)
class LineSection:
    section: Section  # the symmetry half
    d_min: float  # the smallest conductor dimension (m)
    sigma: dict[int, float]  # S/m per conductor index
    pair: bool
    box_half_side: float  # R (m)
    coplanar: bool = False  # coplanar grounds (gcpw): conductor 1's pieces include them


def conductivities(stackup: dict, signal_id: str, plane_ids: tuple[str, ...]) -> dict[str, float]:
    """`conductivity` of the signal layer and each plane layer (S/m), validated: present, finite and > 0."""
    raw = {d.get("id"): d for d in stackup.get("layers", []) if isinstance(d, dict)}
    out = {}
    for lid in (signal_id, *plane_ids):
        i = next(k for k, d in enumerate(stackup["layers"]) if d.get("id") == lid)
        path = f"stackup.layers[{i}].conductivity"
        v = raw[lid].get("conductivity")
        if v is None:
            raise InvalidInputError(path, "conductor loss needs the copper conductivity (S/m) of every conductor; "
                                          "there is no default")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise InvalidInputError(path, "must be a finite number > 0 (S/m)")
        out[lid] = float(v)
    return out


def line_section(r: ResolvedStripline, planes_um: list[dict], sigma_by_layer: dict[str, float], signal_id: str,
                 um: float) -> LineSection:
    """The half cross-section in metres (``um`` = metres per µm: the caller's one unit conversion)."""
    if r.family not in FAMILIES:
        raise UnsupportedStructureError(f"conductor loss: family {r.family} is not supported yet "
                                        f"(supported: {', '.join(FAMILIES)}, single or coupled)")
    w, t, h = r.w * um, r.t * um, r.h * um
    w_top = (r.w_top if r.w_top is not None else r.w) * um
    e = (w - w_top) / 2
    pair = r.s is not None
    x_l = r.s * um / 2 if pair else 0.0  # the trace's left bottom corner in the half
    sigma = {0: sigma_by_layer[signal_id]}
    plane_sig = {sigma_by_layer[p["layer"]] for p in planes_um}
    if len(plane_sig) != 1:
        raise UnsupportedStructureError("conductor loss: return planes of different conductivity are not supported yet")
    sigma[1] = plane_sig.pop()
    coplanar = r.family == "gcpw"
    if coplanar and r.w_gnd is None:
        raise UnsupportedStructureError(WIDE_GROUND)
    if coplanar and sigma[1] != sigma[0]:  # the grounds take the signal layer's σ; a plane of another σ is refused
        raise UnsupportedStructureError(UNEQUAL_NET)
    W = max(p["width"] for p in planes_um) * um
    t_rs = [p["thickness"] * um for p in planes_um]
    # gcpw: the coplanar ground of this half, on the signal layer, from the gap to the gap + w_gnd at its bottom face;
    # its gap-facing edge carries the trace's etch, as the lossless builder's `_ground_shape`
    x_gap = (r.s * um / 2 + w if pair else w / 2) if coplanar else 0.0  # the trace's outer bottom edge
    x0 = x_gap + (r.g * um if coplanar else 0.0)
    x1 = x0 + (r.w_gnd * um if coplanar else 0.0)
    d_min = min(t, w_top, *t_rs, *((x1 - x0 - e,) if coplanar else ()))
    if pair:  # the whole trace at x_l … x_l + w
        tv = ((x_l, h), (x_l + w, h), (x_l + w - e, h + t), (x_l + e, h + t))
        trace = Quad(tv, 0, (True, True, True, True), (0, 1), cap=(d_min / 6.0,) * 4)  # type: ignore[arg-type]
        feats = (x_l, x_l + w)
    else:  # the half trace 0 … w/2, its left side the symmetry cut
        tv = ((0.0, h), (w / 2, h), (w_top / 2, h + t), (0.0, h + t))
        trace = Quad(tv, 0, (True, True, True, False), (0, 1), cap=(d_min / 6.0,) * 4)  # type: ignore[arg-type]
        feats = (w / 2,)
    quads = [trace]
    if coplanar:  # the ground: index 1 with the plane (one net); its gap face (edge 3) and far end (edge 1) capped like
        # a trace's faces, its long faces graded from both corners and growing (a plane's rule); the plane's facing face
        # gets the ground's bottom corners as feature points
        gv = ((x0, h), (x1, h), (x1, h + t), (x0 + e, h + t))
        quads.append(Quad(gv, 1, (True, True, True, True), (0, 3), cap=(0.0, d_min / 6.0, 0.0, d_min / 6.0),
                          signal=False))  # type: ignore[arg-type]
        feats = (*feats, x0, x1)
    b = r.h + r.t + (r.h_top or 0.0)
    two = len(planes_um) == 2
    for p, t_r in zip(planes_um, t_rs):
        Wp = p["width"] * um
        upper = two and p is planes_um[1]
        y0 = b * um if upper else -t_r
        v = ((0.0, y0), (Wp / 2, y0), (Wp / 2, y0 + t_r), (0.0, y0 + t_r))
        if upper:  # the facing face is the bottom (edge 0), from x = 0
            quads.append(Quad(v, 1, (True, True, True, False), (0, 1), features=(feats, (), (), ()),
                              cap=(0.0, d_min / 6.0, 0.0, d_min / 6.0), signal=False))
        else:  # the facing face is the top (edge 2), from x = W/2
            quads.append(Quad(v, 1, (True, True, True, False), (2, 1),
                              features=((), (), tuple(Wp / 2 - x for x in feats), ()),
                              cap=(0.0, d_min / 6.0, 0.0, d_min / 6.0), signal=False))
    # halfway between the lowest and the highest conductor surface (planes of equal thickness on a stripline: b / 2)
    yc = 0.5 * (-t_rs[0] + (b * um + t_rs[1] if two else h + t))
    R = BOX_PER_WIDTH * W
    # a pair's half-gap, from the symmetry line to the trace's inner base corner over the trace's height, capped at
    # (s/2) / N_FAR: at least N_FAR cells across the half-gap, whatever s (the interval rule of `mesh.conductor`)
    caps = ((0.0, x_l, h, h + t, x_l / N_FAR),) if pair else ()
    if coplanar:  # the gap between the trace and the ground: the same interval rule, g / N_FAR
        caps = (*caps, (x_gap, x0, h, h + t, (x0 - x_gap) / N_FAR))
    sec = Section(tuple(quads), (0.0, R, yc - R, yc + R), symmetric=True, caps=caps)
    return LineSection(sec, d_min, sigma, pair, R, coplanar)
