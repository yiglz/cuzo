"""Conductor roughness of a general line (a broadside pair, a pair of two different traces, three or four traces): the
geometry of its displaced section. `roughness.rough_conductor` solves the sections; the model, its corner term and their
constants are those of one line and a symmetric pair, unchanged.

**The faces.** Traces side by side all take the signal layer's faces. A broadside pair's second trace takes the faces of
its own layer. A coplanar ground's bottom, top and gap face take the signal layer's, its far end is smooth and stays.

**The displaced section.** Each rough face moves parallel to itself along its outward normal, so with r = (w − w_top)/2
and L_s = √(r² + t²) a trace becomes t′ = t + m_b + m_t, w′ = w + 2(m_s·L_s + r·m_b)/t, w_top′ = w_top + 2(m_s·L_s −
r·m_t)/t (`roughness.displaced`). The traces' centres stay: a gap between traces a and b becomes
gap − ((w_a′ − w_a) + (w_b′ − w_b))/2, a coplanar gap g − (w′ − w), a ground's width w_gnd + (w′ − w)/2. The distance
between two facing copper faces shrinks by the sum of their moves: trace to plane, and trace to trace in a broadside pair.
A plane grows by its facing face's move and keeps its resolved width. The section is drawn from these resolved dimensions
alone, so a mask, a cover or several dielectric layers need no form of their own (the conductor solve reads no
dielectric).
"""

from __future__ import annotations

import math
from dataclasses import replace

from cuzo.errors import InvalidInputError
from cuzo.geometry.families import ResolvedStripline
from cuzo.geometry.loss import trace_edges

SECOND = "second_"  # the move keys of a broadside pair's trace on `broadside_layer`: second_bottom, second_top, …
SECOND_KEYS = (SECOND + "bottom", SECOND + "top", SECOND + "sides")
ROUGH_SECTION_MESH = (
    "roughness: the conductor-loss mesh of the cross-section moved for {f_ghz:.4g} GHz ({moves}) could not be built; the "
    "smallest top / bottom width ratio of its traces is {r_moved:.3g} (drawn: {r_drawn:.3g}). The mesher's message: ")

Dim = tuple[str, float, float, str, tuple[str, ...]]  # name, moved (µm), drawn (µm), layer, the two faces' move keys


def _trace_keys(broadside: bool) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
    first = ("bottom", "top", "sides")
    return first, (SECOND_KEYS if broadside else first)  # type: ignore[return-value]


def moved_line(r: ResolvedStripline, planes: list[dict], moves: dict[str, float], signal: str
               ) -> tuple[ResolvedStripline, list[dict], list[Dim]]:
    """The resolved line and planes (`geometry.loss.return_planes`' form) with the faces moved outward by ``moves`` (µm),
    and every dimension that two faces bound: its name, moved and drawn value, the stackup layer of its first face and
    the move keys of its two faces. ``signal``: the signal layer's id. Raises nothing: the caller checks the dimensions."""
    from cuzo.roughness import displaced

    broadside = r.family == "broadside_sl"
    k1, k2 = _trace_keys(broadside)
    m1, m2 = tuple(moves[k] for k in k1), tuple(moves[k] for k in k2)
    dims: list[Dim] = []
    second_layer = signal if not broadside else r.trace_layer_ids[1 if r.signal_lower else 0]

    def trace(k: int, t: float, w: float, top: float, m: tuple, keys: tuple, layer: str) -> tuple[float, float, float]:
        t2, w2, top2 = displaced(t, w, top, *m)
        assert top2 is not None  # a top width was given
        dims.append((f"thickness of trace {k}", t2, t, layer, keys[:2]))
        dims.append((f"bottom width of trace {k}", w2, w, layer, (keys[2], keys[2])))
        dims.append((f"top width of trace {k}", top2, top, layer, (keys[2], keys[2])))
        return t2, w2, top2

    top = r.w if r.w_top is None else r.w_top
    t, w, wt = trace(1, r.t, r.w, top, m1, k1, signal)
    dw = [w - r.w]
    new: dict = {"t": t, "w": w, "w_top": wt}
    below, above = moves["plane_below"], moves["plane_above"]
    lower_keys = upper_keys = k1
    if broadside:
        w0, t0 = r.w if r.w2 is None else r.w2, r.t if r.t2 is None else r.t2
        t2, w2, _ = trace(2, t0, w0, w0, m2, k2, second_layer)
        new.update(w2=w2, t2=t2)
        (lower_keys, m_lo), (upper_keys, m_up) = ((k1, m1), (k2, m2)) if r.signal_lower else ((k2, m2), (k1, m1))
        lo_layer, up_layer = r.trace_layer_ids
        assert r.h_mid is not None
        new["h_mid"] = r.h_mid - (m_lo[1] + m_up[0])
        dims.append(("distance between the traces", new["h_mid"], r.h_mid, lo_layer, (lower_keys[1], upper_keys[0])))
    else:
        m_lo = m_up = m1
        lo_layer = up_layer = signal
        if r.s is not None:
            if r.w2 is not None:
                w0 = r.w2
                _, w2, wt2 = trace(2, r.t, w0, w0 if r.w_top2 is None else r.w_top2, m1, k1, signal)
                new.update(w2=w2, w_top2=wt2)
                dw.append(w2 - w0)
            else:
                dw.append(dw[0])
            new["s"] = r.s - (dw[0] + dw[1]) / 2
            dims.append(("gap between traces 1 and 2", new["s"], r.s, signal, ("sides", "sides")))
        more = []
        for k, (gap, w0, wt0) in enumerate(r.more, start=3):
            _, w2, wt2 = trace(k, r.t, w0, wt0, m1, k1, signal)
            dw.append(w2 - w0)
            g2 = gap - (dw[-2] + dw[-1]) / 2
            dims.append((f"gap between traces {k - 1} and {k}", g2, gap, signal, ("sides", "sides")))
            more.append((g2, w2, wt2))
        new["more"] = tuple(more)
    new["h"] = r.h - (m_lo[0] + below)
    dims.append((f"distance from the traces to return plane {planes[0]['layer']}", new["h"], r.h, lo_layer,
                 (lower_keys[0], "plane_below")))
    if len(planes) == 2:
        assert r.h_top is not None
        new["h_top"] = r.h_top - (m_up[1] + above)
        dims.append((f"distance from the traces to return plane {planes[1]['layer']}", new["h_top"], r.h_top, up_layer,
                     (upper_keys[1], "plane_above")))
    if r.family == "gcpw":
        assert r.g is not None and r.w_gnd is not None
        new["g"], new["w_gnd"] = r.g - dw[0], r.w_gnd + dw[0] / 2
        e, e2 = (r.w - top) / 2, (w - wt) / 2
        dims += [("gap between a trace and a ground", new["g"], r.g, signal, ("sides", "sides")),
                 ("ground width", new["w_gnd"], r.w_gnd, signal, ()),
                 ("ground top width", new["w_gnd"] - e2, r.w_gnd - e, signal, ())]
    moved = []
    for p, m in zip(planes, (below, above)):
        moved.append({**p, "thickness": p["thickness"] + m})
        dims.append((f"thickness of return plane {p['layer']}", p["thickness"] + m, p["thickness"], p["layer"], ()))
    return replace(r, **new), moved, dims


def check(dims: list[Dim], path_of: dict[str, str], message: str, **words) -> None:
    """`InvalidInputError` on the roughness field of the layer whose dimension is not > 0."""
    for what, value, drawn, layer, _ in dims:
        if value <= 0:
            raise InvalidInputError(path_of[layer], message.format(what=what, value=value, drawn=drawn, **words))


def dc_areas(faces: dict, r: ResolvedStripline, planes: list[dict], path_of: dict[str, str], signal: str,
             plane_ids: tuple[str, ...], second: str | None) -> dict:
    """`roughness.dc_areas` of a general line: each conductor group's copper area at DC (every rough face inside the drawn
    one by its level) against its drawn area, µm²; `InvalidInputError` where a dimension would not be > 0."""
    from cuzo.roughness import DC_DIMENSION, MOVE_KEYS, _move_key

    mv = {k: 0.0 for k in (*MOVE_KEYS, *SECOND_KEYS)}
    for f in faces.values():
        mv[_move_key(f, plane_ids, second)] = -f.level_um
    r2, planes2, dims = moved_line(r, planes, mv, signal)
    check(dims, path_of, DC_DIMENSION)

    def traces(x: ResolvedStripline) -> float:
        return sum(t * (w + top) / 2 for _, w, top, _, t in trace_edges(x))

    out = {"traces": {"drawn_um2": traces(r), "dc_um2": traces(r2)},
           "return": {"drawn_um2": sum(p["width"] * p["thickness"] for p in planes),
                      "dc_um2": sum(p["width"] * p["thickness"] for p in planes2)}}
    if r.family == "gcpw":
        def grounds(x: ResolvedStripline) -> float:  # two grounds, each t · (its bottom width + its top width) / 2
            assert x.w_gnd is not None and x.w_top is not None
            return x.t * (2 * x.w_gnd - (x.w - x.w_top) / 2)
        out["grounds"] = {"drawn_um2": grounds(r), "dc_um2": grounds(r2)}
    for v in out.values():
        v["ratio"] = v["dc_um2"] / v["drawn_um2"]
    return out


def thin(faces: dict, dims: list[Dim], plane_ids: tuple[str, ...], second: str | None, share: float) -> bool:
    """Whether a moved thickness, top width, gap or distance is below ``share``·Rq of each of the two faces bounding it."""
    from cuzo.roughness import _move_key

    rq = {_move_key(f, plane_ids, second): f.rq_um for f in faces.values()}
    for what, value, _, _, keys in dims:
        rqs = sum(rq.get(k, 0.0) for k in keys)
        if rqs > 0 and value < share * rqs and not what.startswith("bottom width"):
            return True
    return False


def low_band(r: ResolvedStripline, sigma: list[float], f_hz: float, limit: float) -> bool:
    """Whether a trace's drawn thickness is at most ``limit`` skin depths (``sigma``: S/m per trace)."""
    if f_hz == 0:
        return True
    # μ0 typed as 4e-7·π, as in `roughness.flags_at`
    return any(t * 1e-6 * math.sqrt(math.pi * f_hz * 4e-7 * math.pi * s) <= limit
               for (_, _, _, _, t), s in zip(trace_edges(r), sigma))


def ratio(r: ResolvedStripline) -> float:
    """The smallest top / bottom width ratio of the traces."""
    return min(top / w for _, w, top, _, _ in trace_edges(r))
