"""Lossy mode, the input side: the dielectric loss models, the material pieces and the return planes.

Pure functions on the validated stackup, the raw stackup dict (the loss fields `df`, `df_freq`, `model` are accepted
and ignored by `stackup-v0` validation, so they are read here, in a lossy call only), the structure
and the resolved geometry (µm). Nothing here meshes or solves.

- `material_losses`: the dielectric loss model of every material of the cross-section that has `df`, validated.
- `stack_pieces`: the horizontal pieces of the cross-section in the builder's coordinates (µm; y = 0 at the lower
  plane, or at the substrate's bottom for coplanar lines), each with the key of the material it is made of, so a
  caller can give each meshed region its tan δ (`region_keys`).
- `return_planes`: the resolved width and thickness of each reference plane.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Any

from cuzo.errors import InvalidInputError, UnsupportedStructureError
from cuzo.geometry._fields import check_keys, number, one_of, positive, require_dict
from cuzo.geometry.families import ResolvedStripline
from cuzo.geometry.stackup import Layer
from cuzo.geometry.structure import Structure

DF_MAX = 0.1  # the largest df of the first-order dielectric-loss model (G to first order in tan δ); above it
# InvalidInputError
MODELS = ("constant", "wideband_debye")
# The wideband Debye model's default relaxation band, 1 kHz to 1 THz: a chosen default, which describes no particular
# material.
DEBYE_F1_HZ = 1e3
DEBYE_F2_HZ = 1e12
# The default width rule of a return plane, W = w_span + 2·k·d: k at or above the margins of the reference
# cross-sections it was set on (microstrip 39.5 / 38.5 h, stripline 1.77 / 1.37 b), where doubling W changed C and C0
# by less than 0.1 %.
K_ONE_PLANE = 40.0
K_TWO_PLANES = 2.0


def debye_ab(f_hz: float, f1_hz: float, f2_hz: float) -> tuple[float, float]:
    """A(ω) and B(ω) of the wideband Debye model: ε′ = ε∞ + Δε·A, ε″ = Δε·B, with
    A = ½ ln((ω₂² + ω²)/(ω₁² + ω²)) / ln(ω₂/ω₁) and B = (arctan(ω/ω₁) − arctan(ω/ω₂)) / ln(ω₂/ω₁). The ratios need
    only frequencies (the 2π cancels)."""
    lr = math.log(f2_hz / f1_hz)
    return (0.5 * math.log((f2_hz ** 2 + f_hz ** 2) / (f1_hz ** 2 + f_hz ** 2)) / lr,
            (math.atan(f_hz / f1_hz) - math.atan(f_hz / f2_hz)) / lr)


def debye_eps(f_hz: float, eps_inf: float, d_eps: float, f1_hz: float, f2_hz: float) -> complex:
    """ε(ω)/ε0 = ε′ − jε″ of the wideband Debye model (time convention e^{jωt}).

    Definition (the model of Djordjević et al., IEEE Trans. EMC 43 (4), 2001, derived here from its definition):
    Debye relaxations 1/(1 + jωτ) with weights uniform in ln τ between τ_a = 1/ω₂ and τ_b = 1/ω₁, strength Δε,
    above ε∞: ε = ε∞ + (Δε / ln(ω₂/ω₁)) ∫ d(ln τ) / (1 + jωτ). Derivation: with u = ln τ, 1/(1 + jωe^u) =
    1 − jωe^u/(1 + jωe^u), whose antiderivative is u − ln(1 + jωe^u) = −ln(e^{−u} + jω); between the limits,
    ln((ω₂ + jω)/(ω₁ + jω)). Hence ε = ε∞ + Δε·ln((ω₂ + jω)/(ω₁ + jω))/ln(ω₂/ω₁): ε(0) = ε∞ + Δε, ε(∞) = ε∞, causal as a
    positive superposition of Debye terms. The closed form agrees with the defining integral (Gauss–Legendre in ln τ,
    13 frequencies from 0 to 1e16 Hz) to 1.7e-13."""
    return eps_inf + d_eps * cmath.log(complex(f2_hz, f_hz) / complex(f1_hz, f_hz)) / math.log(f2_hz / f1_hz)


def debye_fit(dk: float, fa_hz: float, df: float, fb_hz: float, f1_hz: float, f2_hz: float) -> tuple[float, float]:
    """(ε∞, Δε) such that ε′(f_a) = Dk and ε″/ε′ = Df at f_b: linear in (ε∞, Δε),
    Δε = Df·Dk / (B(f_b) − Df·(A(f_b) − A(f_a))), ε∞ = Dk − Δε·A(f_a). Raises ValueError when the denominator is not
    positive or ε∞ < 1 (the caller turns it into InvalidInputError with the field path)."""
    a_a, _ = debye_ab(fa_hz, f1_hz, f2_hz)
    a_b, b_b = debye_ab(fb_hz, f1_hz, f2_hz)
    den = b_b - df * (a_b - a_a)
    if den <= 0:
        raise ValueError("the model cannot reach this Df at df_freq with these f1, f2")
    d_eps = df * dk / den
    eps_inf = dk - d_eps * a_a
    if eps_inf < 1:
        raise ValueError(f"the fitted high-frequency permittivity ε∞ = {eps_inf:.4g} is below 1")
    return eps_inf, d_eps


@dataclass(frozen=True)
class DielectricLoss:
    """The resolved loss model of one material. ``key``: the layer id, or
    "<signal layer id>.fill" for a fill material."""

    key: str
    model: str  # "constant" | "wideband_debye"
    er: float
    df: float
    er_freq_hz: float | None
    df_freq_hz: float | None
    f1_hz: float | None = None  # wideband Debye only
    f2_hz: float | None = None
    eps_inf: float | None = None
    d_eps: float | None = None

    def at(self, f_hz: float) -> tuple[float, float]:
        """(ε′, tan δ) at ``f_hz``. The constant model: εr and df at every frequency (not causal: a constant ε″/ε′ at
        all frequencies violates the Kramers–Kronig relations; it matches materials defined per frequency point). The
        wideband Debye model: `debye_eps`."""
        if self.model == "constant":
            return self.er, self.df
        e = debye_eps(f_hz, self.eps_inf, self.d_eps, self.f1_hz, self.f2_hz)
        return e.real, -e.imag / e.real + 0.0  # + 0.0: ε″(0) = 0 reads 0.0, not −0.0

    @property
    def frequency_dependent(self) -> bool:
        return self.model != "constant"

    def report(self) -> dict:
        """`loss_model.dielectric.<key>`: the model used and its parameters."""
        out = {"model": self.model, "er": self.er, "er_freq_hz": self.er_freq_hz, "df": self.df,
               "df_freq_hz": self.df_freq_hz}
        if self.model == "wideband_debye":
            out.update(eps_inf=self.eps_inf, d_eps=self.d_eps, f1_hz=self.f1_hz, f2_hz=self.f2_hz)
        return out

    def params(self) -> tuple:
        return (self.model, self.er, self.df, self.er_freq_hz, self.df_freq_hz, self.f1_hz, self.f2_hz)

    def same_loss(self, other: DielectricLoss) -> bool:
        return self.params() == other.params()


def _raw_layers(stackup: dict) -> dict[str, dict]:
    return {d["id"]: d for d in stackup["layers"]}


def _loss(m: dict, path: str, key: str, er: float) -> DielectricLoss | None:
    """A material's loss model in a lossy call, or None without `df` (lossless), validated."""
    if "df" not in m:
        for k in ("df_freq", "model"):
            if k in m:
                raise InvalidInputError(f"{path}.{k}", "given without df")
        return None
    df = number(m["df"], f"{path}.df")
    if not 0 <= df <= DF_MAX:
        raise InvalidInputError(f"{path}.df", f"must be between 0 and {DF_MAX} (the first-order dielectric-loss model "
                                "of a lossy call)")
    df_freq = None if m.get("df_freq") is None else positive(m["df_freq"], f"{path}.df_freq")
    er_freq = None if m.get("er_freq") is None else positive(m["er_freq"], f"{path}.er_freq")
    model, spec = "wideband_debye", {}  # the default
    if "model" in m:
        spec = require_dict(m["model"], f"{path}.model")
        model = one_of(spec.get("type"), f"{path}.model.type", MODELS)
        if model == "constant":
            check_keys(spec, f"{path}.model", {"type"}, set())
        else:
            check_keys(spec, f"{path}.model", {"type"}, {"f1_hz", "f2_hz"})
    if model == "constant":
        return DielectricLoss(key, model, er, df, er_freq, df_freq)
    # The wideband Debye model.
    if df_freq is None:
        raise InvalidInputError(f"{path}.df_freq", "required for the wideband Debye model (the frequency of df)")
    er_freq = df_freq if er_freq is None else er_freq
    f1 = DEBYE_F1_HZ if spec.get("f1_hz") is None else positive(spec["f1_hz"], f"{path}.model.f1_hz")
    f2 = DEBYE_F2_HZ if spec.get("f2_hz") is None else positive(spec["f2_hz"], f"{path}.model.f2_hz")
    if not f1 < f2:
        raise InvalidInputError(f"{path}.model", f"f1_hz ({f1:g}) must be below f2_hz ({f2:g})")
    try:
        eps_inf, d_eps = debye_fit(er, er_freq, df, df_freq, f1, f2)
    except ValueError as exc:
        raise InvalidInputError(path, f"the wideband Debye model cannot represent er {er:g} at {er_freq:g} Hz and "
                                f"df {df:g} at {df_freq:g} Hz: {exc}") from exc
    return DielectricLoss(key, model, er, df, er_freq, df_freq, f1, f2, eps_inf, d_eps)


def material_losses(stackup: dict, layers: tuple[Layer, ...], st: Structure, r: ResolvedStripline
                    ) -> tuple[dict[str, DielectricLoss], list[str]]:
    """The loss model of every material in the cross-section that has `df` (key → model), and the warnings for
    dielectric layers of the cross-section without `df` (lossless there). Air is never warned."""
    raw = _raw_layers(stackup)
    by_id = {layer.id: layer for layer in layers}
    k_of = {lid: k for k, lid in enumerate(raw)}
    out: dict[str, DielectricLoss] = {}
    warnings: list[str] = []
    ids = [*r.ids_below, *r.ids_mid, *r.ids_above, *([r.substrate_id] if r.substrate_id else []),
           *([r.mask_id] if r.mask_id else [])]
    for lid in dict.fromkeys(ids):
        layer = by_id[lid]
        path = f"stackup.layers[{k_of[lid]}].material"
        loss = _loss(require_dict(raw[lid].get("material"), path), path, lid, layer.material.er)
        if loss is None:
            warnings.append(f"lossy call: dielectric layer '{lid}' has no df; it is taken as lossless (tan δ = 0)")
        else:
            out[lid] = loss
    # each trace layer with the layer(s) its fill is made of: the signal layer; a broadside pair's two trace layers
    fills = (tuple(zip(r.trace_layer_ids, (r.fill_ids, r.fill_ids_upper))) if r.trace_layer_ids
             else ((st.signal_layer, r.fill_ids),))
    for lid, fill_ids in fills:
        signal = by_id[lid]
        fill_key = f"{signal.id}.fill"
        if fill_key in fill_ids:
            path = f"stackup.layers[{k_of[signal.id]}].fill"
            loss = _loss(require_dict(raw[signal.id].get("fill"), path), path, fill_key, signal.fill.er)
            if loss is None:
                warnings.append(f"lossy call: the fill material of '{signal.id}' has no df; it is taken as lossless")
            else:
                out[fill_key] = loss
        if len(fill_ids) == 2:  # the equal-εr default fill: its side matters only if the two sides' losses differ
            a, b = (out.get(k) for k in fill_ids)
            if (a is None) != (b is None) or (a is not None and not a.same_loss(b)):
                raise InvalidInputError(f"stackup layer '{signal.id}'.fill",
                                        "the dielectrics on both sides of the trace have the same εr but different "
                                        "loss; give 'above', 'below' or a material for the fill")
    return out, warnings


def stack_pieces(r: ResolvedStripline) -> list[tuple[float, float, str | None]]:
    """The cross-section's horizontal pieces (y0, y1, material key or None for air), µm, bottom first, in the
    builder's coordinates (geometry/builder.py: `_slabs`, `_ms_slabs`, `_cp_slabs`). The last piece reaches up to
    +inf (air, or the upper plane's dielectric for stripline, which ends at b); cpw adds air below y = 0."""
    fill = r.fill_ids[0] if r.fill_ids else None
    if r.family == "broadside_sl":  # below, the lower trace's layer, between the traces, the upper trace's layer, above
        return _broadside_pieces(r)
    if r.g is not None:  # cpw / gcpw
        out = [] if r.family == "gcpw" else [(-math.inf, 0.0, None)]
        return [*out, (0.0, r.h, r.substrate_id), (r.h, r.h + r.t, fill), (r.h + r.t, math.inf, None)]
    below = r.below if r.below is not None else ((r.h, r.er_below),)
    pieces, y = [], r.h
    for (d, _), lid in zip(below, r.ids_below):
        pieces.append((y - d, y, lid))
        y -= d
    pieces.reverse()
    pieces.append((r.h, r.h + r.t, fill))
    y = r.h + r.t
    if r.h_top is not None:  # stripline: the slabs above, to the upper plane
        above = r.above if r.above is not None else ((r.h_top, r.er_above),)
    else:  # microstrip: the embedded cover (with a planar mask beyond it), then air
        above = r.above or ()
    for (d, _), lid in zip(above, r.ids_above):
        pieces.append((y, y + d, lid))
        y += d
    if r.h_top is None:
        pieces.append((y, math.inf, None))
    return pieces


def _broadside_pieces(r: ResolvedStripline) -> list[tuple[float, float, str | None]]:
    """A broadside pair's pieces in the builder's coordinates (`builder._broadside_slabs`): the plane at y = 0, the
    lower trace at y = h."""
    def stack(y: float, slabs, ids) -> tuple[list, float]:
        out = []
        for (d, _), lid in zip(slabs, ids):
            out.append((y, y + d, lid))
            y += d
        return out, y

    t_lo, t_up = (r.t, r.t if r.t2 is None else r.t2) if r.signal_lower else (r.t if r.t2 is None else r.t2, r.t)
    below = r.below if r.below is not None else ((r.h, r.er_below),)
    pieces, y = [], r.h
    for (d, _), lid in zip(below, r.ids_below):
        pieces.append((y - d, y, lid))
        y -= d
    pieces.reverse()
    pieces.append((r.h, r.h + t_lo, r.fill_ids[0] if r.fill_ids else None))
    mid, y = stack(r.h + t_lo, r.mid, r.ids_mid)
    pieces += mid
    pieces.append((y, y + t_up, r.fill_ids_upper[0] if r.fill_ids_upper else None))
    above, _ = stack(y + t_up, r.above if r.above is not None else ((r.h_top, r.er_above),), r.ids_above)
    return pieces + above


def _loss_class(losses: dict[str, DielectricLoss], key: str | None) -> tuple:
    """Two pieces of one loss class may share a region: lossless (no `df`, or air), or the same model and parameters
    (with the wideband Debye model also f1, f2: then ε′(f) is the same too)."""
    m = None if key is None else losses.get(key)
    return ("lossless",) if m is None else m.params()


def named_pieces(r: ResolvedStripline) -> list[tuple[str, float, str | None]]:
    """The cross-section's horizontal pieces, bottom first, with the builder's names (geometry/builder.py
    `_named_stack`, `_ms_slabs`: B<i> below from the trace, F the trace-layer fill, A<i> above (stripline) or C<i> the
    cover (microstrip), AIR), their εr and their material key (None: air). Not defined for coplanar lines."""
    fill = r.fill_ids[0] if r.fill_ids else None
    below = r.below if r.below is not None else ((r.h, r.er_below),)
    out = [(f"B{i}", er, lid) for i, ((_, er), lid) in enumerate(zip(below, r.ids_below))][::-1]
    out.append(("F", r.er_fill, fill))
    if r.h_top is not None:
        above = r.above if r.above is not None else ((r.h_top, r.er_above),)
        out += [(f"A{i}", er, lid) for i, ((_, er), lid) in enumerate(zip(above, r.ids_above))]
    else:
        out += [(f"C{i}", er, lid) for i, ((_, er), lid) in enumerate(zip(r.above or (), r.ids_above))]
        out.append(("AIR", 1.0, None))  # air as εr = 1 (vacuum)
    return out


def loss_split_groups(r: ResolvedStripline, losses: dict[str, DielectricLoss], force: bool = False
                      ) -> tuple[frozenset[str], ...]:
    """The builder's `split` groups for a lossy call: () when no run of neighbouring equal-εr
    pieces mixes loss classes (the regions are merged as in a lossless call), else one group per loss class, so that
    `builder._merge_named` keeps pieces of different classes apart and merges the rest as before. ``force`` (tests):
    every piece apart. Coplanar lines have no split: a mixed run there raises UnsupportedStructureError. A broadside
    pair has none either: `region_keys` refuses one of its merged slabs that mixes losses."""
    if r.family == "broadside_sl":
        return ()
    if r.g is not None:
        pieces = [("S", r.er_below, r.substrate_id), ("F", r.er_fill, r.fill_ids[0] if r.fill_ids else None)]
        if r.er_below == r.er_fill and _loss_class(losses, pieces[0][2]) != _loss_class(losses, pieces[1][2]):
            raise UnsupportedStructureError(
                f"a lossy call cannot give one loss to the coplanar line's substrate '{r.substrate_id}' and the trace "
                "layer's fill, which have the same εr but different loss (a coplanar line takes one loss per εr)")
        return ()
    pieces = named_pieces(r)
    if force:
        return tuple(frozenset({name}) for name, _, _ in pieces)
    mixed, run = False, [pieces[0]]
    for p in pieces[1:]:
        if p[1] == run[-1][1]:
            run.append(p)
            continue
        mixed |= len({_loss_class(losses, k) for _, _, k in run}) > 1
        run = [p]
    mixed |= len({_loss_class(losses, k) for _, _, k in run}) > 1
    if not mixed:
        return ()
    classes: dict[tuple, set[str]] = {}
    for name, _, key in pieces:
        classes.setdefault(_loss_class(losses, key), set()).add(name)
    return tuple(frozenset(v) for v in classes.values())


def region_keys(regions: list[tuple[float, float] | None], pieces_si: list[tuple[float, float, str | None]],
                mask_key: str | None, losses: dict[str, DielectricLoss], eps: float) -> list[str | None]:
    """The material key of each meshed region: ``regions`` holds (y0, y1) of a horizontal slab (m), or None for a
    mask overlay piece (the coated microstrip's mask). A slab made of several pieces (the builder merges neighbouring
    slabs of equal εr) must have one loss: otherwise UnsupportedStructureError.
    Pieces without a loss model map to None (lossless)."""
    out: list[str | None] = []
    for reg in regions:
        if reg is None:
            out.append(mask_key if mask_key in losses else None)
            continue
        y0, y1 = reg
        keys = [k for a, b, k in pieces_si if min(b, y1) - max(a, y0) > eps]
        lossy = [losses.get(k) for k in keys if k is not None]
        models = [m for m in lossy if m is not None]
        if not models:
            out.append(None)
            continue
        first = models[0]
        if len(models) != len(keys) or any(not first.same_loss(m) for m in models):
            names = ", ".join(sorted({k for k in keys if k is not None})) or "air"
            raise UnsupportedStructureError(
                f"a lossy call cannot give one loss to the region of equal εr made of {names} (with air)"
                if None in keys else
                f"a lossy call cannot give one loss to the region of equal εr made of the layers {names}, whose losses "
                "differ; the cross-section merges dielectrics of equal εr into one region")
        out.append(first.key)
    return out


def trace_edges(r: ResolvedStripline) -> list[tuple[float, float, float, float, float]]:
    """Every trace as (x of its bottom-left corner, bottom width, top width, bottom face y, thickness), µm, in the
    lossless builder's coordinates and the matrices' conductor order: one line centred on x = 0; a pair's gap centred
    on x = 0, each further trace its gap beyond the previous one; a broadside pair's trace on the signal layer first,
    the lower one's centre at −dx/2 and the upper one's at +dx/2 (y = 0 on the lower plane's facing face)."""
    top = r.w if r.w_top is None else r.w_top
    if r.family == "broadside_sl":
        w2 = r.w if r.w2 is None else r.w2
        t2 = r.t if r.t2 is None else r.t2
        (wl, tl), (wu, tu) = ((r.w, r.t), (w2, t2)) if r.signal_lower else ((w2, t2), (r.w, r.t))
        lo = (-r.dx / 2 - wl / 2, wl, wl, r.h, tl)
        hi = (r.dx / 2 - wu / 2, wu, wu, r.h + tl + r.h_mid, tu)
        return [lo, hi] if r.signal_lower else [hi, lo]
    if r.s is None:
        return [(-r.w / 2, r.w, top, r.h, r.t)]
    w2 = r.w if r.w2 is None else r.w2
    top2 = top if r.w2 is None else (w2 if r.w_top2 is None else r.w_top2)
    out = [(-r.s / 2 - r.w, r.w, top, r.h, r.t), (r.s / 2, w2, top2, r.h, r.t)]
    x = r.s / 2 + w2
    for gap, w, wt in r.more:
        out.append((x + gap, w, wt, r.h, r.t))
        x += gap + w
    return out


def general_line(r: ResolvedStripline) -> bool:
    """A line without the mirror symmetry of one line or a symmetric pair: a broadside pair, a pair of two widths, or
    three or four traces (its conductor section is solved whole)."""
    return r.family == "broadside_sl" or (r.w2 is not None and r.w2 != r.w) or bool(r.more)


def conductor_span(r: ResolvedStripline) -> tuple[float, float]:
    """The conductors' outermost bottom edges (µm), the coplanar grounds' outer edges included."""
    tr = trace_edges(r)
    x0, x1 = min(x for x, *_ in tr), max(x + w for x, w, *_ in tr)
    if r.family == "gcpw" and r.w_gnd is not None:
        x0, x1 = x0 - r.g - r.w_gnd, x1 + r.g + r.w_gnd
    return x0, x1


def plane_distance(r: ResolvedStripline) -> float:
    """b, the distance between the two planes' facing surfaces (µm), of a line with two planes."""
    if r.family == "broadside_sl":
        return r.h + r.t + r.h_mid + (r.t if r.t2 is None else r.t2) + r.h_top
    return r.h + r.t + r.h_top


def default_plane_width(r: ResolvedStripline) -> tuple[float, float]:
    """(w_span, W): the conductors' span and the default width of a return plane, W = w_span + 2·k·d (k = 40, d = h with
    one plane; k = 2, d = b with two), in µm."""
    if general_line(r):  # the conductors' span at their bottom faces (the coplanar grounds' outer edges included)
        x0, x1 = conductor_span(r)
        span = x1 - x0
    else:  # one line or a symmetric pair, as written since 1.2
        span = r.w if r.s is None else 2 * r.w + r.s
        if r.family == "gcpw" and r.w_gnd is not None:
            span += 2 * r.g + 2 * r.w_gnd
    two = len(r.plane_ids) == 2
    d = plane_distance(r) if two else r.h
    return span, span + 2 * (K_TWO_PLANES if two else K_ONE_PLANE) * d


def return_planes(st: Structure, r: ResolvedStripline, layers: tuple[Layer, ...]) -> list[dict]:
    """Each reference plane's width and thickness (µm): the width as given in
    `structure.return_planes`, or the default rule W = w_span + 2·k·d (k = 40, d = h with one plane; k = 2, d = b with
    two); the thickness is the stackup's copper thickness of that layer. The conductor-loss
    section draws the planes with them."""
    given = st.return_planes or {}
    for lid in given:
        if lid not in r.plane_ids:
            raise InvalidInputError(f"structure.return_planes.{lid}",
                                    "must name a reference plane of this line"
                                    + (f" ({', '.join(r.plane_ids)})" if r.plane_ids else " (it has none)"))
    span, default = default_plane_width(r)
    by_id = {layer.id: layer for layer in layers}
    out = []
    for lid in r.plane_ids:
        w = given.get(lid)
        if w is not None and w <= span:
            raise InvalidInputError(f"structure.return_planes.{lid}.width",
                                    f"must exceed the conductors' span ({span:g} µm)")
        out.append({"layer": lid, "width": default if w is None else w, "thickness": by_id[lid].thickness,
                    "width_source": "default_rule" if w is None else "given"})
    return out
