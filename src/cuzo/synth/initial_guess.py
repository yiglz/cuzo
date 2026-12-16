"""Synthesis starting points (seeds) from closed-form impedance formulas.

A seed only sets where the bracket search starts: its error changes the number of evaluations, never the result
(the search and the final analysis use the field solver). Each seed is the numerical inversion of a cited closed
form for the **analysis** direction (Z from the geometry), by a scalar root on [0.025·d, 40·d], d = h for
microstrip, b for stripline: twice the default synthesis range on each side (that range is [0.05·d_near, 20·d],
d_near the distance from the trace to the nearest plane). Lengths in metres, Z in Ω.

- surface microstrip, single line: [HJ] zero-thickness Z0 (`hj_z0`), E. Hammerstad, Ø. Jensen, "Accurate models
  for microstrip computer-aided design", IEEE MTT-S Int. Microwave Symp. Digest, 1980, 407–409;
- stripline, single line: [Cohn] zero-thickness centred strip (`cohn_z0`), S. B. Cohn, "Characteristic impedance
  of the shielded-strip transmission line", IRE Trans. Microwave Theory Tech. MTT-2(2) (1954) 52–57;
- offset stripline: the same Cohn form with b = h + t + h_top and the thickness-weighted mean εr: a **labelled
  heuristic** with no physical claim; its relative seed error measured up to 1.9 on an offset-stripline case;
- stripline pairs, gap s: [Cohn55] coupled-strip Zodd (`cohn55_z_odd`), S. B. Cohn, "Shielded coupled-strip
  transmission line", IRE Trans. Microwave Theory Tech. MTT-3(5) (1955) 29–38;
- surface microstrip pairs: no closed form; one Newton step in ln s from s = w with the discrete shape derivative
  (`newton_step_ln_s`);
- pairs varied in w: the family's single-line seed with the pair target halved (Zdiff/2 ≈ Zodd ≤ Z0), as a
  starting point only.
"""

import math
from collections.abc import Callable

from scipy.constants import c, mu_0
from scipy.optimize import brentq
from scipy.special import ellipk, ellipkm1

ETA0 = mu_0 * c  # free-space impedance η0 = μ0·c0, Ω
RANGE_LO, RANGE_HI = 0.05, 20.0  # default synthesis range: RANGE_LO·d_near … RANGE_HI·d
SEARCH_WIDEN = 2.0  # the seed is searched on [RANGE_LO/2, 2·RANGE_HI]·d


def hj_z0(u: float, er: float) -> float:
    """[HJ] Hammerstad–Jensen zero-thickness microstrip Z0 for u = w/h:
    f(u) = 6 + (2π − 6)·exp(−(30.666/u)^0.7528), Z01 = (η0/2π)·ln(f/u + √(1 + (2/u)²)),
    εeff = (εr + 1)/2 + (εr − 1)/2·(1 + 10/u)^(−a·b), a(u) = 1 + ln((u⁴ + (u/52)²)/(u⁴ + 0.432))/49
    + ln(1 + (u/18.1)³)/18.7, b(εr) = 0.564·((εr − 0.9)/(εr + 3))^0.053; Z0 = Z01/√εeff."""
    f = 6 + (2 * math.pi - 6) * math.exp(-((30.666 / u) ** 0.7528))
    z01 = ETA0 / (2 * math.pi) * math.log(f / u + math.sqrt(1 + (2 / u) ** 2))
    a = 1 + math.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49 + math.log(1 + (u / 18.1) ** 3) / 18.7
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    eps = (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)
    return z01 / math.sqrt(eps)


def cohn_z0(w: float, b: float, er: float) -> float:
    """[Cohn] zero-thickness strip centred between planes spaced b: Z0·√εr = (η0/4)·K(k)/K(k′), k = sech(πw/2b),
    k′ = tanh(πw/2b), with η0 = μ0·c0."""
    x = math.pi * w / (2 * b)
    k2 = 1 / math.cosh(x) ** 2  # k² = sech²x; k′² = tanh²x = 1 − k², so K(k′) = ellipkm1(k²) without cancellation
    return ETA0 / (4 * math.sqrt(er)) * float(ellipk(k2) / ellipkm1(k2))


def cohn55_z_odd(w: float, s: float, b: float, er: float) -> float:
    """[Cohn55] zero-thickness coupled strips, odd mode: Zodd·√εr = (η0/4)·K(k_o′)/K(k_o),
    k_o = tanh(πw/2b)·coth(π(w + s)/2b)."""
    a, c_ = math.pi * w / (2 * b), math.pi * (w + s) / (2 * b)
    ko2 = (math.tanh(a) / math.tanh(c_)) ** 2
    ko2c = (1 / math.cosh(a) ** 2 - 1 / math.cosh(c_) ** 2) / math.tanh(c_) ** 2  # 1 − k_o², without cancellation
    return ETA0 / (4 * math.sqrt(er)) * float(ellipkm1(ko2) / ellipkm1(ko2c))  # K(k_o′)/K(k_o)


def cohn55_z_even(w: float, s: float, b: float, er: float) -> float:
    """[Cohn55] zero-thickness coupled strips, even mode: Zeven·√εr = (η0/4)·K(k_e′)/K(k_e),
    k_e = tanh(πw/2b)·tanh(π(w + s)/2b)."""
    a, c_ = math.pi * w / (2 * b), math.pi * (w + s) / (2 * b)
    ke2 = (math.tanh(a) * math.tanh(c_)) ** 2
    ke2c = 1 / math.cosh(a) ** 2 + math.tanh(a) ** 2 / math.cosh(c_) ** 2  # 1 − k_e², without cancellation
    return ETA0 / (4 * math.sqrt(er)) * float(ellipkm1(ke2) / ellipkm1(ke2c))  # K(k_e′)/K(k_e)


def offset_heuristic(h: float, t: float, h_top: float, er_below: float, er_fill: float, er_above: float) -> tuple[float, float]:
    """(b, εr) for the offset-stripline seed: b = h + t + h_top and the thickness-weighted mean εr. A **labelled
    heuristic**, not a physical model of the offset line."""
    b = h + t + h_top
    return b, (er_below * h + er_fill * t + er_above * h_top) / b


def _kk(m1: float) -> float:
    """K(k)/K(k′) from the complementary parameter m1 = 1 − k² (no cancellation near k = 1)."""
    m1 = min(max(m1, 1e-300), 1.0)
    return float(ellipkm1(m1) / ellipk(m1))


def cpw_z0(w: float, g: float, h: float, er: float) -> float:
    """cpw (no plane) on a substrate of thickness h, zero thickness, semi-infinite grounds: [Wen] Z0 =
    (η0/4)·K(k′)/K(k)/√εeff, k = a/b (a = w/2, b = w/2 + g), with the finite-substrate partial-capacitance
    εeff = 1 + (εr − 1)/2 · K(k1)/K(k1′) · K(k′)/K(k), k1 = sinh(πa/2h)/sinh(πb/2h) ([Simons] § 2.2.1).
    [Wen]: C. P. Wen, "Coplanar waveguide: a surface strip transmission line suitable for nonreciprocal
    gyromagnetic device applications", IEEE Trans. MTT 17(12) (1969) 1087–1090. [Simons]: R. N. Simons,
    *Coplanar Waveguide Circuits, Components, and Systems*, Wiley–IEEE Press, 2001.
    A seed only (a labelled heuristic for t > 0)."""
    a, b = w / 2, w / 2 + g
    x, y = math.pi * a / (2 * h), math.pi * b / (2 * h)
    r = _kk(1 - (a / b) ** 2)  # K(k)/K(k′)
    r1 = _kk(1 - math.exp(2 * (x - y)) * ((1 - math.exp(-2 * x)) / (1 - math.exp(-2 * y))) ** 2)  # k1 = sinh x / sinh y
    eps = 1 + (er - 1) / 2 * r1 / r
    return ETA0 / 4 / r / math.sqrt(eps)


def gcpw_z0(w: float, g: float, h: float, er: float) -> float:
    """Conductor-backed cpw (gcpw), zero thickness, semi-infinite grounds ([Simons] § 3.2.1):
    k = a/b, k3 = tanh(πa/2h)/tanh(πb/2h), q = K(k3)/K(k3′) · K(k′)/K(k), εeff = (1 + εr·q)/(1 + q),
    Z0 = (η0/2)/√εeff / (K(k)/K(k′) + K(k3)/K(k3′)). A seed only."""
    a, b = w / 2, w / 2 + g
    x, y = math.pi * a / (2 * h), math.pi * b / (2 * h)
    r = _kk(1 - (a / b) ** 2)
    r3 = _kk((1 / math.cosh(x) ** 2 - 1 / math.cosh(y) ** 2) / math.tanh(y) ** 2)  # 1 − k3², k3 = tanh x / tanh y
    q = r3 / r
    eps = (1 + er * q) / (1 + q)
    return ETA0 / 2 / math.sqrt(eps) / (r + r3)


def seed_w_coplanar(plane: bool, g: float, h: float, er: float, z0: float) -> float | None:
    """Width of a cpw (plane False) or gcpw with Z0 = z0 at gap g."""
    f = gcpw_z0 if plane else cpw_z0
    return invert(lambda w: f(w, g, h, er), z0, h)


def invert(z_of: Callable[[float], float], target: float, d: float) -> float | None:
    """The x in [RANGE_LO/2, 2·RANGE_HI]·d with z_of(x) = target (z_of monotone), or None if the closed form
    does not reach the target there."""
    lo, hi = RANGE_LO / SEARCH_WIDEN * d, RANGE_HI * SEARCH_WIDEN * d
    flo, fhi = z_of(lo) - target, z_of(hi) - target
    if flo * fhi > 0:
        return None
    return brentq(lambda x: z_of(x) - target, lo, hi, xtol=1e-12 * d, rtol=1e-12)


def seed_w_microstrip(h: float, er: float, z0: float) -> float | None:
    """Width of a surface microstrip with Z0 = z0 by [HJ] (zero thickness)."""
    return invert(lambda w: hj_z0(w / h, er), z0, h)


def seed_w_stripline(b: float, er: float, z0: float) -> float | None:
    """Width of a centred stripline with Z0 = z0 by [Cohn] (zero thickness); offset lines pass the heuristic b, εr."""
    return invert(lambda w: cohn_z0(w, b, er), z0, b)


def seed_s_stripline_pair(w: float, b: float, er: float, z_diff: float) -> float | None:
    """Gap of a stripline pair with Zdiff = 2·Zodd = z_diff by [Cohn55] (zero thickness)."""
    return invert(lambda s: 2 * cohn55_z_odd(w, s, b, er), z_diff, b)


def newton_step_ln_s(s0: float, z0: float, dz_ds: float, target: float) -> float:
    """One Newton step in ln s for a pair with no closed-form seed (surface microstrip):
    ln s₁ = ln s₀ + (target − Z(s₀)) / (s₀·∂Z/∂s), with ∂Z/∂s from the shape derivative at s₀.
    Zdiff rises with s, so ∂Z/∂s > 0 is required."""
    if not dz_ds > 0 or not s0 > 0:
        raise ValueError(f"need s0 > 0 and dZ/ds > 0, got s0 = {s0}, dZ/ds = {dz_ds}")
    return math.exp(math.log(s0) + (target - z0) / (s0 * dz_ds))
