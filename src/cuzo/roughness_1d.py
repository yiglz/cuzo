r"""Conductor roughness: the gradient model's one-dimensional surface impedance.

**The model.** On a rough face the conductivity follows the profile's bearing curve, σ(x) = σ_bulk·Φ(x / Rq), Φ the
standard normal distribution function and x the signed depth into the metal from the profile's mean surface (G. Gold,
K. Helmreich, "A Physical Surface Roughness Model and Its Applications", IEEE Trans. MTT 65(10), 2017, Eq. 20). With
x into the metal, E_z(x), H_y(x) and e^{jωt}: H′ = σE (Ampère) and E′ = jωμ0·H (Faraday), so (H′/σ)′ = jωμ0·H, which is
ibid. Eq. 25 for H = B/μ0. Its surface impedance by ibid. Eq. 36, Z = −jω ∫B dx / ∫J dx = jωμ0 ∫H dx / H(x_o), over the
range [x_o, ∞), x_o = −5Rq: the range Gold and Helmreich's Figs. 10 and 12 draw and which G. Grujić (IEEE Trans. MTT
66(11), 2018, § IV) and J. Tegowski et al. (IEEE Trans. MTT, 2022, § III-A-2) name as theirs. Referred to the mean
surface, Z_m = Z − jωμ0·5Rq. The smooth face: Z_s = (1 + j)/(σδ), δ = √(2/(ωμ0σ)) (ibid.
Eq. 26).

**What the product uses:** K = Re Z / Re Z_s (the factor `roughness.form_p` applies to the face's share of the loss)
and d = (Im Z_s − Im Z_m)/(ωμ0), the distance outside the mean surface at which a smooth face carrying the rough face's
surface resistance has the rough face's reactance. **At f = 0: K = 1 and d = 0 exactly**: the profile is symmetric
about the mean surface, and the impedance tends to the smooth one as δ/Rq grows; Gold and Helmreich state no DC value.

**The solve** (written from Gold and Helmreich's equations, assembled without a per-node loop): the profile cut at
±5Rq (σ = 0 outside the range's outer end, σ = σ_bulk beyond +5Rq, where 1 − Φ < 2.9e-7); beyond the band the metal
is homogeneous, so H = H(x_i)e^{−γ(x − x_i)}, γ = (1 + j)/δ, exactly (the Robin condition, no truncation). Finite
volumes, node-centred, uniform cells of min(Rq, δ)/`K_BAND` across the band (x = 0 a node), each refined ``level``
times by halving: per cell the flux E_{i+½} = (H_{i+1} − H_i) / ∫_cell σ dx (∫σ by 3-point Gauss–Legendre); per node
E_{i+½} − E_{i−½} = jωμ0·m_i·H_i, m_i the node's half cells; H(x_o) = 1; the last node's right flux −γH_N/σ_bulk;
Z = jωμ0 (Σ m_i H_i + H_N/γ) / H(x_o). The level is `LEVEL`.

Units: SI (Hz, m, S/m, Ω); the roughness inputs are µm at the API boundary, converted where they are read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.constants import mu_0 as MU0
from scipy.linalg import solve_banded
from scipy.special import ndtr

RANGE_RQ = 5.0  # the range's outer end x_o = −5Rq (Gold–Helmreich Figs. 10, 12; Grujić 2018 § IV; Tegowski § III-A-2)
# cells per min(Rq, δ) across the band at level 0: the grid of an independent 1-D finite-difference solve that matched
# the smooth limit Z_s within 1e-6 and agreed with its 2x and 4x refinements within 1e-6
K_BAND = 512
MAX_CELLS = 5e7  # 6 GB and half a minute per face and frequency
# refinements of that grid: none. Over Rq 0.1 – 3 µm and 1 kHz – 100 GHz the change to the next level is at most
# 2.26e-8 (second order), while the round-off grows with refinement (4.5e-11 at level 0, 5.0e-9 at level 3)
LEVEL = 0
_GL3 = (np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)]), np.array([5 / 9, 8 / 9, 5 / 9]))


@dataclass(frozen=True)
class FaceImpedance:
    """One rough face's one-dimensional values at one frequency (SI)."""

    f_hz: float
    rq_m: float
    sigma: float
    z: complex  # Eq. 36 over [−5Rq, ∞), referred to the range's outer end (Ω)
    z_m: complex  # referred to the mean surface (Ω)
    z_s: complex  # the smooth face (Ω)
    k: float  # Re Z / Re Z_s
    d_m: float  # (Im Z_s − Im Z_m)/(ωμ0) (m)


def skin_depth(f_hz: float, sigma: float) -> float:
    """δ = √(2/(ωμ0σ)) (m)."""
    return math.sqrt(2.0 / (2.0 * math.pi * f_hz * MU0 * sigma))


def too_deep(f_hz: float, rq_m: float, sigma: float) -> bool:
    """Whether the profile is so much deeper than the skin depth that its grid has more than `MAX_CELLS` cells."""
    return f_hz > 0 and 2.0 * RANGE_RQ * rq_m / min(rq_m, skin_depth(f_hz, sigma)) * K_BAND > MAX_CELLS


def _grid(rq: float, delta: float, level: int) -> np.ndarray:
    hb = min(rq, delta) / K_BAND
    a, b = -RANGE_RQ * rq, RANGE_RQ * rq
    n = max(1, int(math.ceil((b - a) / hb - 1e-9)))
    if n % 2:  # x = 0 a node (an even number of equal cells)
        n += 1
    x = np.linspace(a, b, n + 1)
    for _ in range(level):
        mid = 0.5 * (x[:-1] + x[1:])
        out = np.empty(2 * len(x) - 1)
        out[0::2], out[1::2] = x, mid
        x = out
    return x


def _sigma(x: np.ndarray, rq: float, sigma: float) -> np.ndarray:
    c = ndtr(-RANGE_RQ)
    phi = ndtr(x / rq)
    return np.where(phi < c, 0.0, np.where(phi > 1 - c, sigma, sigma * phi))


def impedance(f_hz: float, rq_m: float, sigma: float, level: int = LEVEL) -> FaceImpedance:
    """The face's Z, Z_m, Z_s, K and d at ``f_hz`` > 0 (Gold–Helmreich Eqs. 20, 25, 26, 36; this module's docstring)."""
    if not (f_hz > 0 and rq_m > 0 and sigma > 0):
        raise ValueError("f, Rq and sigma must be > 0")
    w = 2.0 * math.pi * f_hz
    delta = skin_depth(f_hz, sigma)
    x = _grid(rq_m, delta, level)
    a, b = x[:-1], x[1:]
    h2, mid = 0.5 * (b - a), 0.5 * (a + b)
    s_cell = sum(wt * _sigma(mid + h2 * g, rq_m, sigma) for g, wt in zip(*_GL3)) * h2  # ∫σ per cell
    if np.any(s_cell <= 0):
        raise ValueError("a cell with no conductivity inside the range")
    h = np.diff(x)
    m = np.zeros(len(x))
    m[:-1] += 0.5 * h
    m[1:] += 0.5 * h
    g = (1 + 1j) / delta
    jwm = 1j * w * MU0
    c = 1.0 / s_cell  # flux coefficient per cell
    # unknowns H_1 … H_N (H_0 = 1); node i = 1 … N: c_{i−1}(H_{i−1} − H_i) + c_i(H_{i+1} − H_i) = jωμ0 m_i H_i
    diag = -(c + jwm * m[1:])
    diag[:-1] -= c[1:]
    diag[-1] -= g / sigma  # the last node's right flux −γ H_N / σ_bulk
    ab = np.zeros((3, len(diag)), dtype=complex)
    ab[0, 1:] = c[1:]
    ab[1] = diag
    ab[2, :-1] = c[1:]
    rhs = np.zeros(len(diag), dtype=complex)
    rhs[0] = -c[0]
    hh = np.concatenate([[1.0 + 0j], solve_banded((1, 1), ab, rhs)])
    z = complex(jwm * (np.sum(m * hh) + hh[-1] / g) / hh[0])
    z_m = z - 1j * w * MU0 * RANGE_RQ * rq_m
    z_s = complex(1.0, 1.0) / (sigma * delta)
    return FaceImpedance(f_hz, rq_m, sigma, z, z_m, z_s, z.real / z_s.real, (z_s.imag - z_m.imag) / (w * MU0))


def face_values(f_hz: float, rq_m: float, sigma: float, level: int = LEVEL) -> tuple[float, float]:
    """(K, d in m) of a rough face at ``f_hz``; at f = 0, (1.0, 0.0) exactly."""
    if f_hz == 0:
        return 1.0, 0.0
    v = impedance(f_hz, rq_m, sigma, level)
    return v.k, v.d_m
