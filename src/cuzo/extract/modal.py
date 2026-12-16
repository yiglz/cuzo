"""Modal parameters of a symmetric edge-coupled pair (C. R. Paul, *Analysis of Multiconductor
Transmission Lines*, 2nd ed., Wiley–IEEE Press, 2008).

With the Maxwell matrices C and C0 (2 × 2, C12 < 0):
  C_odd = C11 − C12, C_even = C11 + C12 (likewise C0),
  Zodd = 1/(c0·√(C_odd·C0_odd)), Zeven = 1/(c0·√(C_even·C0_even)),
  εeff_odd = C_odd/C0_odd, εeff_even = C_even/C0_even,
  Zdiff = 2·Zodd, Zcomm = Zeven/2, and L = μ0ε0·C0⁻¹ (reported matrix);
  delay per unit length of each mode √εeff_mode / c0 (s/m and ps/mm).
The geometry is symmetric, but a mesh need not be, so C11 and C22 differ by the
discretisation error; their mean is used for C11.
"""

import math

import numpy as np
from scipy.constants import c as C_LIGHT
from scipy.constants import epsilon_0, mu_0

from cuzo.errors import SolverError

_S_PER_M_TO_PS_PER_MM = 1e12 / 1e3  # 1 s/m = 1e12 ps per 1e3 mm


def modal_capacitances(c: np.ndarray) -> tuple[float, float]:
    """(C_odd, C_even) of a symmetric pair."""
    if c.shape != (2, 2):
        raise SolverError(f"a pair needs a 2 x 2 capacitance matrix, got {c.shape}")
    c11, c12 = 0.5 * (c[0, 0] + c[1, 1]), 0.5 * (c[0, 1] + c[1, 0])
    return c11 - c12, c11 + c12


def odd_mode(c_odd: float, c0_odd: float) -> dict:
    """The odd-mode outputs alone from C_odd and C0_odd (F/m), by the formulas above: used for the odd half that
    the synthesis search solves alone."""
    if min(c_odd, c0_odd) <= 0:
        raise SolverError("non-positive modal capacitance")
    z_odd = 1.0 / (C_LIGHT * math.sqrt(c_odd * c0_odd))
    eps_o = c_odd / c0_odd
    return {"z_odd": z_odd, "z_diff": 2.0 * z_odd, "eps_eff_odd": eps_o,
            "delay_odd_s_per_m": math.sqrt(eps_o) / C_LIGHT,
            "delay_odd_ps_per_mm": math.sqrt(eps_o) / C_LIGHT * _S_PER_M_TO_PS_PER_MM}


def mutual_estimate(c: np.ndarray, c0: np.ndarray, rel_odd: tuple[float, float],
                    rel_even: tuple[float, float]) -> dict[str, float | None]:
    """Estimates of the mutual terms of a symmetric pair. ``rel_odd`` / ``rel_even``: (δC/C, δC0/C0) of each mode
    (discretisation + truncation). With C_o = C11 − C12 and C_e = C11 + C12, first-order propagation with the
    absolute values of the two modes' terms added (the worst case over their signs):
      c12 = (C_e − C_o)/2:    est(c12) = (ρ_e·C_e + ρ_o·C_o)/(C_o − C_e), relative to |c12|;
      k_C = (C_o − C_e)/(C_o + C_e):  |δk_C| ≤ 2·C_o·C_e·(ρ_o + ρ_e)/(C_o + C_e)², absolute;
    the same with C0 for c0_12 and k_L = −c0_12/c0_11 = L12/L11; FEXT (k_L − k_C)/2:
    (|δk_L| + |δk_C|)/2, absolute. A relative entry is None when C_o ≤ C_e (no coupling resolved: c12 ≥ 0)."""
    co, ce = (float(x) for x in modal_capacitances(c))
    c0o, c0e = (float(x) for x in modal_capacitances(c0))
    (ro, r0o), (re, r0e) = (map(float, rel_odd)), (map(float, rel_even))
    k_c = 2.0 * co * ce * (ro + re) / (co + ce) ** 2
    k_l = 2.0 * c0o * c0e * (r0o + r0e) / (c0o + c0e) ** 2
    return {
        "c12": (re * ce + ro * co) / (co - ce) if co > ce else None,
        "c0_12": (r0e * c0e + r0o * c0o) / (c0o - c0e) if c0o > c0e else None,
        "k_c": k_c,
        "k_l": k_l,
        "fext": 0.5 * (k_c + k_l),
    }


def symmetric_pair(c: np.ndarray, c0: np.ndarray) -> dict:
    """Pair outputs of ``result-v0`` from C and C0 (F/m)."""
    co, ce = modal_capacitances(c)
    c0o, c0e = modal_capacitances(c0)
    if min(co, ce, c0o, c0e) <= 0:
        raise SolverError("non-positive modal capacitance")
    z_odd = 1.0 / (C_LIGHT * math.sqrt(co * c0o))
    z_even = 1.0 / (C_LIGHT * math.sqrt(ce * c0e))
    eps_o, eps_e = co / c0o, ce / c0e
    return {
        "z_odd": z_odd,
        "z_even": z_even,
        "z_diff": 2.0 * z_odd,
        "z_comm": 0.5 * z_even,
        "eps_eff_odd": eps_o,
        "eps_eff_even": eps_e,
        "delay_odd_s_per_m": math.sqrt(eps_o) / C_LIGHT,
        "delay_even_s_per_m": math.sqrt(eps_e) / C_LIGHT,
        "delay_odd_ps_per_mm": math.sqrt(eps_o) / C_LIGHT * _S_PER_M_TO_PS_PER_MM,
        "delay_even_ps_per_mm": math.sqrt(eps_e) / C_LIGHT * _S_PER_M_TO_PS_PER_MM,
        "c_matrix": c.tolist(),
        "l_matrix": (mu_0 * epsilon_0 * np.linalg.inv(c0)).tolist(),
    }
