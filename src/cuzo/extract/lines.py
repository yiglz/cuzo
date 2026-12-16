"""Single-line parameters from C and C0 (C. R. Paul, *Analysis of Multiconductor Transmission Lines*,
2nd ed., Wiley–IEEE Press, 2008).

L = 1/(c0²·C0), Z0 = √(L/C) = 1/(c0·√(C·C0)), εeff = C/C0, delay per unit length
= √εeff / c0. c0 is the CODATA value from scipy.constants.
"""

import math

from scipy.constants import c as C0_LIGHT

from cuzo.errors import SolverError

_S_PER_M_TO_PS_PER_MM = 1e12 / 1e3  # 1 s/m = 1e12 ps per 1e3 mm


def single_line(c: float, c0: float) -> dict[str, float]:
    """Line parameters of one signal conductor over ground; C and C0 in F/m."""
    if not (c > 0 and c0 > 0 and math.isfinite(c) and math.isfinite(c0)):
        raise SolverError(f"invalid capacitances C = {c}, C0 = {c0}")
    eps_eff = c / c0
    delay = math.sqrt(eps_eff) / C0_LIGHT
    return {
        "z0": 1.0 / (C0_LIGHT * math.sqrt(c * c0)),
        "eps_eff": eps_eff,
        "c_pul": c,
        "c0_pul": c0,
        "l_pul": 1.0 / (C0_LIGHT**2 * c0),
        "delay_s_per_m": delay,
        "delay_ps_per_mm": delay * _S_PER_M_TO_PS_PER_MM,
    }
