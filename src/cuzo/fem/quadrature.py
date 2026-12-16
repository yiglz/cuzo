"""Triangle quadrature rules in barycentric coordinates (weights sum to 1; multiply by area).

DEGREE4: the symmetric 6-point rule exact for polynomials of degree 4, from D. A. Dunavant,
"High degree efficient symmetrical Gaussian quadrature rules for the triangle",
Int. J. Numer. Methods Eng. 21 (1985) 1129–1148, Table I (p = 4). Exactness is checked
against the closed-form monomial integrals in the tests.
"""

import numpy as np

_A1, _W1 = 0.445948490915965, 0.223381589678011
_A2, _W2 = 0.091576213509771, 0.109951743655322


def _orbit(a: float) -> list[list[float]]:
    b = 1.0 - 2.0 * a
    return [[b, a, a], [a, b, a], [a, a, b]]


DEGREE4_POINTS = np.array(_orbit(_A1) + _orbit(_A2))  # (6, 3)
DEGREE4_WEIGHTS = np.array([_W1] * 3 + [_W2] * 3)

# Gauss–Legendre rules on [0, 1] for edge integrals (M. Abramowitz, I. A. Stegun, *Handbook
# of Mathematical Functions*, Table 25.4, mapped from [−1, 1]): 2 points exact to degree 3,
# 3 points exact to degree 5. Formulas 25.4.29 (the nodes the zeros of P_n, the weights 2/((1 − x²)P′_n(x)²)) and
# 25.4.30 (an arbitrary interval), p. 887 of the tenth printing; the values below agree with them to round-off
# (≤ 2.3e-16).
GAUSS2_S = np.array([0.5 - 0.5 / np.sqrt(3.0), 0.5 + 0.5 / np.sqrt(3.0)])
GAUSS2_W = np.array([0.5, 0.5])
GAUSS3_S = np.array([0.5 - 0.5 * np.sqrt(0.6), 0.5, 0.5 + 0.5 * np.sqrt(0.6)])
GAUSS3_W = np.array([5.0, 8.0, 5.0]) / 18.0
