"""The conductivity of copper at another temperature than 20 °C.

The formula and its numbers are those of *Copper Wire Tables*, NBS Handbook 100, National Bureau of Standards, 1966:
copper's resistivity is linear in the temperature. At 20 °C annealed copper of 100 % IACS has a volume resistivity of
1/58 Ω·mm²/m, which is 5.8e7 S/m. A sample's coefficient at constant mass is proportional to its conductivity, 0.00393 per
°C at 100 % IACS (p. 3). The coefficient of the volume resistivity adds copper's linear expansion, 0.000017 per °C
(appendix 2):

    ρ(T) = ρ(20 °C)·[1 + (0.00393·σ₂₀/5.8e7 + 0.000017)·(T − 20)],   σ = 1/ρ."""

from __future__ import annotations

from typing import Any

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import number

IACS_S_PER_M = 5.8e7  # 100 % IACS at 20 °C, S/m
ALPHA_MASS = 0.00393  # per °C at 20 °C, constant mass, 100 % IACS
EXPANSION = 0.000017  # per °C, linear
RANGE_C = (0.0, 200.0)  # the temperatures the tables cover
LOWEST_IACS = 0.3  # the lowest conductivity for which the source states the coefficient's proportionality


def copper_conductivity(temperature_c: float, conductivity_20c: float = IACS_S_PER_M) -> float:
    """The conductivity (S/m) of copper at ``temperature_c`` (°C), for `stackup.layers[].conductivity`.

    ``conductivity_20c``: its conductivity at 20 °C (S/m); the default is 100 % IACS. Raises InvalidInputError for a
    temperature outside 0 to 200 °C and for a conductivity outside 30 to 100 % IACS, the ranges of the source."""
    t, s = _number(temperature_c, "temperature_c"), _number(conductivity_20c, "conductivity_20c")
    if not RANGE_C[0] <= t <= RANGE_C[1]:
        raise InvalidInputError("temperature_c", f"must be between {RANGE_C[0]:g} and {RANGE_C[1]:g} °C")
    if not LOWEST_IACS * IACS_S_PER_M <= s <= IACS_S_PER_M:
        raise InvalidInputError("conductivity_20c", f"must be between {LOWEST_IACS * IACS_S_PER_M:g} and {IACS_S_PER_M:g} S/m "
                                "(30 to 100 % IACS)")
    return s / (1.0 + (ALPHA_MASS * (s / IACS_S_PER_M) + EXPANSION) * (t - 20.0))


def _number(x: Any, path: str) -> float:
    return number(x.item() if hasattr(x, "item") else x, path)
