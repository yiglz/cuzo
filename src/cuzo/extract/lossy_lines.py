"""Modal quantities of a line with dielectric loss at one frequency.

From the telegrapher's equations (C. R. Paul, *Analysis of Multiconductor Transmission Lines*, 2nd ed., Wiley–IEEE
Press, 2008 [Paul]) with R = 0 (dielectric loss alone; `mode_rl` below adds R), per mode with L the lossless
inductance, C the capacitance and g = G/ω:
    γ = √((R + jωL)(G + jωC)) = jω √(L·(C − j g)) = α + jβ,   Z = √((R + jωL)/(G + jωC)) = √(L/(C − j g)).
With s = √(L (C − j g)) (principal root: Re s > 0, Im s ≤ 0 since g ≥ 0), α = −ω Im s ≥ 0 and β = ω Re s; εeff =
(β c0/ω)² = (c0 Re s)². Written with g = G/ω, the same formulas hold at ω = 0 as the limit ω → 0⁺ (α = β = 0).
Computed exactly, without the low-loss approximation α ≈ G Z/2. Derived here; [Paul] for the line equations.
"""

import cmath
import math

from scipy.constants import c as C_LIGHT

# The margin factor on G's estimate: set so that the estimate covers the smallest estimate-to-error ratio seen against
# reference solutions (0.95) with about 19 % to spare; not derived. It scales the reported estimates only; no
# convergence decision uses them.
K_G = 1.25


def mode(omega: float, l_pul: float, c_pul: float, g_over_omega: float) -> dict:
    """α (Np/m), β (rad/m), εeff and Z (complex Ω) of one mode with R = 0."""
    y = complex(c_pul, -g_over_omega)
    s = cmath.sqrt(l_pul * y)
    z = cmath.sqrt(l_pul / y)
    return {"alpha_np_per_m": float(-omega * s.imag) + 0.0, "beta_rad_per_m": float(omega * s.real) + 0.0,
            "eps_eff": float((C_LIGHT * s.real) ** 2), "z": complex(z)}


def estimates(rho: float | None, rho0: float | None) -> dict:
    """Relative estimates of one mode's quantities (with the factor K_G on G's part), from the mode's relative
    capacitance estimates ρ = δC/C and ρ0 = δC0/C0 (discretisation plus truncation): est(G) = K_G·ρ,
    est(α) = K_G·ρ + ½(ρ + ρ0), est(Z) = ½(ρ + ρ0), est(εeff) = ρ + ρ0."""
    if rho is None or rho0 is None or not (math.isfinite(rho) and math.isfinite(rho0)):
        return {"c": None, "g": None, "alpha": None, "z": None, "eps_eff": None}
    rho, rho0 = float(rho), float(rho0)
    return {"c": rho, "g": K_G * rho, "alpha": K_G * rho + 0.5 * (rho + rho0), "z": 0.5 * (rho + rho0),
            "eps_eff": rho + rho0}


# ---------------------------------------------------------------------------------------------------------------------
# With conductor loss. R and L per unit length from the interior magnetoquasistatic solve (`conductor_loss`), G and C
# from the dielectric-loss analysis. Derived here; [Paul] for the line equations.


def mode_rl(omega: float, r_pul: float, l_pul: float, c_pul: float, g_pul: float) -> dict:
    """α (Np/m), β (rad/m), εeff and Z (complex Ω) of one mode with R > 0 allowed:
    γ = √((R + jωL)(G + jωC)) = α + jβ and Z = √((R + jωL)/(G + jωC)), principal roots (both factors lie in the closed
    first quadrant, so Re γ ≥ 0, Im γ ≥ 0 and Re Z > 0); εeff = (β c0/ω)². With R = 0 these equal `mode`'s values to
    round-off. **f = 0**: α = β = 0, and Z and εeff are None (with R > 0 and G(0) = 0, Z(ω → 0⁺)
    diverges)."""
    if omega == 0.0:
        return {"alpha_np_per_m": 0.0, "beta_rad_per_m": 0.0, "eps_eff": None, "z": None}
    zs = complex(r_pul, omega * l_pul)
    ys = complex(g_pul, omega * c_pul)
    gamma = cmath.sqrt(zs * ys)
    z = cmath.sqrt(zs / ys)
    return {"alpha_np_per_m": float(gamma.real) + 0.0, "beta_rad_per_m": float(gamma.imag) + 0.0,
            "eps_eff": float((C_LIGHT * gamma.imag / omega) ** 2), "z": complex(z)}


def estimates_rl(omega: float, r_pul: float, l_pul: float, c_pul: float, g_pul: float, e_r: float | None,
                 e_l: float | None, e_c: float | None, e_g: float | None) -> dict:
    """Relative estimates of α, Z and εeff from the relative estimates e_x of x ∈ {R, L, G, C} by the worst-case
    first-order propagation (derived here):
        ∂γ/∂R = Y/(2γ), ∂γ/∂L = jωY/(2γ), ∂γ/∂G = Z_s/(2γ), ∂γ/∂C = jωZ_s/(2γ)   (Z_s = R + jωL, Y = G + jωC),
        est(α) = Σ_x |Re ∂γ/∂x|·|x|·e_x / α,   est(εeff) = 2 Σ_x |Im ∂γ/∂x|·|x|·e_x / β,
        est(Z) = Σ_x |∂Z/∂x|·|x|·e_x / |Z|,   ∂Z/∂R = Z/(2Z_s), ∂Z/∂L = jωZ/(2Z_s), ∂Z/∂G = −Z/(2Y), ∂Z/∂C = −jωZ/(2Y).
    A term with x = 0 contributes nothing (its e_x may be None). With R = 0, low loss and e_L = ρ0,
    est(α) → K_G·ρ + ½(ρ + ρ0), the form of `estimates`, to first order in tan δ. **f = 0:** all three None (their
    values are null or zero). A needed e_x that is None, or α = 0, gives None."""
    none = {"alpha": None, "z": None, "eps_eff": None}
    if omega == 0.0:
        return none
    zs = complex(r_pul, omega * l_pul)
    ys = complex(g_pul, omega * c_pul)
    gamma = cmath.sqrt(zs * ys)
    z = cmath.sqrt(zs / ys)
    xs = {"r": r_pul, "l": l_pul, "g": g_pul, "c": c_pul}
    es = {"r": e_r, "l": e_l, "g": e_g, "c": e_c}
    dg = {"r": ys / (2 * gamma), "l": 1j * omega * ys / (2 * gamma), "g": zs / (2 * gamma),
          "c": 1j * omega * zs / (2 * gamma)}
    dz = {"r": z / (2 * zs), "l": 1j * omega * z / (2 * zs), "g": -z / (2 * ys), "c": -1j * omega * z / (2 * ys)}
    terms = [k for k in xs if xs[k] != 0.0]
    if any(es[k] is None or not math.isfinite(es[k]) for k in terms):
        return none
    a_sum = sum(abs(dg[k].real) * abs(xs[k]) * es[k] for k in terms)
    b_sum = sum(abs(dg[k].imag) * abs(xs[k]) * es[k] for k in terms)
    z_sum = sum(abs(dz[k]) * abs(xs[k]) * es[k] for k in terms)
    return {"alpha": a_sum / gamma.real if gamma.real > 0 else None,
            "z": z_sum / abs(z),
            "eps_eff": 2 * b_sum / gamma.imag if gamma.imag > 0 else None}
