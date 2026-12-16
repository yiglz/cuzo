r"""E-R: the residual error estimate of R and L from one magnetoquasistatic solve. **Used for studies, not by the
product:** the product's estimate of R and L is E-C, the coarser companion mesh with its calibrated factors
(`conductor_loss.COMPANION_F`); E-R is uncalibrated (F_RL = 1).

**The estimator** (the robust residual estimator for a reaction–diffusion equation, Verfürth, Numer. Math. 78 (1998)
479–493): on the solve of `fem.mqs` (diffusion ε = ν, reaction κ = ωσ),

    η² = Σ_K α_K² ‖J_h‖²_K + Σ_E ν^{−1/2} α_E ‖[ν ∂A_h/∂n]‖²_E,
    α_K = min(h_K ν^{−1/2}, (ωσ_K)^{−1/2}),   α_E = min(h_E ν^{−1/2}, (ω max σ)^{−1/2}),

with h the longest edge of K and the edge's length. For P1 the strong element residual is J_h = σ(−jωA_h + U_k)
(∇·ν∇A_h = 0 inside a triangle); the edge sum runs over the interior edges and the Neumann boundary edges (the full
ν∂A/∂n there), not the Dirichlet ones. At ω = 0 the reaction weight drops (α = h ν^{−1/2}).

**From η² to R and L (derived here).** In
the complex-symmetric form of `fem.mqs` with x = (A, V′), V′_k = −U_k / (jω), right-hand side b = (0, −I), the output
bᵀx = Σ_k I_k U_k / (jω) = (Σ|I|²)·(L − jR/ω) is compliant: Galerkin orthogonality gives
(L − jR/ω)_h − (L − jR/ω) = −B(e, e) / Σ|I|², with B(e, e) = ν∫∇e_A·∇e_A + jω∫σ(e_A + e_V)², so
|ΔL| and |ΔR|/ω are bounded by |||e|||² / Σ|I|², |||e|||² = ν‖∇e_A‖² + ω‖σ^{1/2}(e_A + e_V)‖² (the energy norm the
estimator measures). Hence, relative:

    est(L) = F_RL η² / (Σ|I|² L),    est(R) = F_RL ω η² / (Σ|I|² R)

(the compliant output is L − jR/ω, not Z, so the factor ω sits on R, not under L; on nested meshes the output
difference o_f − o_c equals eᵀ𝔸e to round-off). At DC, est(L) is as written, and est(R) = 0: R(0) = Σ 1/(σA) over
the conductors in series is exact for a mesh that represents each conductor's polygon.
"""

from __future__ import annotations

import numpy as np

from cuzo.fem.mqs import NU0, Assembled, Solution, current_density


def eta2(asm: Assembled, sol: Solution, dirichlet: np.ndarray | None) -> float:
    """η² of the module docstring (J·m⁻¹·A⁻²·… in the energy's units: the same as P / ω and W)."""
    omega = sol.omega
    t, p = asm.t, asm.p
    u_el = np.zeros(len(t), dtype=complex)
    for k in asm.conductors:
        u_el[asm.region == k] = sol.U[k]
    J = current_density(asm, sol.A, u_el, omega)
    # element term: α_K² ∫|J|², ∫|Σ J_i N_i|² = area/12 · Σ_ij (1 + δ_ij) J_i J_j*
    sq = (np.sum(np.abs(J) ** 2, axis=1) + np.abs(np.sum(J, axis=1)) ** 2) * asm.area / 12
    topo = asm.edges  # the mesh-only arrays, built once per mesh (`fem.mqs.edge_topology`)
    alpha = topo.h_el / np.sqrt(NU0)
    if omega > 0:
        lossy = asm.sigma_el > 0
        alpha[lossy] = np.minimum(alpha[lossy], 1.0 / np.sqrt(omega * asm.sigma_el[lossy]))
    total = float(np.sum(alpha ** 2 * sq))
    # edge term: the jumps of ν ∂A/∂n
    gA = np.einsum("eij,ei->ej", asm.grad, sol.A[t])  # (m, 2) ∇A per triangle
    uniq, inv, cnt, length, sig_max = topo.uniq, topo.inv, topo.cnt, topo.length, topo.sig_max
    flux = NU0 * np.einsum("ej,ej->e", gA[topo.owner], topo.nrm[inv])  # ν ∇A·n of each owner, one normal per edge
    jump = np.zeros(len(uniq), dtype=complex)
    jump += flux[topo.a_idx]  # the first owner of each edge
    jump[topo.two] -= flux[topo.b_idx]  # the second owner of the interior edges
    alpha_e = length / np.sqrt(NU0)
    if omega > 0:
        lossy = sig_max > 0
        alpha_e[lossy] = np.minimum(alpha_e[lossy], 1.0 / np.sqrt(omega * sig_max[lossy]))
    use = np.ones(len(uniq), dtype=bool)
    if dirichlet is not None and len(dirichlet):
        fixed = np.zeros(len(p), dtype=bool)
        fixed[np.asarray(dirichlet)] = True
        use &= ~((cnt == 1) & fixed[uniq[:, 0]] & fixed[uniq[:, 1]])
    total += float(np.sum((alpha_e / np.sqrt(NU0) * np.abs(jump) ** 2 * length)[use]))
    return total


def relative(eta_sq: float, omega: float, r: float, l: float, i2: float) -> tuple[float, float]:
    """(est(R), est(L)) raw (F_RL = 1) from η², the per-unit-current R and L and Σ|I|² (module docstring)."""
    est_l = eta_sq / (i2 * l)
    est_r = 0.0 if omega == 0 else omega * eta_sq / (i2 * r)
    return est_r, est_l
