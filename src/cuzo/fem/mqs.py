r"""The 2D time-harmonic magnetoquasistatic (eddy-current) solve of conductor loss, with R and L from the dissipated
power and the stored magnetic energy.

**Formulation.** A line along z, fields ∝ e^{jωt}, good conductors (displacement current neglected). With
B = ∇ × (A ẑ) and E_z = −jωA + U_k in conductor k (U_k one constant per conductor, the applied field along the line):

    −∇·(ν ∇A) = J,   J = σ_k (−jωA + U_k) in conductor k,  J = 0 elsewhere   (ν = 1/μ0: every material non-magnetic)

with each conductor's total current imposed, ∫_k J dS = I_k, or (a conductor in an odd-symmetry half) U_k = 0.
References for this formulation: Konrad, IEEE Trans. Magn. 18 (1), 284–292, 1982, and Weiss, Csendes, IEEE Trans.
PAS-101 (10), 3796–3803, 1982. Galerkin with P1 triangles:

    Σ_j [∫ν∇N_i·∇N_j + jω ∫σ N_i N_j] A_j − Σ_k U_k ∫_k σ N_i = 0         (every free node i)
    −jω Σ_j (∫_k σ N_j) A_j + U_k σ_k |S_k| = I_k                          (every current-driven conductor k)

For ω > 0 it is solved in the complex-symmetric form with V′_k = −U_k / (jω) (the second row × −1); at ω = 0 the eddy
term vanishes and J is uniform in each conductor.

**R and L**: P = Σ_k ∫_k σ_k |−jωA + U_k|² dS (exact with the element mass matrix), W = ∫ν|∇A|² dS =
Aᴴ K A; for the Galerkin solution Σ_k U_k I_k* = P + jωW exactly, so R = P / Σ|I|² and L = W / Σ|I|² per unit
current, gauge-free; the indicator |Re Σ U_k I_k* − P| / P is returned as a diagnostic.

**Boundary conditions:** natural (∂A/∂n = 0) where no node is fixed; ``dirichlet`` nodes have A = 0. With no Dirichlet
node A is fixed at one ``pin`` node (the gauge; Z unchanged).

The assembly is vectorised (numpy) and done once per mesh (`assemble`); each ω factorises its own matrix (scipy
SuperLU with a symmetric ordering and diagonal pivoting).

**The residual check**: after each solve, the normwise backward error η of the factorised system (`backward_error`);
above `RESIDUAL_TAU`, one step of iterative refinement with the same LU (N. J. Higham, *Accuracy and Stability of
Numerical Algorithms*, 2nd ed., SIAM, 2002, ch. 12), then `SolverError` if η is still above it. Below it the solution
is returned unchanged.
**What it does and does not do**: it detects a failed factorisation (no pivoting is used); it does not bound the
error of R and L. A backward error τ allows a forward error up to about κ·τ, and κ₁ reached 1.4e12 at 40 GHz, where
2κτ is about 1.3. On the 480 solves that set `RESIDUAL_TAU`, κ₁ ranged from 1.5e5 to 1.4e12 and the first-order
forward bound 2κη was at most 2.2e-4.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.constants import mu_0

from cuzo.errors import SolverError

logger = logging.getLogger(__name__)

NU0 = 1.0 / mu_0
# The bound on the solve's normwise backward error: 100 (a safety margin) × the largest η measured over 480 solves,
# 4.976e-15 (four cases, 12 points from DC to 40 GHz, both frequency axes, mesh levels 0–1, every mode and wall),
# rounded up to 3 digits. A failed-factorisation detector, not a bound on R's and L's error (module docstring).
RESIDUAL_TAU = 4.98e-13


@dataclass
class Assembled:
    """The ω-independent parts on one mesh (SI)."""

    p: np.ndarray
    t: np.ndarray
    region: np.ndarray  # conductor index per triangle, −1 in the field region
    area: np.ndarray
    grad: np.ndarray  # (m, 3, 2) gradients of the shape functions
    sigma_el: np.ndarray  # σ per triangle
    K: sp.csr_matrix  # ∫ν∇N_i·∇N_j
    M: sp.csr_matrix  # ∫σ N_i N_j
    conductors: tuple[int, ...]
    S: np.ndarray  # (n, nk) ∫_k σ N_i
    D: np.ndarray  # (nk,) σ_k |S_k|
    edges: EdgeTopology  # the mesh's edges for the residual estimator (built once per mesh)


@dataclass
class EdgeTopology:
    """The mesh-only part of `adapt.mqs_estimator.eta2`: it depends on p, t and σ only, not on ω, the mode or the
    wall, so it is built once per mesh in `assemble` and reused by every `eta2` call."""

    h_el: np.ndarray  # (m,) each triangle's longest edge
    uniq: np.ndarray  # (ne, 2) the edges, node pairs sorted
    inv: np.ndarray  # (3m,) each triangle side's edge
    cnt: np.ndarray  # (ne,) owners per edge (1 on the boundary, 2 inside)
    owner: np.ndarray  # (3m,) each triangle side's triangle
    a_idx: np.ndarray  # (ne,) the side of each edge in its first triangle
    b_idx: np.ndarray  # the side of each interior edge in its second triangle
    two: np.ndarray  # (ne,) interior edge
    length: np.ndarray  # (ne,)
    nrm: np.ndarray  # (ne, 2) one fixed unit normal per edge
    sig_max: np.ndarray  # (ne,) the larger σ of the edge's owners


def edge_topology(p: np.ndarray, t: np.ndarray, sigma_el: np.ndarray) -> EdgeTopology:
    e = np.linalg.norm(p[t][:, [1, 2, 0]] - p[t][:, [2, 0, 1]], axis=2)
    h_el = e.max(axis=1)
    loc = np.array([[1, 2], [2, 0], [0, 1]])
    ed = np.sort(t[:, loc].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(t)), 3)
    uniq, inv, cnt = np.unique(ed, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    vec = p[uniq[:, 1]] - p[uniq[:, 0]]
    length = np.linalg.norm(vec, axis=1)
    nrm = np.stack([vec[:, 1], -vec[:, 0]], axis=1) / length[:, None]
    order = np.argsort(inv, kind="stable")
    inv_s = inv[order]
    starts = np.r_[0, np.flatnonzero(np.diff(inv_s)) + 1]
    a_idx = order[starts]
    two = cnt == 2
    b_idx = order[starts[two] + 1]
    sig_max = np.zeros(len(uniq))
    np.maximum.at(sig_max, inv, sigma_el[owner])
    return EdgeTopology(h_el, uniq, inv, cnt, owner, a_idx, b_idx, two, length, nrm, sig_max)


def assemble(p: np.ndarray, t: np.ndarray, region: np.ndarray, sigma: dict[int, float]) -> Assembled:
    n = len(p)
    x, y = p[t, 0], p[t, 1]
    b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], axis=1)
    c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], axis=1)
    area = 0.5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    if np.any(area <= 0):
        raise SolverError(f"{int(np.sum(area <= 0))} triangles with non-positive area")
    grad = np.stack([b, c], axis=2) / (2 * area)[:, None, None]
    ks = tuple(sorted(sigma))
    sig = np.zeros(len(t))
    for k in ks:
        sig[region == k] = sigma[k]
    ke = NU0 * (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area)[:, None, None]
    me = (sig * area / 12)[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None]
    rows = np.repeat(t, 3, axis=1).ravel()
    cols = np.tile(t, (1, 3)).ravel()
    K = sp.csr_matrix((ke.ravel(), (rows, cols)), shape=(n, n))
    M = sp.csr_matrix((me.ravel(), (rows, cols)), shape=(n, n))
    S = np.zeros((n, len(ks)))
    D = np.zeros(len(ks))
    for i, k in enumerate(ks):
        sel = region == k
        if not np.any(sel):
            raise SolverError(f"conductor {k} has no triangles")
        np.add.at(S[:, i], t[sel].ravel(), np.repeat(sig[sel] * area[sel] / 3, 3))
        D[i] = float(np.sum(sig[sel] * area[sel]))
    return Assembled(p, t, region, area, grad, sig, K, M, ks, S, D, edge_topology(p, t, sig))


@dataclass
class Solution:
    A: np.ndarray  # nodal A (complex)
    U: dict[int, complex]  # per conductor
    currents: dict[int, complex]  # the total current of every conductor (imposed, or computed where U = 0)
    power: float  # P
    energy: float  # W
    omega: float
    indicator: float
    solve_s: float
    backward_error: float = 0.0  # η of the factorised system


def system(asm: Assembled, omega: float, currents: dict[int, float | None]) -> tuple[sp.csr_matrix, np.ndarray, list[int]]:
    """The global matrix, the right-hand side and the current-driven conductors (in unknown order after the n nodes).
    For ω > 0 the complex-symmetric form with x = (A, V′), V′_k = −U_k / (jω), b = (0, −I): its output
    bᵀx = Σ_k I_k U_k / (jω) = (P + jωW) / (jω) = W − jP/ω (per the drive's currents) is compliant, bᵀx = xᵀ𝔸x
    (`adapt.mqs_estimator`'s docstring)."""
    n = len(asm.p)
    driven = [k for k in asm.conductors if currents.get(k) is not None]
    di = [asm.conductors.index(k) for k in driven]
    nk = len(driven)
    S = sp.csr_matrix(asm.S[:, di])
    if omega == 0:
        top = sp.hstack([asm.K, -S])
        bot = sp.hstack([sp.csr_matrix((nk, n)), sp.diags(asm.D[di])])
        rhs = np.concatenate([np.zeros(n), [float(currents[k]) for k in driven]]).astype(complex)
    else:
        jw = 1j * omega
        top = sp.hstack([asm.K + jw * asm.M, jw * S])
        bot = sp.hstack([jw * S.T, jw * sp.diags(asm.D[di])])
        rhs = np.concatenate([np.zeros(n), [-float(currents[k]) for k in driven]]).astype(complex)
    return sp.vstack([top, bot]).tocsr(), rhs, driven


def solve(asm: Assembled, omega: float, currents: dict[int, float | None], dirichlet: np.ndarray | None = None,
          pin: int | None = None) -> Solution:
    """``currents`` maps every conductor index to its imposed total current (A), or None for U_k = 0."""
    t0 = time.perf_counter()
    n = len(asm.p)
    system_matrix, rhs, driven = system(asm, omega, currents)
    nk = len(driven)
    fixed = np.zeros(n + nk, dtype=bool)
    if dirichlet is not None and len(dirichlet):
        fixed[np.asarray(dirichlet)] = True
    elif pin is not None:
        fixed[pin] = True
    else:
        raise SolverError("the magnetoquasistatic solve needs Dirichlet nodes or a pin node (the gauge)")
    free = np.flatnonzero(~fixed)
    x = np.zeros(n + nk, dtype=complex)
    a_ff = system_matrix[free][:, free].tocsc().astype(complex)
    b_f = rhs[free]
    try:
        lu = spla.splu(a_ff, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True})
        x_f = lu.solve(b_f)
        eta = backward_error(a_ff, x_f, b_f)
        if not eta <= RESIDUAL_TAU:  # one step of iterative refinement with the same LU, then the check again
            x_f = x_f + lu.solve(b_f - a_ff @ x_f)
            eta = backward_error(a_ff, x_f, b_f)
    except (RuntimeError, SystemError, MemoryError) as exc:
        raise SolverError(f"the magnetoquasistatic solve failed ({n + nk} unknowns): {exc}") from exc
    if not eta <= RESIDUAL_TAU:
        raise SolverError(f"the magnetoquasistatic solve is not accurate enough: its backward error {eta:.2e} exceeds "
                          f"{RESIDUAL_TAU:.2e} after one refinement step ({n + nk} unknowns)")
    x[free] = x_f
    if not np.all(np.isfinite(x)):
        raise SolverError("the magnetoquasistatic solve gave non-finite values")
    A = x[:n]
    U = {k: 0j for k in asm.conductors}
    for i, k in enumerate(driven):
        U[k] = x[n + i] if omega == 0 else -1j * omega * x[n + i]
    energy = float(np.real(np.conj(A) @ (asm.K @ A)))
    u_el = np.zeros(len(asm.t), dtype=complex)
    for k in asm.conductors:
        u_el[asm.region == k] = U[k]
    J = current_density(asm, A, u_el, omega)
    cw = asm.sigma_el > 0
    w = -1j * omega * A[asm.t[cw]] + u_el[cw][:, None]
    me = (asm.sigma_el[cw] * asm.area[cw] / 12)[:, None, None] * (np.ones((3, 3)) + np.eye(3))[None]
    power = float(np.real(np.einsum("ei,eij,ej->", np.conj(w), me, w)))
    cur = {}
    for k in asm.conductors:
        sel = asm.region == k
        cur[k] = complex(currents[k]) if currents.get(k) is not None else complex(np.sum(J[sel].mean(axis=1) * asm.area[sel]))
    vi = sum(U[k] * np.conj(cur[k]) for k in asm.conductors)
    indicator = abs(float(np.real(vi)) - power) / power if power > 0 else 0.0
    s = time.perf_counter() - t0
    logger.debug("mqs solve: %d unknowns, omega %.4e, backward error %.2e, %.3f s", len(free), omega, eta, s)
    return Solution(A, U, cur, power, energy, omega, indicator, s, eta)


def backward_error(a: sp.csc_matrix, x: np.ndarray, b: np.ndarray) -> float:
    """The normwise backward error in the ∞-norm, ‖b − a x‖ / (‖a‖ ‖x‖ + ‖b‖) (Rigal and Gaches; Higham, *Accuracy and
    Stability of Numerical Algorithms*, 2nd ed., SIAM 2002, ch. 7). NaN for a non-finite x."""
    if not np.all(np.isfinite(x)):
        return float("nan")
    r = b - a @ x
    den = float(abs(a).sum(axis=1).max()) * float(np.abs(x).max()) + float(np.abs(b).max())
    return float(np.abs(r).max()) / den if den > 0 else 0.0


def current_density(asm: Assembled, A: np.ndarray, u_el: np.ndarray, omega: float) -> np.ndarray:
    """(m, 3) J = σ(−jωA + U_k) at each triangle's vertices (0 outside the conductors)."""
    return asm.sigma_el[:, None] * (-1j * omega * A[asm.t] + u_el[:, None])
