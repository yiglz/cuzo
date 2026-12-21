r"""Line files of a general line of N conductors (a pair of two different traces, three or four traces, a broadside pair
whose traces are not alike, or a pair whose matrices are not those of its two modes), written from its R, L, G and C
matrices at the result's solved frequencies. `cuzo.export` calls this module; the files' forms are its own.

**S of a uniform multiconductor line** (from the telegrapher's equations −dV/dz = Z·I, −dI/dz = Y·V [Paul], Z = R + jωL,
Y = G + jωC, N × N per metre, length ℓ). With M = j·(−ZY)^½ (principal square root, scipy's Schur method: the eigenvalues
of −ZY are (β − jα)², near the positive real axis, so M's eigenvalues are γ = α + jβ with α, β ≥ 0) every solution is
    V(z) = e^(−Mz)·A + e^(−M(ℓ−z))·B,   I(z) = Y_m·(e^(−Mz)·A − e^(−M(ℓ−z))·B),   Y_m = Z⁻¹·M,
a forward wave and a backward wave referred to the far end, so no factor grows along the line. With E = e^(−Mℓ) the
ports' voltages and currents (into the network; ports 1 … N the traces at z = 0, N + 1 … 2N the same at z = ℓ) are
    V_p = P·x,  I_p = Q·x,   P = [[1, E], [E, 1]],   Q = [[Y_m, −Y_m·E], [−Y_m·E, Y_m]],   x = (A, B),
and with the power waves a = (V + Z0·I)/(2√Z0), b = (V − Z0·I)/(2√Z0) of the real reference resistance Z0,
    S = (P − Z0·Q)·(P + Z0·Q)⁻¹.
For N = 1 this is the single line's S of `cuzo.export`. **At f = 0** (G = 0 there for every dielectric model) the line is
the series resistance network: with x = (V(0), I), P = [[1, 0], [1, −R·ℓ]], Q = [[0, 1], [0, −1]], the same formula.

**Mixed mode** (a pair): the differential and common waves of ports i and j, (a_i ∓ a_j)/√2, so S_mm = T·S·Tᵀ with the
orthogonal T of the order D1,2 D3,4 C1,2 C3,4; the differential reference is 2·Z0, the common Z0/2 (Touchstone 2.1). The
conversion terms SDC and SCD are those of the line: zero only for a symmetric pair.

**The estimate of an S entry** is absolute, first order: for every symmetric entry X_ij (i ≤ j, both places together) of
R, L, G and C, a central difference with the step 10⁻⁶·√(|X_ii·X_jj|) gives ∂S/∂X_ij, and |δS| = Σ |∂S/∂X_ij|·δX_ij with
δX_ij the entry's absolute estimate (the result's relative estimate times |X_ij|). As for one line, the largest |δS| is
taken over nine equal steps of L and C together, each entry moved by its own share from −e to +e. Null at a point where an
estimate of a nonzero entry is missing.

[Paul] C. R. Paul, Analysis of Multiconductor Transmission Lines, 2nd ed., Wiley-IEEE Press, 2008.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

QUANTITIES = ("r", "l", "g", "c")
STEP = 1e-6  # chosen: the central difference's step relative to √(|X_ii·X_jj|)
STEPS = np.linspace(-1.0, 1.0, 9)  # as `cuzo.export`: the shares of L's and C's errors at which S's derivatives are taken


def line_s_matrix(f_hz: float, r: np.ndarray, l_pul: np.ndarray, g: np.ndarray, c: np.ndarray, length_m: float,
                  z_ref: float) -> np.ndarray:
    """S (2N × 2N) of a uniform line of N conductors at one frequency, by the module docstring's formulas."""
    n = len(c)
    one, zero = np.eye(n), np.zeros((n, n))
    if f_hz == 0.0:
        p = np.block([[one, zero], [one, -np.asarray(r, float) * length_m]])
        q = np.block([[zero, one], [zero, -one]]).astype(complex)
    else:
        w = 2.0 * math.pi * f_hz
        z = np.asarray(r, float) + 1j * w * np.asarray(l_pul, float)
        y = np.asarray(g, float) + 1j * w * np.asarray(c, float)
        m = 1j * sla.sqrtm(-(z @ y))
        e = sla.expm(-m * length_m)
        ym = np.linalg.solve(z, m)
        p = np.block([[one, e], [e, one]])
        q = np.block([[ym, -ym @ e], [-ym @ e, ym]])
    # S = (P − Z0·Q)(P + Z0·Q)⁻¹, by a solve of the transposed system
    return np.linalg.solve((p + z_ref * q).T, (p - z_ref * q).T).T


def mixed_transform() -> np.ndarray:
    """T of the order D1,2 D3,4 C1,2 C3,4 from the ports 1, 2, 3, 4."""
    h = 1.0 / math.sqrt(2.0)
    return np.array([[h, -h, 0, 0], [0, 0, h, -h], [h, h, 0, 0], [0, 0, h, h]])


def network(f_hz: float, mats: dict[str, np.ndarray], length_m: float, z_ref: float, mixed: bool) -> np.ndarray:
    s = line_s_matrix(f_hz, mats["r"], mats["l"], mats["g"], mats["c"], length_m, z_ref)
    if mixed:
        t = mixed_transform()
        s = t @ s @ t.T
    return s


def network_estimate(f_hz: float, mats: dict[str, np.ndarray], est: dict[str, np.ndarray | None], length_m: float,
                     z_ref: float, mixed: bool) -> np.ndarray:
    """The absolute estimate of every S entry (module docstring); NaN where an estimate that enters is missing."""
    n = len(mats["c"])
    if any(est[k] is None for k in QUANTITIES):
        return np.full((2 * n, 2 * n), np.nan)
    out = np.zeros((2 * n, 2 * n))
    for t in STEPS:
        base = {**mats, "l": mats["l"] * (1.0 + t * est["l"]), "c": mats["c"] * (1.0 + t * est["c"])}
        total = np.zeros((2 * n, 2 * n))
        for k in QUANTITIES:
            x, e = base[k], est[k]
            for i in range(n):
                for j in range(i, n):
                    d = e[i, j] * abs(x[i, j])
                    if d == 0.0 or (f_hz == 0.0 and k != "r"):
                        continue
                    h = STEP * math.sqrt(abs(x[i, i] * x[j, j])) or STEP * abs(x[i, j])
                    up, dn = x.copy(), x.copy()
                    up[i, j] += h
                    dn[i, j] -= h
                    if i != j:
                        up[j, i] += h
                        dn[j, i] -= h
                    ds = (network(f_hz, {**base, k: up}, length_m, z_ref, mixed)
                          - network(f_hz, {**base, k: dn}, length_m, z_ref, mixed)) / (2.0 * h)
                    total += np.abs(ds) * d
        out = np.maximum(out, total)
    return out
