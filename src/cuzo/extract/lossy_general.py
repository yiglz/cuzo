r"""The lossy modes and characteristic impedances of a general line of N conductors at one frequency, from its R, L,
G and C matrices per unit length, with their estimates.

**The line [Paul]:** Z = R + jωL and Y = G + jωC (N × N, SI per metre). The propagation constants are γ_k with γ_k²
the eigenvalues of YZ. They are computed as γ = j·√μ, μ the eigenvalues of −YZ, √ the principal root: for a passive
line μ = (β − jα)² lies near the positive real axis, away from the root's branch cut, and α = Re γ ≥ 0, β = Im γ ≥ 0
(a lossless line too). The modes are listed by increasing β, with εeff = (β/k0)². The characteristic-impedance matrix
is Zc = Y⁻¹·j·(−YZ)^½ (the principal matrix root, scipy's Schur method). With R = G = 0 it is (LC)^½C⁻¹. A pair's
Zdiff = Zc11 + Zc22 − 2·Zc12 and Zcm = (Zc11 + Zc22 + 2·Zc12)/4, complex.

**The estimates:** first-order propagation through every matrix entry. For each symmetric entry (i ≤ j, both places
moved together) of R, L, G and C, a central difference with the step 10⁻⁶·√(X_ii·X_jj) gives ∂f/∂X_ij, and
|δf| ≤ Σ |∂f/∂X_ij|·δX_ij, the worst case over the signs (δX the entry's absolute estimate). Modes whose β differ by no
more than the sum of their δβ are one group, chained, at most N rounds; a group's members are `resolved` false and each
carries the largest member estimate of α and of β plus the group's spread (largest minus smallest α, and β), a design
choice and not a bound. First order; not a bound.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla
from scipy.constants import c as C_LIGHT

_STEP = 1e-6  # the central difference's step relative to √(X_ii·X_jj)


def _modes(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """γ of every mode, by increasing β."""
    mu = np.linalg.eigvals(-(y @ z))
    g = 1j * np.sqrt(mu.astype(complex))
    return g[np.argsort(g.imag)]


def zc_matrix(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Zc = Y⁻¹·j·(−YZ)^½."""
    return np.linalg.solve(y, 1j * sla.sqrtm(-(y @ z)))


def _quantities(r, l, g, c, omega: float) -> np.ndarray:
    """Every output as one real vector: α_k, β_k, then Re and Im of Zc's entries (row-major)."""
    z, y = r + 1j * omega * l, g + 1j * omega * c
    gam = _modes(z, y)
    zc = zc_matrix(z, y)
    return np.concatenate([gam.real, gam.imag, zc.real.ravel(), zc.imag.ravel()])


def _groups(beta: np.ndarray, d_beta: np.ndarray) -> list[list[int]]:
    n = len(beta)
    groups = [[k] for k in range(n)]
    for _ in range(n):
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                if any(abs(beta[i] - beta[j]) <= d_beta[i] + d_beta[j] for i in groups[a] for j in groups[b]):
                    groups[a] = sorted(groups[a] + groups[b])
                    del groups[b]
                    merged = True
                    break
            if merged:
                break
        if not merged:
            break
    return groups


def general_lossy(r: np.ndarray, l: np.ndarray, g: np.ndarray, c: np.ndarray, f_hz: float,
                  est: dict[str, np.ndarray | None]) -> dict:
    """The modes, Zc and a pair's Zdiff and Zcm at ``f_hz`` (> 0) with their estimates. ``est`` maps "r", "l", "g", "c"
    to the matrices' absolute per-entry estimates (None: that matrix carries no estimate, and every estimate is None).

    Returns {"modes": [{alpha_np_per_m, beta_rad_per_m, eps_eff, resolved, est: {alpha, eps_eff}}], "zc_matrix",
    "z_diff", "z_comm" (complex as [re, im]; the pair only, else None), "est": {"zc_matrix", "z_diff", "z_comm"}}; the
    estimates relative (α's to α, εeff's 2·δβ/β, Zc's per entry to |Zc_ij|)."""
    n = len(c)
    omega = 2.0 * math.pi * f_hz
    mats = {"r": np.asarray(r, float), "l": np.asarray(l, float), "g": np.asarray(g, float), "c": np.asarray(c, float)}
    nom = _quantities(mats["r"], mats["l"], mats["g"], mats["c"], omega)
    have = all(est.get(k) is not None for k in mats)
    dev = np.zeros_like(nom)
    if have:
        for key, x in mats.items():
            e = np.asarray(est[key], float)
            for i in range(n):
                for j in range(i, n):
                    if e[i, j] == 0.0:
                        continue
                    h = _STEP * math.sqrt(abs(x[i, i] * x[j, j])) or _STEP * abs(x[i, j]) or _STEP
                    up, dn = x.copy(), x.copy()
                    up[i, j] += h
                    dn[i, j] -= h
                    if i != j:
                        up[j, i] += h
                        dn[j, i] -= h
                    args_up = {**mats, key: up}
                    args_dn = {**mats, key: dn}
                    d = (_quantities(args_up["r"], args_up["l"], args_up["g"], args_up["c"], omega)
                         - _quantities(args_dn["r"], args_dn["l"], args_dn["g"], args_dn["c"], omega)) / (2 * h)
                    dev += np.abs(d) * e[i, j]
    alpha, beta = nom[:n], nom[n:2 * n]
    d_alpha, d_beta = dev[:n], dev[n:2 * n]
    zc = nom[2 * n:2 * n + n * n].reshape(n, n) + 1j * nom[2 * n + n * n:].reshape(n, n)
    d_zc = np.hypot(dev[2 * n:2 * n + n * n].reshape(n, n), dev[2 * n + n * n:].reshape(n, n))
    resolved = [True] * n
    if have:
        for grp in _groups(beta, d_beta):
            if len(grp) < 2:
                continue
            da = max(d_alpha[k] for k in grp) + (max(alpha[grp]) - min(alpha[grp]))
            db = max(d_beta[k] for k in grp) + (max(beta[grp]) - min(beta[grp]))
            for k in grp:
                d_alpha[k], d_beta[k], resolved[k] = da, db, False
    k0 = omega / C_LIGHT
    modes = []
    for k in range(n):
        modes.append({"alpha_np_per_m": float(alpha[k]), "beta_rad_per_m": float(beta[k]),
                      "eps_eff": float((beta[k] / k0) ** 2), "resolved": resolved[k],
                      "est": {"alpha": (float(d_alpha[k] / alpha[k]) if have and alpha[k] > 0 else None),
                              "eps_eff": float(2 * d_beta[k] / beta[k]) if have and beta[k] > 0 else None}})
    out = {"modes": modes, "zc_matrix": [[[float(v.real), float(v.imag)] for v in row] for row in zc],
           "z_diff": None, "z_comm": None,
           "est": {"zc_matrix": [[float(d_zc[i, j] / abs(zc[i, j])) if have and abs(zc[i, j]) > 0 else None
                                  for j in range(n)] for i in range(n)], "z_diff": None, "z_comm": None}}
    if n == 2:
        zd = zc[0, 0] + zc[1, 1] - 2 * zc[0, 1]
        zm = (zc[0, 0] + zc[1, 1] + 2 * zc[0, 1]) / 4
        out["z_diff"], out["z_comm"] = [float(zd.real), float(zd.imag)], [float(zm.real), float(zm.imag)]
        if have:  # the worst case over the entries' signs: |δZd| ≤ δZ11 + δZ22 + 2δZ12, |δZcm| ≤ (… + 2δZ12)/4
            dd = d_zc[0, 0] + d_zc[1, 1] + 2 * d_zc[0, 1]
            out["est"]["z_diff"] = float(dd / abs(zd))
            out["est"]["z_comm"] = float(dd / 4 / abs(zm))
    return out


def dielectric_alpha(l: np.ndarray, g: np.ndarray, c: np.ndarray, f_hz: float) -> list[float]:
    """α of every mode with R = 0 (the loss budget's dielectric part), by increasing β."""
    omega = 2.0 * math.pi * f_hz
    gam = _modes(1j * omega * np.asarray(l, float), np.asarray(g, float) + 1j * omega * np.asarray(c, float))
    return [float(a) for a in gam.real]


def roughness_shares(r: np.ndarray, r_smooth: np.ndarray, l: np.ndarray, g: np.ndarray, c: np.ndarray,
                     f_hz: float) -> list[float]:
    """The part of every mode's copper loss that roughness causes, by increasing β: iᴴ(R − R_smooth)i / iᴴRi with the
    mode's own currents i, the eigenvector of YZ (I″ = YZ·I [Paul]); iᴴRi/2 is the power per metre that the mode loses in the
    copper. One set of modes serves both parts, so close modes, which roughness mixes, need no matching with the smooth
    line's."""
    omega = 2.0 * math.pi * f_hz
    r, rs = np.asarray(r, float), np.asarray(r_smooth, float)
    mu, i = np.linalg.eig(-((np.asarray(g, float) + 1j * omega * np.asarray(c, float)) @ (r + 1j * omega * np.asarray(l, float))))
    i = i[:, np.argsort((1j * np.sqrt(mu.astype(complex))).imag)]
    full, rough = (np.einsum("jk,jm,mk->k", i.conj(), x, i).real for x in (r, r - rs))
    return [float(a / b) for a, b in zip(rough, full)]
