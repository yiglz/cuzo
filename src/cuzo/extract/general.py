"""Modes, characteristic-impedance matrix and estimates of a general line of N conductors (a pair of two different traces,
or three or four traces), from its Maxwell matrices C and C0 and the estimates of the excitations its adaptive run solved.

Excitations: the columns w_m of W ((1, −1) and (1, 1) for two conductors, the unit vectors for three or four), with the
relative estimates (ρ_m, ρ0_m) of their capacitances, discretisation plus truncation. Their absolute energy estimates
are e_m = ρ_m·w_mᵀCw_m and e0_m = ρ0_m·w_mᵀC0w_m.

Error matrix. The discretisation error E = C_h − C is positive semidefinite (vᵀEv = a(e_v, e_v), the energy of the
error of the solution for the potentials v), and the walls' bracket gives the midpoint's error T with −D/2 ⪯ T ⪯ D/2,
D = C_D − C_N ⪰ 0. With B = E + D/2, whose value on w_m e_m estimates, the total error Ẽ obeys, by Cauchy–Schwarz,
|xᵀẼy| ≤ q(x)·q(y), q(x) = Σ_m |(W⁻¹x)_m|·√e_m.
Hence |δC_ij| ≤ q(e_i)q(e_j), and an output f(C, C0) changes to first order by at most
Σ_mn |H_mn|√(e_m e_n) + Σ_mn |H0_mn|√(e0_m e0_n), H = W⁻¹GW⁻ᵀ, G = ∂f/∂C (H0 with G0 = ∂f/∂C0).

Modes: the pencil C x = ε C0 x (L·C = μ0ε0·C0⁻¹C; C. R. Paul, Analysis of Multiconductor Transmission Lines, 2nd ed.,
Wiley–IEEE Press, 2008): εeff_k = ε_k, delay √ε_k/c0, voltages x_k (C0-orthonormal), currents v_k·C x_k, line
impedances x_ik/(v_k (C x_k)_i). δε = xᵀ(δC − ε δC0)x for xᵀC0x = 1, so G = xxᵀ and G0 = −ε xxᵀ. Modes whose εeff
differ by no more than the sum of their absolute estimates form a group, whose vectors the matrices do not fix: the
group's estimate takes the projector P = Σ x_k x_kᵀ over it, and its voltages and line impedances are not reported.

Characteristic-impedance matrix of the forward wave V = Zc·I: Zc = (LC)^½C⁻¹ = C^(−½)(C^½LC^½)^½C^(−½). A pair's
differential and common impedances from it, with Vd = V1 − V2, Id = (I1 − I2)/2, Vc = (V1 + V2)/2, Ic = I1 + I2:
Zdiff = Z11 + Z22 − 2Z12 (Ic = 0), Zcm = (Z11 + Z22 + 2Z12)/4 (Id = 0).

A relative estimate is None where its value is exactly zero (a coupling below the floating-point resolution).

The gradients of everything but εeff are taken by central differences along each symmetric direction of C and C0, with
the step 1e-6·√(C_ii C_jj): the truncation error of the difference is of second order in the step.
"""

import math

import numpy as np
from scipy.constants import c as C_LIGHT
from scipy.constants import epsilon_0, mu_0
from scipy.linalg import eigh

from cuzo.errors import SolverError

_S_PER_M_TO_PS_PER_MM = 1e12 / 1e3
_FD_STEP = 1e-6  # central-difference step, relative to √(C_ii C_jj)


def excitations(n: int) -> tuple[tuple[str, ...], np.ndarray]:
    """(names, W): the excitations the adaptive loop estimates for ``n`` signal nets, as columns of W."""
    if n == 2:
        return ("odd", "even"), np.array([[1.0, 1.0], [-1.0, 1.0]])
    return tuple(f"line_{i + 1}" for i in range(n)), np.eye(n)


def _sqrtm_spd(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    lam, u = np.linalg.eigh(0.5 * (a + a.T))
    if lam.min() <= 0:
        raise SolverError("a matrix of the line is not positive definite")
    r = lam ** (-0.5 if inverse else 0.5)
    return (u * r) @ u.T


def zc_matrix(c: np.ndarray, c0: np.ndarray) -> np.ndarray:
    """Zc = C^(−½)(C^½LC^½)^½C^(−½) (Ω), L = μ0ε0·C0⁻¹."""
    l_mat = mu_0 * epsilon_0 * np.linalg.inv(c0)
    ch, cmh = _sqrtm_spd(c), _sqrtm_spd(c, inverse=True)
    z = cmh @ _sqrtm_spd(ch @ l_mat @ ch) @ cmh
    return 0.5 * (z + z.T)


def _modes(c: np.ndarray, c0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ε ascending, X with XᵀC0X = I) of the pencil C x = ε C0 x."""
    eps, x = eigh(0.5 * (c + c.T), 0.5 * (c0 + c0.T))
    if eps.min() <= 0:
        raise SolverError("non-positive modal permittivity")
    return eps, x


def _bound(h: np.ndarray, se: np.ndarray) -> np.ndarray:
    """Σ_mn |H_mn|·√e_m·√e_n for each H of a stack (..., N, N)."""
    return np.einsum("...mn,m,n->...", np.abs(h), se, se)


def _relative(abs_est: np.ndarray, value: np.ndarray) -> list:
    """Relative estimates |δx|/|x|, None where x is exactly zero (no relative band exists there)."""
    return [None if v == 0 else float(e / abs(v)) for e, v in zip(np.ravel(abs_est), np.ravel(value))]


def _matrix(values: list, n: int) -> list:
    return [values[i * n:(i + 1) * n] for i in range(n)]


def _groups(eps: np.ndarray, est: list[float]) -> list[list[int]]:
    """Chain sorted modes whose εeff differ by no more than the sum of their absolute estimates."""
    out = [[0]]
    for k in range(1, len(eps)):
        if eps[k] - eps[k - 1] <= est[k] + est[k - 1]:
            out[-1].append(k)
        else:
            out.append([k])
    return out


def _smooth(c: np.ndarray, c0: np.ndarray, ref: dict) -> np.ndarray:
    """The outputs that are smooth functions of C and C0, as one vector (the order of ``_unpack``): L, Zc, a pair's
    Zdiff and Zcm, and every resolved mode's voltages (scaled at its reference conductor) and line impedances."""
    n = len(c)
    l_mat = mu_0 * epsilon_0 * np.linalg.inv(c0)
    z = zc_matrix(c, c0)
    parts = [l_mat.ravel(), z.ravel()]
    if n == 2:
        parts.append(np.array([z[0, 0] + z[1, 1] - 2 * z[0, 1], (z[0, 0] + z[1, 1] + 2 * z[0, 1]) / 4]))
    eps, x = _modes(c, c0)
    for k in ref["resolved"]:
        xk = x[:, k] / x[ref["at"][k], k]  # the reference conductor's voltage +1
        v = C_LIGHT / math.sqrt(eps[k])
        parts += [xk, xk / (v * (c @ xk))]
    return np.concatenate(parts)


def _gradient(f, c: np.ndarray, c0: np.ndarray, which: int) -> np.ndarray:
    """∂f/∂M as a stack (K, N, N) of symmetric gradients, M = C (which 0) or C0 (which 1), by central differences."""
    n = len(c)
    m = (c, c0)[which]
    g = None
    for i in range(n):
        for j in range(i, n):
            d = np.zeros((n, n))
            d[i, j] = d[j, i] = 1.0
            h = _FD_STEP * math.sqrt(m[i, i] * m[j, j])
            plus = [c, c0]
            minus = [c, c0]
            plus[which], minus[which] = m + h * d, m - h * d
            df = (f(*plus) - f(*minus)) / (2 * h)  # = G_ii, or G_ij + G_ji = 2 G_ij
            if g is None:
                g = np.zeros((len(df), n, n))
            if i == j:
                g[:, i, i] = df
            else:
                g[:, i, j] = g[:, j, i] = 0.5 * df
    return g


def general_line(c: np.ndarray, c0: np.ndarray, rel: dict[str, tuple[float, float]]) -> tuple[dict, dict]:
    """(outputs, estimates) of a general line: ``rel`` holds (ρ, ρ0) per excitation name of `excitations`."""
    c, c0 = np.asarray(c, float), np.asarray(c0, float)
    n = len(c)
    names, w = excitations(n)
    a = np.linalg.inv(w)
    se = np.sqrt(np.array([max(rel[k][0], 0.0) * float(w[:, m] @ c @ w[:, m]) for m, k in enumerate(names)]))
    se0 = np.sqrt(np.array([max(rel[k][1], 0.0) * float(w[:, m] @ c0 @ w[:, m]) for m, k in enumerate(names)]))
    s = np.abs(a).T @ se  # q(e_i), the bound of each matrix entry's factor

    eps, x = _modes(c, c0)
    y = a @ x  # excitation coordinates of the voltages

    def eps_abs(group: list[int]) -> float:
        h = sum(np.outer(y[:, k], y[:, k]) for k in group)
        return float(_bound(h, se) + max(eps[k] for k in group) * _bound(h, se0))

    groups = [[k] for k in range(n)]
    for _ in range(n):
        est = [0.0] * n
        for grp in groups:
            e = eps_abs(grp)
            for k in grp:
                est[k] = e
        new = _groups(eps, est)
        if new == groups:
            break
        groups = new
    est_eps = [0.0] * n
    for grp in groups:
        e = eps_abs(grp)
        for k in grp:
            est_eps[k] = e
    resolved = [grp[0] for grp in groups if len(grp) == 1]
    at = {k: int(np.argmax(np.abs(x[:, k]))) for k in resolved}
    ref = {"resolved": resolved, "at": at}

    f = lambda cc, cc0: _smooth(cc, cc0, ref)  # noqa: E731
    nominal = f(c, c0)
    abs_est = _bound(a @ _gradient(f, c, c0, 0) @ a.T, se) + _bound(a @ _gradient(f, c, c0, 1) @ a.T, se0)

    l_mat = mu_0 * epsilon_0 * np.linalg.inv(c0)
    z = zc_matrix(c, c0)
    k0 = 2 * n * n
    l_est = _matrix(_relative(abs_est[: n * n], nominal[: n * n]), n)
    z_est = _matrix(_relative(abs_est[n * n: k0], nominal[n * n: k0]), n)
    pos = k0
    pair = {}
    if n == 2:
        pair = {"z_diff": (float(nominal[pos]), float(abs_est[pos] / nominal[pos])),
                "z_comm": (float(nominal[pos + 1]), float(abs_est[pos + 1] / nominal[pos + 1]))}
        pos += 2
    volt = {}
    for k in resolved:
        xk, zk = nominal[pos: pos + n], nominal[pos + n: pos + 2 * n]
        exk, ezk = abs_est[pos: pos + n], _relative(abs_est[pos + n: pos + 2 * n], zk)
        volt[k] = (xk, exk, zk, ezk)
        pos += 2 * n

    delay = np.sqrt(eps) / C_LIGHT
    rel_eps = np.array(est_eps) / eps
    d_abs = 0.5 * rel_eps * delay
    imax, imin = n - 1, 0
    skew = float(delay[imax] - delay[imin])
    skew_abs = float(d_abs[imax] + d_abs[imin])

    modes, z_line_est, volt_est = [], [], []
    for k in range(n):
        if k in volt:
            xk, exk, zk, ezk = volt[k]
            voltages = [float(v) for v in xk]
            shown = [e is not None and e <= 1.0 for e in ezk]  # a value within its own estimate of zero: null
            z_line = [float(v) if ok else None for v, ok in zip(zk, shown)]
            z_line_est.append([e if ok else None for e, ok in zip(ezk, shown)])
            volt_est.append([float(e) for e in exk])
        else:
            voltages = z_line = None
            z_line_est.append(None)
            volt_est.append(None)
        modes.append({"eps_eff": float(eps[k]), "delay_s_per_m": float(delay[k]),
                      "delay_ps_per_mm": float(delay[k] * _S_PER_M_TO_PS_PER_MM), "resolved": k in volt,
                      "voltages": voltages, "z_line": z_line})

    outputs = {
        "z_diff": pair["z_diff"][0] if pair else None,
        "z_comm": pair["z_comm"][0] if pair else None,
        "c_matrix": c.tolist(),
        "l_matrix": l_mat.tolist(),
        "zc_matrix": z.tolist(),
        "modes": modes,
        "skew_s_per_m": skew,
        "skew_ps_per_mm": skew * _S_PER_M_TO_PS_PER_MM,
    }
    by_output = {}
    if pair:
        by_output.update(z_diff=pair["z_diff"][1], z_comm=pair["z_comm"][1])
    for k in range(n):
        by_output[f"eps_eff_{k + 1}"] = float(rel_eps[k])
        by_output[f"delay_{k + 1}_s_per_m"] = float(0.5 * rel_eps[k])
        by_output[f"delay_{k + 1}_ps_per_mm"] = float(0.5 * rel_eps[k])
    c_est = _matrix(_relative(np.outer(s, s), c), n)
    estimates = {
        "by_output": by_output,
        "matrices": {"c_matrix": c_est, "l_matrix": l_est, "zc_matrix": z_est, "z_line": z_line_est,
                     "voltages": volt_est},
        "skew": {"s_per_m": skew_abs, "ps_per_mm": skew_abs * _S_PER_M_TO_PS_PER_MM},
    }
    return outputs, estimates
