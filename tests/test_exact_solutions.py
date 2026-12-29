"""cuzo against exact solutions and exact relations."""

import math

import numpy as np
import pytest
from scipy.constants import c, epsilon_0, mu_0
from scipy.optimize import fsolve
from scipy.special import ellipk, ellipkm1

import cuzo
from boards import CORE, FR4, GND, LINE, MICROSTRIP, PAIR, PATIENT, STRIPLINE

FINE = {**PATIENT, "preset": "fine"}


def without_thickness(stackup: dict) -> dict:
    return {"layers": [{**x, "thickness": 0} if x["id"] == "top" else x for x in stackup["layers"]]}


@pytest.mark.parametrize("settings, limit", [(PATIENT, 1e-3), (FINE, 5e-4)])
@pytest.mark.parametrize("w", [100, 200, 400])
def test_a_thin_strip_centred_between_two_planes(w, settings, limit):
    """Z0 = η0 / (4 √εr) · K(k) / K(k') with k = sech(π w / 2b) and k' = tanh(π w / 2b), the exact value for a strip without
    thickness at the centre of two planes a distance b apart (S. B. Cohn, IRE Trans. MTT 2, 1954)."""
    b = 2 * CORE["thickness"]
    k = 1 / math.cosh(math.pi * w / (2 * b))
    exact = math.sqrt(mu_0 / epsilon_0) / (4 * math.sqrt(FR4["er"])) * ellipk(k * k) / ellipk(1 - k * k)
    r = cuzo.analyze(without_thickness(STRIPLINE), {**LINE, "w": w}, settings)
    error = abs(r["outputs"]["z0"] / exact - 1)
    assert r["quality"]["converged"] and error <= limit
    assert error <= r["quality"]["est_error_by_output"]["z0"]


def thick_stripline_z0(w: float, t: float, b: float, er: float) -> float:
    """Exact Z0 of a stripline centred between planes b apart, whose trace is w wide and t thick (lengths in one unit).

    A quarter of the section, 0 <= y <= b/2 and right of the symmetry line, without the trace, is the Schwarz-Christoffel image
    of a half plane: dz = (b / 2π) √(u − p) / √((u + 1) u (u − q)) du, with the plane on u < −1, the symmetry line above the
    trace on −1 .. 0, half the trace's width on 0 .. p and half its thickness on p .. q. The two lengths fix p and q, and the
    quarter's capacitance is ε K(k) / K(k'), k² = q / (q + 1). R. H. T. Bates, IRE Trans. MTT 4 (1), 28 - 33, 1956, treats the
    same section."""
    x, weight = np.polynomial.legendre.leggauss(400)
    s2, c2, weight = np.sin((x + 1) * np.pi / 4) ** 2, np.cos((x + 1) * np.pi / 4) ** 2, weight * np.pi / 4

    def log_ratios(v):
        p, e = np.exp(v)
        u, over = p * s2, p + e * s2
        return np.log([b / np.pi * np.sum(weight * p * c2 / np.sqrt((u + 1) * (p + e - u))) / (w / 2),
                       b / np.pi * np.sum(weight * e * s2 / np.sqrt((over + 1) * over)) / (t / 2)])

    for start in [(i, j) for i in (-2, 0, 2, 5, 9, 14) for j in (-3, -1, 1, 4, 8)]:
        v, info, found, _ = fsolve(log_ratios, start, full_output=True)
        if found == 1 and np.abs(info["fvec"]).max() < 1e-10:
            m1 = 1 / (np.exp(v).sum() + 1)
            return math.sqrt(mu_0 / epsilon_0 / er) / 4 * ellipk(m1) / ellipkm1(m1)
    raise ValueError("the map's two constants were not found")


@pytest.mark.parametrize("settings, limit", [(PATIENT, 6e-4), (FINE, 3e-4)])
@pytest.mark.parametrize("t", [5, 17.5, 50, 100])
@pytest.mark.parametrize("w", [50, 100, 175, 250, 375, 500, 750, 1250])
def test_a_thick_strip_centred_between_two_planes(w, t, settings, limit):
    b = 500
    slab = {**CORE, "thickness": (b - t) / 2}
    board = {"layers": [{**GND, "id": "roof"}, {**slab, "id": "prepreg"}, {**MICROSTRIP["layers"][0], "thickness": t}, slab, GND]}
    r = cuzo.analyze(board, {**LINE, "w": w}, settings)
    error = abs(r["outputs"]["z0"] / thick_stripline_z0(w, t, b, FR4["er"]) - 1)
    assert r["quality"]["converged"] and error <= limit
    assert error <= r["quality"]["est_error_by_output"]["z0"]


def test_the_thick_strip_s_formula_becomes_the_thin_one_s():
    k = 1 / math.cosh(math.pi * 200 / 800)
    thin = math.sqrt(mu_0 / epsilon_0) / 4 * ellipk(k * k) / ellipk(1 - k * k)
    gaps = [abs(thick_stripline_z0(200, t, 400, 1.0) / thin - 1) for t in (1, 0.1, 0.01)]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-3


def test_one_dielectric_everywhere():
    """In one dielectric every mode travels at c / √εr, and G = ω tan δ C."""
    r = cuzo.analyze(STRIPLINE, {**PAIR, "w": 100}, PATIENT)
    assert [r["outputs"][k] for k in ("eps_eff_odd", "eps_eff_even")] == pytest.approx([FR4["er"]] * 2, rel=1e-9)
    assert r["outputs"]["delay_odd_s_per_m"] == pytest.approx(math.sqrt(FR4["er"]) / c, rel=1e-9)
    f = 1e9  # the frequency at which εr and tan δ are given
    mode = cuzo.analyze(STRIPLINE, {**LINE, "w": 100}, PATIENT, frequencies_hz=[f])["points"][0]["modes"]["single"]
    assert mode["g"] == pytest.approx(2 * math.pi * f * FR4["df"] * mode["c"], rel=1e-6)


def test_every_length_twice_as_large_is_the_same_impedance():
    twice = {"layers": [{**x, "thickness": 2 * x["thickness"]} for x in MICROSTRIP["layers"]]}
    a, b = cuzo.analyze(MICROSTRIP, LINE, PATIENT), cuzo.analyze(twice, {**LINE, "w": 2 * LINE["w"]}, PATIENT)
    assert a["outputs"]["z0"] == pytest.approx(b["outputs"]["z0"], rel=1e-6)


def test_traces_far_apart_are_single_lines():
    z0 = cuzo.analyze(STRIPLINE, {**LINE, "w": 150}, PATIENT)["outputs"]["z0"]
    far = cuzo.analyze(STRIPLINE, {**PAIR, "w": 150, "s": 2000}, PATIENT)["outputs"]
    assert [far["z_odd"], far["z_even"]] == pytest.approx([z0] * 2, rel=2e-3)


def test_a_pair_of_two_equal_widths_is_the_symmetric_pair():
    """The pair solved whole gives the impedances of the pair solved in halves, within both estimates."""
    half, whole = cuzo.analyze(MICROSTRIP, PAIR, PATIENT), cuzo.analyze(MICROSTRIP, {**PAIR, "w2": PAIR["w"] * (1 + 1e-9)}, PATIENT)
    both = half["quality"]["est_error"] + whole["quality"]["est_error"]
    assert whole["outputs"]["z_diff"] == pytest.approx(half["outputs"]["z_diff"], rel=both)
