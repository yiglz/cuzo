"""The files for circuit simulators hold a passive, reciprocal line with the loss of the result."""

import csv
import math
import re

import numpy as np
import pytest

import cuzo
from boards import LINE, MICROSTRIP, PAIR, PATIENT
from cuzo.export import write_csv, write_touchstone, write_w_element
from cuzo.grid import solve_frequencies

TOP_HZ, LENGTH = 1e10, 50_000


@pytest.fixture(scope="module")
def solved() -> dict:
    f = solve_frequencies(TOP_HZ)
    return {k: cuzo.analyze(MICROSTRIP, v, {**PATIENT, "one_mesh": True}, frequencies_hz=f) for k, v in {"line": LINE, "pair": PAIR}.items()}


def scattering(text: str, ports: int) -> tuple[np.ndarray, np.ndarray]:
    """(frequencies in Hz, S) of a Touchstone 1 file with real and imaginary parts."""
    unit = {"HZ": 1.0, "GHZ": 1e9}[re.search(r"^#\s*(\w+)\s+S\s+RI", text, re.M | re.I)[1].upper()]
    rows = " ".join(x.split("!")[0] for x in text.splitlines() if x.strip() and x[0] not in "#!").split()
    v = np.array(rows, float).reshape(-1, 1 + 2 * ports**2)
    s = (v[:, 1::2] + 1j * v[:, 2::2]).reshape(-1, ports, ports)
    return v[:, 0] * unit, (s.transpose(0, 2, 1) if ports == 2 else s)  # two ports are written S11 S21 S12 S22


@pytest.mark.parametrize("name, ports", [("line", 2), ("pair", 4)])
def test_touchstone(solved, tmp_path, name, ports):
    grid = [k * 1e8 for k in range(101)]
    path = tmp_path / f"{name}.s{ports}p"
    write_touchstone(solved[name], length=LENGTH, path=path, frequencies_hz=grid)
    f, s = scattering(path.read_text(encoding="ascii"), ports)
    assert f == pytest.approx(grid)
    assert np.abs(s - s.transpose(0, 2, 1)).max() < 1e-9
    assert np.linalg.svd(s, compute_uv=False).max() <= 1 + 1e-9


def test_the_loss_in_the_file_is_the_result_s(solved, tmp_path):
    """A line with the reference impedance of its own Z0 passes exp(−α · length) of the wave."""
    point = solved["line"]["points"][-1]
    mode = point["modes"]["single"]
    path = tmp_path / "line.s2p"
    write_touchstone(solved["line"], length=LENGTH, path=path, frequencies_hz=[point["f_hz"]])
    _, s = scattering(path.read_text(encoding="ascii"), 2)
    s11, s21 = s[0, 0, 0], s[0, 1, 0]
    a = (1 - s11**2 + s21**2) / (2 * s21)
    loss_db = abs(np.arccosh(a).real) * 20 / math.log(10)
    assert loss_db == pytest.approx(mode["loss_budget"]["total_db_per_m"] * LENGTH * 1e-6, rel=5e-3)


def test_tables(solved, tmp_path):
    write_w_element(solved["pair"], tmp_path / "pair.inc")
    write_csv(solved["pair"], tmp_path / "pair.csv")
    assert ".MODEL" in (tmp_path / "pair.inc").read_text(encoding="ascii").upper()
    rows = [r for r in csv.reader((tmp_path / "pair.csv").open(encoding="utf-8")) if r and not r[0].startswith("#")]
    assert len(rows) > len(solved["pair"]["points"])
