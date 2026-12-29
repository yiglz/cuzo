"""Shared inputs of the tests: lines of round numbers, lengths in µm."""

from pathlib import Path

# A generous time limit, so that no verdict depends on the speed or the load of the machine.
PATIENT = {"budget": {"time_s": 600, "band_time_s": 600}}
COPPER = {"conductivity": 5.8e7}
FR4 = {"er": 4.3, "er_freq": 1e9, "df": 0.02, "df_freq": 1e9}
TOP = {"id": "top", "kind": "copper", "role": "signal", "thickness": 35, **COPPER}
CORE = {"id": "core", "kind": "dielectric", "subtype": "core", "thickness": 200, "material": FR4}
GND = {"id": "gnd", "kind": "copper", "role": "plane", "thickness": 35, **COPPER}
MICROSTRIP = {"layers": [TOP, CORE, GND]}
STRIPLINE = {"layers": [{**GND, "id": "roof"}, {**CORE, "id": "prepreg", "subtype": "prepreg"}, TOP, CORE, GND]}
LINE = {"signal_layer": "top", "w": 370}
PAIR = {**LINE, "w": 220, "coupled": True, "s": 150}
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())  # the repository's top folder
