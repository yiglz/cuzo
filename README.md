# cuzo

cuzo is a 2D quasi-static field solver for PCB transmission-line cross-sections. The name joins Cu, copper, and Zo, the line impedance.

## What cuzo computes

- The characteristic impedance, effective permittivity and delay of a single line; the odd-, even-, differential- and common-mode impedances of a pair, with its odd- and even-mode permittivities and delays.
- The R, L, G and C matrices per unit length at every requested frequency, with the attenuation and phase constant of each mode.
- A loss budget at every frequency: dielectric, smooth conductor and roughness, in Np/m and dB/m.
- Conductor roughness per copper face with the gradient model.
- A constant or a wideband Debye dielectric model for each material.
- Synthesis for a target impedance in one variable: the trace width, the pair gap, the coplanar gap, a dielectric height, the copper thickness or εr.
- A tolerance band of the impedance from the input tolerances, with the sensitivities and the extreme corners.
- Files for circuit simulators: Touchstone, W-element and CSV, on a dense frequency grid.
- Sweeps over one or two inputs, and the potential and electric field of each mode.

The structure families are `surface_ms`, `coated_ms`, `embedded_ms`, `sym_sl`, `offset_sl`, `cpw` and `gcpw`: surface, coated and embedded microstrip, symmetric and offset stripline, and coplanar waveguide with and without a ground plane, as single lines, pairs, pairs of two widths and three or four traces side by side, with rectangular or trapezoidal traces; and `broadside_sl`, a pair with one trace on each of two signal layers between two planes. Every result carries its own error estimates, converged flags and warnings.

## What cuzo brings

cuzo is the first field solver that corrects the roughness loss counted twice where two rough faces meet at a trace corner. It is the first that lets the user state where the drawn copper face lies in the roughness profile: at the mean surface, at the peaks, or at a given offset. It is the first whose tolerance band carries the solver's own error estimate (the band widened by it), and whose synthesis returns the achieved impedance with that estimate, accepts a target that lies inside it at a range end, and names the reachable range and any excluded band when a target cannot be met. It is the first whose every loss result carries its models, its sources, its validity limits and its validation statement.

cuzo is the first open-source solver that reports error estimates for the resistance and the inductance of the lossy solve, with a converged flag at every frequency point, and the first open-source solver with a three-part loss budget: dielectric, smooth conductor, roughness.

cuzo introduces roughness reactance by moving each rough face, frequency by frequency, and roughness per face on bare copper, the side walls included, with the gradient model.

## The corner correction

Where two rough faces of a trace meet, per-face roughness models count the loss of the corner zone twice. cuzo corrects this at every such corner, for rectangular and trapezoidal traces, at corner angles from 45° to 90°. Its two constants are calibrated against 204 reference solutions that resolve the roughness profile as a graded conductivity, and the resistance agrees with them within 0.71 % rms.

## What every loss result carries

Every loss result states its own models, sources, limits and validation statement under `loss_model`: the conductor method in `conductor` with `conductor_sources` and `conductor_limits`; each dielectric material in `dielectric.<layer>` with its `sources` and `limits`; the roughness model in `roughness` with its `sources` and `limits`; the definition of the loss budget in `loss_budget`; and the `validation_statement`.

## Example

```python
from cuzo import analyze, synthesize

rough = {"model": "gradient", "rq": 1.0, "level": "mean_surface"}
stackup = {
    "schema": "stackup-v0",
    "layers": [
        {"id": "S", "kind": "copper", "role": "signal", "thickness": 35.0,
         "conductivity": 5.8e7, "roughness": rough},
        {"id": "D1", "kind": "dielectric", "subtype": "core", "thickness": 100.0,
         "material": {"er": 4.3, "df": 0.002, "model": {"type": "constant"}}},
        {"id": "P2", "kind": "copper", "role": "plane", "thickness": 35.0,
         "conductivity": 5.8e7, "roughness": rough},
    ],
}
line = {"schema": "structure-v0", "signal_layer": "S", "w": 100.0,
        "solve": {"mode": "analyze", "frequencies_hz": [1e9, 1e10]}}

result = analyze(stackup, line)
for p in result["points"]:
    m = p["modes"]["single"]
    b = m["loss_budget"]
    print(f"{p['f_hz'] / 1e9:g} GHz: eps_eff {m['eps_eff']:.3f}, "
          f"loss {b['total_db_per_m']:.3g} dB/m = dielectric {b['dielectric_db_per_m']:.3g} "
          f"+ conductor {b['conductor_db_per_m']:.3g} + roughness {b['roughness_db_per_m']:.3g}, "
          f"R estimate {m['est']['r']:.1e}, converged {p['converged']}")

target = {"schema": "structure-v0", "signal_layer": "S", "w": 100.0,
          "solve": {"mode": "synthesize", "target": {"z0": 50.0}, "vary": "w", "range": [50.0, 400.0]}}
s = synthesize(stackup, target)
print(f"w = {s['synthesis']['value']:.1f} um for Z0 = {s['synthesis']['achieved']:.2f} ohm, "
      f"estimate {s['quality']['est_error_by_output']['z0']:.1e}")
```

Output:

```
1 GHz: eps_eff 2.891, loss 4.76 dB/m = dielectric 0.257 + conductor 3.48 + roughness 1.02, R estimate 2.9e-03, converged True
10 GHz: eps_eff 2.808, loss 28.3 dB/m = dielectric 2.55 + conductor 11.1 + roughness 14.7, R estimate 2.2e-03, converged True
w = 169.8 um for Z0 = 50.00 ohm, estimate 8.5e-04
```

Lengths are in µm, frequencies in Hz, and the estimates are relative.

## Files, sweeps and fields

These blocks go on from the example above, with a pair on smooth copper.

### Files for circuit simulators

`solve_frequencies` lists the frequencies to solve, `analyze` solves them, and `cuzo.export` writes the line at any frequency up to the highest one: S-parameters of a length of line as Touchstone, or R, L, G and C per metre as a W-element table or CSV. Each file states its largest error estimates and what the interpolation adds. The setting `one_mesh` solves every frequency on one conductor mesh, so R and L run through 100 MHz without a step.

```python
from cuzo.export import write_csv, write_touchstone, write_w_element
from cuzo.grid import solve_frequencies

smooth = {**stackup, "layers": [{k: v for k, v in layer.items() if k != "roughness"} for layer in stackup["layers"]]}
pair = {"schema": "structure-v0", "signal_layer": "S", "w": 100.0, "coupled": True, "s": 120.0}
solved = analyze(smooth, {**pair, "solve": {"mode": "analyze", "frequencies_hz": solve_frequencies(20e9)}},
                 {"one_mesh": True})

grid = [k * 1e7 for k in range(2001)]  # 0 to 20 GHz in steps of 10 MHz
write_touchstone(solved, length=50_000.0, path="pair.s4p", frequencies_hz=grid)  # 50 mm of line
write_touchstone(solved, length=50_000.0, path="pair_mixed.s4p", mixed_mode=True, frequencies_hz=grid)
write_w_element(solved, "pair.inc", frequencies_hz=grid)
write_csv(solved, "pair.csv", frequencies_hz=grid)
```

A mixed-mode file lists its ports as D1,2 D3,4 C1,2 C3,4; scikit-rf reads it and orders them D1,2 C1,2 D3,4 C3,4. `cuzo.export.s_parameters` returns the same S-parameters as numbers, with an estimate of every entry.

### Synthesis in any variable

`vary` is `w`, `s`, `g`, `h`, `h_top`, `t` or `er`.

```python
s = synthesize(smooth, {**pair, "solve": {"mode": "synthesize", "target": {"zdiff": 90.0}, "vary": "h"}})
print(f"h = {s['synthesis']['value']:.1f} um for Zdiff = {s['synthesis']['achieved']:.1f} ohm")
```

```
h = 63.7 um for Zdiff = 90.0 ohm
```

### Sweeps

`sweep` analyses the line at every value of one input or every pair of values of two. Each entry holds the complete `analyze` result.

```python
from cuzo import sweep

for entry in sweep(smooth, pair, {"h": [80.0, 120.0], "w": [100.0, 150.0]})["entries"]:
    print(entry["values"], f"Zdiff = {entry['result']['outputs']['z_diff']:.1f} ohm")
```

```
{'h': 80.0, 'w': 100.0} Zdiff = 98.5 ohm
{'h': 80.0, 'w': 150.0} Zdiff = 81.7 ohm
{'h': 120.0, 'w': 100.0} Zdiff = 111.3 ohm
{'h': 120.0, 'w': 150.0} Zdiff = 95.3 ohm
```

### The field of each mode

`field_map` returns the potential and the electric field of each mode on the mesh of its solve, for x ≥ 0, with the `analyze` result beside them.

```python
from cuzo import field_map

odd = field_map(smooth, pair)["modes"]["odd"]
x, y = odd["nodes"].T
print(f"{odd['potential'].max():.0f} V on the trace, {odd['potential'].min():.0f} V on the plane")
# with matplotlib: plt.tripcolor(x, y, odd["triangles"][:, :3], odd["potential"], shading="gouraud")
```

```
1 V on the trace, 0 V on the plane
```

### Pairs of two widths, broadside pairs and three or four traces

`w2` gives a pair's second trace its own width, `widths` and `gaps` place three or four traces side by side, and `broadside_layer` puts a pair's second trace on another signal layer. These lines return the C, L and characteristic-impedance matrices, each mode's εeff, delay and voltages, and the skew between the modes, each with its estimate; a pair also returns Zdiff and Zcomm. With conductor loss they return the R, L, G and C matrices at every frequency, and `cuzo.export` writes their S-parameters of 2N ports and tables of every matrix entry.

```python
asym = analyze(smooth, {**pair, "w2": 150.0})["outputs"]
print(f"Zdiff = {asym['z_diff']:.1f} ohm, Zcomm = {asym['z_comm']:.1f} ohm, skew {asym['skew_ps_per_mm']:.2f} ps/mm")

three = {"schema": "structure-v0", "signal_layer": "S", "coupled": True,
         "widths": [100.0, 80.0, 100.0], "gaps": [120.0, 120.0]}
modes = analyze(smooth, three)["outputs"]["modes"]
print("eps_eff of the modes:", ", ".join(f"{m['eps_eff']:.3f}" for m in modes))

copper = {"kind": "copper", "thickness": 18.0, "conductivity": 5.8e7}
core = {"kind": "dielectric", "subtype": "core", "material": stackup["layers"][1]["material"]}
broad = {"schema": "stackup-v0", "layers": [
    {"id": "P1", "role": "plane", **copper}, {"id": "D1", "thickness": 150.0, **core},
    {"id": "S1", "role": "signal", **copper}, {"id": "D2", "thickness": 120.0, **core},
    {"id": "S2", "role": "signal", **copper}, {"id": "D3", "thickness": 150.0, **core},
    {"id": "P2", "role": "plane", **copper}]}
side = analyze(broad, {"schema": "structure-v0", "signal_layer": "S1", "broadside_layer": "S2", "coupled": True,
                       "w": 100.0})["outputs"]
print(f"broadside: Zdiff = {side['z_diff']:.1f} ohm, Zcomm = {side['z_comm']:.1f} ohm")
```

```
Zdiff = 97.9 ohm, Zcomm = 33.5 ohm, skew 0.67 ps/mm
eps_eff of the modes: 2.357, 2.678, 3.275
broadside: Zdiff = 77.5 ohm, Zcomm = 40.2 ohm
```

## Install

From a clone of this repository, with Python 3.12:

```bash
pip install .
```

## Reproducibility

Bit-for-bit reproducible on each platform: a bit-identity chain verifies every release before it is tagged.

## The laminate library

A dielectric layer can name a laminate construction instead of giving er and df. You supply the record, a JSON file
with the Dk and Df your laminate maker prints, and cuzo uses the values printed at 10 GHz. The result carries the
document, the place and the printed strings with them.

This record is invented and shows the format:

```json
{"version": "laminates-v1",
 "documents": {"ex": {"maker": "Example Laminates", "title": "EX-1 tables", "revision": "A",
                      "date_printed": "January 2026"}},
 "products": {"EX-1": {"constructions": {"core 0.1 mm": {
   "kind": "core", "document": "ex", "printed": {"thickness": "0.1 mm"},
   "values": [
     {"parameter": "Dk", "value_printed": "4.20", "value": 4.20, "unit": "1", "f_hz": 1e10,
      "frequency_printed": "10 GHz", "method": "stripline resonator", "place": "page 1"},
     {"parameter": "Df", "value_printed": "0.0123", "value": 0.0123, "unit": "1", "f_hz": 1e10,
      "frequency_printed": "10 GHz", "method": "stripline resonator", "place": "page 1"}]}}}}}
```

Load it with `record = cuzo.laminates.load("my_laminates.json")`, give the layer
`"material": {"library": {"product": "EX-1", "construction": "core 0.1 mm"}}`, and pass `laminates=record` to
`analyze()`. `help(cuzo.laminates)` describes every field.

## Licence

cuzo is free software under the GNU General Public License, version 3 or later (GPL-3.0-or-later): see [LICENSE](LICENSE) and the [licence page](https://www.gnu.org/licenses/gpl-3.0.html).

Copyright (C) 2026 Yiğit Gölebatmaz

## Release notes

### 1.4.2

- Fixed: lossy results of a broadside pair without offset used half of the conductance and, in most cases, half of the capacitance: impedance up to twice the right value, attenuation and delay too low. R, L, the lossless results and pairs with an offset were right. Affects 1.4.0 and 1.4.1; please update.
- New: every lossy call checks its capacitance against its own lossless analysis and ends with an error if the two differ.
- Every other call returns the same numbers as 1.4.1.

### 1.4.1

- Fixed: a lossy call of a broadside pair never returned when an edge of one trace lay exactly above an edge of the other, as for two equal traces without offset.
- Fixed: a lossy call with a trace of zero thickness never returned. It is now refused with a message.
- Changed: copper too thin for the node limit is refused within seconds.
- Every call that returned a result in 1.4.0 returns the same numbers.

### 1.4.0

- New: broadside-coupled pairs in stripline (`broadside_layer`), pairs of two widths (`w2`) and three or four traces side by side (`widths`, `gaps`), lossless and lossy, with their matrices, modes, skew and estimates. Their default time budget is set per family, from 2 s to 64 s.
- New: `cuzo.export` writes their S-parameters of 2N ports, a pair's mixed mode with its conversion terms, and W-element and CSV tables of every matrix entry.
- New: the setting `one_mesh` solves a lossy call on one conductor mesh, so R and L have no step at 100 MHz; its error estimates have their own calibration.

### 1.3.0

- New: `cuzo.export` writes Touchstone, W-element and CSV files, and `cuzo.grid` gives R, L, G and C on a dense frequency grid.
- New: `synthesize()` varies `g`, `h`, `h_top`, `t` and `er` as well as `w` and `s`.
- New: `sweep()` and `field_map()`.
- Fixed: up to 1.2.4, `synthesize()` could raise an error for a target whose root lay at its search bracket's end. It never returned a wrong value.
