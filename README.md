# cuzo

cuzo is a 2D quasi-static field solver for PCB transmission-line cross-sections. The name joins Cu, copper, and Zo, the line impedance.

## What cuzo computes

- The characteristic impedance, effective permittivity and delay of a single line; the odd-, even-, differential- and common-mode impedances of a pair, with its odd- and even-mode permittivities and delays.
- The R, L, G and C matrices per unit length at every requested frequency, with the attenuation and phase constant of each mode.
- A loss budget at every frequency: dielectric, smooth conductor and roughness, in Np/m and dB/m.
- Conductor roughness per copper face with the gradient model.
- A constant or a wideband Debye dielectric model for each material.
- Synthesis of a trace width or a pair gap for a target impedance.
- A tolerance band of the impedance from the input tolerances, with the sensitivities and the extreme corners.

The structure families are `surface_ms`, `coated_ms`, `embedded_ms`, `sym_sl`, `offset_sl`, `cpw` and `gcpw`: surface, coated and embedded microstrip, symmetric and offset stripline, and coplanar waveguide with and without a ground plane, as single lines and pairs, with rectangular or trapezoidal traces. Every result carries its own error estimates, converged flags and warnings.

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
