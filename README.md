# cuzo

cuzo is an open-source 2D field solver for PCB traces, in Python. It computes their impedance, loss and coupling from the cross-section, and tells you how far each number can be trusted.

[![PyPI](https://img.shields.io/pypi/v/cuzo)](https://pypi.org/project/cuzo/) [![Python](https://img.shields.io/pypi/pyversions/cuzo)](https://pypi.org/project/cuzo/) [![Licence](https://img.shields.io/pypi/l/cuzo)](https://github.com/yiglz/cuzo/blob/main/LICENSE)

![Cross-section of a differential pair over a ground plane, with the electric field strongest in the gap and at the trace corners](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/pair_field.png)

*A differential pair solved by cuzo. Colour is the strength of the electric field; white lines join points of equal voltage, 0.1 V apart.*

## What cuzo brings

- **Every result says how far to trust it:** an error estimate, a flag for convergence and, for losses, the models, sources and limits behind it.
- **The first tolerance band that includes the solver's own error**, not only your fabrication tolerances.
- **The first field solver that corrects the roughness loss counted twice** where two rough faces meet at a trace corner.
- **The first that lets you say where the drawn copper face lies in the roughness**: at the mean surface, at the peaks, or at an offset.
- **The first synthesis that returns its result's own error estimate** and, for a target out of reach, the impedances it can reach.
- **The first open-source solver with error estimates for the resistance and inductance** of a lossy line.

## Install

```bash
pip install cuzo
```

cuzo runs on Python 3.12 to 3.15, on Windows and Linux.

## Your first impedance

A 370 µm trace on 200 µm of FR-4, over a ground plane. Lengths are in µm, layers are listed from top to bottom.

```python
import cuzo

top = {"id": "top", "kind": "copper", "role": "signal", "thickness": 35}
core = {"id": "core", "kind": "dielectric", "subtype": "core", "thickness": 200, "material": {"er": 4.3}}
gnd = {"id": "gnd", "kind": "copper", "role": "plane", "thickness": 35}
stackup = {"layers": [top, core, gnd]}
line = {"signal_layer": "top", "w": 370}

result = cuzo.analyze(stackup, line)
print(f"Z0 = {result['outputs']['z0']:.2f} ohm")
print(f"error estimate {result['quality']['est_error_by_output']['z0']:.2%}, converged: {result['quality']['converged']}")
```

```
Z0 = 49.17 ohm
error estimate 0.09%, converged: True
```

The estimate is a relative ± band for the error of the calculation itself. If `converged` is False, the call ran out of time: [give it more](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#when-a-call-has-not-converged).

## Everything cuzo does

![Six cross-sections with their electric field: a microstrip under solder mask, a stripline, a coplanar line, a differential pair, three traces and a broadside pair](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/structures.png)

*Six cross-sections solved by cuzo. Colour is the strength of the electric field; white lines join points of equal voltage, 0.1 V apart.*

| Capability | In one line |
|---|---|
| [Structures](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#describe-your-board) | microstrip (bare, coated, embedded), stripline, coplanar; any number of dielectric layers; rectangular or etched traces |
| [Pairs](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#differential-pairs) | Zdiff, Zodd, Zeven, Zcomm, with the delay of each mode |
| [Two widths, three and four traces, broadside pairs](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#unequal-pairs-three-and-four-traces-broadside-pairs) | the full matrices, the modes and their skew |
| [Synthesis](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#find-a-dimension-for-a-target-impedance) | the width, gap, height, thickness or εr that meets a target |
| [Tolerance band](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#tolerance-band) | the impedance range of your fabrication tolerances, and what drives it |
| [Losses](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#losses) | attenuation, R, L, G and C at each frequency, split into dielectric, copper and roughness |
| [Rough copper](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#rough-copper) | roughness for each copper face |
| [Files](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#files-for-circuit-simulators) | Touchstone, W-element and CSV, checked before they are written |
| [Sweeps](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#sweeps) | one or two inputs over a list of values |
| [Field](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#the-field) | the potential and electric field of each mode |
| [Laminate library](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#laminate-library) | your laminate maker's printed Dk and Df, by name |
| [Input check](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#check-your-inputs) | warnings for mixed-up units and missing values, without a calculation |
| [Copper by temperature](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#copper-conductivity-by-temperature) | the conductivity of copper from 0 to 200 °C |
| [Saved results](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#save-a-result-and-verify-it) | a result kept with its inputs, solved again and compared |
| [Result fields](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#every-field-of-a-result) | a description of every field, with its unit |

## Step by step

Each block goes on from the ones above it.

### A solder mask

The mask is one more layer on top, with its thickness on the substrate, on the trace and on its sides.

```python
mask = {"id": "mask", "kind": "mask", "on_substrate": 25, "on_trace": 15, "on_side": 10, "material": {"er": 3.5}}
coated = {**stackup, "layers": [mask, top, core, gnd]}

print(f"Z0 = {cuzo.analyze(coated, line)['outputs']['z0']:.2f} ohm")
```

```
Z0 = 47.78 ohm
```

### A stripline

Put a dielectric and a second plane above the trace.

```python
roof, prepreg = {**gnd, "id": "roof"}, {**core, "id": "prepreg", "subtype": "prepreg"}
buried = {**stackup, "layers": [roof, prepreg, top, core, gnd]}

print(f"Z0 = {cuzo.analyze(buried, {**line, 'w': 150})['outputs']['z0']:.2f} ohm")
```

```
Z0 = 49.00 ohm
```

### A differential pair

`coupled` makes it a pair and `s` is the gap between the traces.

```python
pair = {**line, "w": 220, "coupled": True, "s": 150}

z = cuzo.analyze(coated, pair)["outputs"]
print(f"Zdiff = {z['z_diff']:.1f} ohm, Zcomm = {z['z_comm']:.1f} ohm")
```

```
Zdiff = 93.3 ohm, Zcomm = 37.2 ohm
```

### The width for a target impedance

`vary` names the dimension to find.

```python
found = cuzo.synthesize(coated, pair, target={"zdiff": 100}, vary="w")["synthesis"]

print(f"w = {found['value']:.1f} um gives Zdiff = {found['achieved']:.2f} ohm")
```

```
w = 180.9 um gives Zdiff = 100.00 ohm
```

### The tolerance band

Give each dimension its ± tolerance.

```python
band = cuzo.analyze(stackup, {**line, "tolerances": {"w": 20, "h": 15, "er": 0.2}})["tolerance"]

print(f"Z0 = {band['nominal']:.1f} ohm, from {band['band']['min']:.1f} to {band['band']['max']:.1f} ohm")
for name, (low, high) in band["contributions"].items():
    print(f"  {name}: {low:+.1f} to {high:+.1f} ohm")
```

```
Z0 = 49.2 ohm, from 44.6 to 54.0 ohm
  w: -1.5 to +1.5 ohm
  h: -2.2 to +2.2 ohm
  er: -1.0 to +1.0 ohm
```

![Left: impedance against trace width for three heights, with the width that gives 50 ohm marked on each curve. Right: bars of the impedance range from the height, width and permittivity tolerances and from all together](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/design.png)

*Left: the widths `synthesize` finds for 50 Ω, on the curves of a sweep. Right: the tolerance band above and the share of each tolerance.*

### Losses with rough copper

Losses need the copper's conductivity (S/m), the dielectric's loss tangent `df`, and the frequencies (Hz). `rq` is the roughness in µm rms.

```python
copper = {"conductivity": 5.8e7, "roughness": {"model": "gradient", "rq": 0.5, "level": "mean_surface"}}
fr4 = {"er": 4.3, "er_freq": 1e9, "df": 0.02, "df_freq": 1e9}
lossy = {**stackup, "layers": [{**top, **copper}, {**core, "material": fr4}, {**gnd, **copper}]}

for point in cuzo.analyze(lossy, line, frequencies_hz=[1e9, 10e9])["points"]:
    loss = point["modes"]["single"]["loss_budget"]
    print(f"{point['f_hz'] / 1e9:g} GHz: {loss['total_db_per_m']:.2f} dB/m, of it dielectric "
          f"{loss['dielectric_db_per_m']:.2f}, copper {loss['conductor_db_per_m']:.2f}, "
          f"roughness {loss['roughness_db_per_m']:.2f}")
```

```
1 GHz: 4.86 dB/m, of it dielectric 2.83, copper 1.81, roughness 0.22
10 GHz: 37.82 dB/m, of it dielectric 28.43, copper 5.70, roughness 3.69
```

### A Touchstone file

`solve_frequencies` picks the frequencies to solve, here 51, so this call takes about half a minute. The file can hold any others up to the highest.

```python
from cuzo.export import write_touchstone
from cuzo.grid import solve_frequencies

solved = cuzo.analyze(lossy, line, frequencies_hz=solve_frequencies(20e9, rough=True))
grid = [k * 10e6 for k in range(2001)]  # 0 to 20 GHz

print(write_touchstone(solved, length=50_000, path="line.s2p", frequencies_hz=grid))  # 50 mm of line
```

```
line.s2p
```

![Left: loss against frequency up to 20 GHz, stacked from dielectric, copper and roughness loss. Right: S21 and S11 of 50 mm of the line in dB](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/losses.png)

*The lossy line up to 20 GHz: what its loss is made of, and the S-parameters of 50 mm of it.*

### A sweep

```python
for entry in cuzo.sweep(stackup, line, {"w": [300, 370, 440]})["entries"]:
    print(entry["values"], f"Z0 = {entry['result']['outputs']['z0']:.1f} ohm")
```

```
{'w': 300} Z0 = 55.1 ohm
{'w': 370} Z0 = 49.2 ohm
{'w': 440} Z0 = 44.5 ohm
```

![Left: curves of equal differential impedance over trace width and gap, the 100 ohm curve thick. Right: near-end crosstalk against the gap for a microstrip and a stripline, on a logarithmic scale](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/pairs.png)

*Left: one sweep over the width and gap of a pair; every point of the thick line gives 100 Ω, the shaded band is ±10 %. Right: near-end crosstalk between two long traces, from their odd and even impedances; it falls much faster between two planes.*

### The field

Each mode has its potential and field on the mesh of its solve, as numpy arrays.

```python
odd = cuzo.field_map(stackup, pair)["modes"]["odd"]

print(len(odd["nodes"]), "nodes, potential", odd["potential"].min(), "to", odd["potential"].max(), "V")
# with matplotlib: plt.tripcolor(*odd["nodes"].T, odd["triangles"][:, :3], odd["potential"], shading="gouraud")
```

```
1707 nodes, potential 0.0 to 1.0 V
```

### Two widths, three traces, a broadside pair

`w2` gives the second trace its own width; `widths` and `gaps` place three or four traces; `broadside_layer` puts the second trace on another layer.

```python
uneven = cuzo.analyze(stackup, {**pair, "w2": 300})["outputs"]
print(f"two widths: Zdiff = {uneven['z_diff']:.1f} ohm")

three = {"signal_layer": "top", "coupled": True, "widths": [220, 220, 220], "gaps": [150, 150]}
print("three traces, delays:", [f"{m['delay_ps_per_mm']:.2f}" for m in cuzo.analyze(stackup, three)["outputs"]["modes"]], "ps/mm")

low, middle = {**top, "id": "low"}, {**core, "id": "middle", "thickness": 150}
between = {**stackup, "layers": [roof, prepreg, top, middle, low, core, gnd]}
stacked = {**line, "w": 120, "coupled": True, "broadside_layer": "low"}
print(f"broadside: Zdiff = {cuzo.analyze(between, stacked)['outputs']['z_diff']:.1f} ohm")
```

```
two widths: Zdiff = 93.2 ohm
three traces, delays: ['5.24', '5.53', '6.16'] ps/mm
broadside: Zdiff = 76.5 ohm
```

### Common mistakes

Lengths are in µm, frequencies in Hz, conductivity in S/m. `check_input` finds a mixed-up unit before you calculate.

```python
for warning in cuzo.check_input(lossy, {**line, "w": 0.37}, frequencies_hz=[1, 10])["warnings"]:
    print(f"{warning['field']}: {warning['text']}")
```

```
structure.w: the trace's width is 0.37 um, outside the usual range of boards, 25 to 10000 um; it looks like a value in mm
structure.solve.frequencies_hz: the highest frequency is 10 Hz, outside the usual range of boards, 1e+06 to 1e+11 Hz; it looks like a value in GHz or MHz
```

## How it is checked

- **Exact solutions:** the impedance of a coaxial line and of 32 centred striplines within 0.06 %, at `fine` within 0.03 %.
- **Independent reference solutions:** 351 cross-sections of seven structures against a separately written finite-element solver: every impedance and effective permittivity within 0.07 %, half of them within 0.03 %.
- **Rough copper:** with every face rough, the resistance within −2.3 to +5.7 % of reference solutions that resolve the roughness itself.
- **A measured microstrip:** 45.2 Ω computed with the εr measured on the same line, 45.5 ± 0.5 Ω measured.

![Two charts of cuzo's error estimate against its error, for striplines with an exact solution and for cross-sections against an independent solver; every point lies above the line where both are equal](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/accuracy.png)

*cuzo's own error estimate against the error it made: 32 striplines with an exact solution, and 351 cross-sections against an independent solver. Every estimate is larger than the error.*

The cases, the references and the limits are in [the validation document](https://github.com/yiglz/cuzo/blob/main/docs/accuracy.md).

## More

- **[The guide](https://github.com/yiglz/cuzo/blob/main/docs/guide.md)**: every capability step by step, and every input with its unit and default.
- **[Questions and problems](https://github.com/yiglz/cuzo/issues)**: please open an issue.
- **Cite cuzo** with [CITATION.cff](https://github.com/yiglz/cuzo/blob/main/CITATION.cff); GitHub's "Cite this repository" button formats it.
- **Licence:** GNU General Public License, version 3 or later ([LICENSE](https://github.com/yiglz/cuzo/blob/main/LICENSE)). Copyright (C) 2026 Yiğit Gölebatmaz.

## New in 1.5.0

- **New calls:** `check_input`, `copper_conductivity`, `cuzo.record` (save a result, solve it again, compare) and `cuzo.schema` (every field described).
- **Shorter calls:** frequencies, targets and the dimension to find go straight into the call.
- **Synthesis, tolerance band and field** for broadside pairs and pairs of two widths; the field for three and four traces.
- **Rough copper** for broadside pairs, pairs of two widths, three and four traces.
- **Rough copper now also acts on C and G**, so the impedance and delay of a line with rough copper change.
- **Files are checked before they are written**; a result that is not a passive line is refused with its reason.
- **`mutual_refine`** has its own time limit of 60 s, so weakly coupled pairs meet their targets.

[Release notes of earlier versions](https://github.com/yiglz/cuzo/blob/v1.4.2/README.md#release-notes)
