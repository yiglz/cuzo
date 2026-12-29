# The cuzo guide

Every capability of cuzo step by step, then every input with its unit and default. New here? Start with the [README](https://github.com/yiglz/cuzo/blob/main/README.md).

Lengths are in **µm**, frequencies in **Hz**, conductivity in **S/m**. Each block goes on from the ones above it.

## Contents

- [Read a result](#read-a-result)
  - [When a call has not converged](#when-a-call-has-not-converged)
- [Describe your board](#describe-your-board)
  - [Solder mask](#solder-mask)
  - [Stripline](#stripline)
  - [Several dielectric layers](#several-dielectric-layers)
  - [Embedded microstrip](#embedded-microstrip)
  - [Coplanar lines](#coplanar-lines)
  - [Etched traces](#etched-traces)
  - [Which planes count](#which-planes-count)
- [Differential pairs](#differential-pairs)
- [Unequal pairs, three and four traces, broadside pairs](#unequal-pairs-three-and-four-traces-broadside-pairs)
- [Find a dimension for a target impedance](#find-a-dimension-for-a-target-impedance)
- [Tolerance band](#tolerance-band)
- [Losses](#losses)
  - [A narrow return plane](#a-narrow-return-plane)
- [Rough copper](#rough-copper)
- [Files for circuit simulators](#files-for-circuit-simulators)
- [Sweeps](#sweeps)
- [The field](#the-field)
- [Laminate library](#laminate-library)
- [Check your inputs](#check-your-inputs)
- [Copper conductivity by temperature](#copper-conductivity-by-temperature)
- [Save a result and verify it](#save-a-result-and-verify-it)
- [Every field of a result](#every-field-of-a-result)
- [Errors](#errors)
- [Common mistakes](#common-mistakes)
- [All inputs](#all-inputs)
  - [Stackup](#stackup)
  - [Material](#material)
  - [Roughness](#roughness)
  - [Structure](#structure)
  - [Solve](#solve)
  - [Tolerances](#tolerances)
  - [Settings](#settings)

## Read a result

Describe the layers from top to bottom, name the layer of the trace, and call `analyze`. `w` is the width at the trace's bottom.

```python
import cuzo

top = {"id": "top", "kind": "copper", "role": "signal", "thickness": 35}
core = {"id": "core", "kind": "dielectric", "subtype": "core", "thickness": 200, "material": {"er": 4.3}}
gnd = {"id": "gnd", "kind": "copper", "role": "plane", "thickness": 35}
stackup = {"layers": [top, core, gnd]}
line = {"signal_layer": "top", "w": 370}

result = cuzo.analyze(stackup, line)
```

A result is a plain dictionary. The values are in `outputs`; `family` names the structure cuzo recognised.

```python
out = result["outputs"]
print(result["family"])
print(f"Z0 = {out['z0']:.2f} ohm, eps_eff = {out['eps_eff']:.3f}, delay = {out['delay_ps_per_mm']:.2f} ps/mm")
```

```
surface_ms
Z0 = 49.17 ohm, eps_eff = 3.141, delay = 5.91 ps/mm
```

`quality` says how far to trust them. Each estimate is a relative ± band for one output, for the cross-section as you gave it.

```python
quality = result["quality"]
print("converged:", quality["converged"], "warnings:", quality["warnings"])
for name in ("z0", "eps_eff"):
    print(f"{name}: within {quality['est_error_by_output'][name]:.2%}")
```

```
converged: True warnings: []
z0: within 0.09%
eps_eff: within 0.18%
```

The estimate covers the calculation, not your inputs: a wrong εr gives a precise wrong impedance. The [tolerance band](#tolerance-band) covers the inputs.

### When a call has not converged

`converged` is false when a limit ended the calculation before it met its accuracy. The values are the best so far, with their larger estimates, and a warning names the limit. Give the call more time.

```python
quick = cuzo.analyze(stackup, line, {"budget": {"time_s": 0.001}})["quality"]
print("converged:", quick["converged"], f"estimate {quick['est_error']:.1%}")

patient = cuzo.analyze(stackup, line, {"budget": {"time_s": 60}})["quality"]
print("converged:", patient["converged"], f"estimate {patient['est_error']:.2%}")
```

```
converged: False estimate 2.2%
converged: True estimate 0.18%
```

For closer estimates use the preset `fine`: it stops when the estimate of the impedance is below 0.05 %, instead of 0.1 %.

```python
fine = cuzo.analyze(stackup, line, {"preset": "fine"})
print(f"Z0 = {fine['outputs']['z0']:.2f} ohm within {fine['quality']['est_error_by_output']['z0']:.3%}")
```

```
Z0 = 49.18 ohm within 0.049%
```

## Describe your board

cuzo recognises the structure from the layers. A trace on an outer layer is a microstrip, one between two planes a stripline, one with grounds beside it a coplanar line.

### Solder mask

The mask is the outermost layer, with its thickness on the substrate, on the trace's top and on its sides.

```python
mask = {"id": "mask", "kind": "mask", "on_substrate": 25, "on_trace": 15, "on_side": 10, "material": {"er": 3.5}}
coated = {**stackup, "layers": [mask, top, core, gnd]}

print(f"Z0 = {cuzo.analyze(coated, line)['outputs']['z0']:.2f} ohm")
```

```
Z0 = 47.78 ohm
```

### Stripline

A dielectric layer's thickness is the distance between the copper faces around it. The space beside the trace is filled with the prepreg; `fill` on the copper layer changes that.

```python
roof, prepreg = {**gnd, "id": "roof"}, {**core, "id": "prepreg", "subtype": "prepreg"}
buried = {**stackup, "layers": [roof, prepreg, top, core, gnd]}
thin = {**line, "w": 150}

print(f"Z0 = {cuzo.analyze(buried, thin)['outputs']['z0']:.2f} ohm")
```

```
Z0 = 49.00 ohm
```

### Several dielectric layers

List every layer between the trace and its plane.

```python
ply = {"id": "ply", "kind": "dielectric", "subtype": "prepreg", "thickness": 75, "material": {"er": 3.9}}
layered = {**stackup, "layers": [top, ply, core, gnd]}

print(f"Z0 = {cuzo.analyze(layered, line)['outputs']['z0']:.2f} ohm")
```

```
Z0 = 59.99 ohm
```

### Embedded microstrip

A dielectric above the trace and no plane over it.

```python
cover = {**ply, "id": "cover"}
embedded = {**stackup, "layers": [cover, top, core, gnd]}

print(f"Z0 = {cuzo.analyze(embedded, line)['outputs']['z0']:.2f} ohm")
```

```
Z0 = 45.55 ohm
```

### Coplanar lines

`g` is the gap to the ground copper beside the trace, `w_gnd` that ground's width. Without `w_gnd` the grounds are wide. Without a plane below, leave the plane out of the stackup.

```python
beside = {**line, "w": 320, "g": 150}
print(f"over a plane: Z0 = {cuzo.analyze(stackup, {**beside, 'w_gnd': 1000})['outputs']['z0']:.2f} ohm")

no_plane = {**stackup, "layers": [top, {**core, "thickness": 1500}]}
print(f"no plane: Z0 = {cuzo.analyze(no_plane, beside)['outputs']['z0']:.2f} ohm")
```

```
over a plane: Z0 = 47.64 ohm
no plane: Z0 = 65.04 ohm
```

### Etched traces

A real trace is narrower at its top. Give the top width `w_top`, or the etch factor: the copper thickness over the sideways etch on one side.

```python
etched = {**line, "etch": {"type": "etch_factor", "value": 3.0}}
r = cuzo.analyze(stackup, etched)

print(f"top width {r['geometry_resolved']['w_top']:.1f} um, Z0 = {r['outputs']['z0']:.2f} ohm")
```

```
top width 346.7 um, Z0 = 49.62 ohm
```

### Which planes count

The nearest plane on each side is the reference. A plane your line does not have must not be in `layers`. `reference_below` and `reference_above` name the plane you expect; cuzo refuses the call if another one is nearer.

```python
r = cuzo.analyze(buried, {**thin, "reference_above": "roof", "reference_below": "gnd"})
print(r["family"], f"Z0 = {r['outputs']['z0']:.2f} ohm")
```

```
sym_sl Z0 = 49.00 ohm
```

Planes are wide. In a call with frequencies, `return_planes` gives one a [finite width](#a-narrow-return-plane).

## Differential pairs

`coupled` makes the line a pair of two equal traces and `s` is the gap between them.

```python
pair = {**line, "w": 220, "coupled": True, "s": 150}
z = cuzo.analyze(coated, pair)["outputs"]

print(f"Zdiff = {z['z_diff']:.1f} ohm, Zcomm = {z['z_comm']:.1f} ohm")
print(f"Zodd = {z['z_odd']:.1f} ohm, Zeven = {z['z_even']:.1f} ohm")
```

```
Zdiff = 93.3 ohm, Zcomm = 37.2 ohm
Zodd = 46.6 ohm, Zeven = 74.4 ohm
```

`c_matrix` and `l_matrix` hold the coupling (F/m and H/m). For a weakly coupled pair, `mutual_refine` calculates until the coupling itself is accurate.

```python
far = cuzo.analyze(stackup, {**pair, "s": 600}, {"mutual_refine": True})
c = far["outputs"]["c_matrix"]

print(f"C12 = {c[0][1] * 1e12:.4f} pF/m, targets met: {far['quality']['mutual_refine']['met']}")
```

```
C12 = -1.7186 pF/m, targets met: True
```

![The electric field of the pair in its odd mode, crossing the gap, and in its even mode, avoiding the gap](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/modes.png)

*The pair without its solder mask, in its two modes. Driven oppositely, the field crosses the gap and the impedance falls; driven together, it avoids the gap and the impedance rises.*

## Unequal pairs, three and four traces, broadside pairs

`w2` is the second trace's width.

```python
uneven = cuzo.analyze(stackup, {**pair, "w2": 300})["outputs"]
print(f"Zdiff = {uneven['z_diff']:.1f} ohm, skew {uneven['skew_ps_per_mm']:.2f} ps/mm")
```

```
Zdiff = 93.2 ohm, skew 0.68 ps/mm
```

`widths` and `gaps` place three or four traces, from left to right. The result has one entry per mode.

```python
three = {**line, "coupled": True, "widths": [220, 220, 220], "gaps": [150, 150]}
del three["w"]
for mode in cuzo.analyze(stackup, three)["outputs"]["modes"]:
    print(f"eps_eff {mode['eps_eff']:.3f}, delay {mode['delay_ps_per_mm']:.2f} ps/mm")
```

```
eps_eff 2.465, delay 5.24 ps/mm
eps_eff 2.749, delay 5.53 ps/mm
eps_eff 3.408, delay 6.16 ps/mm
```

`broadside_layer` puts the second trace on another layer, between the same two planes. `broadside_offset` moves it sideways.

```python
low, middle = {**top, "id": "low"}, {**core, "id": "middle", "thickness": 150}
between = {**stackup, "layers": [roof, prepreg, top, middle, low, core, gnd]}
stacked = {**line, "w": 120, "coupled": True, "broadside_layer": "low"}

for offset in (0, 100):
    r = cuzo.analyze(between, {**stacked, "broadside_offset": offset})
    print(f"offset {offset} um: Zdiff = {r['outputs']['z_diff']:.1f} ohm")
```

```
offset 0 um: Zdiff = 76.5 ohm
offset 100 um: Zdiff = 81.1 ohm
```

## Find a dimension for a target impedance

`synthesize` changes one dimension of a single trace or a pair until the target is met. The value you give for that dimension is not used.

```python
r = cuzo.synthesize(stackup, line, target={"z0": 50}, vary="w")
found = r["synthesis"]

print(f"w = {found['value']:.1f} um, Z0 = {found['achieved']:.2f} ohm")
print(f"error estimate {r['quality']['est_error_by_output']['z0']:.2%}, converged: {found['converged']}")
```

```
w = 359.1 um, Z0 = 50.00 ohm
error estimate 0.08%, converged: True
```

| `target` | For |
|---|---|
| `z0` | a single trace |
| `zdiff`, `zodd` | a pair of equal traces |
| `zdiff`, `zcm`, `z11`, `z22` | a pair of two widths, a broadside pair |

`vary` is `w`, `s`, `g`, `h`, `h_top`, `t` or `er`, `w2` for a pair of two widths and `h_mid` for a broadside pair. `range` limits the search.

```python
found = cuzo.synthesize(coated, pair, target={"zdiff": 100}, vary="s", range=[100, 500])["synthesis"]

print(f"s = {found['value']:.0f} um, Zdiff = {found['achieved']:.2f} ohm")
```

```
s = 200 um, Zdiff = 99.99 ohm
```

A target out of reach raises an error that names what can be reached.

```python
try:
    cuzo.synthesize(stackup, line, target={"z0": 150}, vary="w", range=[100, 800])
except cuzo.errors.TargetUnreachableError as error:
    print("from {:.1f} to {:.1f} ohm".format(*error.reachable))
```

```
from 30.1 to 86.9 ohm
```

## Tolerance band

Give each dimension its ± tolerance, or `[minus, plus]`. The band is the lowest and highest impedance they allow, for a single trace or a pair, in a call without frequencies.

```python
r = cuzo.analyze(stackup, {**line, "tolerances": {"w": 20, "h": [10, 20], "er": 0.2}})
band = r["tolerance"]

print(f"Z0 = {band['nominal']:.1f} ohm, from {band['band']['min']:.2f} to {band['band']['max']:.2f} ohm")
print("with the solver's own error: {:.2f} to {:.2f} ohm".format(*band["band_with_est"]))
```

```
Z0 = 49.2 ohm, from 45.34 to 54.70 ohm
with the solver's own error: 45.30 to 54.75 ohm
```

`contributions` shows what drives it.

```python
for name, (low_end, high_end) in band["contributions"].items():
    print(f"{name}: {low_end:+.2f} to {high_end:+.2f} ohm")
```

```
w: -1.49 to +1.49 ohm
h: -1.47 to +2.93 ohm
er: -1.00 to +1.00 ohm
```

The keys are in the [table of tolerances](#tolerances). A request takes up to seven.

## Losses

Losses need three more inputs: the copper's conductivity, the dielectric's loss tangent, and the frequencies. The result then has one entry per frequency in `points`.

```python
fr4 = {"er": 4.3, "er_freq": 1e9, "df": 0.02, "df_freq": 1e9}
lossy = {**stackup, "layers": [{**top, "conductivity": 5.8e7}, {**core, "material": fr4}, {**gnd, "conductivity": 5.8e7}]}
r = cuzo.analyze(lossy, line, frequencies_hz=[100e6, 1e9, 10e9])

for point in r["points"]:
    mode = point["modes"]["single"]
    print(f"{point['f_hz'] / 1e9:g} GHz: {mode['loss_budget']['total_db_per_m']:.2f} dB/m, eps_eff {mode['eps_eff']:.3f}")
```

```
0.1 GHz: 0.86 dB/m, eps_eff 3.330
1 GHz: 4.65 dB/m, eps_eff 3.171
10 GHz: 34.13 dB/m, eps_eff 3.066
```

Each mode holds `r`, `l`, `g` and `c` per metre with their estimates in `est`, and the loss split into its parts.

```python
mode = r["points"][1]["modes"]["single"]
print(f"R = {mode['r']:.2f} ohm/m within {mode['est']['r']:.1%}, L = {mode['l'] * 1e9:.1f} nH/m")
for part in ("dielectric", "conductor", "roughness"):
    print(f"{part}: {mode['loss_budget'][part + '_db_per_m']:.2f} dB/m")
```

```
R = 20.64 ohm/m within 0.3%, L = 293.4 nH/m
dielectric: 2.83 dB/m
conductor: 1.81 dB/m
roughness: 0.00 dB/m
```

- **The dielectric changes with frequency.** cuzo uses the wideband Debye model through the values you give, so state `er_freq` and `df_freq`. `"model": {"type": "constant"}` keeps both fixed.
- **Copper loss** needs the conductivity on the trace and on every plane of the line, the same on both planes of a stripline. Without any, only the dielectric loss is calculated.
- **Coplanar lines** have copper loss with a plane below and a given `w_gnd`.
- **`loss_model`** in the result names each model, its sources and its limits.

### A narrow return plane

`return_planes` gives a plane its width. The width acts on R and L; C and G are those of a wide plane, and a warning says when the width would change them.

```python
for width in (1000, 10_000):
    narrow = {**line, "return_planes": {"gnd": {"width": width}}}
    mode = cuzo.analyze(lossy, narrow, frequencies_hz=[1e9])["points"][0]["modes"]["single"]
    print(f"{width} um: R = {mode['r']:.2f} ohm/m, L = {mode['l'] * 1e9:.1f} nH/m")
```

```
1000 um: R = 22.62 ohm/m, L = 310.6 nH/m
10000 um: R = 20.70 ohm/m, L = 293.6 nH/m
```

## Rough copper

Give `roughness` on a copper layer. `rq` is the rms height in µm, and `level` says where the drawn face lies in it: `mean_surface`, `peaks` (with `rz`, the peak-to-valley height) or `{"um": …}`.

```python
rough = {"model": "gradient", "rq": 0.5, "level": "mean_surface"}
copper = {"conductivity": 5.8e7, "roughness": rough}
matte = {**stackup, "layers": [{**top, **copper}, {**core, "material": fr4}, {**gnd, **copper}]}
r = cuzo.analyze(matte, line, frequencies_hz=[10e9])

budget = r["points"][0]["modes"]["single"]["loss_budget"]
print(f"{budget['total_db_per_m']:.1f} dB/m, of it roughness {budget['roughness_db_per_m']:.1f} dB/m")
```

```
37.8 dB/m, of it roughness 3.7 dB/m
```

`top`, `bottom` and `sides` set each face of a layer; `None` leaves one smooth. Here only the face toward the laminate is rough.

```python
treated = {"model": "gradient", "bottom": {"rq": 0.5, "level": "mean_surface"}}
layers = [{**top, "conductivity": 5.8e7, "roughness": treated}, *lossy["layers"][1:]]
r = cuzo.analyze({"layers": layers}, line, frequencies_hz=[10e9])

print(f"roughness {r['points'][0]['modes']['single']['loss_budget']['roughness_db_per_m']:.1f} dB/m")
```

```
roughness 1.5 dB/m
```

cuzo replaces each rough face by a smooth one with the rough face's resistance, and moves it outward, toward the peaks, as the frequency rises.

![Left: resistance against frequency from 1 MHz to 20 GHz for smooth copper and three roughness values, on logarithmic scales. Right: loss in dB per metre up to 20 GHz for the same four cases](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/copper.png)

*Resistance and loss of the same line with smooth copper and with three roughness values.*

Use the measured rms height of the face. An Rz alone does not give it.

## Files for circuit simulators

Solve the frequencies `solve_frequencies` lists, once. The files can then hold any frequencies up to the highest; cuzo interpolates and states what that adds to the error.

```python
from cuzo.export import write_csv, write_touchstone, write_w_element
from cuzo.grid import solve_frequencies

solved = cuzo.analyze(lossy, pair, {"one_mesh": True}, frequencies_hz=solve_frequencies(20e9))
grid = [k * 10e6 for k in range(2001)]

write_touchstone(solved, length=50_000, path="pair.s4p", frequencies_hz=grid)
write_touchstone(solved, length=50_000, path="pair_mixed.s4p", mixed_mode=True, frequencies_hz=grid)
```

`length` is in µm like every length. W-element and CSV tables are per metre and need none.

```python
write_w_element(solved, "pair.inc", frequencies_hz=grid)
write_csv(solved, "pair.csv", frequencies_hz=grid)
```

- Every file is checked before it is written: a line that is not passive and reciprocal is refused with the reason.
- `one_mesh` keeps R and L free of a step at 100 MHz on smooth copper.
- Rough copper: use `solve_frequencies(20e9, rough=True)` without `one_mesh`, and Touchstone or CSV. A W-element table needs L at infinite frequency, which a rough line does not have.
- `cuzo.export.s_parameters(solved, length=…)` returns the S-parameters as numbers.

## Sweeps

`sweep` analyses the line for every value of one input, or every combination of two. Each entry holds a complete result.

```python
for entry in cuzo.sweep(stackup, line, {"h": [150, 200], "w": [300, 400]})["entries"]:
    print(entry["values"], f"Z0 = {entry['result']['outputs']['z0']:.1f} ohm")
```

```
{'h': 150, 'w': 300} Z0 = 46.6 ohm
{'h': 150, 'w': 400} Z0 = 39.2 ohm
{'h': 200, 'w': 300} Z0 = 55.1 ohm
{'h': 200, 'w': 400} Z0 = 47.0 ohm
```

The names are `w`, `s`, `g`, `h`, `h_top`, `t` and `er`. An entry that fails has `status` `"failed"` and its error; the others go on. `time_s` limits the whole sweep.

## The field

`field_map` returns the potential (V) and the electric field (V/m) of each mode, for 1 V on the trace, as numpy arrays.

```python
mode = cuzo.field_map(stackup, pair)["modes"]["odd"]
x, y = mode["nodes"].T
print("potential", mode["potential"].min(), "to", mode["potential"].max(), "V")
# with matplotlib: plt.tripcolor(x, y, mode["triangles"][:, :3], mode["potential"], shading="gouraud")
```

```
potential 0.0 to 1.0 V
```

- A single line has the mode `single`, a pair `odd` and `even`, for x ≥ 0: the other half mirrors it.
- Unequal pairs, three or four traces and broadside pairs have one map per trace, `line_1`, `line_2` and so on. Any set of trace voltages is their weighted sum.

## Laminate library

Keep your laminate maker's printed values in a JSON file and name a construction in the stackup. The result then carries the document and the printed text. This record is invented and shows the format.

```json
{"version": "laminates-v1",
 "documents": {"ex": {"maker": "Example Laminates", "title": "EX-1 tables", "revision": "A",
                      "date_printed": "January 2026"}},
 "products": {"EX-1": {"constructions": {"core 0.2 mm": {
   "kind": "core", "document": "ex", "printed": {"thickness": "0.2 mm"},
   "values": [
     {"parameter": "Dk", "value_printed": "4.20", "value": 4.20, "unit": "1", "f_hz": 1e10,
      "frequency_printed": "10 GHz", "method": "stripline resonator", "place": "page 1"},
     {"parameter": "Df", "value_printed": "0.0123", "value": 0.0123, "unit": "1", "f_hz": 1e10,
      "frequency_printed": "10 GHz", "method": "stripline resonator", "place": "page 1"}]}}}}}
```

Save it as `my_laminates.json`, load it, and pass it to a call with frequencies.

```python
record = cuzo.laminates.load("my_laminates.json")
print(cuzo.laminates.constructions(record, "EX-1"))

ex1 = {"library": {"product": "EX-1", "construction": "core 0.2 mm"}}
named = {**stackup, "layers": [lossy["layers"][0], {**core, "material": ex1}, lossy["layers"][2]]}
r = cuzo.analyze(named, line, laminates=record, frequencies_hz=[10e9])
print(f"{r['points'][0]['modes']['single']['loss_budget']['total_db_per_m']:.1f} dB/m")
```

```
['core 0.2 mm']
22.8 dB/m
```

cuzo uses the values printed at 10 GHz. `help(cuzo.laminates)` describes every field of the file.

## Check your inputs

`check_input` takes the arguments of `analyze` and returns warnings, without a calculation.

```python
for warning in cuzo.check_input(lossy, {**line, "w": 0.37}, frequencies_hz=[1, 10])["warnings"]:
    print(f"{warning['kind']}: {warning['field']}: {warning['text']}")
```

```
unit: structure.w: the trace's width is 0.37 um, outside the usual range of boards, 25 to 10000 um; it looks like a value in mm
unit: structure.solve.frequencies_hz: the highest frequency is 10 Hz, outside the usual range of boards, 1e+06 to 1e+11 Hz; it looks like a value in GHz or MHz
missing: stackup.layers[0].roughness: no roughness is given: the copper is taken as smooth
```

| `kind` | Meaning |
|---|---|
| `unit` | the value looks like another unit: mm, mil, GHz, MS/m |
| `range` | the value lies outside the usual range of boards |
| `missing` | a value that the analysis replaces by a default or does without |

## Copper conductivity by temperature

For copper from 0 to 200 °C. The second argument is its conductivity at 20 °C.

```python
for celsius in (20, 85):
    print(f"{celsius} C: {cuzo.copper_conductivity(celsius):.3e} S/m")
```

```
20 C: 5.800e+07 S/m
85 C: 4.616e+07 S/m
```

## Save a result and verify it

A record keeps a result with its inputs and versions. `verify` solves it again and compares.

```python
from cuzo import record as records

records.save(records.make(result, stackup, line), "z0.json")
print(records.verify(records.load("z0.json"))["answer"])
```

```
identical
```

| `answer` | Meaning |
|---|---|
| `identical` | every number is the same |
| `within_estimates` | the numbers differ by no more than their error estimates, as on another machine |
| `different` | something else changed; `reasons` names it |
| `not_verifiable` | the recorded result had not converged |

A record that was changed after it was saved is refused.

## Every field of a result

`cuzo.schema.fields` describes every field; `cuzo.schema.check` tests that a result is complete.

```python
from cuzo import schema

for field in schema.fields("result-v0")[:3]:
    print(field["path"], "-", field["text"])
schema.check(result)
```

```
schema - the result's format
input_hash - SHA-256 of the inputs with every default filled in
family - the structure family of the cross-section
```

The formats are `result-v0` (without frequencies), `result-v1` (with frequencies), `sweep-v0` and `field-map-v0`.

## Errors

A wrong input raises an error that names the field.

```python
try:
    cuzo.analyze(stackup, {**line, "width": 370})
except cuzo.errors.CuzoError as error:
    print(type(error).__name__, "-", error)
```

```
InvalidInputError - structure: unknown field(s): width
```

| Error | When |
|---|---|
| `InvalidInputError` | a field is missing, unknown or not valid; `path` names it |
| `UnsupportedStructureError` | the structure is valid, but cuzo does not calculate it |
| `TargetUnreachableError` | no value in the range meets the target; `reachable` holds the lowest and highest impedance |
| `MeshError`, `SolverError` | the calculation itself failed |
| `SolverBusyError` | another calculation runs in the same process: use separate processes for parallel work |

## Common mistakes

- **mm or mil instead of µm.** A width of 0.2 is 0.2 µm. 1 mil is 25.4 µm.
- **GHz instead of Hz.** 10 GHz is `10e9`.
- **MS/m instead of S/m.** Copper is `5.8e7`, not 58.
- **The board's total thickness as `thickness`.** Each layer has its own: the distance between the copper faces around it.
- **The trace's top width as `w`.** `w` is the bottom width; give the top with `w_top` or `etch`.
- **A pair's centre distance as `s`.** `s` is the gap from edge to edge.
- **Zdiff for Zodd.** Zdiff is twice Zodd.
- **εr without its frequency.** In a call with frequencies, state `er_freq` and `df_freq`.

[`check_input`](#check-your-inputs) finds the unit mistakes for you.

## All inputs

Required fields have no default.

### Stackup

`{"layers": […]}`, the layers from top to bottom. `name` is optional, and so is `schema`, the version of the format: `"stackup-v0"`.

| Copper layer | Unit | Default | Meaning |
|---|---|---|---|
| `id` | | required | its name, unique |
| `kind` | | required | `"copper"` |
| `role` | | required | `"signal"` or `"plane"` |
| `thickness` | µm | required | finished thickness; 0 on a signal layer is an ideal strip, without copper loss |
| `fill` | | the prepreg's side; air on an outer layer | what fills the space beside the traces: `"above"`, `"below"` or a material |
| `conductivity` | S/m | no copper loss | for calls with frequencies |
| `roughness` | | smooth | [see below](#roughness) |

| Dielectric layer | Unit | Default | Meaning |
|---|---|---|---|
| `id` | | required | its name |
| `kind` | | required | `"dielectric"` |
| `subtype` | | required | `"core"`, `"prepreg"` or `"other"` |
| `thickness` | µm | required | the distance between the copper faces around it |
| `material` | | required | [see below](#material) |

| Mask layer | Unit | Default | Meaning |
|---|---|---|---|
| `id` | | required | its name |
| `kind` | | required | `"mask"`; the outermost layer |
| `on_substrate`, `on_trace`, `on_side` | µm | none | its thickness there |
| `between_traces` | µm | `on_substrate` | its thickness between the traces of a pair |
| `material` | | required | [see below](#material) |

### Material

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `er` | | required | relative permittivity, at least 1 |
| `er_freq` | Hz | `df_freq` | the frequency `er` was stated at |
| `df` | | 0, with a warning | loss tangent, up to 0.1 |
| `df_freq` | Hz | required with `df` in the default model | the frequency `df` was stated at |
| `model` | | `{"type": "wideband_debye"}` | or `{"type": "constant"}`; `f1_hz` (1e3) and `f2_hz` (1e12) bound the Debye model |
| `library` | | none | `{"product": …, "construction": …}` instead of the four values above it |
| `name` | | none | your own label |

### Roughness

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `model` | | required | `"gradient"` |
| `rq` | µm | smooth | rms height |
| `rz` | µm | none | peak-to-valley height, for the level `"peaks"` |
| `level` | | required | `"mean_surface"`, `"peaks"` or `{"um": …}`: where the drawn face lies |
| `top`, `bottom`, `sides` | | the layer's values | the same fields for one face; `None` is smooth |

### Structure

`{"signal_layer": …}` and the fields below. `schema`, the version of the format, is optional: `"structure-v0"`.

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `signal_layer` | | required | the trace's layer |
| `w` | µm | required, except with `widths` | width at the bottom |
| `w_top` | µm | `w` | width at the top |
| `etch` | | none | `{"type": "etch_factor", "value": …}` instead of `w_top`; at least 0.84 |
| `coupled` | | false | true for two or more traces |
| `s` | µm | required for a pair | gap from edge to edge, at the bottom |
| `w2` | µm | `w` | the second trace's width |
| `widths`, `gaps` | µm | none | three or four traces and the gaps between them, instead of `w` and `s` |
| `broadside_layer` | | none | the second trace's layer, instead of `s` |
| `broadside_offset` | µm | 0 | the distance between the two centres, sideways |
| `g` | µm | not coplanar | gap to the ground copper beside the line |
| `w_gnd` | µm | wide | that ground's width; needs a plane below |
| `reference_above`, `reference_below` | | `"auto"`: the nearest plane | the `id` of the plane you expect; another one is refused |
| `return_planes` | | 40 × the height to the plane on each side of the trace; in a stripline 2 × the distance between the planes | `{"<plane>": {"width": …}}`, for calls with frequencies |
| `tolerances` | | none | [see below](#tolerances) |
| `solve` | | analyse, without frequencies | [see below](#solve) |
| `family` | | `"auto"` | the structure you expect; another one is refused |

### Solve

Give these to the call by name, as `cuzo.analyze(stackup, line, frequencies_hz=[1e9])`, or keep them in the structure as `solve` with a `mode`: `"analyze"` or `"synthesize"`. The result is the same.

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `frequencies_hz` | Hz | no losses | up to 1000 increasing frequencies; 0 is allowed |
| `target` | Ω | required for a synthesis | one of `z0`, `zdiff`, `zodd`, `zcm`, `z11`, `z22` |
| `vary` | | required for a synthesis | the dimension to find |
| `range` | µm, or εr | from the cross-section | `[lowest, highest]` |

### Tolerances

Each is a ± value or `[minus, plus]`.

| Key | Unit | For |
|---|---|---|
| `w`, `t`, `h` | µm | width, copper thickness, height to the lower plane |
| `s` | µm | a pair's gap |
| `h_top` | µm | height to the upper plane of a stripline |
| `er` | | the substrate; every dielectric of a stripline with one εr |
| `er_below`, `er_above` | | a stripline with two |
| `etch` | | the etch factor |
| `g`, `w_gnd` | µm | coplanar lines |
| `mask_on_substrate`, `mask_on_trace`, `mask_on_side`, `mask_between_traces` | µm | the solder mask |
| `er_mask` | | the solder mask |
| `cover`, `er_cover` | µm, – | the dielectric above an embedded microstrip |
| `layers` | µm, – | `{"<layer id>": {"thickness": …, "er": …}}` with several dielectric layers |
| `w2`, `h_mid`, `t2` | µm | the second trace, the distance between a broadside pair's traces |

### Settings

The third argument of every call, for example `{"preset": "fine", "budget": {"time_s": 60}}`.

| Field | Unit | Default | Meaning |
|---|---|---|---|
| `preset` | | `"product"` | stops when the estimate of the impedance is below 0.1 %; `"fine"` below 0.05 % |
| `budget.time_s` | s | by structure, below | the time limit of an analysis |
| `budget.band_time_s` | s | 60; none with `fine` | the time limit of a tolerance band |
| `budget.max_nodes` | | the built-in ceiling | the largest mesh |
| `budget.max_iterations` | | none | the most refinement steps |
| `mutual_refine` | | false | calculate until a pair's coupling is accurate; 60 s if you give no `time_s` |
| `one_mesh` | | false | no step in R and L at 100 MHz; smooth copper only |
| `width_check` | | false | mark the frequencies where a wider return plane would change R or L |
| `roughness_check` | | false | check the interpolation between the rough faces' positions |

| Default `time_s` | Single trace or equal pair | Two widths | Three or four traces |
|---|---|---|---|
| surface microstrip | 2 | 4 | 8 |
| symmetric stripline | 2 | 16 | 16 |
| offset stripline | 2 | 2 | 6 |
| coated microstrip | 8 | 64 | 64 |
| embedded microstrip | 4 | 4 | 12 |
| several dielectric layers | 12 for a microstrip, 4 for a stripline | at least the first column's | at least the first column's |
| coplanar with a plane | 2 | 3 | 16 |
| coplanar without a plane | 4 | 12 | 32 |
| broadside pair | 2 | 2 | – |

These are the limits at the preset `product` without frequencies; `fine` has 30 s. Copper loss has no time limit unless you give `time_s`, which then covers the whole call.
