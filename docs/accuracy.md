# How accurate is cuzo?

cuzo gives every impedance with its own error estimate. This page shows what that estimate covers, how cuzo was checked, and where its limits are. New here? Start with the [README](https://github.com/yiglz/cuzo/blob/main/README.md).

## What the estimate covers

The estimate is the error of the calculation: how far the result may lie from the exact solution of the cross-section you gave. Three other errors are yours to judge:

- **Your inputs.** An εr that is 5 % too high makes the impedance about 2 % too low. The [tolerance band](https://github.com/yiglz/cuzo/blob/main/docs/guide.md#tolerance-band) shows this for your numbers.
- **The straight, uniform line.** cuzo calculates a cross-section, not vias, bends or connectors.
- **The loss models.** Roughness is a model of a real surface; its deviation is given [below](#losses).

## Impedance

| Checked against | Cases | Largest difference |
|---|---|---|
| exact solution, coaxial line | 1 | 0.05 % |
| exact solution, striplines centred between their planes | 32, from narrow to wide and from thin to thick traces | 0.06 % |
| exact solution, broadside pairs of thin strips | 16 | 0.06 % |
| an independent finite-element solver | 351 cross-sections: microstrip (bare, coated, embedded), stripline, coplanar; single and pairs | 0.07 % |
| the same, with several dielectric layers | 40 | 0.08 % |
| a second independent solver, itself precise to about 0.13 % | about 2400 | 0.5 % |
| independent solvers, pairs of two widths, broadside pairs, three and four traces | 32 | 0.14 % |

All at the default setting; at `fine` the 32 striplines are within 0.03 %. For the 32 striplines and the 351 cross-sections, cuzo's own estimate was larger than the difference every time, at both settings:

![Two charts of cuzo's error estimate against its error; every point lies above the line where both are equal](https://raw.githubusercontent.com/yiglz/cuzo/main/docs/accuracy.png)

**Measured:** a surface microstrip measured at 45.5 ± 0.5 Ω is calculated as 45.2 Ω. Its εr was determined on the same line.

## Synthesis and tolerance band

- **Synthesis:** for 156 target impedances of pairs, the dimension cuzo found was analysed again at `fine`. Every one met its target within 0.04 %.
- **Tolerance band:** for 120 pairs, every corner of the tolerances was solved on its own. Both ends of cuzo's band were within 0.04 Ω.

## Losses

| Quantity | Checked against | Difference |
|---|---|---|
| dielectric loss | the exact relation in a line with one dielectric | none beyond rounding |
| R and L, smooth copper | an independent finite-element solver, 216 values from 0 to 40 GHz | at most 1 % |
| R, every face rough | independent solutions that resolve the roughness itself | −2.3 to +5.7 % |
| R, one rough trace face beside smooth ones | the same | −4.7 to +0.3 % |
| L, rough copper, rectangular traces | the same | −1.1 to +0.9 % |
| L, rough copper, sloped sides | the same | −5.4 to +1.1 % |

The rough cases have an rms height of 0.3 to 3 µm, up to 40 GHz. These ranges are the model's own deviation; the estimates of R and L cover the calculation. Every result with losses repeats them in `loss_model`.

**Rough copper slows the signal.** cuzo includes this, and four published measurements show more of it than cuzo calculates: for example an effective permittivity 4.1 % higher with rough copper, against 0.5 % calculated.

## Where the limits are

- **Frequency.** cuzo assumes that the field lies in the cross-section, which holds while the line is small against the wavelength. Against a full-wave solver, on a 100 µm substrate of εr 4.3, a single microstrip was confirmed up to 10 GHz and a pair up to 3 GHz. A thicker board reaches the limit earlier. The other structures were not checked against a full-wave solver.
- **Narrow return planes.** Their width acts on R and L; C and G are those of a wide plane, and a warning says when it matters.
- **Time.** A calculation that runs out of time returns `converged` false and a larger estimate.
- **Last digits.** They depend on the versions of numpy, scipy and the other packages. `pip install cuzo[exact]` installs the versions cuzo was checked with.

## Check it yourself

The repository holds tests against exact solutions, and runs every example of the README and the guide:

```bash
git clone https://github.com/yiglz/cuzo
cd cuzo
pip install -e ".[test]"
python -m pytest
```
