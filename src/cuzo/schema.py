"""The fields of every result, with their units and meaning, and a check of a result against them.

- `check(result)`: raises `InvalidInputError` with the field's path when a field is missing, of the wrong type or unknown.
  It takes what `analyze`, `synthesize`, `sweep` and `field_map` return, also after a JSON file.
- `fields(schema)`: the description of one result format, one entry per field: ``path``, ``type``, ``unit``, ``role``,
  ``when`` and ``text``.

``role`` says what a field is: a "value"; an "estimate" of a value's error; "validity" (whether and where the values hold);
an "assumption" the values rest on (a model, a default, a source); "input", as resolved from the call; "record" (what was
run). `VERSION` names this description. It changes when a field is added, removed or changes its meaning.

The table's columns are path, type, unit, role, condition and text. In a path ``*`` stands for any name and ``[]`` for each
entry of a list. Types: ``num`` (a finite number), ``int``, ``bool``, ``str``, ``null``, ``obj``, ``list``; ``num[]`` and
``str[]`` lists of these, ``num[2]`` two numbers; ``cplx`` a complex number as [re, im]; ``mat`` an N × N matrix, ``mat~``
one whose entries may be null, ``cmat`` one of complex numbers; ``array(2,f)`` a numpy array (or nested lists) of two
dimensions of numbers, ``i`` for whole numbers; ``@name`` a result of that format; ``a|b`` one of the words. ``?`` after a
type allows null. A condition names the results that hold the field ("" all of them; ``!`` not; ``&`` and): the field is
then required, and unknown elsewhere. A condition that ends in ``?`` marks an optional field: its absence is a valid result
too."""

from __future__ import annotations

import functools
import math
import re
from dataclasses import dataclass, field

import numpy as np

from cuzo.errors import InvalidInputError
from cuzo.geometry._fields import join

VERSION = "result-schema-1"
BAND_EDGE_HZ = 1e8  # a call with frequencies on both sides of it uses two conductor meshes
MOVES = ("bottom", "top", "sides", "plane_below", "plane_above")
SECOND_MOVES = ("second_bottom", "second_top", "second_sides")
RANGES = {"r": ("every_face_rough", "beside_smooth_faces"), "l": ("rectangle", "sloped_sides")}
RESULT, LOSSY, SWEEP, MAP = "result-v0", "result-v1", "sweep-v0", "field-map-v0"

_HEAD = """
schema                 | str  |  | record |  | the result's format
input_hash             | str  |  | record |  | SHA-256 of the inputs with every default filled in
family                 | str  |  | input  |  | the structure family of the cross-section
coupled                | bool |  | input  |  | whether the line has two or more traces
solver_version         | str  |  | record |  | the version of cuzo that computed the result
settings               | obj  |  | record |  | the settings with every default filled in
settings.preset        | product\\|fine |  | record |  | the preset
settings.budget        | obj  |  | record |  | the limits of the analysis
settings.budget.max_nodes      | int? | 1 | record |  | the largest number of mesh nodes; null: the built-in ceiling
settings.budget.max_iterations | int? | 1 | record |  | the largest number of refinement levels; null: no limit
settings.budget.time_s         | num? | s | record |  | the time limit; null: none
settings.budget.band_time_s    | num  | s | record | ? | the tolerance band's time limit
settings.mutual_refine         | bool |  | record | ? | refinement for a pair's mutual terms asked for
settings.width_check           | bool |  | record | ? | the return-width check asked for
settings.one_mesh              | bool |  | record | ? | one conductor mesh over all frequencies asked for
settings.roughness_check       | bool |  | record | ? | the roughness interpolation check asked for
geometry_resolved      | obj  |  | input  |  | the cross-section as resolved
geometry_resolved.w    | num  | um | input |  | the trace's bottom width (the first trace's)
geometry_resolved.w_top| num  | um | input |  | its top width
geometry_resolved.t    | num  | um | input |  | the trace's thickness
geometry_resolved.h    | num  | um | input |  | the dielectric height below the trace
geometry_resolved.h_top| num? | um | input |  | the dielectric height above it, to the upper plane; null: no upper plane
geometry_resolved.s    | num? | um | input |  | the gap of a pair; null: a single line, or traces on two layers
geometry_resolved.g    | num  | um | input | coplanar | the gap to the coplanar grounds
geometry_resolved.w_gnd| num? | um | input | coplanar | their width; null: wide
geometry_resolved.w_gnd_final   | obj |    | assumption | wide | the ground width each solved part was computed with
geometry_resolved.w_gnd_final.* | num | um | assumption | wide | the ground width of this part
geometry_resolved.h_mid| num  | um | input | broadside | the dielectric height between the two traces
geometry_resolved.w2   | num  | um | input | two_widths | the second trace's bottom width
geometry_resolved.w2   | num  | um | input | broadside? | the second trace's bottom width, where it differs
geometry_resolved.t2   | num  | um | input | broadside? | the second trace's thickness, where it differs
geometry_resolved.dx   | num  | um | input | broadside? | the offset between the two traces' centres
geometry_resolved.widths | num[] | um | input | lines | every trace's bottom width
geometry_resolved.gaps   | num[] | um | input | lines | the gaps between neighbours
quality                | obj  |  | validity |  | how far the numbers can be trusted
quality.converged      | bool |  | validity |  | whether every part met its tolerance within its limits
quality.est_error      | num  | 1 | estimate |  | the largest entry of est_error_by_output
quality.est_error_by_output    | obj |   | estimate |  | the relative estimate of each output
quality.est_error_by_output.*  | num | 1 | estimate |  | the relative estimate of this output
quality.converged_by_output    | obj |   | validity |  | whether the part behind each output converged
quality.converged_by_output.*  | bool |  | validity |  | whether the part behind this output converged
quality.est_error_mutual       | null |  | estimate | !pair | no estimate of mutual terms: not a symmetric pair
quality.est_error_mutual       | obj  |  | estimate | pair | the estimates of a symmetric pair's mutual terms
quality.est_error_mutual.c12   | num? | 1 | estimate | pair | relative, of c_matrix[0][1]; null: no coupling resolved
quality.est_error_mutual.c0_12 | num? | 1 | estimate | pair | relative, of the mutual capacitance without dielectric
quality.est_error_mutual.k_c   | num  | 1 | estimate | pair | absolute, of the capacitive coupling -c12/c11
quality.est_error_mutual.k_l   | num  | 1 | estimate | pair | absolute, of the inductive coupling L12/L11
quality.est_error_mutual.fext  | num  | 1 | estimate | pair | absolute, of (k_l - k_c)/2
quality.mutual_refine          | obj  |   | validity | refined | the refinement for the mutual terms
quality.mutual_refine.met      | bool |   | validity | refined | whether every mutual term met its target
quality.mutual_refine.rounds   | int  | 1 | record   | refined | the refinement rounds run
quality.mutual_refine.tol_scale| num  | 1 | record   | refined | the factor on the preset's tolerance at the end
quality.mutual_refine.time_s   | num? | s | record   | refined | the time limit of the analysis and its refinement
quality.est_error_matrices     | obj  |   | estimate | general | the relative estimates of the matrices' entries
quality.est_error_matrices.c_matrix  | mat~ | 1 | estimate | general | of c_matrix; null: an entry that is zero
quality.est_error_matrices.l_matrix  | mat~ | 1 | estimate | general | of l_matrix
quality.est_error_matrices.zc_matrix | mat~ | 1 | estimate | general | of zc_matrix
quality.est_error_matrices.z_line    | mat~~ | 1 | estimate | general | of each mode's z_line; null as the value
quality.est_error_matrices.voltages  | mat~~ | V | estimate | general | absolute, of each mode's voltages; null as the value
quality.est_error_skew         | obj  |   | estimate | general | the absolute estimate of the skew
quality.est_error_skew.s_per_m   | num | s/m   | estimate | general | of skew_s_per_m
quality.est_error_skew.ps_per_mm | num | ps/mm | estimate | general | of skew_ps_per_mm
quality.iterations     | int  | 1 | record |  | the refinement levels of all parts
quality.mesh_size      | int  | 1 | record |  | the mesh nodes of all parts at the end
quality.warnings       | str[] |  | validity |  | what limits the numbers, in words
"""

_V0 = _HEAD + """
outputs                | obj  |  | value |  | the lossless line's values
outputs.z0             | num  | ohm | value | single | characteristic impedance
outputs.eps_eff        | num  | 1   | value | single | effective permittivity
outputs.c_pul          | num  | F/m | value | single | capacitance
outputs.c0_pul         | num  | F/m | value | single | capacitance without dielectric
outputs.l_pul          | num  | H/m | value | single | inductance
outputs.delay_s_per_m  | num  | s/m | value | single | delay
outputs.delay_ps_per_mm| num  | ps/mm | value | single | delay
outputs.z0             | null |  | value | !single | a single line's
outputs.eps_eff        | null |  | value | !single | a single line's
outputs.c_pul          | null |  | value | !single | a single line's
outputs.c0_pul         | null |  | value | !single | a single line's
outputs.l_pul          | null |  | value | !single | a single line's
outputs.delay_s_per_m  | null |  | value | !single | a single line's
outputs.delay_ps_per_mm| null |  | value | !single | a single line's
outputs.z_odd          | num  | ohm | value | pair | a symmetric pair's odd-mode impedance
outputs.z_even         | num  | ohm | value | pair | its even-mode impedance
outputs.eps_eff_odd    | num  | 1   | value | pair | effective permittivity of the odd mode
outputs.eps_eff_even   | num  | 1   | value | pair | of the even mode
outputs.delay_odd_s_per_m    | num | s/m   | value | pair | delay of the odd mode
outputs.delay_even_s_per_m   | num | s/m   | value | pair | of the even mode
outputs.delay_odd_ps_per_mm  | num | ps/mm | value | pair | delay of the odd mode
outputs.delay_even_ps_per_mm | num | ps/mm | value | pair | of the even mode
outputs.z_odd          | null |  | value | !pair | a symmetric pair's
outputs.z_even         | null |  | value | !pair | a symmetric pair's
outputs.eps_eff_odd    | null |  | value | !pair | a symmetric pair's
outputs.eps_eff_even   | null |  | value | !pair | a symmetric pair's
outputs.delay_odd_s_per_m    | null |  | value | !pair | a symmetric pair's
outputs.delay_even_s_per_m   | null |  | value | !pair | a symmetric pair's
outputs.delay_odd_ps_per_mm  | null |  | value | !pair | a symmetric pair's
outputs.delay_even_ps_per_mm | null |  | value | !pair | a symmetric pair's
outputs.z_diff         | num  | ohm | value | two | differential impedance of two traces
outputs.z_comm         | num  | ohm | value | two | common-mode impedance of two traces
outputs.z_diff         | null |  | value | !two | two traces'
outputs.z_comm         | null |  | value | !two | two traces'
outputs.c_matrix       | mat  | F/m | value | !single | capacitance matrix in Maxwellian form
outputs.l_matrix       | mat  | H/m | value | !single | inductance matrix
outputs.c_matrix       | null |  | value | single | a line of several traces'
outputs.l_matrix       | null |  | value | single | a line of several traces'
outputs.zc_matrix      | mat  | ohm | value | general | characteristic-impedance matrix of the forward wave
outputs.modes          | list |  | value | general | the modes by increasing effective permittivity
outputs.modes[]        | obj  |  | value | general | one mode
outputs.modes[].eps_eff         | num | 1     | value | general | its effective permittivity
outputs.modes[].delay_s_per_m   | num | s/m   | value | general | its delay
outputs.modes[].delay_ps_per_mm | num | ps/mm | value | general | its delay
outputs.modes[].resolved        | bool |      | validity | general | whether the matrices fix its voltages
outputs.modes[].voltages        | num[]? | V   | value | general | its voltages on the traces, the largest 1; null: not resolved
outputs.modes[].z_line          | num~[]? | ohm | value | general | each trace's voltage over its current; null: not resolved
outputs.skew_s_per_m   | num  | s/m   | value | general | the largest minus the smallest delay of the modes
outputs.skew_ps_per_mm | num  | ps/mm | value | general | the largest minus the smallest delay of the modes
synthesis              | null |  | record | !synthesis | no synthesis: an analysis of the given line
synthesis              | obj  |  | value  | synthesis | the synthesis whose final line this result is
synthesis.varied       | str  |  | input  | synthesis | the varied quantity
synthesis.value        | num  | um or 1 | value | synthesis | its value found; um, or 1 for er
synthesis.target       | obj  |  | input  | synthesis | the target
synthesis.target.*     | num  | ohm | input | synthesis | the target impedance by its name
synthesis.achieved     | num  | ohm | value | synthesis | the impedance at the value found
synthesis.deviation    | num  | 1 | value | synthesis | (achieved - target)/target
synthesis.root_tol     | num  | 1 | record | synthesis | the search's relative tolerance on the value
synthesis.iterations   | int  | 1 | record | synthesis | the search's steps
synthesis.evaluations  | int  | 1 | record | synthesis | the analyses it ran
synthesis.seed         | num? | um or 1 | record | synthesis | the search's start; null: none
synthesis.bracket      | num[2]? | um or 1 | record | synthesis | the interval that holds the value; null: none found
synthesis.converged    | bool |  | validity | synthesis | whether the search met its tolerance
synthesis.warnings     | str[] | | validity | synthesis | what limits the synthesis, in words
tolerance              | obj  |  | value | ? | the impedance band of the given tolerances
tolerance.inputs       | obj  |  | input |  | the tolerances as resolved
tolerance.inputs.*     | num[2] | um or 1 | input |  | [minus, plus] of this quantity
tolerance.quantity     | z0\\|z_diff\\|z_comm |  | input |  | the impedance the band is of
tolerance.nominal      | num  | ohm | value |  | the nominal line's impedance
tolerance.sensitivities   | obj |  | value |  | the impedance's derivatives
tolerance.sensitivities.* | num | ohm/um or ohm | value |  | by this quantity; ohm per unit for er
tolerance.contributions   | obj |  | value |  | each quantity's own share, to first order
tolerance.contributions.* | num[2] | ohm | value |  | [low, high] of this quantity
tolerance.contributions_kind | str |  | assumption |  | how the shares are formed
tolerance.band         | obj  |  | value |  | the impedance's range
tolerance.band.min     | num  | ohm | value |  | its lower end
tolerance.band.max     | num  | ohm | value |  | its upper end
tolerance.corners      | obj  |  | value |  | where the ends lie
tolerance.corners.min    | obj |  | value |  | the quantities at the lower end
tolerance.corners.min.*  | num | um or 1 | value |  | this quantity there
tolerance.corners.max    | obj |  | value |  | the quantities at the upper end
tolerance.corners.max.*  | num | um or 1 | value |  | this quantity there
tolerance.method       | str  |  | assumption |  | which corners were evaluated
tolerance.sensitivity_method | str |  | assumption |  | how the derivatives are formed
tolerance.warnings     | str[] | | validity |  | what limits the band, in words
tolerance.fresh_corners_converged | bool |  | validity |  | whether every corner analysed anew converged
tolerance.nominal_converged | bool |  | validity |  | whether the nominal impedance converged
tolerance.converged    | bool |  | validity |  | whether the band is complete and converged
tolerance.est_error    | num  | 1 | estimate |  | the relative estimate of the nominal impedance
tolerance.band_with_est| num[2] | ohm | estimate |  | the band widened by that estimate
"""

_BUDGET = "\n".join(f"{{p}}.loss_budget.{k}_{u} | num? | {t} | value | {{c}} | {x}" for u, t in
                    (("np_per_m", "Np/m"), ("db_per_m", "dB/m")) for k, x in (
                        ("dielectric", "the dielectric's part"), ("conductor", "the smooth copper's part"),
                        ("roughness", "the roughness's part"), ("total", "the attenuation")))


def _budget(path: str, when: str = "") -> str:
    return (f"{path}.loss_budget | obj | | value | {when} | the attenuation divided between its causes\n"
            + _BUDGET.format(p=path, c=when) + "\n")


_GENERAL_POINT = """
{p}zc_matrix | cmat? | ohm | value | general{c} | characteristic-impedance matrix; null: f = 0, or not computed
{p}est          | obj |  | estimate | general{c} | the relative estimates of the matrices' entries
{p}est.c_matrix | mat~ | 1 | estimate | general{c} | of c_matrix
{p}est.g_matrix | mat~ | 1 | estimate | general{c} | of g_matrix
{p}est.l_matrix | mat~? | 1 | estimate | general{c} | of l_matrix; null: with conductor loss, in rl_est
{p}est.zc_matrix | mat~? | 1 | estimate | general{c} | of zc_matrix
{p}est.z_diff   | num? | 1 | estimate | general{c} | of z_diff
{p}est.z_comm   | num? | 1 | estimate | general{c} | of z_comm
{p}modes[]                | obj  |  | value | general{c} | one mode, by increasing phase constant
{p}modes[].alpha_np_per_m | num? | Np/m  | value | general{c} | its attenuation
{p}modes[].beta_rad_per_m | num? | rad/m | value | general{c} | its phase constant
{p}modes[].eps_eff        | num? | 1 | value | general{c} | its effective permittivity; null at f = 0
{p}modes[].resolved       | bool? |  | validity | general{c} | whether it is told apart from its neighbours; null at f = 0
{p}modes[].est            | obj  |  | estimate | general{c} | its relative estimates
{p}modes[].est.alpha      | num? | 1 | estimate | general{c} | of alpha_np_per_m
{p}modes[].est.eps_eff    | num? | 1 | estimate | general{c} | of eps_eff
"""

_RL_EST = """
{p}rl_est            | obj{n} |  | estimate | {c} | the relative estimates of R and L; null: not computed
{p}rl_est.r          | mat~ | 1 | estimate | {c} | of r_matrix; null: an entry without one
{p}rl_est.l          | mat~ | 1 | estimate | {c} | of l_matrix
{p}rl_est.calibrated | bool |  | validity | {c} | whether the estimates' factors belong to this kind of call
"""

_V1 = _HEAD + """
n_conductors           | int  | 1 | input |  | the number of traces
geometry_resolved.return_planes             | list |  | assumption |  | the planes that carry the return current
geometry_resolved.return_planes[]           | obj  |  | assumption |  | one plane
geometry_resolved.return_planes[].layer     | str  |  | input |  | its layer
geometry_resolved.return_planes[].width     | num  | um | assumption |  | its width
geometry_resolved.return_planes[].thickness | num  | um | input |  | its thickness
geometry_resolved.return_planes[].width_source | default_rule\\|given |  | assumption |  | where the width comes from
quality.quasi_tem_limit_hz | null | Hz | validity |  | reserved
quality.return_plane_width | obj |  | validity | ? | what a given plane width below the default one changes
quality.return_plane_width.default_width | num | um | assumption |  | the default rule's width
quality.return_plane_width.kind     | str |  | validity |  | which change was measured
quality.return_plane_width.change   | obj |  | validity |  | the relative change per part
quality.return_plane_width.change.* | num | 1 | validity |  | of this part
lossless               | @result-v0 |  | value |  | the lossless analysis of the same line
frequencies_hz         | num[] | Hz | input |  | the frequencies
loss_model             | null |  | assumption | wrapped | a lossless result in this format
loss_model             | obj  |  | assumption | !wrapped | the models behind the loss values
loss_model.conductor   | str  |  | assumption | !wrapped | how R and L were computed, or why they were not
loss_model.conductor_sources | str[] |  | assumption | !wrapped | its literature
loss_model.conductor_limits  | str |  | validity | !wrapped | its limits
loss_model.validation_statement | str |  | validity | !wrapped | what the loss values were checked against
loss_model.loss_budget | obj  |  | assumption | !wrapped | how the attenuation is divided
loss_model.loss_budget.definition | str |  | assumption | !wrapped | the rule
loss_model.loss_budget.order      | str[] |  | assumption | !wrapped | the order of the parts
loss_model.loss_budget.text       | str |  | assumption | !wrapped | the rule in words
loss_model.dielectric  | obj  |  | assumption | !wrapped | each lossy material's model
loss_model.dielectric.*  | obj |  | assumption | !wrapped | one material
loss_model.dielectric.*.model | constant\\|wideband_debye |  | assumption | !wrapped | its model
loss_model.dielectric.*.er    | num | 1 | input | !wrapped | its permittivity as given
loss_model.dielectric.*.er_freq_hz | num? | Hz | assumption | !wrapped | the frequency it holds at
loss_model.dielectric.*.df    | num | 1 | input | !wrapped | its loss tangent as given
loss_model.dielectric.*.df_freq_hz | num? | Hz | assumption | !wrapped | the frequency it holds at
loss_model.dielectric.*.eps_inf | num | 1 | assumption | debye | the model's permittivity at infinite frequency
loss_model.dielectric.*.d_eps   | num | 1 | assumption | debye | its relaxation strength
loss_model.dielectric.*.f1_hz   | num | Hz | assumption | debye | its lower corner
loss_model.dielectric.*.f2_hz   | num | Hz | assumption | debye | its upper corner
loss_model.dielectric.*.sources | str[] |  | assumption | !wrapped | where the numbers and the model come from
loss_model.dielectric.*.limits  | str |  | validity | !wrapped | its limits
loss_model.dielectric.*.library | obj |  | assumption | ? | the laminate construction it was read from
loss_model.dielectric.*.library.version      | str |  | record |  | the laminate record's format
loss_model.dielectric.*.library.product      | str |  | input |  | the product
loss_model.dielectric.*.library.construction | str |  | input |  | the construction
loss_model.dielectric.*.library.kind         | str |  | assumption |  | its kind
loss_model.dielectric.*.library.printed      | obj |  | assumption |  | its fields as printed
loss_model.dielectric.*.library.printed.*    | str |  | assumption |  | this field as printed
loss_model.dielectric.*.library.document     | obj |  | assumption |  | the document
loss_model.dielectric.*.library.document.maker        | str |  | assumption |  | its maker
loss_model.dielectric.*.library.document.title        | str |  | assumption |  | its title
loss_model.dielectric.*.library.document.revision     | str |  | assumption |  | its revision
loss_model.dielectric.*.library.document.date_printed | str |  | assumption |  | its date
loss_model.dielectric.*.library.document.url          | str |  | assumption | ? | its address
loss_model.dielectric.*.library.document.retrieved    | str |  | assumption | ? | the date it was read
loss_model.dielectric.*.library.document.sha256       | str |  | assumption | ? | its checksum
loss_model.dielectric.*.library.document.stated_nearby | str |  | assumption | ? | what it says of its values
{used}loss_model.dielectric.*.library.er_freq_hz    | num | Hz | assumption |  | the frequency the values hold at
loss_model.dielectric.*.library.er_freq_basis | str |  | assumption |  | printed, or the stated choice in a printed band
loss_model.dielectric.*.library.notes         | str[] |  | assumption |  | its notes
loss_model.dielectric.*.library.layer         | obj |  | input |  | the layer that uses it
loss_model.dielectric.*.library.layer.id      | str |  | input |  | its id
loss_model.dielectric.*.library.layer.kind    | str |  | input |  | its kind
loss_model.dielectric.*.library.layer.subtype | str? |  | input |  | its subtype
loss_model.dielectric.*.library.layer.thickness_um | num? | um | input |  | its thickness
loss_model.dielectric.*.library.other_points  | list |  | validity |  | the other printed frequencies
loss_model.dielectric.*.library.other_points[] | obj |  | validity |  | one of them
loss_model.dielectric.*.library.other_points[].f_hz | num | Hz | validity |  | the frequency
loss_model.dielectric.*.library.other_points[].frequency_printed | str |  | validity |  | as printed
loss_model.dielectric.*.library.other_points[].dk_printed | str? |  | validity |  | the printed Dk
loss_model.dielectric.*.library.other_points[].df_printed | str? |  | validity |  | the printed Df
loss_model.dielectric.*.library.other_points[].model_eps_r | num | 1 | validity |  | the model's permittivity there
loss_model.dielectric.*.library.other_points[].model_tan_delta | num | 1 | validity |  | the model's loss tangent there
loss_model.roughness   | obj  |  | assumption | rough | the roughness model
loss_model.roughness.model   | str |  | assumption | rough | the model in words
loss_model.roughness.sources | str[] |  | assumption | rough | its literature
loss_model.roughness.faces   | obj |  | input | rough | each rough face
loss_model.roughness.faces.* | obj |  | input | rough | one face, by layer and side
loss_model.roughness.faces.*.rq_um    | num  | um | input | rough | its rms height
loss_model.roughness.faces.*.rz_um    | num? | um | input | rough | its peak-to-valley height
loss_model.roughness.faces.*.level    | str  |  | input | rough | where the drawn face lies in the profile
loss_model.roughness.faces.*.level_um | num  | um | input | rough | its distance outside the mean surface
loss_model.roughness.faces.*.role     | str  |  | input | rough | which face it is
loss_model.roughness.faces.*.electrical_um | num | um | assumption | rough | where it stands for C and G, outside the mean surface
loss_model.roughness.not_roughened      | list |  | validity | rough | faces given and not roughened
loss_model.roughness.not_roughened[]    | obj |  | validity | rough | one of them
loss_model.roughness.not_roughened[].face | str |  | validity | rough | the face
loss_model.roughness.not_roughened[].why  | str |  | validity | rough | the reason
loss_model.roughness.level_note | str |  | assumption | rough | what the level means
loss_model.roughness.range      | str |  | validity | rough | the range against the references, in words
loss_model.roughness.dc_copper_area   | obj |  | assumption | rough | the copper's areas at f = 0
loss_model.roughness.dc_copper_area.* | obj |  | assumption | rough | of these conductors
loss_model.roughness.dc_copper_area.*.drawn_um2 | num | um2 | input | rough | as drawn
loss_model.roughness.dc_copper_area.*.dc_um2    | num | um2 | assumption | rough | with each rough face at its mean surface
loss_model.roughness.dc_copper_area.*.ratio     | num | 1 | assumption | rough | the second over the first
loss_model.roughness.sections | obj? |  | record | rough | the moved sections solved; null: none
loss_model.roughness.sections.count | int | 1 | record | rough | how many
loss_model.roughness.sections.exact | bool |  | record | rough | whether every frequency has its own
loss_model.roughness.sections.parameter | str? |  | record | rough | the face whose move the others follow
loss_model.roughness.sections.f_hz  | num[] | Hz | record | rough | their frequencies
loss_model.roughness.sections.moves_um | list |  | record | rough | the faces' moves per section
loss_model.roughness.sections.moves_um[] | obj |  | record | rough | one section
loss_model.roughness.sections.moves_um[].* | num | um | record | rough | this face's move outward
loss_model.roughness.sections.drawn_section_solved | bool |  | record | rough | whether the drawn section was solved too
loss_model.roughness.interp_check | bool |  | record | rough | whether the interpolation check ran
loss_model.roughness.width_check_section | str |  | assumption | rough | the section the return-width check used
loss_model.roughness.cost   | str |  | record | rough | the solves the model needs
loss_model.roughness.limits | str |  | validity | rough | its limits
loss_model.roughness.range_against_references_pct   | obj |  | validity | rough | the range against the references
loss_model.roughness.range_against_references_pct.* | obj |  | validity | rough | of this quantity
loss_model.roughness.range_against_references_pct.*.* | num[2] | % | validity | rough | [lowest, highest] for these lines
loss_model.roughness.corner_term | obj? |  | assumption | rough | the correction at the trace's corners; null: not solved
loss_model.roughness.corner_term.form | str |  | assumption | rough | its name
loss_model.roughness.corner_term.expression | str |  | assumption | rough | its formula
loss_model.roughness.corner_term.s | str |  | assumption | rough | a function in it
loss_model.roughness.corner_term.gamma | num | 1 | assumption | rough | a fitted constant
loss_model.roughness.corner_term.x_h | num | 1 | assumption | rough | a fitted constant
loss_model.roughness.corner_term.angle_factor | str |  | assumption | rough | its dependence on the angle
loss_model.roughness.corner_term.zone_radius | str |  | assumption | rough | its reach
loss_model.roughness.corner_term.fitted | bool |  | assumption | rough | whether its constants are fitted
loss_model.roughness.corner_term.fitted_on | str |  | assumption | rough | the references they are fitted on
loss_model.roughness.corner_term.corners | list |  | assumption | rough | the trace's corners
loss_model.roughness.corner_term.corners[] | obj |  | assumption | rough | one corner
loss_model.roughness.corner_term.corners[].vertex | str |  | assumption | rough | which one
loss_model.roughness.corner_term.corners[].angle_deg | num | deg | input | rough | its inner angle
loss_model.roughness.corner_term.corners[].faces | list |  | input | rough | its two faces; null: a smooth one
loss_model.roughness.corner_term.corners[].faces[] | str? |  | input | rough | one of them
loss_model.roughness.corner_term.corners[].rq_um | list |  | input | rough | their rms heights
loss_model.roughness.corner_term.corners[].rq_um[] | num? | um | input | rough | of one of them
loss_model.roughness.corner_term.corners[].rq_um_used | num? | um | assumption | rough | the height the term takes
loss_model.roughness.corner_term.corners[].applied | bool |  | validity | rough | whether the term applies here
loss_model.roughness.corner_term.corners[].why | str |  | validity | rough | the reason
conductor_bands          | obj |  | validity | ? | the two conductor meshes
conductor_bands.edge_hz  | num | Hz | validity |  | the frequency where the mesh changes
conductor_bands.jump     | obj? |  | estimate |  | the relative step of R and L there; null: not solved
conductor_bands.jump.*   | obj |  | estimate |  | of this mode or excitation
conductor_bands.jump.*.r | num | 1 | estimate |  | of R
conductor_bands.jump.*.l | num | 1 | estimate |  | of L
points_mesh              | obj |  | record | !wrapped | the mesh the points were computed on
points_mesh.source       | lossless_analysis\\|split_analysis |  | record | !wrapped | which analysis made it
points_mesh.note         | str? |  | validity | !wrapped | what that means for C
points                   | list |  | value |  | the values at each frequency
points[]                 | obj |  | value |  | one frequency
points[].f_hz            | num | Hz | input |  | the frequency
points[].r_matrix        | mat | ohm/m | value | solved | resistance matrix
points[].r_matrix        | null |  | value | !solved | not computed: no conductor loss, or its time limit ended before this point
points[].l_matrix        | mat | H/m | value | has_l | inductance matrix
points[].l_matrix        | null |  | value | !has_l | not computed: the time limit ended before this point
points[].g_matrix        | mat | S/m | value |  | conductance matrix
points[].c_matrix        | mat | F/m | value |  | capacitance matrix in Maxwellian form
points[].modes           | obj  |  | value | !general | the line's mode, or a pair's odd and even mode
points[].modes           | list |  | value | general | the modes
points[].z_diff          | cplx? | ohm | value |  | differential impedance; null: one, three or four traces, or f = 0
points[].z_comm          | cplx? | ohm | value |  | common-mode impedance; null: one, three or four traces, or f = 0
points[].dielectric      | obj |  | assumption |  | the lossy materials at this frequency
points[].dielectric.*    | obj |  | assumption |  | one material
points[].dielectric.*.eps_r     | num | 1 | assumption |  | its permittivity
points[].dielectric.*.tan_delta | num | 1 | assumption |  | its loss tangent
points[].converged       | bool |  | validity |  | whether this point's values are complete and met their tolerance
points[].band_checked    | null |  | validity |  | reserved
points[].width_checked   | bool? |  | validity | conductor | whether the return-width check ran here; null: not computed
points[].ground_width_checked | bool? |  | validity | conductor&coplanar&!general | the same for the coplanar grounds
points[].rl_trunc        | obj? |  | estimate | conductor&general | the outer boundary's relative share in R and L
points[].rl_trunc.r      | mat~ | 1 | estimate | conductor&general | in r_matrix
points[].rl_trunc.l      | mat~ | 1 | estimate | conductor&general | in l_matrix
points[].roughness       | obj? |  | validity | rough&general | what limits the roughness model here; null: not computed
points[].roughness.thin       | bool |  | validity | rough&general | a dimension is small beside the roughness
points[].roughness.low_band   | bool |  | validity | rough&general | the current fills the trace
points[].roughness.corner_low | bool |  | validity | rough&general | R can read low at the corners
points[].interp_check    | obj? |  | estimate | rough&general | the interpolation check; null: not run
points[].interp_check.r  | num | 1 | estimate | rough&general | relative, of R
points[].interp_check.l  | num | 1 | estimate | rough&general | relative, of L
points[].corner          | obj? |  | assumption | rough&general | the corner correction; null: none
points[].corner.s        | obj |  | assumption | rough&general | its size per corner
points[].corner.s.*      | num | 1 | assumption | rough&general | at this corner
points[].corner.correction_rel | num | 1 | assumption | rough&general | what it takes off R, relative
points[].smooth          | obj? |  | value | rough | the drawn line without roughness; null: not computed
points[].smooth.r_matrix | mat | ohm/m | value | rough | its resistance matrix
points[].smooth.l_matrix | mat | H/m | value | rough | its inductance matrix
points[].smooth.z_diff   | cplx? | ohm | value | rough | its differential impedance
points[].smooth.z_comm   | cplx? | ohm | value | rough | its common-mode impedance
points[].smooth.modes    | list |  | value | rough&general | its modes
points[].modes.*         | obj |  | value | !general | one mode: single, odd or even
points[].modes.*.c       | num | F/m | value | !general | its capacitance
points[].modes.*.g       | num | S/m | value | !general | its conductance
points[].modes.*.l       | num? | H/m | value | !general | its inductance; null: not computed
points[].modes.*.alpha_np_per_m | num? | Np/m | value | !general | its attenuation; null: not computed
points[].modes.*.beta_rad_per_m | num? | rad/m | value | !general | its phase constant; null: not computed
points[].modes.*.eps_eff | num? | 1 | value | !general | its effective permittivity; null: f = 0 with conductor loss, or not computed
points[].modes.*.z       | cplx? | ohm | value | !general | its impedance; null as eps_eff
points[].modes.*.est     | obj |  | estimate | !general | its relative estimates
points[].modes.*.est.c   | num | 1 | estimate | !general | of c
points[].modes.*.est.g   | num | 1 | estimate | !general | of g
points[].modes.*.est.alpha   | num? | 1 | estimate | !general | of alpha_np_per_m
points[].modes.*.est.z       | num? | 1 | estimate | !general | of z
points[].modes.*.est.eps_eff | num? | 1 | estimate | !general | of eps_eff
points[].modes.*.est.r   | num? | 1 | estimate | conductor&!general | of r; null: the comparison mesh is missing
points[].modes.*.est.l   | num? | 1 | estimate | conductor&!general | of l; null: the comparison mesh is missing
points[].modes.*.r       | num? | ohm/m | value | conductor&!general | its resistance; null: not computed
points[].modes.*.trunc   | obj? |  | estimate | conductor&!general | the outer boundary's relative share in r and l
points[].modes.*.trunc.r | num | 1 | estimate | conductor&!general | in r
points[].modes.*.trunc.l | num | 1 | estimate | conductor&!general | in l
points[].modes.*.trunc.kind | own_half_gap\\|joint_term |  | assumption | conductor&!general | how it was found
{marks}points[].modes.*.smooth  | obj? |  | value | rough&!general | the drawn line without roughness; null: not computed
points[].modes.*.smooth.r | num | ohm/m | value | rough&!general | its resistance
points[].modes.*.smooth.l | num | H/m | value | rough&!general | its inductance
points[].modes.*.smooth.alpha_np_per_m | num? | Np/m | value | rough&!general | its attenuation
points[].modes.*.smooth.beta_rad_per_m | num? | rad/m | value | rough&!general | its phase constant
points[].modes.*.smooth.z | cplx? | ohm | value | rough&!general | its impedance
points[].modes.*.smooth.eps_eff | num? | 1 | value | rough&!general | its effective permittivity
points[].modes.*.smooth.est | obj |  | estimate | rough&!general | its relative estimates
points[].modes.*.smooth.est.r | num? | 1 | estimate | rough&!general | of r
points[].modes.*.smooth.est.l | num? | 1 | estimate | rough&!general | of l
points[].modes.*.smooth.est.alpha | num? | 1 | estimate | rough&!general | of alpha_np_per_m
points[].modes.*.smooth.est.z | num? | 1 | estimate | rough&!general | of z
points[].modes.*.smooth.est.eps_eff | num? | 1 | estimate | rough&!general | of eps_eff
points[].modes.*.roughness | obj? |  | validity | rough&!general | what limits the roughness model here; null: not computed
points[].modes.*.roughness.thin | bool |  | validity | rough&!general | a dimension is small beside the roughness
points[].modes.*.roughness.low_band | bool |  | validity | rough&!general | the current fills the trace
points[].modes.*.roughness.corner_low | bool |  | validity | rough&!general | R can read low at the corners
points[].modes.*.interp_check | obj? |  | estimate | rough&!general | the interpolation check; null: not run
points[].modes.*.interp_check.r | num | 1 | estimate | rough&!general | relative, of r
points[].modes.*.interp_check.l | num | 1 | estimate | rough&!general | relative, of l
points[].modes.*.corner | obj? |  | assumption | rough&!general | the corner correction; null: none
points[].modes.*.corner.A | num | 1 | assumption | rough&!general | the corners' share of the current's path
points[].modes.*.corner.s | obj |  | assumption | rough&!general | its size per corner
points[].modes.*.corner.s.* | num | 1 | assumption | rough&!general | at this corner
points[].modes.*.corner.correction_rel | num | 1 | assumption | rough&!general | what it takes off r, relative
""".replace("{used}", "".join(
    f"loss_model.dielectric.*.library.{k} | obj |  | assumption |  | the printed {t} used\n" + "".join(
        f"loss_model.dielectric.*.library.{k}.{a} | {kind} | {u} | assumption | {'?' if a in ('document', 'construction_text', 'note') else ''} | {x}\n" for a, kind, u, x in (
            ("parameter", "str", "", "its name as printed"), ("value_printed", "str", "", "its text as printed"),
            ("value", "num", "1", "its number"), ("unit", "str", "", "its unit"),
            ("f_hz", "num\\|num[2]", "Hz", "its frequency, or its band"),
            ("frequency_printed", "str", "", "the frequency as printed"), ("method", "str", "", "the measurement method"),
            ("place", "str", "", "where in the document"), ("document", "str", "", "the document's name in the record"),
            ("construction_text", "str", "", "the construction as printed"), ("note", "str", "", "a note")))
    for k, t in (("dk", "Dk"), ("df", "Df")))).replace("{marks}", "".join(
        f"points[].modes.*.{k} | obj? |  | validity | {c} | whether r and l depend on {t}; null: not computed\n"
        f"points[].modes.*.{k}.r | str |  | validity | {c} | r's mark\npoints[].modes.*.{k}.l | str |  | validity | {c} | l's mark\n"
        f"points[].modes.*.{k}_change | obj? |  | validity | {c} | the relative changes with twice that width; null: not checked\n"
        f"points[].modes.*.{k}_change.r | num | 1 | validity | {c} | of r\n"
        f"points[].modes.*.{k}_change.l | num | 1 | validity | {c} | of l\n" for k, c, t in (
            ("width", "conductor&!general", "the return planes' width"),
            ("ground_width", "conductor&coplanar&!general", "the coplanar grounds' width")))) + (
    _GENERAL_POINT.format(p="points[].", c="") + _budget("points[].modes[]", "general")
    + _GENERAL_POINT.format(p="points[].smooth.", c="&rough") + _budget("points[].smooth.modes[]", "general&rough")
    + _budget("points[].modes.*", "!general") + _RL_EST.format(p="points[].", c="conductor", n="?")
    + _RL_EST.format(p="points[].smooth.", c="rough&general", n=""))

_SWEEP = """
schema            | str  |  | record |  | the result's format
vary              | obj  |  | input  |  | the varied quantities
vary.*            | num[] | um or 1 | input |  | this quantity's values; um, or 1 for er
entries           | list |  | value  |  | one entry per point
entries[]         | obj  |  | value  |  | one point
entries[].values  | obj  |  | input  |  | the varied quantities there
entries[].values.*| num  | um or 1 | input |  | this quantity's value
entries[].status  | done\\|failed\\|not_run |  | validity |  | whether the point was computed
entries[].result  | @result |  | value | done | the point's analysis
entries[].result  | null |  | value | !done | not computed
entries[].error   | obj  |  | validity | failed | what the point's analysis raised
entries[].error.type    | str |  | validity | failed | the error's type
entries[].error.message | str |  | validity | failed | its text
entries[].error   | null |  | validity | !failed | no error
warnings          | str[] |  | validity |  | what limits the sweep, in words
"""

_MAP = """
schema            | str  |  | record |  | the result's format
result            | @result |  | value |  | the analysis the maps belong to
modes             | obj  |  | value  |  | one map per mode, or per trace
modes.*           | obj  |  | value  |  | one map
modes.*.nodes     | array(2,f) | um | value |  | x and y of the nodes
modes.*.triangles | array(2,i) | 1 | value |  | the six nodes of each triangle
modes.*.er        | array(1,f) | 1 | value |  | the permittivity of each triangle
modes.*.potential | array(1,f) | V | value |  | the potential at the nodes for 1 V on the trace
modes.*.wall_part | array(1,f) | V | estimate |  | half the difference between grounded and flux-free walls
modes.*.field     | array(3,f) | V/m | value |  | Ex and Ey at each triangle's vertices
modes.*.symmetry  | even\\|odd? |  | assumption |  | the potential at -x: the same or opposite; null: the map is whole
"""

TABLES = {RESULT: _V0, LOSSY: _V1, SWEEP: _SWEEP, MAP: _MAP}


@functools.cache
def _rows(schema: str) -> tuple[dict, ...]:
    out = []
    for line in TABLES[schema].splitlines():
        if line.strip():
            cells = [c.strip().replace("\0", "|") for c in line.replace("\\|", "\0").split("|", 5)]
            kind = cells[1]
            out.append(dict(zip(("path", "type", "unit", "role", "when", "text"), [cells[0], kind, *cells[2:]])))
    return tuple(out)


def fields(schema: str) -> list[dict]:
    """The description of one result format ("result-v0", "result-v1", "sweep-v0" or "field-map-v0"), one entry per field."""
    if schema not in TABLES:
        raise InvalidInputError("schema", f"must be one of {', '.join(TABLES)}")
    return [dict(r) for r in _rows(schema)]


# ------------------------------------------------------------------------------------------------- the check
@dataclass
class _Node:
    """One field name's descriptions (`_rows` entries, each under its own condition) and the fields inside it."""

    rows: list[dict] = field(default_factory=list)
    inside: dict[str, _Node] = field(default_factory=dict)


@functools.cache
def _tree(schema: str) -> _Node:
    root = _Node()
    for r in _rows(schema):
        node = root
        for name in r["path"].replace("[]", ".[]").split("."):
            node = node.inside.setdefault(name, _Node())
        node.rows.append(r)
    return root


def _holds(when: str, facts: dict[str, bool]) -> bool:
    return all(facts.get(w.lstrip("!"), False) != w.startswith("!") for w in when.rstrip("?").split("&") if w)


def _facts(r: dict) -> dict[str, bool]:
    """Which conditions a result meets, each read from one place of the result."""
    def at(*keys):
        x = r
        for k in keys:
            x = x.get(k) if isinstance(x, dict) else None
        return x
    v0 = at("lossless") if r.get("schema") == LOSSY else r
    q, g = (v0.get(k) if isinstance(v0, dict) and isinstance(v0.get(k), dict) else {} for k in ("quality", "geometry_resolved"))
    general, coupled = "est_error_matrices" in q, at("coupled") is True
    family, note = at("family"), at("loss_model", "conductor")
    lines = general and "widths" in g
    coplanar = family in ("cpw", "gcpw")
    pair = coupled and not general
    return {"single": not coupled, "pair": pair, "general": general, "lines": lines, "two": coupled and not lines,
            "broadside": family == "broadside_sl", "two_widths": general and not lines and family != "broadside_sl",
            "coplanar": coplanar, "wide": coplanar and g.get("w_gnd") is None,
            "synthesis": at("synthesis") is not None, "wrapped": at("frequencies_hz") == [],
            "refined": at("settings", "mutual_refine") is True and pair and at("synthesis") is None,
            "conductor": isinstance(note, str) and not note.startswith("none"),
            "rough": isinstance(at("loss_model"), dict) and "roughness" in r["loss_model"]}


def _local(value: dict, node: str, facts: dict[str, bool]) -> dict[str, bool]:
    """``facts`` with those of one point, one material or one sweep entry."""
    if node == "point":
        done = value.get("l_matrix") is not None
        return {**facts, "has_l": done or not facts["conductor"], "solved": facts["conductor"] and done}
    if node == "material":
        return {**facts, "debye": value.get("model") == "wideband_debye"}
    return {**facts, "done": value.get("status") == "done", "failed": value.get("status") == "failed"}


_LOCAL = {"points[]": "point", "loss_model.dielectric.*": "material", "entries[]": "entry"}


def _fail(path: str, why: str) -> None:
    raise InvalidInputError(path or "result", why)


def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _list_of(test, n: int | None = None):
    return lambda x: isinstance(x, (list, tuple)) and (n is None or len(x) == n) and all(test(v) for v in x)


def _or_null(test):
    return lambda x: x is None or test(x)


def _array(dims: int, kinds: str):
    def test(x) -> bool:
        a = np.asarray(x) if isinstance(x, (list, np.ndarray)) else None
        return a is not None and a.ndim == dims and a.dtype.kind in kinds and bool(np.isfinite(a).all())
    return test


def _square(test, rows_null: bool = False):
    def ok(x) -> bool:
        if not isinstance(x, list) or not x:
            return False
        return all((v is None and rows_null) or (isinstance(v, list) and len(v) == len(x) and all(test(e) for e in v)) for v in x)
    return ok


_COMPLEX = _list_of(_number, 2)
_TESTS = {
    "num": _number, "int": lambda x: isinstance(x, int) and not isinstance(x, bool), "bool": lambda x: isinstance(x, bool),
    "str": lambda x: isinstance(x, str), "null": lambda x: x is None, "obj": lambda x: isinstance(x, dict),
    "list": lambda x: isinstance(x, list), "num[]": _list_of(_number), "str[]": _list_of(lambda x: isinstance(x, str)),
    "num~[]": _list_of(_or_null(_number)), "num[2]": _list_of(_number, 2), "cplx": _COMPLEX, "mat": _square(_number),
    "mat~": _square(_or_null(_number)), "mat~~": _square(_or_null(_number), rows_null=True), "cmat": _square(_COMPLEX),
    "array(1,f)": _array(1, "fiu"), "array(2,f)": _array(2, "fiu"), "array(3,f)": _array(3, "fiu"), "array(2,i)": _array(2, "iu"),
}
_NAMES = {"num": "a finite number", "int": "a whole number", "bool": "true or false", "str": "a text", "null": "null",
          "obj": "an object", "list": "a list", "num[]": "a list of numbers", "str[]": "a list of texts",
          "num~[]": "a list of numbers or nulls", "num[2]": "two numbers", "cplx": "a complex number [re, im]",
          "mat": "a square matrix of numbers", "mat~": "a square matrix of numbers or nulls",
          "mat~~": "a list of rows, each of numbers or null", "cmat": "a square matrix of complex numbers [re, im]"}


def _typed(value, kind: str, path: str) -> None:
    """``value`` is of the described type; a type of several is met by one of them."""
    null, plain_kind = kind.endswith("?"), kind.rstrip("?")
    if value is None and null:
        return
    if plain_kind in _TESTS:
        ok, wanted = _TESTS[plain_kind](value), _NAMES.get(plain_kind, "an array of numbers")
    else:
        parts = plain_kind.split("|")
        ok = any(_TESTS[p](value) if p in _TESTS else isinstance(value, str) and value == p for p in parts)
        wanted = " or ".join(_NAMES.get(p, repr(p)) for p in parts)
    if not ok:
        _fail(path, f"must be {wanted}{' or null' if null else ''}")


def _inside(value, node: _Node, facts: dict[str, bool], path: str, where: str) -> None:
    """The fields of ``value``, an object or a list that `_typed` has passed."""
    if where in _LOCAL and isinstance(value, dict):
        facts = _local(value, _LOCAL[where], facts)
    if isinstance(value, list):
        each = node.inside.get("[]")
        if each is not None:
            for i, v in enumerate(value):
                _field(v, each, facts, join(path, i), where + "[]")
        return
    if not isinstance(value, dict):
        return
    named = {k: [r for r in n.rows if _holds(r["when"], facts)] for k, n in node.inside.items()}
    for k, rows in named.items():
        if k not in ("*", "[]") and k not in value and any(not r["when"].endswith("?") for r in rows):
            _fail(join(path, k), "missing")
    for k, v in value.items():
        name = k if named.get(k) else "*" if named.get("*") and k not in node.inside else None
        if name is None:
            _fail(join(path, str(k)), "unknown field")
        _field(v, node.inside[name], facts, join(path, str(k)), f"{where}.{name}" if where else name)


def _field(value, node: _Node, facts: dict[str, bool], path: str, where: str) -> None:
    row = next(r for r in node.rows if _holds(r["when"], facts))
    if row["type"].startswith("@"):
        _result(value, row["type"][1:], path)
        return
    _typed(value, row["type"], path)
    _inside(value, node, facts, path, where)


def _result(value, wanted: str, path: str) -> None:
    allowed = {"result": (RESULT, LOSSY), "any": tuple(TABLES)}.get(wanted, (wanted,))
    if not isinstance(value, dict):
        _fail(path, "must be an object")
    schema = value.get("schema")
    if schema not in allowed:
        _fail(join(path, "schema"), f"must be {' or '.join(repr(a) for a in allowed)}")
    _inside(value, _tree(schema), _facts(value) if schema in (RESULT, LOSSY) else {}, path, "")
    if schema in (RESULT, LOSSY):
        _sizes(value, path)
    elif schema == MAP:
        _map_sizes(value, path)
    else:
        for i, e in enumerate(value["entries"]):
            _names(e["values"], value["vary"], join(path, f"entries[{i}].values"))


def _names(given: dict, wanted, path: str) -> None:
    """The entries of an object whose names the rest of the result fixes."""
    for k in given:
        if k not in wanted:
            _fail(join(path, str(k)), "unknown field")
    for k in wanted:
        if k not in given:
            _fail(join(path, str(k)), "missing")


def _outputs_of(facts: dict[str, bool], n: int) -> list[str]:
    """The outputs that have an estimate and a convergence flag."""
    if facts["single"]:
        return ["z0", "eps_eff"]
    delays = ("delay_{}_s_per_m", "delay_{}_ps_per_mm")
    if facts["general"]:
        return [*(("z_diff", "z_comm") if n == 2 else ()),
                *(x.format(k) for k in range(1, n + 1) for x in ("eps_eff_{}", *delays))]
    return ["z_odd", "z_even", "z_diff", "z_comm", *(x.format(m) for m in ("odd", "even") for x in ("eps_eff_{}", *delays))]


def _sizes(r: dict, path: str) -> None:
    """Every matrix has one row per trace, every list by trace, mode or frequency one entry, and every object by name the
    names that the rest of the result fixes."""
    facts, q, g = _facts(r), r["quality"], r["geometry_resolved"]
    n = len(g["widths"]) if "widths" in g else 2 if r["coupled"] else 1
    for k in ("est_error_by_output", "converged_by_output"):
        _names(q[k], _outputs_of(facts, n), join(path, f"quality.{k}"))
    if "w_gnd_final" in g:
        parts = ({"line"},) if facts["single"] else ({"odd", "even"}, {"full"})
        if set(g["w_gnd_final"]) not in parts:
            _names(g["w_gnd_final"], parts[0], join(path, "geometry_resolved.w_gnd_final"))
    rows = {f"quality.est_error_matrices.{k}": v for k, v in q.get("est_error_matrices", {}).items()}
    if r["schema"] == RESULT:
        rows.update({f"outputs.{k}": r["outputs"][k] for k in ("c_matrix", "l_matrix", "zc_matrix", "modes")
                     if r["outputs"].get(k) is not None})
        if r["synthesis"] is not None and len(r["synthesis"]["target"]) != 1:
            _fail(join(path, "synthesis.target"), "must hold one target")
        if "tolerance" in r:
            t = r["tolerance"]
            if r["settings"]["preset"] == "product":
                _names(r["settings"]["budget"], ("max_nodes", "max_iterations", "time_s", "band_time_s"),
                       join(path, "settings.budget"))
            for k in ("sensitivities", "contributions"):
                _names(t[k], t["inputs"], join(path, f"tolerance.{k}"))
            for k in ("min", "max"):
                _names(t["corners"][k], t["inputs"], join(path, f"tolerance.corners.{k}"))
    else:
        if r["n_conductors"] != n:
            _fail(join(path, "n_conductors"), f"must be {n}, the number of traces")
        _lossy_sizes(r, facts, n, path, rows)
    for k, v in rows.items():
        if len(v) != n:
            _fail(join(path, k), f"must have {n} rows, one per trace")


def _lossy_sizes(r: dict, facts: dict[str, bool], n: int, path: str, rows: dict) -> None:
    if len(r["points"]) != len(r["frequencies_hz"]):
        _fail(join(path, "points"), "must hold one entry per frequency")
    model = r["loss_model"] or {}
    record = model.get("roughness") or {}
    if record:
        where = join(path, "loss_model.roughness")
        second = SECOND_MOVES if facts["broadside"] else ()
        for i, m in enumerate((record["sections"] or {"moves_um": []})["moves_um"]):
            _names(m, (*MOVES, *second), f"{where}.sections.moves_um[{i}]")
        _names(record["dc_copper_area"], ("traces", "return", *(("grounds",) if facts["coplanar"] else ())), f"{where}.dc_copper_area")
        _names(record["range_against_references_pct"], RANGES, f"{where}.range_against_references_pct")
        for k, v in RANGES.items():
            _names(record["range_against_references_pct"][k], v, f"{where}.range_against_references_pct.{k}")
        corners = {c["vertex"] for c in (record["corner_term"] or {"corners": []})["corners"]}
        _names({k: 0 for c in (record["corner_term"] or {"corners": []})["corners"] for k in c["faces"] if k is not None
                and k not in record["faces"]}, (), f"{where}.faces (named by corner_term.corners)")
    jump = (r.get("conductor_bands") or {}).get("jump")
    if jump is not None:
        k = range(1, n + 1)
        whole = facts["general"] or facts["broadside"]  # solved on the whole section: one name per excitation
        _names(jump, ("single",) if n == 1 else ("odd", "even") if not whole else (
            *(f"line_{a}" for a in k), *(("even", "odd") if n == 2 else (f"{a}{x}{b}" for a in k for b in k if a < b for x in "+-"))),
            join(path, "conductor_bands.jump"))
    f = r["frequencies_hz"]
    if (facts["conductor"] and f and min(f) < BAND_EDGE_HZ < max(f) and r["settings"].get("one_mesh") is not True
            and "conductor_bands" not in r):
        _fail(join(path, "conductor_bands"), "missing")
    for i, p in enumerate(r["points"]):
        at = join(path, f"points[{i}]")
        rows.update({f"points[{i}].{k}": p[k] for k in ("r_matrix", "l_matrix", "g_matrix", "c_matrix", "zc_matrix")
                     if p.get(k) is not None})
        for k in ("est", "rl_est", "rl_trunc", "smooth"):
            rows.update({f"points[{i}].{k}.{a}": v for a, v in (p.get(k) or {}).items()
                         if isinstance(v, list) and a not in ("z_diff", "z_comm")})
        _names(p["dielectric"], model.get("dielectric", {}), f"{at}.dielectric")
        if facts["general"]:
            if len(p["modes"]) != n:
                _fail(f"{at}.modes", f"must hold {n} modes")
        else:
            _names(p["modes"], ("single",) if n == 1 else ("odd", "even"), f"{at}.modes")
        if record:
            for where, m in ([(at, p)] if facts["general"] else [(f"{at}.modes.{k}", m) for k, m in p["modes"].items()]):
                if m["corner"] is not None:
                    _names(m["corner"]["s"], corners, f"{where}.corner.s")


def _map_sizes(r: dict, path: str) -> None:
    line = r["result"]
    facts, g = _facts(line), line["geometry_resolved"]
    n = len(g["widths"]) if "widths" in g else 2
    if facts["single"]:
        names = ["single"]
    elif facts["pair"] and not facts["broadside"]:
        names = ["odd", "even"]
    else:  # solved whole: one map per trace
        names = [f"line_{k + 1}" for k in range(n)]
    _names(r["modes"], names, join(path, "modes"))
    for name, m in r["modes"].items():
        n, t = len(m["nodes"]), len(m["triangles"])
        for k, shape in (("nodes", (n, 2)), ("triangles", (t, 6)), ("er", (t,)), ("potential", (n,)), ("wall_part", (n,)),
                         ("field", (t, 3, 2))):
            if np.shape(m[k]) != shape:
                _fail(join(path, f"modes.{name}.{k}"), f"must have the shape {shape}")


def check(result: dict) -> None:
    """Raise `InvalidInputError`, with the field's path, unless ``result`` holds exactly the fields of its format, each of its
    type. The result is not changed."""
    _result(result, "any", "")
