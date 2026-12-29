"""The calls agree with one another, and wrong inputs are refused."""

import pytest

import cuzo
from boards import CORE, FR4, LINE, MICROSTRIP, PAIR, PATIENT
from cuzo import record, schema

F = [1e8, 1e9, 1e10]


def test_the_short_and_the_long_form_are_one_call():
    long = {"schema": "structure-v0", **LINE, "solve": {"mode": "analyze", "frequencies_hz": F}}
    r = cuzo.analyze({"schema": "stackup-v0", **MICROSTRIP}, long, PATIENT)
    assert cuzo.analyze(MICROSTRIP, LINE, PATIENT, frequencies_hz=F) == r
    ask = {"target": {"z0": 50}, "vary": "w"}
    s = cuzo.synthesize(MICROSTRIP, {**LINE, "solve": {"mode": "synthesize", **ask}}, PATIENT)
    assert cuzo.synthesize(MICROSTRIP, LINE, PATIENT, **ask) == s


@pytest.mark.parametrize("line, target, output", [(LINE, {"z0": 50}, "z0"), (PAIR, {"zdiff": 90}, "z_diff")])
def test_a_found_width_meets_its_target(line, target, output):
    found = cuzo.synthesize(MICROSTRIP, line, PATIENT, target=target, vary="w")["synthesis"]
    again = cuzo.analyze(MICROSTRIP, {**line, "w": found["value"]}, {**PATIENT, "preset": "fine"})
    assert found["converged"] and again["outputs"][output] == pytest.approx(next(iter(target.values())), rel=2e-3)


def test_the_tolerance_band_holds_its_corners():
    dw, dh = 20, 15
    band = cuzo.analyze(MICROSTRIP, {**LINE, "tolerances": {"w": dw, "h": dh}}, PATIENT)["tolerance"]["band"]
    corners = [cuzo.analyze({"layers": [MICROSTRIP["layers"][0], {**CORE, "thickness": CORE["thickness"] + a}, MICROSTRIP["layers"][2]]},
                            {**LINE, "w": LINE["w"] + b}, PATIENT)["outputs"]["z0"] for a, b in ((-dh, dw), (dh, -dw))]
    assert [band["min"], band["max"]] == pytest.approx(corners, abs=0.1)


def test_a_sweep_is_its_single_calls():
    entries = cuzo.sweep(MICROSTRIP, LINE, {"w": [300, 400]}, PATIENT)["entries"]
    assert [e["result"] for e in entries] == [cuzo.analyze(MICROSTRIP, {**LINE, "w": w}, PATIENT) for w in (300, 400)]


def test_the_losses_add_up():
    rough = {"roughness": {"model": "gradient", "rq": 0.5, "level": "mean_surface"}}
    layers = [{**x, **rough} if x["kind"] == "copper" else x for x in MICROSTRIP["layers"]]
    smooth, matte = (cuzo.analyze({"layers": x}, LINE, PATIENT, frequencies_hz=F)["points"] for x in (MICROSTRIP["layers"], layers))
    for a, b in zip(smooth, matte, strict=True):
        loss = b["modes"]["single"]["loss_budget"]
        parts = [loss[k + "_db_per_m"] for k in ("dielectric", "conductor", "roughness")]
        assert min(parts) >= 0 and sum(parts) == pytest.approx(loss["total_db_per_m"], rel=1e-9)
        assert loss["total_db_per_m"] >= a["modes"]["single"]["loss_budget"]["total_db_per_m"]


def test_a_saved_result_is_solved_again(tmp_path):
    r = cuzo.analyze(MICROSTRIP, LINE, PATIENT, frequencies_hz=F)
    path = record.save(record.make(r, MICROSTRIP, LINE, PATIENT, frequencies_hz=F), tmp_path / "r.json")
    assert record.verify(record.load(path))["answer"] == "identical"
    path.write_text(path.read_text(encoding="utf-8").replace('"w": 370', '"w": 371'), encoding="utf-8")
    with pytest.raises(cuzo.errors.InvalidInputError):
        record.load(path)


def test_every_result_has_the_fields_it_is_described_with():
    for r in (cuzo.analyze(MICROSTRIP, LINE, PATIENT), cuzo.analyze(MICROSTRIP, PAIR, PATIENT, frequencies_hz=F),
              cuzo.analyze(MICROSTRIP, {**PAIR, "w2": 300}, PATIENT)):
        schema.check(r)
        with pytest.raises(cuzo.errors.CuzoError):
            schema.check({**r, "quality": {k: v for k, v in r["quality"].items() if k != "converged"}})


def test_the_input_check_names_a_mixed_up_unit():
    assert {w["kind"] for w in cuzo.check_input(MICROSTRIP, LINE, frequencies_hz=F)["warnings"]} == {"missing"}  # no roughness is given
    fields = {w["field"] for w in cuzo.check_input(MICROSTRIP, {**LINE, "w": 0.37}, frequencies_hz=[1, 10])["warnings"]}
    assert "structure.w" in fields and any("frequencies_hz" in f for f in fields)


def test_copper_conducts_less_when_warm():
    at_20, at_85 = cuzo.copper_conductivity(20), cuzo.copper_conductivity(85)
    assert at_20 == pytest.approx(5.8e7, rel=0.01) and 0.75 < at_85 / at_20 < 0.85


@pytest.mark.parametrize("line, field", [({**LINE, "width": 370}, "structure"), ({**LINE, "w": -1}, "structure.w"),
                                         ({**LINE, "signal_layer": "bottom"}, "structure.signal_layer")])
def test_a_wrong_input_names_its_field(line, field):
    with pytest.raises(cuzo.errors.InvalidInputError) as error:
        cuzo.analyze(MICROSTRIP, line)
    assert error.value.path == field


def test_a_target_out_of_reach_names_what_can_be_reached():
    with pytest.raises(cuzo.errors.TargetUnreachableError) as error:
        cuzo.synthesize(MICROSTRIP, LINE, PATIENT, target={"z0": 150}, vary="w", range=[100, 800])
    low, high = error.value.reachable
    ends = [cuzo.analyze(MICROSTRIP, {**LINE, "w": w}, PATIENT)["outputs"]["z0"] for w in (800, 100)]
    assert [low, high] == pytest.approx(ends, rel=2e-3)


def test_εr_raises_the_capacitance_only():
    plain = {**MICROSTRIP, "layers": [MICROSTRIP["layers"][0], {**CORE, "material": {**FR4, "er": 1.0}}, MICROSTRIP["layers"][2]]}
    a, b = cuzo.analyze(plain, LINE, PATIENT)["outputs"], cuzo.analyze(MICROSTRIP, LINE, PATIENT)["outputs"]
    assert a["eps_eff"] == pytest.approx(1.0, abs=1e-9)
    assert b["z0"] * b["eps_eff"] ** 0.5 == pytest.approx(a["z0"], rel=1e-3)
