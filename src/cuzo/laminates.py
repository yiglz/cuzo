"""The laminate library: printed Dk and Df of named laminate constructions, used in place of typed er and df.

The user supplies the record, a JSON file with the values their laminate maker prints. `load` reads and checks it, and
the calls take it as an argument; nothing is kept between calls:

    record = cuzo.laminates.load("my_laminates.json")
    result = cuzo.analyze(stackup, structure, laminates=record)

A lossy `analyze()` call's dielectric slab `material`, or a copper layer's `fill` material, then names a construction of
the record instead of giving `er`, `er_freq`, `df` and `df_freq`:
``"material": {"library": {"product": "EX-1", "construction": "core 0.2 mm"}}``. The reference is resolved at one point,
before anything else reads the stackup (`resolve`): `er` = the construction's Dk printed at 10 GHz, `er_freq` = 10 GHz,
`df` = its Df printed at 10 GHz, `df_freq` = 10 GHz; the numbers are the record's, bit for bit. From there the call is
the same call as with those numbers typed in. `model` and `name` stay the user's. The result carries the construction's
printed fields and its document, and `input_hash` covers both.

**The record's format**, version ``laminates-v1`` (an invented example)::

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

Every text field is a non-empty string; an unknown field is refused.

- The record: `version`, `documents` and `products`. Optional: `retrieved`, `names`, `rule`, `transcription` (texts).
- `documents.<id>`: `maker`, `title`, `revision` and `date_printed`, as printed. Optional texts: `url`, `retrieved` (the
  date the file was read), `sha256` (the file's checksum), `stated_nearby` (what the document says of its values),
  `unit_check`, `rendered_check`; optional lists of texts: `headings_printed`, `frequencies_printed`, `notes`; `pages`, a
  list of page numbers; `units_used`, an object of texts.
- `products.<product>`: `constructions`. Optional: `maker`.
- `constructions.<id>`: `kind` (such as core or prepreg); `document`, an id of `documents`; `printed`, an object of texts
  with the construction as printed (glass style, resin content, thickness), empty when nothing is printed; `values`, a
  list. Optional: `notes`, a list of texts; `er_freq_choice`.
- One of `values`: `parameter`, "Dk", "Df", "Dk (process)" or "Dk (design)"; `value_printed`, the printed text, and
  `value`, the number it starts with ("5.00 ± 0.05" is 5.0); `unit`, "1"; `f_hz`, the frequency in Hz, or ``[low, high]``
  for a value printed for a band; `frequency_printed`; `method`, the measurement method as printed; `place`, where in the
  document. Optional: `document` (the construction's), `construction_text`, `note`. Where `frequency_printed` holds
  numbers with a unit of frequency ("10 GHz", "8 to 40 GHz", "1, 5, 10 GHz"), one of them must be `f_hz`.
- `er_freq_choice`: for a Dk printed for a band that contains 10 GHz, ``{"f_hz": 1e10, "text": "..."}``. It states that
  10 GHz is a choice inside the band; the result carries the text.

A construction is usable when it has exactly one Dk and one Df at 10 GHz. Its values at other frequencies are reported
beside the model's in the result.

**No conversion:** `CONVERSIONS` is empty. Reading a printed number, a printed frequency in Hz and the number before a
printed "±" are transcription, not conversions.

Public: `load(path)`, `products(record)`, `constructions(record, product)`. Internal: `check`, `resolve`,
`with_entries`, `refuse_reference`, `result_record`. No module state, and a record given is never changed.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
import sys
from collections.abc import Callable
from typing import Any

from cuzo.errors import InvalidInputError

VERSION = "laminates-v1"  # the record's format
F_10GHZ = 10e9  # the frequency a library material resolves at: the 10 GHz value where printed
CONVERSIONS: tuple[str, ...] = ()  # conversions applied to a printed value: none
LIBRARY_KEYS = ("product", "construction")
TYPED_KEYS = ("er", "er_freq", "df", "df_freq")  # what a library reference replaces
PRINTED = "printed"  # er_freq_basis of a Dk printed at 10 GHz
PARAMETERS = ("Dk", "Df", "Dk (process)", "Dk (design)")
# the refusals where a reference is not accepted: self-contained, saying what to do instead
LOSSLESS_REFUSAL = ("a laminate-library material is accepted only in a lossy analysis (structure.solve.frequencies_hz); "
                    "give er (and df) for this material instead, or ask for frequencies")
BAND_REFUSAL = ("a laminate-library material is not accepted with a tolerance band, which is computed only by a lossless "
                "analysis; give er (and df) for this material instead")
SYNTHESIS_REFUSAL = ("synthesis is lossless and does not accept a laminate-library material; give er (and df) for this "
                     "material instead")
NO_RECORD = ("this material names a laminate construction, and the call was given no laminate record; pass one as "
             "laminates=cuzo.laminates.load(path), or give er and df for this material")
# the frequencies a text names: 10 GHz; 2.5 or 2,5 GHz; 10 000 or 10,000 MHz; 1e10 Hz; a band 8 to 40 GHz; a list 1, 5, 10 GHz
_UNITS = {"hz": 0, "khz": 3, "mhz": 6, "ghz": 9, "thz": 12}  # powers of ten
_HZ = r"([kMGTkmgt]?[Hh][Zz])"
_THOUSANDS = r"\d{1,3}(?:[ ,]\d{3})+(?![\d.])"
_AMOUNT = rf"(?:{_THOUSANDS}|\d+(?:[.,]\d+)?(?:[eE][+-]?\d+)?)"
_BAND = re.compile(rf"({_AMOUNT})\s*(?:to|-|–)\s*({_AMOUNT})")
_AMOUNTS = re.compile(rf"(?<![\d^.])({_AMOUNT}(?:\s*(?:,|;|/|and|&|to|-|–)\s*{_AMOUNT})*)\s*{_HZ}\b")
_PLUS_MINUS = re.compile(rf"±\s*{_AMOUNT}\s*(?:{_HZ}\b)?")
_UNIT_TWICE = re.compile(rf"({_AMOUNT})\s*{_HZ}\s*(to|-|–)\s*({_AMOUNT})\s*\2\b")
_NUMBER = re.compile(r"\s*((?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")  # the number a printed value starts with


def load(path: str | os.PathLike) -> dict:
    """Read the record at ``path`` (JSON, UTF-8) and check it (`check`). Raises InvalidInputError for a file that cannot
    be read, is not JSON, repeats a key, or is not a record of this format."""
    if not isinstance(path, (str, os.PathLike)):
        raise InvalidInputError("laminates", "the record's path must be a string or a path")

    def unique(pairs: list[tuple[str, Any]]) -> dict:
        out: dict = {}
        for k, v in pairs:
            if k in out:
                raise InvalidInputError("laminates", f"the record repeats the key {k!r}")
            out[k] = v
        return out

    try:
        with open(path, encoding="utf-8-sig") as f:
            record = json.load(f, object_pairs_hook=unique)
    except OSError as exc:
        raise InvalidInputError("laminates", f"the record cannot be read: {exc}") from exc
    except (ValueError, RecursionError) as exc:  # not UTF-8, or not JSON
        raise InvalidInputError("laminates", f"the record is not valid JSON: {exc}") from exc
    check(record)
    return record


def products(record: dict) -> list[str]:
    """The record's products, in the record's order."""
    check(record)
    return list(record["products"])


def constructions(record: dict, product: str) -> list[str]:
    """The construction ids of ``product``, in the record's order. Raises InvalidInputError for an unknown product."""
    check(record)
    rec = record["products"]
    if not isinstance(product, str) or product not in rec:
        raise InvalidInputError("product", f"unknown laminate product {product!r}; the record's products: "
                                f"{', '.join(rec)}")
    return list(rec[product]["constructions"])


# ---- the record's check: one function per kind of field, each raising InvalidInputError with the field's path -----------
def _text(x: Any, path: str) -> None:
    if not isinstance(x, str) or not x.strip():
        raise InvalidInputError(path, "must be a non-empty string")


def _texts(x: Any, path: str) -> None:
    if not isinstance(x, list):
        raise InvalidInputError(path, "must be a list of strings")
    for i, v in enumerate(x):
        _text(v, f"{path}[{i}]")


def _text_map(x: Any, path: str) -> None:
    for k, v in _mapping(x, path).items():
        _text(v, f"{path}[{k!r}]")


def _pages(x: Any, path: str) -> None:
    if not isinstance(x, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in x):
        raise InvalidInputError(path, "must be a list of page numbers")


def _mapping(x: Any, path: str) -> dict:
    if not isinstance(x, dict):
        raise InvalidInputError(path, "must be an object")
    for k in x:
        _text(k, f"{path} (a key)")
    return x


def _is_number(x: Any) -> bool:
    """A finite JSON number (NaN, infinity and an integer beyond a float's range are not)."""
    return isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) <= sys.float_info.max


def _positive(x: Any, path: str) -> float:
    """A finite number above zero."""
    if not _is_number(x) or x <= 0:
        raise InvalidInputError(path, "must be a number above 0")
    return x


def _fields(x: Any, path: str, required: dict, optional: dict) -> dict:
    """``x`` is an object with every field of ``required`` and no field outside the two; each field's own check is run
    where it has one."""
    _mapping(x, path)
    for k in x:
        if k not in required and k not in optional:
            raise InvalidInputError(f"{path}.{k}", f"unknown field; the fields here are {', '.join([*required, *optional])}")
    for k in required:
        if k not in x:
            raise InvalidInputError(f"{path}.{k}", "missing")
    for k, v in x.items():
        test = required[k] if k in required else optional[k]
        if test is not None:
            test(v, f"{path}.{k}")
    return x


_RECORD = ({"version": _text, "documents": _mapping, "products": _mapping},
           {"retrieved": _text, "names": _text, "rule": _text, "transcription": _text})
_DOCUMENT = ({"maker": _text, "title": _text, "revision": _text, "date_printed": _text},
             {"url": _text, "retrieved": _text, "sha256": _text, "stated_nearby": _text, "pages": _pages,
              "headings_printed": _texts, "frequencies_printed": _texts, "units_used": _text_map, "unit_check": _text,
              "rendered_check": _text, "notes": _texts})
_PRODUCT = ({"constructions": _mapping}, {"maker": _text})
_CONSTRUCTION = ({"kind": _text, "document": _text, "printed": _text_map, "values": None},
                 {"notes": _texts, "er_freq_choice": None})
_CHOICE = ({"f_hz": _positive, "text": _text}, {})
_VALUE = ({"parameter": _text, "value_printed": _text, "value": None, "unit": _text, "f_hz": None,
           "frequency_printed": _text, "method": _text, "place": _text},
          {"document": _text, "construction_text": _text, "note": _text})


def check(record: Any) -> None:
    """Check a whole record against the format (the module's text describes it). Raises InvalidInputError with the path of
    the first field at fault."""
    if not isinstance(record, dict):
        raise InvalidInputError("laminates", "must be a laminate record as cuzo.laminates.load(path) returns it")
    if record.get("version") != VERSION:  # first: another version may have other fields
        raise InvalidInputError("laminates.version", f"must be {VERSION!r}, the record format this version reads; got "
                                f"{record.get('version')!r}")
    _fields(record, "laminates", *_RECORD)
    for did, d in record["documents"].items():
        _fields(d, f"laminates.documents[{did!r}]", *_DOCUMENT)
    for pid, p in record["products"].items():
        pp = f"laminates.products[{pid!r}]"
        _fields(p, pp, *_PRODUCT)
        for cid, c in p["constructions"].items():
            cp = f"{pp}.constructions[{cid!r}]"
            _fields(c, cp, *_CONSTRUCTION)
            if c["document"] not in record["documents"]:
                raise InvalidInputError(f"{cp}.document", f"{c['document']!r} is not one of the record's documents")
            if "er_freq_choice" in c:
                _fields(c["er_freq_choice"], f"{cp}.er_freq_choice", *_CHOICE)
                if c["er_freq_choice"]["f_hz"] != F_10GHZ:
                    raise InvalidInputError(f"{cp}.er_freq_choice.f_hz", "must be 1e10: a library material is used at 10 GHz")
            if not isinstance(c["values"], list):
                raise InvalidInputError(f"{cp}.values", "must be a list")
            for i, v in enumerate(c["values"]):
                _check_value(v, f"{cp}.values[{i}]", c["document"])


def _check_value(v: Any, path: str, document: str) -> None:
    """One printed value: its fields, its frequency or band, and ``value`` equal to the number its printed text starts
    with."""
    _fields(v, path, *_VALUE)
    if v["parameter"] not in PARAMETERS:
        raise InvalidInputError(f"{path}.parameter", f"must be one of {', '.join(PARAMETERS)}")
    if v["unit"] != "1":
        raise InvalidInputError(f"{path}.unit", "must be \"1\": Dk and Df are ratios")
    if v.get("document", document) != document:
        raise InvalidInputError(f"{path}.document", "must be the construction's document")
    f = v["f_hz"]
    if isinstance(f, list):
        if len(f) != 2 or _positive(f[0], f"{path}.f_hz[0]") >= _positive(f[1], f"{path}.f_hz[1]"):
            raise InvalidInputError(f"{path}.f_hz", "a band must be [low, high] in Hz")
    else:
        _positive(f, f"{path}.f_hz")
    read = _frequencies(v["frequency_printed"])
    if read and not any(_same_frequency(f, x) for x in read):
        raise InvalidInputError(f"{path}.f_hz", f"{f!r} is not the printed frequency: {v['frequency_printed']!r} reads "
                                f"{' or '.join(repr(x) for x in read)} Hz")
    x = v["value"]
    if not _is_number(x):
        raise InvalidInputError(f"{path}.value", "must be a number")
    m = _NUMBER.match(v["value_printed"])
    if m is None:
        raise InvalidInputError(f"{path}.value_printed", f"must start with the printed number; got {v['value_printed']!r}")
    if float(m.group(1)) != x:
        raise InvalidInputError(f"{path}.value", f"{x!r} is not the printed number: {v['value_printed']!r} starts with "
                                f"{m.group(1)}")


def _frequencies(text: str) -> list[float | list[float]]:
    """The frequencies (Hz) and bands ([low, high]) that a printed text names; none where no number has a unit of frequency."""
    def hz(x: str, scale: int) -> float:
        plain_number = re.sub("[ ,]", "", x) if re.fullmatch(_THOUSANDS, x) else x.replace(",", ".")
        return float(plain_number) * 10.0 ** scale

    out: list[float | list[float]] = []
    for m in _AMOUNTS.finditer(_UNIT_TWICE.sub(r"\1 \3 \4 \2", _PLUS_MINUS.sub("", text))):
        scale = _UNITS[m.group(2).lower()]
        out += [[hz(a, scale), hz(b, scale)] for a, b in _BAND.findall(m.group(1))]
        out += [hz(x, scale) for x in re.findall(_AMOUNT, _BAND.sub("", m.group(1)))]
    return out


def _same_frequency(a: float | list[float], b: float | list[float]) -> bool:
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and all(map(_same_frequency, a, b))
    return math.isclose(a, b, rel_tol=1e-9)  # the decimal text's rounding


def _materials(stackup: Any) -> list[tuple[str, str, str, dict, dict]]:
    """(path, key, layer kind, material dict, raw layer) of every material dict of a stackup that is well formed enough
    to be walked; anything else is left to the stackup's own validation."""
    out = []
    layers = stackup.get("layers") if isinstance(stackup, dict) else None
    if not isinstance(layers, list):
        return out
    for i, d in enumerate(layers):
        if not isinstance(d, dict):
            continue
        lid = d.get("id")
        if d.get("kind") in ("dielectric", "mask") and isinstance(d.get("material"), dict):
            out.append((f"stackup.layers[{i}].material", str(lid), d["kind"], d["material"], d))
        if d.get("kind") == "copper" and isinstance(d.get("fill"), dict):
            out.append((f"stackup.layers[{i}].fill", f"{lid}.fill", "copper", d["fill"], d))
    return out


def _construction(record: dict, lp: str, product: str, cid: str) -> dict:
    """The record's entry of ``product`` / ``cid``. Refused: an unknown product; an unknown construction (a bare product
    id names the product's choices; otherwise the message says how to list the ids)."""
    if product not in record["products"]:
        raise InvalidInputError(f"{lp}.product", f"unknown laminate product {product!r}; the library's products "
                                "are listed by cuzo.laminates.products(record)")
    cons = record["products"][product]["constructions"]
    if cid not in cons:
        if cid == product:
            raise InvalidInputError(f"{lp}.construction", f"{cid!r} names the product, not a construction; choose "
                                    f"one of {', '.join(repr(c) for c in cons)}")
        raise InvalidInputError(f"{lp}.construction", f"{cid!r} is not a construction of {product!r} in the "
                                f"laminate library; its construction ids are listed by "
                                f"cuzo.laminates.constructions(record, {product!r})")
    return cons[cid]


def _printed_values(c: dict, lp: str, product: str, cid: str) -> str:
    """What the record prints for a construction, labelled as the record's: its Dk and Df at 10 GHz, or for a design-Dk
    construction the design Dk with its printed band and the 10 GHz Df; the printed strings only, nothing computed.
    "" when the entry has no such pair (the refusal then stays as it is)."""
    try:
        dk, df = _value_at(c, "Dk", lp, product, cid), _value_at(c, "Df", lp, product, cid)
    except InvalidInputError:
        return ""
    label = {"Dk (process)": "process Dk", "Dk (design)": "design Dk"}.get(dk["parameter"], dk["parameter"])
    at = "for" if isinstance(dk["f_hz"], list) else "at"
    return (f". The laminate library records for {product!r} {cid!r}, as printed: {label} {dk['value_printed']} {at} "
            f"{dk['frequency_printed']} and Df {df['value_printed']} at {df['frequency_printed']}")


def refuse_reference(stackup: Any, reason: str, record: dict | None = None) -> None:
    """Raise InvalidInputError at the first library reference of ``stackup`` (a call that does not accept one). With a
    ``record``, when the reference names one of its constructions, the message adds what the record prints for it; an
    unknown product or construction raises that refusal instead, since it names the fault."""
    for path, _key, _kind, m, _d in _materials(stackup):
        if "library" not in m:
            continue
        lp, lib = f"{path}.library", m["library"]
        if record is None or not (isinstance(lib, dict) and all(isinstance(lib.get(k), str) for k in LIBRARY_KEYS)):
            raise InvalidInputError(lp, reason)
        check(record)
        c = _construction(record, lp, lib["product"], lib["construction"])
        raise InvalidInputError(lp, reason + _printed_values(c, lp, lib["product"], lib["construction"]))


def _value_at(c: dict, parameter: str, path: str, product: str, cid: str) -> dict:
    """The construction's value of ``parameter`` ("Dk" or "Df") printed at 10 GHz; for a design-Dk construction the
    band Dk that contains it (its stated choice). No fallback: a missing value is refused."""
    vals = [v for v in c["values"] if v["parameter"].startswith(parameter)]
    at = [v for v in vals if v["f_hz"] == F_10GHZ]
    if parameter == "Dk" and not at and "er_freq_choice" in c:
        at = [v for v in vals if isinstance(v["f_hz"], list) and v["f_hz"][0] <= F_10GHZ <= v["f_hz"][1]]
    if len(at) != 1:
        raise InvalidInputError(path, f"the laminate library's entry {product!r} / {cid!r} has no single {parameter} "
                                "printed at 10 GHz, so it cannot be used; give er and df for this material instead")
    return at[0]


def resolve(stackup: Any, record: dict | None = None) -> tuple[Any, dict[str, dict]]:
    """Replace every library reference by the 10 GHz numbers of ``record``. Returns (the stackup to analyse, the
    references by material key: the layer id, or "<copper layer id>.fill"). Without a reference: ``(stackup, {})``, the
    same object, so nothing downstream sees a difference, and the record is not looked at. Refusals (InvalidInputError
    with the field path): no record; a record that is not of the format (`check`); an unknown key inside `library`; an
    unknown product; an unknown construction (a bare product id names the product's choices); a reference together with
    er, er_freq, df or df_freq; a reference on a solder mask; an entry without its 10 GHz values."""
    found = [x for x in _materials(stackup) if "library" in x[3]]
    if not found:
        return stackup, {}
    if record is not None:
        check(record)
    out = copy.deepcopy(stackup)
    refs: dict[str, dict] = {}
    for path, key, kind, m, d in found:
        lp = f"{path}.library"
        lib = m["library"]
        if not isinstance(lib, dict):
            raise InvalidInputError(lp, "must be an object with 'product' and 'construction'")
        for k in lib:
            if k not in LIBRARY_KEYS:
                raise InvalidInputError(f"{lp}.{k}", "unknown field; a library reference has only 'product' and "
                                        "'construction'")
        for k in LIBRARY_KEYS:
            if not isinstance(lib.get(k), str):
                raise InvalidInputError(f"{lp}.{k}", "must be a string")
        if kind == "mask":
            raise InvalidInputError(lp, "the laminate library has no solder-mask entries; give the mask's er (and df)")
        for k in TYPED_KEYS:
            if k in m:
                raise InvalidInputError(f"{path}.{k}", "given together with 'library': a library material takes er and "
                                        "df (and their frequencies, 10 GHz) from the library; give either 'library' or "
                                        "the numbers")
        if record is None:
            raise InvalidInputError(lp, NO_RECORD)
        product, cid = lib["product"], lib["construction"]
        c = _construction(record, lp, product, cid)
        dk, df = _value_at(c, "Dk", lp, product, cid), _value_at(c, "Df", lp, product, cid)
        target = out["layers"][int(path.split("[")[1].split("]")[0])]
        target_key = "material" if path.endswith(".material") else "fill"
        target[target_key] = {**{k: v for k, v in m.items() if k != "library"},
                              "er": dk["value"], "er_freq": F_10GHZ, "df": df["value"], "df_freq": F_10GHZ}
        refs[key] = {"product": product, "construction": cid, "entry": c, "dk": dk, "df": df,
                     "document": record["documents"][c["document"]],
                     "layer": {"id": d.get("id"), "kind": "fill" if target_key == "fill" else kind,
                               "subtype": d.get("subtype"), "thickness_um": d.get("thickness")}}
    return out, refs


def with_entries(stackup: Any, refs: dict[str, dict]) -> Any:
    """The stackup to hash: ``stackup`` as given, each library reference joined by the construction and the document it
    resolved to, so that two records that differ in a construction a call uses give two hashes. Without a reference, the
    same object."""
    if not refs:
        return stackup
    out = copy.deepcopy(stackup)
    for _path, key, _kind, m, _d in _materials(out):
        if "library" in m:
            m["library"] = {**m["library"], "entry": refs[key]["entry"], "document": refs[key]["document"]}
    return out


def result_record(ref: dict, at: Callable[[float], tuple[float, float]]) -> dict:
    """`loss_model.dielectric.<key>.library`: the record's format version, product, construction id, kind and printed
    fields, the document, the Dk and Df used (each with its printed string, frequency, method and place), er_freq's
    basis (printed, or the stated choice inside a printed band), the notes, the layer's thickness and kind beside the
    construction's printed ones (side by side, no check), and every other printed point of the construction with its
    printed Dk and Df and the call's model ε′ and tan δ there (``at``: the material's own model; information, no fit,
    no verdict)."""
    c = ref["entry"]
    doc = {k: ref["document"][k] for k in ("maker", "title", "revision", "date_printed", "url", "retrieved", "sha256",
                                           "stated_nearby") if k in ref["document"]}
    used = (id(ref["dk"]), id(ref["df"]))
    others: dict[float, dict] = {}
    for v in c["values"]:
        if id(v) in used or isinstance(v["f_hz"], list):
            continue
        p = others.setdefault(v["f_hz"], {"f_hz": v["f_hz"], "frequency_printed": v["frequency_printed"],
                                          "dk_printed": None, "df_printed": None})
        p["dk_printed" if v["parameter"].startswith("Dk") else "df_printed"] = v["value_printed"]
    points = []
    for f in sorted(others):
        eps, tan = at(f)
        points.append({**others[f], "model_eps_r": eps, "model_tan_delta": tan})
    choice = c.get("er_freq_choice")
    out = {"version": VERSION, "product": ref["product"], "construction": ref["construction"], "kind": c["kind"],
           "printed": copy.deepcopy(c["printed"]), "document": copy.deepcopy(doc),
           "dk": copy.deepcopy(ref["dk"]), "df": copy.deepcopy(ref["df"]),
           "er_freq_hz": F_10GHZ, "er_freq_basis": PRINTED if choice is None else choice["text"],
           "notes": list(c.get("notes", [])), "layer": dict(ref["layer"]), "other_points": points}
    return out
