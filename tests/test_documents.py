"""Every python block of the README and the guide runs, in order, and prints what the page shows."""

import contextlib
import inspect
import io
import platform
import re

import pytest

import cuzo
from boards import PATIENT, ROOT

NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[+-]\d+)?")
ESTIMATE = re.compile(r"(estimate|within|mesh: |nodes)\s*$")
FILES = {"README.md": {"line.s2p"},
         "docs/guide.md": {"my_laminates.json", "pair.s4p", "pair_mixed.s4p", "pair.inc", "pair.csv", "z0.json"}}
SAME_DIGITS = {"numpy": "2.5.4", "scipy": "1.18.1", "numba": "0.68.1"}  # the versions the pages were written with


def same_digits() -> bool:
    from importlib.metadata import version
    return platform.system() == "Windows" and all(version(k) == v for k, v in SAME_DIGITS.items())


def numbers_agree(got: str, want: str) -> bool:
    """Each number within 5 % of the page's, one that depends on the mesh within a factor of 2."""
    for g, w in zip(NUMBER.finditer(got), NUMBER.finditer(want), strict=True):
        a, b, before = float(g[0]), float(w[0]), want[:w.start()].rsplit("\n", 1)[-1]
        mesh = ESTIMATE.search(before) or want[w.end():].startswith(" nodes")
        if not (0.5 * b <= a <= 2 * b if mesh else a == pytest.approx(b, rel=0.05, abs=0.011)):
            return False
    return True


def patient(call):
    """The call with a generous time limit where the block gives none."""
    signature = inspect.signature(call)

    def run(*args, **kwargs):
        bound = signature.bind_partial(*args, **kwargs)
        given = bound.arguments.get("settings") or {}
        bound.arguments["settings"] = {**given, "budget": {**PATIENT["budget"], **given.get("budget", {})}}
        return call(*bound.args, **bound.kwargs)
    return run


@pytest.mark.parametrize("page", FILES)
def test_every_block_prints_what_the_page_shows(page, tmp_path, monkeypatch):
    for name in ("analyze", "synthesize", "sweep", "field_map"):
        monkeypatch.setattr(cuzo, name, patient(getattr(cuzo, name)))
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"^```(\w*)\n(.*?)^```$", (ROOT / page).read_text(encoding="utf-8"), re.S | re.M)
    space: dict = {}
    for i, (kind, code) in enumerate(blocks):
        if kind == "json":
            (tmp_path / "my_laminates.json").write_text(code, encoding="utf-8")
        if kind != "python":
            continue
        want = blocks[i + 1][1] if i + 1 < len(blocks) and not blocks[i + 1][0] else ""
        with contextlib.redirect_stdout(io.StringIO()) as out:
            exec(compile(code, f"{page}, block {i}", "exec"), space)  # noqa: S102  (the repository's own text)
        got = out.getvalue()
        if same_digits():
            assert got == want, code
        else:
            assert NUMBER.sub("#", got) == NUMBER.sub("#", want), code
            assert numbers_agree(got, want), (code, got)
    assert {p.name for p in tmp_path.iterdir()} == FILES[page]


def test_every_link_and_picture_exists():
    """Links inside a page go to one of its headings, links into the repository to a file that is there."""
    def anchors(text: str) -> set[str]:
        heads = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```$", "", text, flags=re.S | re.M), re.M)
        return {re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-") for h in heads}

    base = r"https://(?:github\.com/yiglz/cuzo/blob|raw\.githubusercontent\.com/yiglz/cuzo)/main/"
    for page in ("README.md", "docs/guide.md", "docs/accuracy.md"):
        text = (ROOT / page).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            local = re.match(base + r"([^#]+)#?(.*)", target)
            if target.startswith("#"):
                assert target[1:] in anchors(text), (page, target)
            elif local:
                assert (ROOT / local[1]).is_file(), (page, target)
                assert not local[2] or local[2] in anchors((ROOT / local[1]).read_text(encoding="utf-8")), (page, target)
            else:
                assert target.startswith("https://"), (page, target)
