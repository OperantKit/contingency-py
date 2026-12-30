"""Execute every ```python block in the READMEs and docs pages and compare what it prints with its comments."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
READMES = ("README.md", "README.ja.md")
PAGES = tuple(
    f"docs/{lang}/{page}.md"
    for lang in ("en", "ja")
    for page in ("schedules", "respondent", "gymnasium")
)
_BLOCK = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _blocks(name: str) -> list[str]:
    return _BLOCK.findall((ROOT / name).read_text(encoding="utf-8"))


def _documented_output(code: str) -> list[str]:
    """Output lines a README block documents in the comments of its ``print`` lines."""

    def clean(comment: str) -> str:
        return comment.split(" — ")[0].rstrip()  # drop a trailing " — note"

    expected: list[str] = []
    lines = code.splitlines()
    for i, line in enumerate(lines):
        if not line.lstrip().startswith("print("):
            continue
        _, same_line, comment = line.partition("  # ")
        if same_line:  # print(x)  # X
            expected.append(clean(comment))
            continue
        for nxt in lines[i + 1 :]:  # comment lines directly below the print
            if nxt.startswith("#  ") and expected:  # "#" + 2 spaces: continues the line above
                expected[-1] += " " + clean(nxt[1:].strip())
            elif nxt.startswith("# "):
                expected.append(clean(nxt[2:]))
            else:
                break
    return expected


@pytest.mark.parametrize("name", READMES + PAGES)
def test_readme_has_python_examples(name: str) -> None:
    blocks = _blocks(name)
    assert blocks
    assert any(_documented_output(block) for block in blocks), f"{name} documents no output"


@pytest.mark.parametrize(
    ("name", "index"),
    [(name, i) for name in READMES + PAGES for i in range(len(_blocks(name)))],
)
def test_readme_example_runs(name: str, index: int) -> None:
    block = _blocks(name)[index]
    if "gymnasium" in block:
        # The Gymnasium examples need the optional ``gym`` extra.
        pytest.importorskip("gymnasium")
        pytest.importorskip("numpy")
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(compile(block, f"{name}#{index}", "exec"), {})
    assert out.getvalue().splitlines() == _documented_output(block)
