"""Write the links from ``contingency_core`` to the Rust source.

``core/contingency_core.pyi`` and the docstrings of the schedule classes have
lines of two forms, which this script completes with a link to a line of
contingency-rs at the commit that ``core/Cargo.toml`` pins:

* ``Rust source:`` (in the stub) is where the name it documents is defined;
* ``Decided in Rust (FI):`` is the function that decides the steps of ``FI``.

The lines are looked up in the source. One that is not found stops the script.
For a new entry, write the line without a link and run::

    python scripts/core_links.py ../contingency-rs

The argument is a clone of contingency-rs that has the pinned commit; what it
has checked out does not matter. With ``--check`` nothing is written: the exit
status is 1 when a link, or a type in the stub, is not that of the source.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUB = ROOT / "core" / "contingency_core.pyi"
SCHEDULES = ROOT / "src" / "contingency" / "schedules"
CRATE = "contingency"
REPOSITORY = "https://github.com/OperantKit/contingency-rs"
BINDINGS = "src/python.rs"

LINK = re.compile(r"(\s*(?:Rust source|Decided in Rust \((\w+)\)):) ?(.*)")

#: Path to text of the Rust source files.
Files = dict[str, str]
#: Path and line number in the Rust source.
Place = tuple[str, int]


# -- The Rust source ----------------------------------------------------------


def pinned_commit() -> str:
    """The commit of contingency-rs that ``core/Cargo.toml`` pins."""
    manifest = tomllib.loads((ROOT / "core" / "Cargo.toml").read_text(encoding="utf-8"))
    return str(manifest["dependencies"][CRATE]["rev"])


def read_source(clone: Path, commit: str) -> Files:
    """The files under ``src/`` at ``commit``."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(clone), *args], check=True, stdout=subprocess.PIPE, encoding="utf-8"
        ).stdout

    paths = git("ls-tree", "-r", "--name-only", commit, "src").splitlines()
    return {path: git("show", f"{commit}:{path}") for path in paths if path.endswith(".rs")}


def _find(files: Files, pattern: str, what: str) -> Place:
    """The line of group 1 of ``pattern``, which must match once in ``files``."""
    places = [
        (path, text.count("\n", 0, match.start(1)) + 1)
        for path, text in files.items()
        for match in re.finditer(pattern, text, re.MULTILINE | re.DOTALL)
    ]
    if len(places) != 1:
        raise LookupError(f"{what}: found {len(places)} times in the Rust source")
    return places[0]


def _bindings(text: str) -> dict[str, tuple[int, str]]:
    """Python name to line and declaration, for the PyO3 classes and functions."""
    found: dict[str, tuple[int, str]] = {}
    classes: dict[str, str] = {}
    owner = ""
    attributes = ""
    lines = text.splitlines()
    for number, line in enumerate(lines, start=1):
        if line.strip().startswith("//"):
            continue
        if line.strip().startswith("#["):
            attributes += line
            continue
        renamed = re.search(r'\bname = "(\w+)"', attributes)
        if (m := re.match(r"(?:pub )?struct (\w+)", line)) and "#[pyclass" in attributes:
            classes[m[1]] = renamed[1] if renamed else m[1]
            found[classes[m[1]]] = (number, "")
        elif (m := re.match(r"impl (\w+) \{", line)) and "#[pymethods]" in attributes:
            owner = classes[m[1]] + "."
        elif (m := re.match(r"\s*(?:pub )?fn (\w+)", line)) and (
            owner or "#[pyfunction]" in attributes
        ):
            name = renamed[1] if renamed else "__new__" if "#[new]" in attributes else m[1]
            found[owner + name] = (number, "\n".join(lines[number - 1 :]).partition("{")[0])
        elif line == "}":
            owner = ""
        attributes = ""
    return found


def definition(files: Files, name: str) -> Place:
    """Where ``name`` (``from_spec``, ``Schedule.step``) is defined."""
    if name in (bindings := _bindings(files[BINDINGS])):
        return BINDINGS, bindings[name][0]
    word = re.escape(name)
    return _find(files, rf"(?:create_exception!\(\s*\w+,\s*|^pub const )({word})[,:]", name)


def decision(files: Files, kind: str) -> Place:
    """Where a step of the spec type ``kind`` is decided."""
    sources = "\n".join(files.values())
    if alias := re.search(rf"^pub fn {kind.lower()}\(\) -> (\w+) ", sources, re.MULTILINE):
        kind = alias[1]  # CRF is FR 1.
    step = r"[^\n]* \{\n(?:(?!^\}).)*?^    (fn step\()"
    if f"schedule_by_table!({kind});" in sources:
        # A compound: its step is that of the rule its constructor makes.
        rules = set(re.findall(r"^impl Rule for (\w+)", sources, re.MULTILINE))
        own = re.search(rf"^impl {kind} \{{\n.*?^\}}", sources, re.MULTILINE | re.DOTALL)
        code = re.sub(r"//[^\n]*", "", own[0] if own else "")
        # Not what follows a "::", such as the variant MtsPhase::Choice.
        used = rules & set(re.findall(r"(?<![\w:])\w+", code))
        if len(used) != 1:
            raise LookupError(f"{kind}: its constructor names {len(used)} rules")
        return _find(files, rf"^impl Rule for {used.pop()}\b{step}", kind)
    return _find(files, rf"^impl(?:<[^\n]*?>)? Schedule for {kind}\b{step}", kind)


# -- The links ----------------------------------------------------------------


def linked_files() -> list[Path]:
    """The files with links."""
    return [STUB, *sorted(SCHEDULES.glob("*.py"))]


def _documented(body: list[ast.stmt], owner: str = "") -> Iterator[tuple[range, str]]:
    """The lines of each docstring below ``body`` and the name it documents."""
    name = owner.removesuffix(".")
    for node in body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            yield range(node.lineno, (node.end_lineno or node.lineno) + 1), name
        if isinstance(node, ast.ClassDef | ast.FunctionDef):
            yield from _documented(node.body, f"{owner}{node.name}.")
        # A string after an annotated name documents that name.
        name = ast.unparse(node.target) if isinstance(node, ast.AnnAssign) else ""


def _link_lines(text: str) -> Iterator[tuple[int, str, re.Match[str]]]:
    """Index, documented name and match of each line that has or needs a link."""
    lines = text.splitlines()
    for numbers, name in _documented(ast.parse(text).body):
        for number in numbers:
            if match := LINK.fullmatch(lines[number - 1]):
                yield number - 1, name, match


def links_in(text: str) -> list[tuple[str, str | None, str]]:
    """Documented name, spec type (``None`` for a definition) and link of each."""
    return [(name, match[2], match[3]) for _, name, match in _link_lines(text)]


def stale_links(text: str, commit: str) -> list[str]:
    """The lines whose link is missing or of another commit."""
    base = re.escape(f"{REPOSITORY}/blob/{commit}/")
    return [
        match[0].strip()
        for _, _, match in _link_lines(text)
        if not re.fullmatch(rf"{base}\S+\.rs#L\d+", match[3])
    ]


def relink(text: str, files: Files, commit: str) -> str:
    """``text`` with every link written again from the source."""
    lines = text.splitlines(keepends=True)
    for index, name, match in _link_lines(text):
        path, line = decision(files, match[2]) if match[2] else definition(files, name)
        lines[index] = f"{match[1]} {REPOSITORY}/blob/{commit}/{path}#L{line}\n"
    return "".join(lines)


# -- The types ----------------------------------------------------------------

_SCALARS = {
    "f64": "float",
    "u32": "int",
    "u64": "int",
    "usize": "int",
    "bool": "bool",
    "str": "str",
    "String": "str",
    "()": "None",
}


def _split(text: str) -> list[str]:
    """``text`` split at the commas outside brackets."""
    parts = [""]
    depth = 0
    for char in text:
        depth += (char in "(<[") - (char in ")>]")
        if char == "," and depth == 0:
            parts.append("")
        else:
            parts[-1] += char
    return [part.strip() for part in parts if part.strip()]


def _python_type(rust: str, classes: dict[str, str], owner: str) -> str | None:
    """The annotation for a Rust type; ``None`` when it does not decide one."""
    rust = re.sub(r"&(?:'\w+ )?(?:mut )?", "", rust.strip())
    if rust in _SCALARS:
        return _SCALARS[rust]
    if rust == "Self":
        return owner
    if rust in classes:
        return classes[rust]
    if rust.startswith("(") and rust.endswith(")"):
        items = [_python_type(item, classes, owner) for item in _split(rust[1:-1])]
        return f"tuple[{', '.join(map(str, items))}]"
    if not (generic := re.fullmatch(r"(\w+)<(.*)>", rust, re.DOTALL)):
        raise LookupError(f"no Python type is known for the Rust type {rust}")
    wrapper, inner = generic[1], _split(generic[2])[-1]
    if wrapper == "Bound":
        return {"PyAny": None, "PyDict": "dict[str, Any]"}[inner]
    python = _python_type(inner, classes, owner)
    if wrapper in {"PyResult", "PyRef", "PyRefMut"} or python is None:
        return python
    return {"Option": f"{python} | None", "Vec": f"Sequence[{python}]"}[wrapper]


def type_differences(stub: str, files: Files) -> list[str]:
    """Where the types in ``stub`` are not those of the Rust signatures."""
    text = files[BINDINGS]
    bindings = _bindings(text)
    classes = {
        rust: name
        for name, rust in re.findall(
            r'#\[pyclass\(name = "(\w+)"[^\n]*\n(?:#[^\n]*\n)*(?:pub )?struct (\w+)', text
        )
    }
    differences = []

    def compare(name: str, node: ast.FunctionDef, owner: str) -> None:
        if name not in bindings:
            raise LookupError(f"{name}: not in {BINDINGS}")
        declared = re.search(r"\((.*)\)(?: -> (.*))?\s*$", bindings[name][1], re.DOTALL)
        assert declared is not None, name
        rust: dict[str, str | None] = {}
        for argument in _split(declared[1]):
            key, _, kind = argument.partition(": ")
            if not key.endswith("self") and key != "_cls" and not kind.startswith("Python<"):
                rust[key] = _python_type(kind, classes, owner)
        rust["return"] = _python_type((declared[2] or "()").strip(), classes, owner)
        arguments = [a for a in node.args.args if a.arg not in ("self", "cls")]
        python = {a.arg: ast.unparse(a.annotation) for a in arguments if a.annotation}
        python["return"] = ast.unparse(node.returns) if node.returns else ""
        if python["return"] == "Self":
            python["return"] = owner
        if list(python) != list(rust) or any(
            kind is not None and kind != python[key] for key, kind in rust.items()
        ):
            differences.append(f"{name}: {python} in the stub, {rust} in the Rust source")

    for node in ast.parse(stub).body:
        if isinstance(node, ast.FunctionDef):
            compare(node.name, node, "")
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                # == and != are one Rust function, __richcmp__.
                if isinstance(item, ast.FunctionDef) and item.name not in ("__eq__", "__ne__"):
                    compare(f"{node.name}.{item.name}", item, node.name)
    return differences


def main() -> int:
    parser = argparse.ArgumentParser(description="Link contingency_core to its Rust source.")
    parser.add_argument("clone", type=Path, help="a clone of contingency-rs")
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args()

    commit = pinned_commit()
    files = read_source(args.clone, commit)
    texts = {path: path.read_text(encoding="utf-8") for path in linked_files()}
    try:
        relinked = {path: relink(text, files, commit) for path, text in texts.items()}
        problems = type_differences(texts[STUB], files)
    except LookupError as exc:
        sys.exit(f"error: {exc}")
    for path, written in relinked.items():
        if written == texts[path]:
            continue
        if args.check:
            problems.append(f"{path.relative_to(ROOT)}: its links are not those of {commit}")
        else:
            path.write_text(written, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
