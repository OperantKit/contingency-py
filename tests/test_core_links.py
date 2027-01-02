"""The type stub of ``contingency_core`` and its links to the Rust source.

``core/contingency_core.pyi`` and the docstrings of the schedule classes name
lines of contingency-rs at the commit that ``core/Cargo.toml`` pins.
``scripts/core_links.py`` writes those links. These tests need neither the
network nor a clone of contingency-rs; CI runs the script with ``--check`` on
a clone, which also compares the types in the stub with the Rust signatures.
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import contingency.schedules

core = pytest.importorskip("contingency_core")

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = ROOT / "tests" / "core_stubtest_allowlist.txt"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("core_links", ROOT / "scripts" / "core_links.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


links = _script()


# -- The committed links ------------------------------------------------------


@pytest.mark.parametrize("path", links.linked_files(), ids=lambda path: path.name)
def test_links_are_to_the_pinned_commit(path: Path) -> None:
    stale = links.stale_links(path.read_text(encoding="utf-8"), links.pinned_commit())
    assert stale == [], "run scripts/core_links.py (see CONTRIBUTING.md)"


def test_stub_links_every_name_to_its_definition() -> None:
    text = links.STUB.read_text(encoding="utf-8")
    tree = ast.parse(text)
    public: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
            public |= set(ast.literal_eval(node.value))
        if isinstance(node, ast.ClassDef) and node.name in public:
            public |= {
                f"{node.name}.{item.name}"
                for item in node.body
                if isinstance(item, ast.FunctionDef)
                and not item.name.startswith("__")
                and not any(ast.unparse(d) == "property" for d in item.decorator_list)
            }
    linked = {name for name, kind, _ in links.links_in(text) if kind is None}
    assert "from_spec" in public
    assert public - linked == set()


def test_stub_links_every_spec_type_to_its_decision() -> None:
    text = links.STUB.read_text(encoding="utf-8")
    linked = {kind for name, kind, _ in links.links_in(text) if name == "from_spec"}
    assert set(core.SPEC_TYPES) - linked == set()


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                name == "Percentile", reason="its docstring has no link yet", strict=True
            ),
        )
        for name in core.SPEC_TYPES
    ],
)
def test_schedule_docstring_links_to_its_decision(name: str) -> None:
    doc = inspect.getdoc(getattr(contingency.schedules, name)) or ""
    assert f"Decided in Rust ({name}): https://" in doc


# -- The stub and the installed module ----------------------------------------


def test_stub_agrees_with_the_module() -> None:
    """mypy's stubtest: names, parameters and defaults are those of the module."""
    pytest.importorskip("mypy.stubtest")
    installed = Path(core.__file__).with_name("__init__.pyi")
    if not installed.is_file() or installed.read_bytes() != links.STUB.read_bytes():
        pytest.skip("the installed contingency_core was not built from this core/")
    done = subprocess.run(
        [sys.executable, "-m", "mypy.stubtest", "contingency_core", "--allowlist", str(ALLOWED)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


# -- The script, on a small Rust source ---------------------------------------

RUST = {
    "src/python.rs": """\
#[pyclass(name = "Thing", unsendable)]
#[derive(Clone)]
pub struct PyThing {
    inner: u8,
}

impl PyThing {
    fn make(x: u32) -> Self {}
}

#[pymethods]
impl PyThing {
    #[new]
    fn new(time: f64) -> Self {
        Self {}
    }

    /// Doc.
    #[classmethod]
    #[pyo3(signature = (mean, seed = None))]
    fn make(
        _cls: &Bound<'_, PyType>,
        mean: f64,
        seed: Option<u64>,
    ) -> PyResult<Self> {
    }

    fn join(&mut self, parts: Vec<(String, PyRefMut<'_, PyThing>)>, other: &PyThing) {}
}

#[pyfunction]
#[pyo3(name = "build")]
fn py_build(spec: &Bound<'_, PyAny>) -> PyResult<PyThing> {}

pyo3::create_exception!(
    core,
    Trouble,
    PyValueError
);
""",
    "src/spec.rs": '// Kinds.\n\npub const KINDS: [&str; 1] = ["FI"];\n// The end.\n',
    "src/schedules/simple.rs": """\
impl FI {
    pub fn new() -> Self {}
}

impl Schedule for FI {
    fn step(&mut self) {}
}

pub fn crf() -> FI {
}
""",
    "src/schedules/table.rs": """\
impl Timeout {
    pub fn new() -> Self {
        // Not an Other.
        let rule = Window { x: 1, phase: Phase::Other };
    }
}

schedule_by_table!(Timeout);

impl Rule for Window {
    fn told(&mut self) {}

    fn step(&mut self) {}
}

impl Rule for Other {
    fn step(&mut self) {}
}
""",
}

STUB = '''\
class Thing:
    """A thing.

    Rust source:
    """

    def __new__(cls, time: float) -> Self: ...
    @classmethod
    def make(cls, mean: float, seed: int | None = None) -> Thing:
        """Make one.

        Rust source: https://example.com/old#L1
        Decided in Rust (FI):
        """
    def join(self, parts: Sequence[tuple[str, Thing]], other: Thing) -> None: ...

def build(spec: dict[str, Any] | str) -> Thing: ...

KINDS: tuple[str, ...]
"""The kinds.

Rust source:
"""
'''


@pytest.mark.parametrize(
    ("name", "place"),
    [
        ("Thing", ("src/python.rs", 3)),
        ("Thing.make", ("src/python.rs", 21)),
        ("build", ("src/python.rs", 33)),
        ("Trouble", ("src/python.rs", 37)),
        ("KINDS", ("src/spec.rs", 3)),
    ],
)
def test_definition(name: str, place: tuple[str, int]) -> None:
    assert links.definition(RUST, name) == place


@pytest.mark.parametrize(
    ("kind", "place"),
    [
        ("FI", ("src/schedules/simple.rs", 6)),
        ("CRF", ("src/schedules/simple.rs", 6)),
        ("Timeout", ("src/schedules/table.rs", 13)),
    ],
)
def test_decision(kind: str, place: tuple[str, int]) -> None:
    assert links.decision(RUST, kind) == place


def test_a_name_that_is_not_in_the_source_stops_the_script() -> None:
    with pytest.raises(LookupError, match="Thing.gone"):
        links.definition(RUST, "Thing.gone")
    with pytest.raises(LookupError, match="VI"):
        links.decision(RUST, "VI")


def test_relink_writes_the_links_and_nothing_else() -> None:
    written = links.relink(STUB, RUST, "c0ffee")
    base = "https://github.com/OperantKit/contingency-rs/blob/c0ffee/src/"
    assert links.links_in(written) == [
        ("Thing", None, base + "python.rs#L3"),
        ("Thing.make", None, base + "python.rs#L21"),
        ("Thing.make", "FI", base + "schedules/simple.rs#L6"),
        ("KINDS", None, base + "spec.rs#L3"),
    ]
    assert links.relink(written, RUST, "c0ffee") == written
    assert links.stale_links(written, "c0ffee") == []
    assert len(links.stale_links(written, "0ther")) == 4
    assert len(links.stale_links(STUB, "c0ffee")) == 4


@pytest.mark.parametrize(
    ("stub", "rust", "name"),
    [
        ("mean: float", "mean: int", "Thing.make"),
        ("seed: int | None", "seed: int", "Thing.make"),
        ("-> None", "-> Thing", "Thing.join"),
        ("tuple[str, Thing]", "Thing", "Thing.join"),
        ("-> Self", "-> int", "Thing.__new__"),
        ("other: Thing", "another: Thing", "Thing.join"),
    ],
)
def test_types_are_those_of_the_rust_signatures(stub: str, rust: str, name: str) -> None:
    assert links.type_differences(STUB, RUST) == []
    (difference,) = links.type_differences(STUB.replace(stub, rust), RUST)
    assert difference.startswith(name)
