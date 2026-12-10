"""``scripts/generate_conformance.py --check`` against the committed corpus."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _generator() -> ModuleType:
    path = ROOT / "scripts" / "generate_conformance.py"
    spec = importlib.util.spec_from_file_location("generate_conformance", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.unit
def test_committed_corpus_matches_generator() -> None:
    assert _generator().main(["--check"]) == 0


@pytest.fixture
def corpus_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[ModuleType, Path]:
    gen = _generator()
    root = tmp_path / "repo"
    shutil.copytree(ROOT / "conformance", root / "conformance")
    shutil.copy(ROOT / "conformance-index.json", root / "conformance-index.json")
    monkeypatch.setattr(gen, "ROOT", root)
    monkeypatch.setattr(gen, "CONFORMANCE_DIR", root / "conformance")
    monkeypatch.setattr(gen, "INDEX_PATH", root / "conformance-index.json")
    return gen, root


@pytest.mark.unit
def test_check_reports_a_changed_fixture(corpus_copy: tuple[ModuleType, Path]) -> None:
    gen, root = corpus_copy
    path = root / "conformance" / "atomic" / "delta_p_zero_seed1.json"
    path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
    assert gen.main(["--check"]) == 1


@pytest.mark.unit
def test_check_reports_a_fixture_it_does_not_write(
    corpus_copy: tuple[ModuleType, Path],
) -> None:
    gen, root = corpus_copy
    (root / "conformance" / "atomic" / "orphan.json").write_text("{}\n", encoding="utf-8")
    assert gen.main(["--check"]) == 1


@pytest.mark.unit
def test_check_ignores_the_respondent_corpus(corpus_copy: tuple[ModuleType, Path]) -> None:
    gen, root = corpus_copy
    (root / "conformance" / "respondent" / "extra.json").write_text("{}\n", encoding="utf-8")
    assert gen.main(["--check"]) == 0
