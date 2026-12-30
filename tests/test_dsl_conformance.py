"""Check ``to_spec`` against the DSL corpus (``conformance/dsl/``).

Each case pairs a DSL program with the schedule spec that it means, or
with ``SpecUnrepresentable`` when the spec has no form for it. The
expected specs are written by hand, not generated from ``to_spec``.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pytest
from contingency_dsl import analyze, parse
from contingency_dsl.annotations.stimulus.extension import StimulusExtension
from contingency_dsl.annotations.temporal.extension import TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry

from contingency import to_spec
from contingency.conformance import iter_fixtures
from contingency.errors import SpecUnrepresentableError

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "conformance" / "dsl"
SPEC_BUILDER = ROOT / "src" / "contingency" / "conformance" / "spec.py"
ERRORS = {"SpecUnrepresentable": SpecUnrepresentableError}
FLOAT_TOL = 1e-9
# ``@algorithm`` and ``@components`` are temporal annotations and
# ``@reinforcer`` a stimulus one; the parser needs their extensions.
_REGISTRY = ExtensionRegistry.build(StimulusExtension(), TemporalExtension())


def _cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        (f"{path.stem}/{case['id']}", case)
        for path in sorted(CORPUS.glob("*.json"))
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"]
    ]


CASES = _cases()
SPEC_CASES = [(cid, c) for cid, c in CASES if "spec" in c]
ERROR_CASES = [(cid, c) for cid, c in CASES if "error" in c]


def _program(source: str) -> Any:
    """Parse ``source``; resolve its let-bindings when it has any.

    ``analyze`` is not run otherwise: it drops the ``@algorithm``
    annotation and the program-level ``COD`` / ``FRCO`` before ``to_spec``
    sees them.
    """
    program = parse(source, extensions=_REGISTRY)
    return analyze(program).program if program.bindings else program


def _difference(expected: Any, observed: Any, at: str = "spec") -> str | None:
    """First difference, or ``None``.

    Objects must have the same keys (``Concurrent`` components also in the
    same order), an integer is not a float, and floats agree within
    ``FLOAT_TOL``.
    """
    if type(expected) is not type(observed):
        return f"{at}: expected {expected!r}, got {observed!r}"
    if isinstance(expected, dict):
        if set(expected) != set(observed):
            return f"{at}: expected keys {sorted(expected)}, got {sorted(observed)}"
        if at.endswith(".components") and list(expected) != list(observed):
            return f"{at}: expected order {list(expected)}, got {list(observed)}"
        pairs = [(f"{at}.{k}", v, observed[k]) for k, v in expected.items()]
    elif isinstance(expected, list):
        if len(expected) != len(observed):
            return f"{at}: expected {len(expected)} items, got {len(observed)}"
        pairs = [
            (f"{at}[{i}]", e, o) for i, (e, o) in enumerate(zip(expected, observed, strict=True))
        ]
    elif isinstance(expected, float):
        same = math.isclose(expected, observed, rel_tol=0.0, abs_tol=FLOAT_TOL)
        return None if same else f"{at}: expected {expected!r}, got {observed!r}"
    else:
        return None if expected == observed else f"{at}: expected {expected!r}, got {observed!r}"
    return next((d for p, e, o in pairs if (d := _difference(e, o, p)) is not None), None)


def _types(node: Any) -> set[str]:
    if isinstance(node, list):
        return set().union(*(_types(v) for v in node))
    if not isinstance(node, dict):
        return set()
    own = {node["type"]} if "type" in node and "params" in node else set()
    return own.union(*(_types(v) for v in node.values()))


@pytest.mark.unit
def test_corpus_shape() -> None:
    assert CASES
    ids = [cid for cid, _ in CASES]
    assert len(set(ids)) == len(ids)
    for cid, case in CASES:
        assert set(case) in ({"id", "input", "spec"}, {"id", "input", "error"}), cid
        assert case.get("error") in (None, *ERRORS), cid


@pytest.mark.unit
@pytest.mark.parametrize(("cid", "case"), CASES, ids=[cid for cid, _ in CASES])
def test_input_is_a_valid_program(cid: str, case: dict[str, Any]) -> None:
    """``parse`` alone accepts programs that the DSL rejects."""
    assert analyze(parse(case["input"], extensions=_REGISTRY)).program is not None, cid


#: Spec types that no case of the corpus produces: contingency-dsl has no
#: syntax for DeltaP, and the corpus has no case for
#: ProbabilisticReversal.
WITHOUT_DSL_FORM = frozenset({"DeltaP", "ProbabilisticReversal"})


@pytest.mark.unit
def test_corpus_covers_every_spec_type() -> None:
    source = SPEC_BUILDER.read_text(encoding="utf-8")
    known = set(re.findall(r'if stype == "(\w+)":', source)) - WITHOUT_DSL_FORM
    assert len(known) >= 35
    covered = set().union(*(_types(c["spec"]) for _, c in SPEC_CASES))
    assert covered == known


@pytest.mark.unit
@pytest.mark.parametrize(("cid", "case"), SPEC_CASES, ids=[cid for cid, _ in SPEC_CASES])
def test_to_spec_matches(cid: str, case: dict[str, Any]) -> None:
    # Through JSON, as another implementation would read it.
    observed = json.loads(json.dumps(to_spec(_program(case["input"]))))
    assert _difference(case["spec"], observed) is None, cid


@pytest.mark.unit
@pytest.mark.parametrize(("cid", "case"), ERROR_CASES, ids=[cid for cid, _ in ERROR_CASES])
def test_to_spec_rejects(cid: str, case: dict[str, Any]) -> None:
    program = _program(case["input"])
    with pytest.raises(ERRORS[case["error"]]):
        to_spec(program)


@pytest.mark.unit
def test_schedule_runner_skips_dsl_corpus() -> None:
    rels = [fx.rel for fx in iter_fixtures(ROOT / "conformance")]
    assert rels
    assert not any(rel.startswith("dsl/") for rel in rels)
