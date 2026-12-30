"""from_dsl refuses combinator parameters the runtime does not read.

Silently dropping a parameter would run a different contingency from the
one written (e.g. ``Chain(FR5, FI30s, BO=5s)`` would run without the
blackout), so the bridge raises instead.
"""

from __future__ import annotations

import pytest

pytest.importorskip("contingency_dsl")

from contingency_dsl import parse  # noqa: E402

from contingency.bridge import from_dsl, to_spec  # noqa: E402
from contingency.errors import ScheduleConfigError  # noqa: E402


def _trace(schedule: object, steps: int = 12) -> list[tuple[bool, object]]:
    from contingency import ResponseEvent

    out = []
    for i in range(1, steps + 1):
        now = float(i)
        outcome = schedule.step(now, ResponseEvent(time=now))  # type: ignore[attr-defined]
        out.append((outcome.reinforced, outcome.meta.get("current_component")))
    return out


@pytest.mark.unit
@pytest.mark.parametrize("combinator", ["Mult", "Mix"])
@pytest.mark.parametrize(
    "source", ["{}(FR2, FR3, BO=5s)", "{}(FR2, FR3, Blackout=5s)", "BO = 5s\n{}(FR2, FR3)"]
)
def test_blackout_on_mult_mix_runs(source: str, combinator: str) -> None:
    ast = parse(source.format(combinator))
    assert to_spec(ast)["params"]["blackout"] == 5.0
    # FR 2 at 2; dark until 7; FR 3 at 9.
    trace = _trace(from_dsl(ast), 9)
    assert [i + 1 for i, (reinforced, _) in enumerate(trace) if reinforced] == [2, 9]
    assert [i + 1 for i, (_, component) in enumerate(trace) if component is None] == [3, 4, 5, 6]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("BO = 5s\nFR3", "FR"),
        # An expression-level BO=0 overrides the program-level BO.
        ("BO = 5s\nMult(FR2, FR3, BO=0s)", "Multiple"),
        # An unused binding does not receive the program-level BO.
        ("BO = 5s\nlet m = Mix(FR2, FR3)\nFR3", "FR"),
    ],
)
def test_program_level_blackout_that_applies_to_nothing_is_accepted(
    source: str, expected: str
) -> None:
    assert type(from_dsl(parse(source))).__name__ == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("Conc(VI30s, VI60s, COD=2s, BO=5s)", "BO"),
        ("Chain(FR5, FI30s, BO=5s)", "BO"),
        ("Tand(FR5, FI30s, BO=5s)", "BO"),
        ("Alt(FR5, FI30s, BO=5s)", "BO"),
        ("Conj(FR5, FI30s, BO=5s)", "BO"),
        ("Mult(FR2, FR3, COD=2s)", "COD"),
        ("Mix(FR2, FR3, FRCO=3)", "FRCO"),
        ("Chain(FR5, FI30s, COD=2s)", "COD"),
        ("Overlay(FR5, FR10, target=changeover)", "target"),
    ],
)
def test_unused_combinator_parameters_are_rejected(source: str, name: str) -> None:
    with pytest.raises(ScheduleConfigError, match=name):
        from_dsl(parse(source))


@pytest.mark.unit
@pytest.mark.parametrize("combinator", ["Mult", "Mix"])
def test_zero_blackout_is_the_same_as_omitting_it(combinator: str) -> None:
    with_zero = from_dsl(parse(f"{combinator}(FR2, FR3, BO=0s)"))
    without = from_dsl(parse(f"{combinator}(FR2, FR3)"))
    assert _trace(with_zero) == _trace(without)
    assert to_spec(parse(f"{combinator}(FR2, FR3, BO=0s)")) == to_spec(
        parse(f"{combinator}(FR2, FR3)")
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "source",
    [
        "Conc(VI30s, VI60s, COD=2s, FRCO=3)",
        "Interpolate(FR2, FR3, count=3, onset=5s)",
    ],
)
def test_read_parameters_still_pass(source: str) -> None:
    from_dsl(parse(source))
