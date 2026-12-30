"""``@components`` and ``@reinforcer(clock_resume="post_consumption")``.

The corpus (``conformance/dsl/components.json``) pins the specs. Here are
what the schedules of ``from_dsl`` then do, that both engines agree, and the
programs that are errors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("contingency_dsl")

from contingency_dsl import parse  # noqa: E402
from contingency_dsl.annotations.stimulus.extension import StimulusExtension  # noqa: E402
from contingency_dsl.annotations.temporal.extension import TemporalExtension  # noqa: E402
from contingency_dsl.ast import (  # noqa: E402
    AnnotatedSchedule,
    Annotation,
    Program,
)
from contingency_dsl.extensions import ExtensionRegistry  # noqa: E402

from contingency.bridge import from_dsl, to_spec  # noqa: E402
from contingency.entities import ResponseEvent  # noqa: E402
from contingency.errors import ScheduleConfigError, SpecUnrepresentableError  # noqa: E402

pytestmark = pytest.mark.unit

_REGISTRY = ExtensionRegistry.build(StimulusExtension(), TemporalExtension())
_CORPUS = Path(__file__).resolve().parents[1] / "conformance"
FOOD = '@reinforcer("food", duration=4-s, clock_resume="post_consumption")'


def _parse(source: str) -> Any:
    return parse(source, extensions=_REGISTRY)


def _every_second(schedule: Any, last: int) -> tuple[list[int], list[int]]:
    """Reinforcement times and component onsets, one response per second."""
    fired, onsets, current = [], [], None
    for t in range(last + 1):
        out = schedule.step(float(t), ResponseEvent(time=float(t)))
        if out.reinforced:
            fired.append(t)
        if out.meta["current_component"] != current:
            onsets.append(t)
            current = out.meta["current_component"]
    return fired, onsets


@pytest.mark.parametrize("engine", ["python", "rust"])
@pytest.mark.parametrize("combinator", ["Mult", "Mix"])
def test_components_change_every_60_s(combinator: str, engine: Any) -> None:
    plain = f"{combinator}(FI 5-s, EXT)"
    # Without the annotation, extinction never ends.
    assert _every_second(from_dsl(_parse(plain), engine=engine), 240) == ([5], [0, 6])
    timed = from_dsl(_parse(f"{plain} @components(duration=60-s)"), engine=engine)
    fired, onsets = _every_second(timed, 240)
    assert onsets == [0, 60, 120, 180, 240]
    # The interval that ran out at 60 s reinforces at the return.
    assert fired == [*range(5, 60, 5), *range(120, 180, 5), 240]


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_the_time_of_the_reinforcers_is_left_out(engine: Any) -> None:
    program = _parse(f"{FOOD}\nMult(FI 5-s, EXT) @components(duration=10-s)")
    assert _every_second(from_dsl(program, engine=engine), 24) == ([5, 24], [0, 14, 24])


@pytest.mark.parametrize(
    ("source", "fixture"),
    [
        (
            "Mult(FI 5-s, EXT) @components(duration=60-s)",
            "multiple_component_duration.json",
        ),
        (
            f'@algorithm("fleshler-hoffman", seed=7) {FOOD}\n'
            'Mix(FI 5-s, EXT, FI 3-s) @components(duration=10-s, order="random")',
            "mixed_random_order_seeded_7.json",
        ),
    ],
)
def test_the_program_does_what_the_fixture_says(source: str, fixture: str) -> None:
    data = json.loads((_CORPUS / "compound" / fixture).read_text(encoding="utf-8"))
    program = _parse(source)
    assert to_spec(program) == data["schedule"]
    schedule = from_dsl(program)
    for step in data["steps"]:
        out = schedule.step(step["now"], ResponseEvent(time=step["event"]["time"]))
        assert out.reinforced == step["expect"]["reinforced"], step["now"]
        assert dict(out.meta) == step["expect"]["meta"], step["now"]


def test_an_expression_without_a_program() -> None:
    program = _parse(f"Mult(FI 5-s, EXT) @components(duration=60-s) {FOOD}")
    assert to_spec(program.schedule) == to_spec(program)
    # The chain is the whole schedule, not the part with the annotation.
    chain = _parse(f"Chain(FR 1, Mult(FI 5-s, EXT) @components(duration=60-s) {FOOD})")
    for build in (from_dsl, to_spec):
        with pytest.raises(SpecUnrepresentableError, match="whole schedule"):
            build(chain.schedule)


def test_a_refused_program_leaves_nothing_for_the_next_one() -> None:
    with pytest.raises(ScheduleConfigError):
        to_spec(_parse("@components(duration=60-s)\nMult(FR 2, FR 3, BO=5-s)"))
    assert "component_duration" not in to_spec(_parse("Mult(FR 2, FR 3)"))["params"]


def test_times_are_in_the_clock_unit_of_the_caller() -> None:
    program = _parse(f"{FOOD}\nMult(FI 5-s, EXT) @components(duration=60-s)")
    params = to_spec(program, time_unit_seconds=1000.0)["params"]
    assert params["component_duration"] == 60_000.0
    assert params["reinforcer_duration"] == 4_000.0


@pytest.mark.parametrize("build", [from_dsl, to_spec])
@pytest.mark.parametrize(
    "extra", ['at_end="cut"', 'unobtained="cancel"']
)
def test_what_is_refused_is_named(build: Any, extra: str) -> None:
    program = _parse(f'Mult(FI 5-s, EXT) @components(duration=60-s, order="random", {extra})')
    with pytest.raises(SpecUnrepresentableError, match=extra.split("=")[0]) as error:
        build(program)
    assert "@components" in str(error.value)
    assert "duration" not in str(error.value)


@pytest.mark.parametrize("build", [from_dsl, to_spec])
@pytest.mark.parametrize(
    "params",
    [
        None,
        {"duration": 0},
        {"duration": {"value": -5, "time_unit": "s"}},
        {"duration": {"value": 50, "unit": "%"}},
        {"duration": "long"},
        {"duration": True},
        {"order": "blocked"},
        {"order": 1},
        {"max_in_a_row": 2},
        {"order": "random", "max_in_a_row": 0},
        {"per_session": 0},
        {"per_session": 1.5},
        {"per_session": "all"},
        {"per_session": True},
    ],
)
def test_malformed_parameters(build: Any, params: Any) -> None:
    mult = _parse("Mult(FR 2, FR 3)").schedule
    annotation = Annotation(keyword="components", params=params)
    on_the_schedule = AnnotatedSchedule(expr=mult, annotations=(annotation,))
    on_the_program = Program(schedule=mult, program_annotations=(annotation,))
    for node in (on_the_schedule, Program(schedule=on_the_schedule), on_the_program):
        with pytest.raises(ScheduleConfigError, match="@components"):
            build(node)


@pytest.mark.parametrize("build", [from_dsl, to_spec])
@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("FI 5-s @components(duration=60-s)", "applies to Mult and Mix"),
        (
            '@components(order="fixed")\nMult(FR 2, FR 3) @components(duration=5-s)',
            "more than one",
        ),
        (
            '@reinforcer("food", clock_resume="post_consumption")\n'
            "Mult(FI 5-s, EXT) @components(duration=60-s)",
            "needs duration",
        ),
        (f"Mult(FI 5-s {FOOD}, FI 5-s) @components(duration=60-s)", "some components only"),
    ],
)
def test_programs_that_are_errors(build: Any, source: str, message: str) -> None:
    with pytest.raises(ScheduleConfigError, match=message):
        build(_parse(source))


def test_a_punisher_does_not_stop_the_clocks() -> None:
    punisher = Annotation(
        keyword="reinforcer",
        positional="shock",
        params={"duration": 1, "clock_resume": "post_consumption"},
        label="punisher",
    )
    schedule = _parse("Mult(FI 5-s, EXT) @components(duration=60-s)").schedule
    program = Program(schedule=schedule, program_annotations=(punisher,))
    assert "reinforcer_duration" not in to_spec(program)["params"]
