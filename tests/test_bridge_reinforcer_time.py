"""``@reinforcer(duration=, clock_resume=)`` without ``@components``.

The corpus (``conformance/dsl/reinforcer_time.json``) pins the specs. Here are
the times at which the schedules then reinforce, with one response per second,
and the programs that are errors.
"""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("contingency_dsl")

from contingency_dsl import parse  # noqa: E402
from contingency_dsl.annotations.stimulus.extension import StimulusExtension  # noqa: E402
from contingency_dsl.annotations.temporal.extension import TemporalExtension  # noqa: E402
from contingency_dsl.extensions import ExtensionRegistry  # noqa: E402

from contingency.bridge import from_dsl, to_spec  # noqa: E402
from contingency.entities import ResponseEvent  # noqa: E402
from contingency.errors import ScheduleConfigError, SpecUnrepresentableError  # noqa: E402

pytestmark = pytest.mark.unit

_REGISTRY = ExtensionRegistry.build(StimulusExtension(), TemporalExtension())
FOOD = '@reinforcer("food", duration=4-s, clock_resume="post_consumption")'
AVAILABLE = '@reinforcer("food", duration=4-s, clock_resume="availability")'


def _parse(source: str) -> Any:
    return parse(source, extensions=_REGISTRY)


def _reinforced(schedule: Any, last: int, silent: range = range(0)) -> list[int]:
    """Reinforcement times, one response per second except in ``silent``."""
    fired = []
    for t in range(last + 1):
        event = None if t in silent else ResponseEvent(time=float(t))
        if schedule.step(float(t), event).reinforced:
            fired.append(t)
    return fired


@pytest.mark.parametrize("engine", ["python", "rust"])
@pytest.mark.parametrize(
    ("source", "times"),
    [
        # The next interval begins when the food ends: 5 + 4 + 5.
        (f"{FOOD}\nFI 5-s", [5, 14, 23, 32]),
        (f"{FOOD}\nFT 5-s", [5, 14, 23, 32]),
        ("FI 5-s", [5, 10, 15, 20, 25, 30]),
        ('@reinforcer("food", duration=4-s)\nFI 5-s', [5, 10, 15, 20, 25, 30]),
        # The first link is timed from the end of the food, and the second,
        # which no food precedes, from its onset: 8 + 4 + 3 + 5.
        (f"{FOOD}\nChain(FI 3-s, FI 5-s)", [8, 20, 32]),
        (f"{FOOD}\nChain(FR 1, Mult(FI 5-s, EXT) @components(duration=60-s))", [5, 14, 23, 32]),
        # Mult stops for the food once, not once more in its component.
        (f"{FOOD}\nMult(FI 5-s, EXT)", [5]),
        (f"{FOOD}\nMult(FI 5-s, FI 5-s) @components(duration=60-s)", [5, 14, 23, 32]),
    ],
)
def test_times_of_reinforcement(engine: Any, source: str, times: list[int]) -> None:
    assert _reinforced(from_dsl(_parse(source), engine=engine), 32) == times


@pytest.mark.parametrize("engine", ["python", "rust"])
def test_availability_times_the_next_interval_from_when_the_food_was_ready(engine: Any) -> None:
    # Ready at 5 and taken at 7: the next is ready at 10, and the food that
    # began at 7 is over at 11.
    silent = range(1, 7)
    ready = from_dsl(_parse(f"{AVAILABLE}\nFI 5-s"), engine=engine)
    assert _reinforced(ready, 21, silent) == [7, 11, 15, 20]
    delivered = from_dsl(_parse("FI 5-s"), engine=engine)
    assert _reinforced(delivered, 21, silent) == [7, 12, 17]


def test_times_are_in_the_clock_unit_of_the_caller() -> None:
    spec = to_spec(_parse(f"{FOOD}\nFI 5-s"), time_unit_seconds=1000.0)
    assert spec["params"] == {"interval": 5_000.0, "reinforcer_duration": 4_000.0}


def test_an_expression_without_a_program() -> None:
    program = _parse(f"FI 5-s {FOOD}")
    assert to_spec(program.schedule) == to_spec(program)


@pytest.mark.parametrize("build", [from_dsl, to_spec])
@pytest.mark.parametrize(
    ("source", "message"),
    [
        ('@reinforcer("food", clock_resume="post_consumption")\nFI 5-s', "needs duration"),
        (f"Conc(FI 5-s {FOOD}, FI 9-s, COD=0-s)", "some components only"),
    ],
)
def test_programs_that_are_errors(build: Any, source: str, message: str) -> None:
    with pytest.raises(ScheduleConfigError, match=message):
        build(_parse(source))


@pytest.mark.parametrize("build", [from_dsl, to_spec])
@pytest.mark.parametrize(
    ("source", "named"),
    [("RI 5-s", "RI"), ("DRO 5-s", "DRO"), ("Conc(FI 5-s, DRL 5-s, COD=0-s)", "DRL")],
)
def test_a_schedule_whose_clock_does_not_stop_is_named(
    build: Any, source: str, named: str
) -> None:
    with pytest.raises(SpecUnrepresentableError, match=named):
        build(_parse(f"{FOOD}\n{source}"))


def test_a_refused_program_leaves_nothing_for_the_next_one() -> None:
    with pytest.raises(SpecUnrepresentableError):
        to_spec(_parse(f"{FOOD}\nTand(FI 5-s, RI 5-s)"))
    assert to_spec(_parse("FI 5-s"))["params"] == {"interval": 5.0}
