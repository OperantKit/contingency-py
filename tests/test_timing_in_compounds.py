"""``timing`` and ``reinforcer_duration`` inside compounds, and the operandum
of the reinforcers of ``Concurrent``, against times worked out by hand."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pytest

from contingency.entities import ResponseEvent
from contingency.errors import ScheduleStateError
from contingency.schedules import (
    EXT,
    FI,
    FR,
    FT,
    VI,
    VT,
    Alternative,
    Concurrent,
    Conjunctive,
    Multiple,
    Tandem,
)

pytestmark = pytest.mark.unit

CLOCK = "by_the_clock"


def _run(schedule: Any, responses: Iterable[float], ticks: Iterable[float] = ()) -> list[float]:
    """The times of reinforcement."""
    responses = set(responses)
    return [
        t
        for t in sorted(responses | set(ticks))
        if schedule.step(t, ResponseEvent(t) if t in responses else None).reinforced
    ]


@pytest.mark.parametrize("every", [4, 2, 1])
def test_an_interval_left_by_time_is_restarted_where_it_was_left(every: int) -> None:
    # Left at 7, 3 before its end; FR 3 delivers at 9, so it ends at 12.
    first = Multiple([FI(10.0, timing=CLOCK), EXT()], component_duration=7.0)
    schedule = Alternative(first, FR(3))
    assert _run(schedule, [5, 8, 9, 11.9, 12], range(0, 10, every)) == [9, 12]


def test_opportunities_not_obtained_are_cancelled() -> None:
    # Left at 12 with the opportunity of 10; the next is that of 15, 3 after
    # the return at 24.
    schedule = Multiple(
        [FI(5.0, timing=CLOCK), EXT()], component_duration=12.0, unobtained="cancel"
    )
    assert _run(schedule, [24.0, 26.5, 27.0], range(24)) == [27.0]


def test_time_that_passes_while_conjunctive_waits_is_not_queued() -> None:
    schedule = Conjunctive(FT(10.0, timing=CLOCK), FR(1))
    assert _run(schedule, [*range(25, 37), 40], range(41)) == [25, 30, 40]


def test_a_multiple_inside_waits_for_the_reinforcer_that_was_delivered() -> None:
    inner = Multiple([FI(10.0), FI(10.0)], reinforcer_duration=[6.0, 2.0])
    outer = Multiple([inner, EXT()], component_duration=1000.0, reinforcer_duration=2.0)
    assert _run(outer, range(61)) == [10, 26, 38, 54]


def test_a_reinforcer_from_outside_waits_for_the_component_in_force() -> None:
    # 20: FR 1 delivers from outside; component 1 waits its own 6 s.
    inner = Multiple([FI(5.0), FI(5.0)], reinforcer_duration=[2.0, 6.0])
    schedule = Multiple([inner, FR(1)])
    assert _run(schedule, [5, *range(20, 32)]) == [5, 20, 31]


def test_a_held_reinforcer_is_presented_when_it_is_delivered() -> None:
    # 4: held by the COD. 7: collected, and its 2 s are left out of the
    # interval that began at 4.
    components = {"L": FT(4.0, reinforcer_duration=2.0), "R": EXT()}
    schedule = Concurrent(components, cod=3.0)
    keys = {1: "R", 4: "L", 7: "L"}
    times = [
        t
        for t in range(12)
        if schedule.step(t, ResponseEvent(t, keys[t]) if t in keys else None).reinforced
    ]
    assert times == [7, 10]


def test_what_ends_while_conjunctive_waits_is_dropped_across_components() -> None:
    # The FI is met at 5 and the reinforcer delivered at 15 on the clock of
    # the component (24), so the next end is 20.
    schedule = Multiple([Conjunctive(FI(5.0, timing=CLOCK), FR(3)), EXT()], component_duration=9.0)
    responses = [5, 23.5, 24, 24.2, 24.4, 24.6, 25]
    assert _run(schedule, responses, [8, 9, 18]) == [24]


@pytest.mark.parametrize("cls", [VI, VT])
def test_too_many_intervals_for_one_step_is_an_error(cls: Any) -> None:
    schedule = cls(3.0, seed=1, timing=CLOCK)
    schedule.step(0.0, ResponseEvent(0.0))
    with pytest.raises(ScheduleStateError):
        schedule.step(1e12, ResponseEvent(1e12))


@pytest.mark.parametrize(("delayed", "other"), [("left", "right"), ("right", "left")])
def test_a_reinforcer_is_of_the_component_that_produced_it(delayed: str, other: str) -> None:
    components = {"left": FR(5), "right": FR(5), delayed: Tandem([FR(1), FT(5.0)])}
    schedule = Concurrent(components)
    schedule.step(1.0, ResponseEvent(1.0, operandum=delayed))
    # The last response before the reinforcer is on the other operandum.
    schedule.step(3.0, ResponseEvent(3.0, operandum=other))
    out = schedule.step(6.0)
    assert out.reinforced
    assert out.meta["operandum"] == delayed
