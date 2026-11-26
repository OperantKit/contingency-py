"""Interval schedules inside compound components are timed from the reinforcer.

Alternative and Conjunctive start the next cycle of their components at a
reinforcer, and SecondOrder starts the next cycle of its unit at a unit
completion. When the component is itself a compound (Multiple, Concurrent,
Timeout, Overlay, ...), the FI, VI or RI inside it must be timed from there
too: a fixed interval is "measured from the preceding reinforcement"
(Ferster & Skinner, 1957, chapter 2).

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts.

Kelleher, R. T. (1966). Chaining and conditioned reinforcement. In
W. K. Honig (Ed.), *Operant behavior: Areas of research and application*
(pp. 160-212). Appleton-Century-Crofts.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contingency.entities import ResponseEvent
from contingency.interfaces import Schedule
from contingency.schedules import (
    EXT,
    FI,
    FR,
    RI,
    VI,
    Alternative,
    Chained,
    Concurrent,
    Conjunctive,
    Interpolate,
    LimitedHold,
    Mixed,
    Multiple,
    Overlay,
    ResponseCost,
    SecondOrder,
    Tandem,
    Timeout,
)

OP = "a"
OUT_OF_REACH = 10_000

INTERVALS: list[tuple[str, Callable[[], Schedule]]] = [
    ("FI", lambda: FI(2.0)),
    ("VI", lambda: VI(2.0, n_intervals=4, seed=3)),
    ("RI", lambda: RI(2.0, seed=3)),
    ("LimitedHold(VI)", lambda: LimitedHold(VI(2.0, n_intervals=4, seed=3), hold=0.6)),
]

# Compounds that reinforce exactly when the schedule they hold does, as long
# as they stay in their first component.
WRAPPERS: list[tuple[str, Callable[[Schedule], Schedule]]] = [
    ("ResponseCost", lambda s: ResponseCost(s, 1.0)),
    ("Timeout", lambda s: Timeout(s, 0.1)),
    ("Overlay", lambda s: Overlay(s, EXT())),
    ("Interpolate", lambda s: Interpolate(s, EXT(), 1e6, 1.0)),
    ("Concurrent", lambda s: Concurrent({OP: s, "b": EXT()})),
    ("Multiple", lambda s: Multiple([s, EXT()])),
    ("Mixed", lambda s: Mixed([s, EXT()])),
    ("SecondOrder", lambda s: SecondOrder(FR(1), s)),
    ("Alternative", lambda s: Alternative(FR(OUT_OF_REACH), s)),
]

each_interval = pytest.mark.parametrize(
    "make", [m for _, m in INTERVALS], ids=[name for name, _ in INTERVALS]
)
each_wrapper = pytest.mark.parametrize(
    "wrap", [w for _, w in WRAPPERS], ids=[name for name, _ in WRAPPERS]
)


def respond(schedule: Schedule, times: list[float]) -> list[bool]:
    return [schedule.step(t, ResponseEvent(t, operandum=OP)).reinforced for t in times]


def test_second_order_unit_is_timed_from_its_completion() -> None:
    schedule = SecondOrder(FR(1), FI(2.0))
    times = [2.0, 2.25, 2.5, 2.75, 4.0]
    assert respond(schedule, times) == [True, False, False, False, True]


def test_second_order_unit_without_a_reinforcer_is_timed_from_its_completion() -> None:
    schedule = SecondOrder(FR(3), FI(2.0))
    times = [i * 0.25 for i in range(1, 61)]
    reinforced = [t for t, r in zip(times, respond(schedule, times), strict=True) if r]
    assert reinforced == [6.0, 12.0]


@each_wrapper
def test_losing_compound_is_timed_from_the_reinforcer(
    wrap: Callable[[Schedule], Schedule],
) -> None:
    # FR 2 wins at 2.5, so the FI 4 inside the other component is due at 6.5.
    schedule = Alternative(wrap(FI(4.0)), FR(2))
    assert respond(schedule, [1.0, 2.5, 6.0]) == [False, True, False]
    outcome = schedule.step(6.5, ResponseEvent(6.5, operandum=OP))
    assert outcome.reinforced
    assert outcome.meta["alternative_winner"] == "first"


@pytest.mark.parametrize(
    "chain",
    [lambda: Chained([FI(2.0), FR(1)]), lambda: Tandem([FI(2.0), FR(1)])],
    ids=["Chained", "Tandem"],
)
def test_sequence_runs_its_first_component_from_the_reinforcer(
    chain: Callable[[], Schedule],
) -> None:
    schedule = Alternative(FR(OUT_OF_REACH), chain())
    times = [i * 0.25 for i in range(1, 41)]
    reinforced = [t for t, r in zip(times, respond(schedule, times), strict=True) if r]
    assert reinforced == [2.25, 4.5, 6.75, 9.0]


@each_interval
@each_wrapper
@given(ticks=st.lists(st.integers(1, 12), min_size=1, max_size=60))
def test_out_of_reach_alternative_leaves_the_compound_as_it_is(
    make: Callable[[], Schedule], wrap: Callable[[Schedule], Schedule], ticks: list[int]
) -> None:
    times = [sum(ticks[: i + 1]) * 0.25 for i in range(len(ticks))]
    alone = respond(make(), times)
    assert respond(Alternative(FR(OUT_OF_REACH), wrap(make())), times) == alone
    assert respond(Conjunctive(FR(1), wrap(make())), times) == alone
    assert respond(SecondOrder(FR(1), wrap(make())), times) == alone
