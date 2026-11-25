"""Interval components of Alternative and Conjunctive after a reinforcer.

A fixed interval is "measured from the preceding reinforcement" (Ferster &
Skinner, 1957, chapter 2). An FI, VI or RI component must therefore time its next
interval from the reinforcer, whichever component delivered it, and not from
the start of the session.

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contingency.entities import ResponseEvent
from contingency.interfaces import Schedule
from contingency.schedules import FI, FR, RI, VI, Alternative, Conjunctive, LimitedHold

INTERVALS: list[tuple[str, Callable[[], Schedule]]] = [
    ("FI", lambda: FI(2.0)),
    ("VI", lambda: VI(2.0, n_intervals=5, seed=3)),
    ("RI", lambda: RI(2.0, seed=3)),
    ("LimitedHold(FI)", lambda: LimitedHold(FI(2.0), hold=1.0)),
    ("LimitedHold(VI)", lambda: LimitedHold(VI(2.0, n_intervals=5, seed=3), hold=1.0)),
]
each_interval = pytest.mark.parametrize(
    "make", [m for _, m in INTERVALS], ids=[name for name, _ in INTERVALS]
)
OUT_OF_REACH = 10_000


def respond(schedule: Schedule, times: list[float]) -> list[bool]:
    return [schedule.step(t, ResponseEvent(t)).reinforced for t in times]


def test_alternative_fi_is_timed_from_its_own_reinforcer() -> None:
    schedule = Alternative(FR(5), FI(2.0))
    assert respond(schedule, [2.0, 2.25, 2.5, 2.75, 4.0]) == [True, False, False, False, True]


def test_alternative_fi_is_timed_from_the_reinforcer_of_the_other_component() -> None:
    schedule = Alternative(FR(3), FI(2.0))
    # FR 3 wins at 1.5, so FI 2 is due at 3.5 (not at 2.0).
    assert respond(schedule, [0.5, 1.0, 1.5, 3.0, 3.5]) == [False, False, True, False, True]


def test_alternative_order_of_the_components_does_not_matter() -> None:
    schedule = Alternative(FI(2.0), FR(3))
    # FR 3 wins at 1.5 as the second component; FI 2 is due at 3.5.
    assert respond(schedule, [0.5, 1.0, 1.5, 3.0, 3.5]) == [False, False, True, False, True]


def test_alternative_limited_hold_starts_over_when_the_ratio_wins() -> None:
    schedule = Alternative(FR(3), LimitedHold(FI(2.0), hold=1.0))
    assert respond(schedule, [0.5, 1.0, 1.5, 3.0, 3.5]) == [False, False, True, False, True]


def test_conjunctive_fi_is_timed_from_the_reinforcer() -> None:
    schedule = Conjunctive(FR(1), FI(2.0))
    assert respond(schedule, [2.0, 2.25, 2.5, 2.75, 4.0]) == [True, False, False, False, True]


@each_interval
@given(ticks=st.lists(st.integers(1, 12), min_size=1, max_size=60))
def test_alternative_with_an_unreachable_ratio_is_the_interval_schedule(
    make: Callable[[], Schedule], ticks: list[int]
) -> None:
    times = [sum(ticks[: i + 1]) * 0.25 for i in range(len(ticks))]
    alone = respond(make(), times)
    assert respond(Alternative(FR(OUT_OF_REACH), make()), times) == alone
    assert respond(Alternative(make(), FR(OUT_OF_REACH)), times) == alone


@each_interval
@given(ticks=st.lists(st.integers(1, 12), min_size=1, max_size=60))
def test_conjunctive_with_fr1_is_the_interval_schedule(
    make: Callable[[], Schedule], ticks: list[int]
) -> None:
    times = [sum(ticks[: i + 1]) * 0.25 for i in range(len(ticks))]
    alone = respond(make(), times)
    assert respond(Conjunctive(FR(1), make()), times) == alone
    assert respond(Conjunctive(make(), FR(1)), times) == alone


@given(
    ratio=st.integers(1, 6),
    interval=st.integers(1, 16),
    ticks=st.lists(st.tuples(st.integers(1, 6), st.booleans()), min_size=1, max_size=80),
)
def test_alternative_fr_fi_matches_the_definition(
    ratio: int, interval: int, ticks: list[tuple[int, bool]]
) -> None:
    """A response is reinforced iff it is the ratio-th since the preceding
    reinforcer or comes at least the interval after it (0 at the start)."""
    schedule = Alternative(FR(ratio), FI(interval * 0.25))
    now = last = count = 0
    for step, responds in ticks:
        now += step
        event = ResponseEvent(now * 0.25) if responds else None
        expected = False
        if responds:
            count += 1
            expected = count >= ratio or now - last >= interval
        assert schedule.step(now * 0.25, event).reinforced == expected
        if expected:
            last, count = now, 0


def test_reset_puts_the_interval_back_at_time_zero() -> None:
    schedule = Alternative(FR(5), FI(2.0))
    respond(schedule, [2.0, 2.5])
    schedule.reset()
    assert respond(schedule, [1.0, 2.0, 2.5]) == [False, True, False]
