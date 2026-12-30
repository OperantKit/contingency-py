"""VR, RR, VT, RT and PR inside Alternative and Conjunctive keep their series.

In a variable-ratio schedule reinforcements follow "a random series of
ratios" (Ferster & Skinner, 1957, chapter 2). A component must take the next
value after a reinforcer, whichever component delivered it, and not the first
value of its seed again.

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from contingency.entities import ResponseEvent
from contingency.interfaces import Schedule
from contingency.schedules import (
    FR,
    RR,
    RT,
    VR,
    VT,
    Alternative,
    Conjunctive,
    ProgressiveRatio,
)
from contingency.schedules.progressive import arithmetic

OUT_OF_REACH = 1_000_000


def reinforced_at(schedule: Schedule, n: int) -> list[int]:
    """The numbers of the responses, one per time unit, that are reinforced."""
    return [i for i in range(1, n + 1) if schedule.step(float(i), ResponseEvent(float(i))).reinforced]


def cycles(at: list[int]) -> list[int]:
    return [b - a for a, b in zip([0, *at], at)]


@pytest.mark.parametrize(
    "make", [lambda: VR(20, seed=7), lambda: RR(0.05, seed=7)], ids=["VR", "RR"]
)
def test_an_alternative_that_never_wins_changes_nothing(make: Callable[[], Schedule]) -> None:
    want = reinforced_at(make(), 5000)
    assert len(want) > 150
    assert reinforced_at(Alternative(make(), FR(OUT_OF_REACH)), 5000) == want
    assert reinforced_at(Conjunctive(FR(1), make()), 5000) == want


def test_a_vr_that_loses_takes_the_next_ratio() -> None:
    alone = cycles(reinforced_at(VR(20, seed=7), 5000))
    got = cycles(reinforced_at(Alternative(FR(15), VR(20, seed=7)), 2000))
    assert got == [min(ratio, 15) for ratio in alone[: len(got)]]


@pytest.mark.parametrize(
    "make", [lambda: VT(20.0, seed=7), lambda: RT(20.0, seed=7)], ids=["VT", "RT"]
)
def test_the_intervals_of_vt_and_rt_vary(make: Callable[[], Schedule]) -> None:
    alone = cycles(reinforced_at(make(), 3000))[1:]
    got = cycles(reinforced_at(Alternative(FR(OUT_OF_REACH), make()), 3000))[1:]
    # The interval starts on the step after the reinforcer.
    assert got == [length + 1 for length in alone[: len(got)]]


def test_a_progressive_ratio_rises_with_its_own_reinforcers_only() -> None:
    def pr() -> Schedule:
        return ProgressiveRatio(arithmetic(1, 5))  # 1, 6, 11, 16, ...

    want = [1, 7, 18, 34, 55, 81]
    assert reinforced_at(pr(), 100) == want
    assert reinforced_at(Alternative(pr(), FR(OUT_OF_REACH)), 100) == want
    assert reinforced_at(Conjunctive(FR(1), pr()), 100) == want
    # FR 8 wins every cycle once the ratio is 11.
    assert reinforced_at(Alternative(pr(), FR(8)), 40) == [1, 7, 15, 23, 31, 39]
