"""A later component is timed from the transition into it.

Ferster & Skinner (1957, ch. 2, def. H): "In tand FR 300 FI 5 a response
is reinforced after the lapse of 5 seconds, timed from the completion of
300 responses." An FI component of a mixed schedule is timed from the
preceding reinforcement (defs. C and L), including one produced by the
other component. These hold however the caller steps: here only
responses are stepped, with no tick at the transition. FT, VT, RT and
DRO, which start their own clock, count from the transition as well.
"""

from __future__ import annotations

from collections.abc import Iterable

import pytest

from contingency import ResponseEvent
from contingency.schedules import DRO, FI, FR, FT, RT, VT, Chained, Mixed, Multiple, Tandem


def _reinforced_at(schedule: object, times: Iterable[float]) -> list[float]:
    out = []
    for t in times:
        if schedule.step(t, ResponseEvent(time=t)).reinforced:  # type: ignore[attr-defined]
            out.append(t)
    return out


@pytest.mark.parametrize(
    "make",
    [
        lambda: Tandem([FR(3), FI(5.0)]),
        lambda: Chained([FR(3), FI(5.0)]),
    ],
    ids=["tandem", "chained"],
)
def test_fi_link_is_timed_from_the_completion_of_the_ratio(make: object) -> None:
    # FR 3 completes at 2 s, so FI 5 elapses at 7 s.
    times = [0.0, 1.0, 2.0, 3.0, 6.0, 7.5, 8.5]
    assert _reinforced_at(make(), times) == [7.5]  # type: ignore[operator]


def test_multiple_fi_component_is_timed_from_the_component_change() -> None:
    times = [0.0, 1.0, 2.0, 3.0, 5.5, 6.5]
    assert _reinforced_at(Multiple([FR(3), FI(4.0)]), times) == [2.0, 6.5]


def test_mixed_fi_component_is_timed_from_the_preceding_reinforcement() -> None:
    times = [float(t) for t in range(1, 15)]
    assert _reinforced_at(Mixed([FR(3), FI(4.0)]), times) == [3.0, 7.0, 10.0, 14.0]


EVERY_SECOND = [float(t) for t in range(31)]


def test_chained_ft_link_is_timed_from_every_completion() -> None:
    # FR 5 is completed at 4 and 19 s.
    assert _reinforced_at(Chained([FR(5), FT(10.0)]), EVERY_SECOND) == [14.0, 29.0]
    assert _reinforced_at(Tandem([FR(5), FT(10.0)]), EVERY_SECOND) == [14.0, 29.0]


@pytest.mark.parametrize("make", [Multiple, Mixed])
def test_ft_component_is_timed_from_the_preceding_reinforcement(make: type) -> None:
    times = [float(t) for t in range(15)]
    assert _reinforced_at(make([FR(3), FT(4.0)]), times) == [2.0, 6.0, 9.0, 13.0]


@pytest.mark.parametrize(
    "make",
    [lambda: VT(6.0, n_intervals=4, seed=3), lambda: RT(6.0, seed=3)],
    ids=["vt", "rt"],
)
def test_first_vt_and_rt_interval_is_timed_from_the_completion(make: object) -> None:
    grid = [k * 0.125 for k in range(800)]
    alone = make()  # type: ignore[operator]
    first = next(t for t in grid if alone.step(t).reinforced)
    assert first > 0.125
    schedule = Tandem([FR(1), make()])  # type: ignore[operator]
    schedule.step(3.0, ResponseEvent(time=3.0))
    assert next(t for t in grid if t > 3.0 and schedule.step(t).reinforced) == 3.0 + first


@pytest.mark.parametrize("dro_type", ["resetting", "momentary"])
def test_dro_link_is_timed_from_the_completion(dro_type: str) -> None:
    schedule = Tandem([FR(3), DRO(5.0, dro_type)])  # type: ignore[arg-type]
    assert _reinforced_at(schedule, [0.0, 1.0, 2.0]) == []
    assert [t for t in (3.5, 6.5, 7.0) if schedule.step(t).reinforced] == [7.0]
