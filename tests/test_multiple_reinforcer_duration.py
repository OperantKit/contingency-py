"""The clocks of a multiple schedule stop while a reinforcer is presented.

"Component and VI timing was suspended during reinforcement" (Harper &
McLean, 1992, Experiment 1): a component lasts its duration without the
time of its reinforcers, and an interval goes on from where it was.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest

from contingency import ResponseEvent
from contingency.conformance.spec import build_schedule_from_spec
from contingency.errors import ScheduleConfigError
from contingency.schedules import EXT, FI, FR, FT, VI, Multiple


def _respond(schedule: Multiple, t: float) -> tuple[bool, str]:
    out = schedule.step(t, ResponseEvent(time=t))
    if out.reinforcer is not None:
        assert out.reinforcer.time == t
    return out.reinforced, str(out.meta["current_component"])


def _every_second(schedule: Multiple, last: int) -> tuple[list[int], list[int]]:
    """Reinforcement times and component onsets, one response per second."""
    steps = [_respond(schedule, float(t)) for t in range(last + 1)]
    names = [""] + [name for _, name in steps]
    fired = [t for t, (hit, _) in enumerate(steps) if hit]
    return fired, [t for t in range(last + 1) if names[t] != names[t + 1]]


def test_component_lasts_its_duration_without_its_reinforcers() -> None:
    plain = Multiple([FT(5.0), FT(5.0)], component_duration=10.0)
    assert _every_second(plain, 40)[1] == [0, 10, 20, 30, 40]
    mult = Multiple([FT(5.0), FT(5.0)], component_duration=10.0, reinforcer_duration=4.0)
    fired, onsets = _every_second(mult, 64)
    assert fired == [5, 19, 28, 37, 46, 55, 64]
    assert onsets == [0, 14, 28, 46, 64]
    mult.reset()
    assert _every_second(mult, 64) == (fired, onsets)


@pytest.mark.parametrize(
    "make",
    [
        lambda **kw: Multiple([VI(15.0, seed=7), VI(40.0, seed=11)], component_duration=60, **kw),
        lambda **kw: Multiple([VI(9.0, seed=5), FR(4)], **kw),
        lambda **kw: Multiple(
            [FI(7.0), FR(9)], component_duration=30, order="random", seed=3, **kw
        ),
    ],
    ids=["vi-vi-timed", "vi-fr-by-reinforcement", "fi-fr-random"],
)
def test_same_as_a_clock_that_leaves_the_reinforcers_out(
    make: Callable[..., Multiple],
) -> None:
    presented, plain = make(reinforcer_duration=4.0), make()
    left_out, hits = 0.0, 0
    for i in range(2000):
        t = i * 0.5
        expected = _respond(plain, t)
        assert _respond(presented, t + left_out) == expected, t
        if expected[0]:
            hits += 1
            assert not _respond(presented, t + left_out + 2.0)[0]
            left_out += 4.0
    assert hits > 20


def test_reinforcer_just_before_the_end_leaves_the_rest_of_the_component() -> None:
    mult = Multiple([FI(9.0), EXT()], component_duration=10.0, reinforcer_duration=4.0)
    assert _respond(mult, 9.5) == (True, "comp_0")
    assert _respond(mult, 13.75)[1] == "comp_0"
    assert _respond(mult, 14.0)[1] == "comp_1"
    # Exactly at the end, a response belongs to the next component.
    mult.reset()
    assert _respond(mult, 10.0) == (False, "comp_1")


def test_one_duration_per_component() -> None:
    mult = Multiple([FI(6.0), FI(6.0)], component_duration=10.0, reinforcer_duration=[2, 6])
    assert mult.reinforcer_duration == (2.0, 6.0)
    assert _every_second(mult, 28) == ([6, 18], [0, 12, 28])


@pytest.mark.parametrize("bad", [-1.0, float("nan"), "4", True, [1.0], [1.0, -1.0], [1.0, None]])
def test_bad_durations_are_rejected(bad: object) -> None:
    with pytest.raises(ScheduleConfigError):
        Multiple([FR(1), FR(1)], reinforcer_duration=bad)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [4.0, [4.0, 2.0]])
def test_spec_passes_the_setting_through(value: object) -> None:
    mult = build_schedule_from_spec(
        {
            "type": "Multiple",
            "params": {
                "components": [{"type": "CRF"}, {"type": "CRF"}],
                "reinforcer_duration": value,
            },
        }
    )
    assert isinstance(mult, Multiple)
    assert mult.reinforcer_duration == ((4.0, 4.0) if value == 4.0 else (4.0, 2.0))


def test_default_does_not_stop_the_clocks() -> None:
    assert Multiple([FR(1), FR(1)]).reinforcer_duration is None
