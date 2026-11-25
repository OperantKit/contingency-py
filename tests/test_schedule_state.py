"""``state()`` / ``restore()`` of FR and VI.

A schedule stopped after any number of steps, saved with ``state()`` and
restored into a new instance gives the same outcomes for the remaining
steps as the schedule that was not stopped.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contingency import ResponseEvent
from contingency.engine import rust_engine_available
from contingency.errors import ScheduleConfigError
from contingency.schedules import FI, FR, VI, LimitedHold

pytestmark = pytest.mark.skipif(
    not rust_engine_available(), reason="contingency_core is not installed"
)

Step = tuple[float, ResponseEvent | None]

SEEDS = st.one_of(st.none(), st.integers(min_value=0, max_value=2**64 - 1))


@st.composite
def step_lists(draw: st.DrawFn) -> list[Step]:
    """Responses and ticks at increasing times."""
    gaps = draw(
        st.lists(
            st.tuples(st.floats(min_value=0.0, max_value=20.0), st.booleans()),
            min_size=1,
            max_size=120,
        )
    )
    steps: list[Step] = []
    now = 0.0
    for gap, responded in gaps:
        now += gap
        steps.append((now, ResponseEvent(now, "left") if responded else None))
    return steps


def run(schedule: Any, steps: list[Step]) -> list[Any]:
    return [schedule.step(now, event) for now, event in steps]


def responses(n: int, gap: float = 1.0, start: float = 0.0) -> list[Step]:
    times = [start + gap * (i + 1) for i in range(n)]
    return [(t, ResponseEvent(t)) for t in times]


def through_json(state: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(state))  # type: ignore[no-any-return]


@given(n=st.integers(min_value=1, max_value=12), steps=step_lists(), data=st.data())
def test_fr_restored_continues_like_the_uninterrupted_run(
    n: int, steps: list[Step], data: st.DataObject
) -> None:
    cut = data.draw(st.integers(min_value=0, max_value=len(steps)))
    uninterrupted = run(FR(n), steps)

    stopped = FR(n)
    run(stopped, steps[:cut])
    resumed = FR(n)
    resumed.restore(through_json(stopped.state()))

    assert run(resumed, steps[cut:]) == uninterrupted[cut:]


@given(
    mean=st.floats(min_value=0.5, max_value=10.0),
    n_intervals=st.integers(min_value=1, max_value=12),
    seed=SEEDS,
    steps=step_lists(),
    data=st.data(),
)
def test_vi_restored_continues_like_the_uninterrupted_run(
    mean: float, n_intervals: int, seed: int | None, steps: list[Step], data: st.DataObject
) -> None:
    cut = data.draw(st.integers(min_value=0, max_value=len(steps)))
    # The run that goes on past the cut is the same object whose state was
    # taken, so that an unseeded VI has one sequence to compare with.
    uninterrupted = VI(mean, n_intervals=n_intervals, seed=seed)
    run(uninterrupted, steps[:cut])
    saved = through_json(uninterrupted.state())
    expected = run(uninterrupted, steps[cut:])

    resumed = VI(mean, n_intervals=n_intervals, seed=seed)
    resumed.restore(saved)

    assert run(resumed, steps[cut:]) == expected


def test_vi_restored_past_the_end_of_its_first_cycle() -> None:
    """The next cycle is drawn from the RNG, not from the first sequence."""
    steps = responses(600)
    uninterrupted = run(VI(5.0, n_intervals=4, seed=11), steps)
    reinforced = [i for i, outcome in enumerate(uninterrupted) if outcome.reinforced]
    assert len(reinforced) > 20
    for cut in (reinforced[3], reinforced[4], reinforced[4] + 1, reinforced[9]):
        stopped = VI(5.0, n_intervals=4, seed=11)
        run(stopped, steps[:cut])
        resumed = VI(5.0, n_intervals=4, seed=11)
        resumed.restore(through_json(stopped.state()))
        assert run(resumed, steps[cut:]) == uninterrupted[cut:]


def test_state_holds_the_spec_and_the_steps_since_reset() -> None:
    schedule = FR(3)
    schedule.step(0, ResponseEvent(0, "left"))
    schedule.reset()
    schedule.step(1, ResponseEvent(1, "left"))
    schedule.step(2)
    assert schedule.state() == {
        "spec": {"type": "FR", "params": {"n": 3}},
        "steps": [[1.0, [1.0, "left"]], [2.0, None]],
    }


def test_state_of_vi_holds_the_seed_it_runs_on() -> None:
    seeded = VI(5.0, seed=7).state()
    assert seeded["seed"] == 7
    assert seeded["spec"]["params"]["seed"] == 7
    unseeded = VI(5.0)
    assert unseeded.state()["seed"] is None
    before = unseeded.state()["spec"]["params"]["seed"]
    assert isinstance(before, int)
    unseeded.reset()
    assert unseeded.state()["spec"]["params"]["seed"] != before


def test_changing_the_returned_state_does_not_change_the_schedule() -> None:
    schedule = FR(2)
    run(schedule, responses(1))
    state = schedule.state()
    state["steps"].clear()
    state["spec"]["params"]["n"] = 99
    assert schedule.step(2.0, ResponseEvent(2.0)).reinforced
    assert FR(2).state()["spec"]["params"]["n"] == 2


def test_restore_replaces_the_steps_of_the_schedule() -> None:
    saved = FR(3)
    run(saved, responses(2))
    other = FR(3)
    run(other, responses(1, start=50.0))
    other.restore(saved.state())
    assert other.state() == saved.state()
    assert other.step(3.0, ResponseEvent(3.0)).reinforced


def test_reset_after_restore_returns_to_the_start() -> None:
    steps = responses(100)
    first = run(VI(5.0, seed=7), steps)
    stopped = VI(5.0, seed=7)
    run(stopped, steps[:40])
    resumed = VI(5.0, seed=7)
    resumed.restore(stopped.state())
    resumed.reset()
    assert run(resumed, steps) == first


def test_restored_schedule_can_be_saved_and_copied() -> None:
    stopped = VI(5.0)
    run(stopped, responses(30))
    resumed = VI(5.0)
    resumed.restore(stopped.state())
    assert resumed.state() == stopped.state()
    rest = responses(60, start=30.0)
    assert run(copy.deepcopy(resumed), rest) == run(stopped, rest)


def test_limited_hold_takes_the_restored_sequence() -> None:
    """A VI restored from a state without steps is a VI with that sequence."""
    source = VI(5.0)
    restored = VI(5.0)
    restored.restore(source.state())
    steps = responses(200)
    assert run(LimitedHold(restored, 2.0), steps) == run(LimitedHold(source, 2.0), steps)


@pytest.mark.parametrize(
    ("target", "source"),
    [
        (lambda: FR(5), lambda: FR(3)),
        (lambda: FR(5), lambda: VI(5.0, seed=1)),
        (lambda: VI(5.0, seed=1), lambda: FR(3)),
        (lambda: VI(5.0, seed=1), lambda: VI(6.0, seed=1)),
        (lambda: VI(5.0, seed=1), lambda: VI(5.0, n_intervals=3, seed=1)),
        (lambda: VI(5.0, seed=1), lambda: VI(5.0, seed=2)),
        (lambda: VI(5.0), lambda: VI(5.0, seed=2)),
        (lambda: VI(5.0, seed=2), lambda: VI(5.0)),
    ],
)
def test_restore_rejects_the_state_of_another_schedule(
    target: Callable[[], Any], source: Callable[[], Any]
) -> None:
    saved = source().state()
    with pytest.raises(ScheduleConfigError):
        target().restore(saved)


FR5 = {"type": "FR", "params": {"n": 5}}


@pytest.mark.parametrize(
    "state",
    [
        None,
        [],
        {},
        {"spec": FR5},
        {"steps": []},
        {"spec": FR5, "steps": [], "more": 1},
        {"spec": FR5, "steps": "no"},
        {"spec": FR5, "steps": [1.0]},
        {"spec": FR5, "steps": [[1.0]]},
        {"spec": FR5, "steps": [["1.0", None]]},
        {"spec": FR5, "steps": [[True, None]]},
        {"spec": FR5, "steps": [[1.0, "left"]]},
        {"spec": FR5, "steps": [[1.0, [1.0]]]},
        {"spec": FR5, "steps": [[1.0, [None, "left"]]]},
        {"spec": FR5, "steps": [[1.0, [1.0, 3]]]},
        {"spec": FR5, "steps": [[10**400, None]]},
        {"spec": {"type": "FR", "params": []}, "steps": []},
        {"spec": FR5, "steps": [[2.0, None], [1.0, None]]},
        {"spec": FR5, "steps": [[2.0, [1.0, "left"]]]},
    ],
)
def test_restore_rejects_a_malformed_state_and_keeps_the_schedule(state: Any) -> None:
    schedule = FR(5)
    run(schedule, responses(4))
    before = schedule.state()
    with pytest.raises(ScheduleConfigError):
        schedule.restore(state)
    assert schedule.state() == before
    assert schedule.step(5.0, ResponseEvent(5.0)).reinforced


@pytest.mark.parametrize("seed", [True, 1.5, "7", -1, 2**64])
def test_restore_rejects_a_bad_seed_in_the_spec(seed: Any) -> None:
    schedule = VI(5.0)
    state = schedule.state()
    state["spec"]["params"]["seed"] = seed
    with pytest.raises(ScheduleConfigError):
        schedule.restore(state)


def test_schedules_without_state_do_not_offer_it() -> None:
    assert not hasattr(FI(5.0), "state")
    assert not hasattr(FI(5.0), "restore")
