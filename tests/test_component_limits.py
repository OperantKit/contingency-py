"""How many times in a row a component of ``Multiple`` or ``Mixed`` can be
presented, and how many times in a session."""

from __future__ import annotations

from itertools import groupby
from typing import Any

import pytest

from contingency.conformance.spec import build_schedule_from_spec
from contingency.engine import from_spec
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules import EXT, FI, FR, Mixed, Multiple

pytestmark = pytest.mark.unit

PODLESNIK: dict[str, Any] = {
    "component_duration": 60.0,
    "order": "random",
    "max_in_a_row": 2,
    "per_session": 12,
}


def _presented(schedule: Any, n: int) -> list[Any]:
    """The component in force in each of ``n`` periods of 60."""
    steps = []
    for k in range(n):
        now = k * 60.0 + 1.0
        out = schedule.step(now, ResponseEvent(time=now))
        steps.append(None if out.meta.get("finished") else out.meta["current_component"])
    return steps


@pytest.mark.parametrize("seed", range(20))
def test_every_component_is_presented_per_session_times(seed: int) -> None:
    mixed = Mixed([FI(5.0), FR(3), EXT()], seed=seed, **PODLESNIK)
    order = _presented(mixed, 37)
    assert order[36] is None and mixed.finished
    assert [order.count(i) for i in range(3)] == [12, 12, 12]
    assert max(len(list(run)) for _, run in groupby(order[:36])) <= 2
    mixed.reset()
    assert not mixed.finished
    assert _presented(mixed, 37) == order
    for same in (from_spec, build_schedule_from_spec):
        assert _presented(same(mixed._rust_spec()), 37) == order


def test_nothing_is_reinforced_after_the_last_presentation() -> None:
    mult = Multiple([FR(1), FR(1)], ["red", "green"], component_duration=10.0, per_session=1)
    assert mult.step(19.0, ResponseEvent(time=19.0)).reinforced
    for now in (20.0, 25.0, 500.0):
        out = mult.step(now, ResponseEvent(time=now))
        assert not out.reinforced
        assert dict(out.meta) == {"finished": True}


def test_properties() -> None:
    plain = Multiple([FR(1), FR(2)])
    assert (plain.max_in_a_row, plain.per_session, plain.finished) == (None, None, False)
    limited = Multiple([FR(1), FR(2)], **PODLESNIK)
    assert (limited.max_in_a_row, limited.per_session) == (2, 12)


@pytest.mark.parametrize("schedule", [Multiple, Mixed])
@pytest.mark.parametrize(
    "settings",
    [
        {"max_in_a_row": 2},
        {"max_in_a_row": 0, "order": "random"},
        {"max_in_a_row": True, "order": "random"},
        {"max_in_a_row": 1.0, "order": "random"},
        {"per_session": 0},
        {"per_session": -1},
        {"per_session": "12"},
        {"per_session": 2**32},
    ],
)
def test_settings_that_cannot_be_followed_are_errors(schedule: Any, settings: Any) -> None:
    with pytest.raises(ScheduleConfigError, match="max_in_a_row|per_session"):
        schedule([FR(1), FR(2)], **settings)


@pytest.mark.parametrize("schedule", [Multiple, Mixed])
def test_a_core_that_ignores_the_settings_is_too_old(
    schedule: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contingency.schedules import mixed, sequence

    class Old:
        def state(self) -> dict[str, Any]:
            return {"active_index": 0, "random_order": True, "component_duration": 60.0}

    module = sequence if schedule is Multiple else mixed
    monkeypatch.setattr(module, "compound_schedule", lambda spec, needs_state: Old())
    with pytest.raises(ScheduleConfigError, match="ignores max_in_a_row, per_session"):
        schedule([FR(1), FR(2)], **PODLESNIK)
