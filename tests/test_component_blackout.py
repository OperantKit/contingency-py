"""The blackout between the components of ``Multiple`` and ``Mixed``. The
times were worked out by hand."""

from __future__ import annotations

from typing import Any

import pytest

from contingency.engine import from_spec
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules import EXT, FI, Mixed, Multiple

pytestmark = pytest.mark.unit


def _run(schedule: Any, last: int) -> tuple[list[int], list[tuple[int, Any]]]:
    fired: list[int] = []
    changes: list[tuple[int, Any]] = []
    for t in range(last + 1):
        out = schedule.step(float(t), ResponseEvent(time=float(t)))
        if out.reinforced:
            fired.append(t)
        at = out.meta.get("current_component", next(iter(out.meta), None))
        if not changes or changes[-1][1] != at:
            changes.append((t, at))
    return fired, changes


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        # The interval that ran out at 10 reinforces at the return at 26.
        (
            {},
            (
                [5, 26, 31],
                [(0, 0), (10, "blackout"), (13, 1), (23, "blackout"), (26, 0), (36, "blackout"),
                 (39, 1), (49, "finished")],
            ),
        ),
        # Three reinforcers of 2: the presentations end at 12 and at 42.
        (
            {"reinforcer_duration": 2.0},
            (
                [5, 28, 35],
                [(0, 0), (12, "blackout"), (15, 1), (25, "blackout"), (28, 0), (42, "blackout"),
                 (45, 1), (55, "finished")],
            ),
        ),
    ],
)
def test_a_blackout_separates_the_components(settings: dict[str, Any], expected: Any) -> None:
    given = {"component_duration": 10.0, "per_session": 2, "blackout": 3.0, **settings}
    mixed = Mixed([FI(5.0), EXT()], **given)
    assert mixed.blackout == 3.0
    assert _run(mixed, 60) == expected
    mixed.reset()
    assert _run(mixed, 60) == expected
    assert _run(from_spec(mixed._rust_spec()), 60) == expected
    fired, changes = _run(Multiple([FI(5.0), EXT()], ["0", "1"], **given), 60)
    named = [(t, str(at) if isinstance(at, int) else at) for t, at in expected[1]]
    assert (fired, changes) == (expected[0], named)


def test_zero_is_no_blackout() -> None:
    schedule = Mixed([FI(5.0), EXT()], blackout=0)
    assert schedule.blackout is None
    assert "blackout" not in schedule._rust_spec()["params"]


@pytest.mark.parametrize("blackout", [-1.0, float("inf"), "3 s", True])
def test_errors(blackout: Any) -> None:
    with pytest.raises(ScheduleConfigError, match="blackout"):
        Multiple([FI(5.0), EXT()], blackout=blackout)
