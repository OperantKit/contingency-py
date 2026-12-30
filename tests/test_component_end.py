"""What happens when the time of a component is over during a delay of
reinforcement, and to a reinforcer that was not obtained. The times were
worked out by hand."""

from __future__ import annotations

from typing import Any

import pytest

from contingency.engine import from_spec
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules import EXT, FI, FT, VI, Concurrent, Mixed, Multiple, SecondOrder, Tandem

pytestmark = pytest.mark.unit


def _run(schedule: Any, last: int, first_response: int = 0) -> tuple[list[int], list[int]]:
    """Reinforcement times and component onsets, one step per second."""
    fired, onsets, current = [], [], None
    for t in range(last + 1):
        event = ResponseEvent(time=float(t)) if t >= first_response else None
        out = schedule.step(float(t), event)
        if out.reinforced:
            fired.append(t)
        if out.meta["current_component"] != current:
            onsets.append(t)
            current = out.meta["current_component"]
    return fired, onsets


@pytest.mark.parametrize("schedule", [Multiple, Mixed])
@pytest.mark.parametrize(
    ("settings", "last", "expected"),
    [
        # FI 5 ends at 5, so the reinforcer is due at 8. The next component
        # shows at the step after it and lasts 6 from 8.
        ({"at_end": "finish"}, 30, ([8, 22], [0, 9, 14, 23, 28])),
        # The reinforcer is over at 12. Back at 18: FI until 23, delay until
        # 26, although the time is over at 24.
        ({"at_end": "finish", "reinforcer_duration": 4.0}, 29, ([8, 26], [0, 12, 18])),
        ({}, 30, ([14, 28], [0, 6, 12, 18, 24, 30])),
        # The delay starts anew with every presentation and is never over.
        ({"unobtained": "cancel"}, 30, ([], [0, 6, 12, 18, 24, 30])),
    ],
)
def test_a_component_that_ends_during_a_delay(
    schedule: Any, settings: dict[str, Any], last: int, expected: Any
) -> None:
    s = schedule([Tandem([FI(5.0), FT(3.0)]), EXT()], component_duration=6.0, **settings)
    assert (s.at_end, s.unobtained) == (
        settings.get("at_end", "cut"),
        settings.get("unobtained", "keep"),
    )
    assert _run(s, last) == expected
    s.reset()
    assert _run(s, last) == expected
    assert _run(from_spec(s._rust_spec()), last) == expected


@pytest.mark.parametrize(("unobtained", "fired"), [("keep", [20, 25]), ("cancel", [25])])
def test_a_reinforcer_that_was_not_obtained(unobtained: Any, fired: list[int]) -> None:
    # The interval ran out at 5; the first response comes at 11.
    s = Multiple([FI(5.0), EXT()], component_duration=10.0, unobtained=unobtained)
    assert _run(s, 29, first_response=11)[0] == fired


def test_errors() -> None:
    for settings in ({"at_end": "wait"}, {"unobtained": None}):
        with pytest.raises(ScheduleConfigError, match="at_end|unobtained"):
            Mixed([FI(5.0), EXT()], **settings)  # type: ignore[arg-type]
    for told in ({"at_end": "finish"}, {"unobtained": "cancel"}):
        with pytest.raises(ScheduleConfigError, match="component 0 is of a type"):
            Mixed([SecondOrder(FI(5.0), FI(1.0)), EXT()], **told)  # type: ignore[arg-type]
        Mixed([Concurrent({"a": VI(5.0), "b": VI(9.0)}), EXT()], **told)  # type: ignore[arg-type]
