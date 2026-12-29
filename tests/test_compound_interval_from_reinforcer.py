"""Interval components of compound schedules time from the reinforcer.

A fixed-interval schedule reinforces "the first response occurring after
a given interval of time measured from the preceding reinforcement"
(Ferster & Skinner, 1957). Inside a compound schedule the interval
component is therefore timed again from the moment the compound
reinforces (or, in a second-order schedule, from the moment the unit
completes), not from time zero.

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts. https://doi.org/10.1037/10627-000

Kelleher, R. T. (1966). Chaining and conditioned reinforcement. In
W. K. Honig (Ed.), *Operant behavior: Areas of research and
application* (pp. 160-212). Appleton-Century-Crofts.
"""

from __future__ import annotations

import pytest

from contingency import ResponseEvent
from contingency.engine import rust_engine_available
from contingency.schedules import FI, FR, Alternative, SecondOrder

pytestmark = pytest.mark.skipif(
    not rust_engine_available(), reason="contingency_core is not installed"
)


def _reinforced_times(schedule: object, last_second: int) -> list[float]:
    """Respond once per second from 1 s to ``last_second`` s."""
    times: list[float] = []
    for second in range(1, last_second + 1):
        now = float(second)
        outcome = schedule.step(now, ResponseEvent(time=now))  # type: ignore[attr-defined]
        if outcome.reinforced:
            times.append(now)
    return times


def test_alternative_fi_component_times_from_each_reinforcer() -> None:
    """alt FR 100 FI 4, one response per second: the FI wins at 4, 8, 12, 16 s."""
    alt = Alternative(FR(100), FI(4.0))
    assert _reinforced_times(alt, 16) == [4.0, 8.0, 12.0, 16.0]


def test_second_order_fi_unit_times_from_each_unit_completion() -> None:
    """FR 3 (FI 4), one response per second.

    The FI 4 unit completes at 4, 8, 12, ... s; every third completion
    produces the primary reinforcer, at 12 and 24 s.
    """
    schedule = SecondOrder(FR(3), FI(4.0))
    assert _reinforced_times(schedule, 24) == [12.0, 24.0]
