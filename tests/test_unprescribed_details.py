"""Details that the sources of a schedule leave open or do in more than one way.

The series of VR and VT, the first response of DRL, the window of DRH.
"""

from __future__ import annotations

import pytest

from contingency.entities import ResponseEvent
from contingency.helpers.fleshler_hoffman import generate_intervals, generate_ratios
from contingency.interfaces import Schedule
from contingency.schedules import DRH, DRL


def _reinforced(schedule: Schedule, now: float) -> bool:
    return schedule.step(now, ResponseEvent(time=now)).reinforced


@pytest.mark.parametrize("mean", [3, 5, 10, 20, 60, 150])
def test_ratios_are_the_rounded_progression_with_its_largest_value_adjusted(mean: int) -> None:
    """Nevin et al. (2001) made their ratios so; the mean is the nominal value."""
    ratios = sorted(generate_ratios(mean, 12, seed=1))
    values = sorted(generate_intervals(mean, 12, seed=1))
    assert sum(ratios) == mean * 12
    assert ratios[:-1] == [max(1, round(v)) for v in values[:-1]]


def test_the_first_response_of_drl_is_reinforced_whenever_it_comes() -> None:
    """It has no interresponse time. A timer that starts with the session would not do so."""
    drl = DRL(5.0)
    assert not drl.step(0.0).reinforced
    assert [_reinforced(drl, t) for t in (1.0, 5.5, 10.5)] == [True, False, True]


def test_the_window_of_drh_slides() -> None:
    """Three responses within 3 s (Nevin, 1974), wherever the 3 s begin."""
    drh = DRH(3, 3.0)
    # In periods from 0 to 3 and 3 to 6 there would be two and one.
    assert [_reinforced(drh, t) for t in (2.0, 2.5, 4.0)] == [False, False, True]
    drh.reset()
    # A response counts in full until it leaves the window.
    assert [_reinforced(drh, t) for t in (0.0, 0.1, 3.0, 3.5)] == [False, False, True, False]
