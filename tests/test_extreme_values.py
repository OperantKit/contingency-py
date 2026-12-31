"""Values that would exhaust the memory, overflow or not return are errors."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.schedules import EXT, VI, VR, VT, DeltaP, Multiple, Percentile

pytestmark = pytest.mark.unit

LARGEST = 10_000


@pytest.mark.parametrize("cls", [VR, VI, VT])
def test_n_intervals_has_a_largest_value(cls: Any) -> None:
    cls(5.0, n_intervals=LARGEST, seed=1)
    for n in (LARGEST + 1, 2**63 - 1):
        with pytest.raises(ScheduleConfigError):
            cls(5.0, n_intervals=n, seed=1)


def test_the_window_of_percentile_has_a_largest_value() -> None:
    Percentile("irt", 50, window=LARGEST)
    for window in (LARGEST + 1, 2**32 - 1):
        with pytest.raises(ScheduleConfigError):
            Percentile("irt", 50, window=window)


@pytest.mark.parametrize(
    "build", [lambda: VR(1e300), lambda: VI(1.7e308), lambda: VT(1.7e308)], ids=["VR", "VI", "VT"]
)
def test_the_values_of_a_series_can_be_added_up(build: Callable[[], Any]) -> None:
    with pytest.raises(ScheduleConfigError):
        build()


def test_one_step_of_delta_p_passes_a_million_cycles_at_most() -> None:
    schedule = DeltaP(0.5, 1.0, 1.0, seed=1)
    schedule.step(0.0)
    with pytest.raises(ScheduleStateError):
        schedule.step(500_000.5)
    assert schedule.step(500_000.0).reinforced


def test_one_step_passes_a_million_components_at_most() -> None:
    schedule = Multiple([EXT(), EXT()], component_duration=1.0)
    schedule.step(0.0)
    with pytest.raises(ScheduleStateError):
        schedule.step(1e10)
    schedule.step(1.0)
