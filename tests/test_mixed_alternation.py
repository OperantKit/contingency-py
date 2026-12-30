"""``Mixed`` takes the settings of ``Multiple`` and decides as it does."""

from __future__ import annotations

from typing import Any

import pytest

from contingency.engine import from_spec
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules import EXT, FI, FR, VI, Mixed, Multiple

pytestmark = pytest.mark.unit

SETTINGS: list[dict[str, Any]] = [
    {},
    {"component_duration": 20.0},
    {"order": "random", "seed": 3},
    {"component_duration": 20.0, "order": "random", "seed": 3},
    {"component_duration": 20.0, "reinforcer_duration": 4.0},
    {"component_duration": 20.0, "reinforcer_duration": [2.0, 6.0, 0.0]},
]


def _components() -> list[Any]:
    return [VI(7.0, seed=3), FR(9), FI(5.0)]


def _run(schedule: Any) -> list[tuple[bool, Any]]:
    steps = []
    for t in range(600):
        out = schedule.step(float(t), ResponseEvent(time=float(t)))
        steps.append((out.reinforced, out.meta["current_component"]))
    return steps


@pytest.mark.parametrize("settings", SETTINGS)
def test_mixed_decides_as_multiple(settings: dict[str, Any]) -> None:
    mixed = Mixed(_components(), **settings)
    multiple = Multiple(_components(), **settings)
    steps = _run(mixed)
    assert steps == [(hit, int(name.removeprefix("comp_"))) for hit, name in _run(multiple)]
    mixed.reset()
    assert _run(mixed) == steps
    assert _run(from_spec(mixed._rust_spec())) == steps


def test_components_change_by_time() -> None:
    schedule = Mixed([FI(5.0), EXT()], component_duration=60.0)
    components = [c for _, c in _run(schedule)]
    assert [t for t in range(1, 600) if components[t] != components[t - 1]] == list(
        range(60, 600, 60)
    )


def test_properties() -> None:
    plain = Mixed([FR(1), FR(2)])
    assert (plain.component_duration, plain.order, plain.reinforcer_duration) == (
        None,
        "cyclic",
        None,
    )
    timed = Mixed(
        [FR(1), FR(2)], component_duration=60, order="random", reinforcer_duration=4
    )
    assert (timed.component_duration, timed.order, timed.reinforcer_duration) == (
        60.0,
        "random",
        (4.0, 4.0),
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"component_duration": 0},
        {"component_duration": "60"},
        {"order": "fixed"},
        {"seed": 1},
        {"reinforcer_duration": -1},
        {"reinforcer_duration": [1.0]},
    ],
)
def test_invalid_settings(settings: dict[str, Any]) -> None:
    with pytest.raises(ScheduleConfigError):
        Mixed([FR(1), FR(2)], **settings)
