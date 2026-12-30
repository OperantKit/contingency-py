"""How the components of a multiple schedule take turns.

Reynolds (1961, p. 58) ran sessions of 30 cycles, each 3 min of the first
component followed by 3 min of the second, both VI 3 min: the component
changes with time, not with reinforcement. Ferster & Skinner (1957)
define the multiple schedule as components "alternating usually at
random", report key colours changing at random after reinforcement (the
same colour can come again), and changes every 4 min "without respect
to reinforcement". The default stays a cyclic change after each
reinforcement.
"""

from __future__ import annotations

import pytest

from contingency import ResponseEvent
from contingency.conformance.spec import build_schedule_from_spec
from contingency.errors import ScheduleConfigError
from contingency.schedules import FI, FR, VI, Multiple


def _respond(schedule: Multiple, t: float) -> tuple[bool, str]:
    out = schedule.step(t, ResponseEvent(time=t))
    return out.reinforced, str(out.meta["current_component"])


def test_mult_vi3_vi3_alternates_every_180_s() -> None:
    mult = Multiple(
        [VI(180.0, seed=7), VI(180.0, seed=11)],
        stimuli=["red", "green"],
        component_duration=180.0,
    )
    reinforced = {"red": 0, "green": 0}
    for i in range(30 * 360):
        hit, name = _respond(mult, float(i))
        assert name == ("red" if (i // 180) % 2 == 0 else "green"), i
        reinforced[name] += hit
    # Both components reinforced many times without ending a period.
    assert min(reinforced.values()) >= 10, reinforced
    assert mult.component_duration == 180.0


def test_timed_change_happens_at_the_boundary_not_the_next_step() -> None:
    mult = Multiple([FI(15.0), FR(1000)], component_duration=10.0)
    _respond(mult, 0.0)
    # Boundaries 10 (-> comp_1) and 20 (-> comp_0) pass between the
    # steps; the FI clock has run 10 s + 1 s.
    assert _respond(mult, 21.0) == (False, "comp_0")
    assert not mult.step(24.9).reinforced
    assert _respond(mult, 25.0) == (True, "comp_0")


def test_timed_and_random_change_only_at_period_ends() -> None:
    mult = Multiple([FR(1), FR(1)], component_duration=240.0, order="random", seed=9)
    firsts = []
    for period in range(20):
        names = {_respond(mult, float(period * 240 + i))[1] for i in range(240)}
        assert len(names) == 1, period
        firsts.append(names.pop())
    assert any(a == b for a, b in zip(firsts, firsts[1:], strict=False))
    assert any(a != b for a, b in zip(firsts, firsts[1:], strict=False))


def _random_names(seed: int, n: int) -> list[str]:
    mult = Multiple([FR(1), FR(1), FR(1)], order="random", seed=seed)
    return [_respond(mult, float(i + 1))[1] for i in range(n)]


def test_random_order_can_repeat_a_component_and_is_seeded() -> None:
    names = _random_names(3, 300)
    assert any(a == b for a, b in zip(names, names[1:], strict=False))
    assert all(names.count(f"comp_{k}") > 60 for k in range(3))
    assert names == _random_names(3, 300)
    assert names != _random_names(4, 300)


def test_reset_replays_the_random_order() -> None:
    mult = Multiple([FR(1), FR(1), FR(1)], order="random", seed=5)
    first = [_respond(mult, float(i))[1] for i in range(1, 41)]
    mult.reset()
    assert [_respond(mult, float(i))[1] for i in range(1, 41)] == first


def test_default_is_cyclic_after_reinforcement() -> None:
    mult = Multiple([FR(1), FR(1)])
    assert [_respond(mult, float(i))[1] for i in range(1, 5)] == [
        "comp_0",
        "comp_1",
        "comp_0",
        "comp_1",
    ]
    assert mult.component_duration is None
    assert mult.order == "cyclic"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"component_duration": 0.0},
        {"component_duration": float("nan")},
        {"order": "shuffle"},
        {"seed": 1},
        {"order": "random", "seed": -1},
        {"order": "random", "seed": True},
        {"order": "random", "seed": 1.5},
    ],
)
def test_bad_settings_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ScheduleConfigError):
        Multiple([FR(1), FR(1)], **kwargs)  # type: ignore[arg-type]


def test_spec_passes_the_settings_through() -> None:
    mult = build_schedule_from_spec(
        {
            "type": "Multiple",
            "params": {
                "components": [{"type": "CRF"}, {"type": "CRF"}],
                "component_duration": 2.0,
                "order": "random",
                "seed": 1,
            },
        }
    )
    assert isinstance(mult, Multiple)
    assert mult.component_duration == 2.0
    assert mult.order == "random"
