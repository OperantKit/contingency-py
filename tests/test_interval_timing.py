"""Where FI and VI time the next interval from.

``timing="from_reinforcer"`` (the default) stops the timer for
``reinforcer_duration``; ``timing="by_the_clock"`` times each interval
from the end of the preceding one.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from contingency.conformance.spec import build_schedule_from_spec
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules import (
    EXT,
    FI,
    FR,
    VI,
    Alternative,
    Chained,
    Concurrent,
    LimitedHold,
    Multiple,
    SecondOrder,
)

MAKE: list[Callable[..., Any]] = [
    lambda **kw: FI(10.0, **kw),
    lambda **kw: VI(10.0, 6, 3, **kw),
]


def _respond(s: Any, t: float, operandum: str = "main") -> bool:
    return bool(s.step(t, ResponseEvent(time=t, operandum=operandum)).reinforced)


def _times(s: Any, dt: float, until: float) -> list[float]:
    """Reinforced times of a response every ``dt``."""
    return [i * dt for i in range(1, round(until / dt) + 1) if _respond(s, i * dt)]


def test_fi_is_timed_from_the_end_of_the_reinforcer() -> None:
    assert _times(FI(10.0), 1.0, 40.0) == [10.0, 20.0, 30.0, 40.0]
    assert _times(FI(10.0, reinforcer_duration=4.0), 1.0, 52.0) == [10.0, 24.0, 38.0, 52.0]


@pytest.mark.parametrize("make", MAKE)
def test_session_time_without_the_reinforcers_is_unchanged(make: Callable[..., Any]) -> None:
    def session(s: Any, duration: float) -> list[float]:
        spent, out = 0.0, []
        for i in range(1, 1001):
            if _respond(s, i * 0.5 + spent):
                out.append(i * 0.5)
                spent += duration
        return out

    plain = session(make(), 0.0)
    assert len(plain) > 30
    assert session(make(reinforcer_duration=4.0), 4.0) == plain


def test_by_the_clock() -> None:
    s = FI(10.0, timing="by_the_clock", reinforcer_duration=3.0)
    assert _times(s, 3.0, 60.0) == [12.0, 21.0, 30.0, 42.0, 51.0, 60.0]
    # Shorter than the reinforcer: due again as soon as it ends.
    s = FI(4.0, timing="by_the_clock", reinforcer_duration=5.0)
    assert _times(s, 0.5, 20.0) == [4.0, 9.0, 14.0, 19.0]


def test_limited_hold_opens_after_the_interval() -> None:
    for t, want in [(12.9, False), (13.0, True), (15.1, False)]:
        s = LimitedHold(FI(5.0, reinforcer_duration=3.0), 2.0)
        assert _respond(s, 5.0)
        assert _respond(s, t) is want


def test_compounds_count_the_reinforcer_once() -> None:
    fi = lambda v=10.0: FI(v, reinforcer_duration=4.0)  # noqa: E731
    assert _times(Alternative(fi(), FR(100)), 1.0, 40.0) == [10.0, 24.0, 38.0]
    mult = Multiple([fi(), EXT()], component_duration=60.0)
    assert _times(mult, 1.0, 140.0) == [10.0, 24.0, 38.0, 52.0, 126.0, 140.0]
    # The first link ends without a reinforcer.
    chain = Chained([FR(1), fi(5.0)])
    assert [t for t in (1.0, 5.9, 6.0) if _respond(chain, t)] == [6.0]
    # Units end at 5, 10 (food until 14), 19, 24.
    assert _times(SecondOrder(FR(2), fi(5.0)), 0.5, 24.0) == [10.0, 24.0]
    conc = Concurrent({"a": fi(), "b": fi(12.0)}, cod=0.0)
    assert _respond(conc, 10.0, "a")
    assert _respond(conc, 14.0, "b")


@pytest.mark.parametrize("make", MAKE)
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"timing": "clock"}, "timing"),
        ({"reinforcer_duration": -1.0}, "reinforcer_duration"),
        ({"reinforcer_duration": float("inf")}, "reinforcer_duration"),
        ({"reinforcer_duration": True}, "reinforcer_duration"),
    ],
)
def test_rejects_bad_settings(make: Callable[..., Any], kwargs: dict, match: str) -> None:
    with pytest.raises(ScheduleConfigError, match=match):
        make(**kwargs)


@pytest.mark.parametrize("make", MAKE)
def test_properties_and_the_spec_of_the_defaults(make: Callable[..., Any]) -> None:
    s = make(timing="by_the_clock", reinforcer_duration=2.0)
    assert (s.timing, s.reinforcer_duration) == ("by_the_clock", 2.0)
    assert (make().timing, make().reinforcer_duration) == ("from_reinforcer", 0.0)
    assert not {"timing", "reinforcer_duration"} & set(make()._rust_spec["params"])


def test_spec_passes_the_settings_through() -> None:
    for spec, plain in [
        ({"type": "FI", "params": {"interval": 10.0}}, FI(10.0)),
        ({"type": "VI", "params": {"mean_interval": 10.0, "seed": 3}}, VI(10.0, seed=3)),
    ]:
        expected = _times(plain, 0.5, 100.0)
        assert _times(build_schedule_from_spec(spec), 0.5, 100.0) == expected
        spec["params"]["reinforcer_duration"] = 4.0  # type: ignore[index]
        assert _times(build_schedule_from_spec(spec), 0.5, 100.0) != expected


@pytest.mark.parametrize(("kind", "make"), list(zip(["FI", "VI"], MAKE, strict=True)))
def test_an_engine_without_timing_is_refused(
    kind: str, make: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import contingency.schedules.time_based as tb

    monkeypatch.setattr(tb, "_RUST_TIME_ORIGIN", {kind: False})
    with pytest.raises(ScheduleConfigError, match="contingency_core"):
        make(reinforcer_duration=1.0)
    make()  # the defaults need nothing new


def test_a_multiple_and_its_component_leave_a_reinforcer_out_once() -> None:
    def run(own: float, whole: float) -> list[float]:
        fi = FI(5.0, reinforcer_duration=own)
        mult = Multiple([fi, EXT()], component_duration=10.0, reinforcer_duration=whole)
        return _times(mult, 1.0, 40.0)

    # The component ends at 14, 10 s without the reinforcer of 5-9, and
    # comes back at 24.
    assert run(0.0, 4.0) == [5.0, 24.0, 33.0]
    assert run(4.0, 4.0) == [5.0, 24.0, 33.0]


@pytest.mark.parametrize("key", ["timing", "reinforcer_duration"])
def test_ri_has_no_such_setting(key: str) -> None:
    value = {"timing": "by_the_clock", "reinforcer_duration": 4.0}[key]
    with pytest.raises(ScheduleConfigError, match="not supported"):
        build_schedule_from_spec({"type": "RI", "params": {"mean_interval": 6.0, key: value}})
