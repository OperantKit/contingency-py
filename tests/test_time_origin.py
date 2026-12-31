"""Where FT, VT and RT time the next interval from.

``timing="from_reinforcer"`` (the default) stops the timer while the
reinforcer is presented and times the next interval from its end, so the
session time excluding reinforcer time advances by one interval per
reinforcer. ``timing="by_the_clock"`` times each interval from the end of
the preceding one, so neither the reinforcer duration nor late steps
accumulate.
"""

from __future__ import annotations

import math

import pytest

from contingency.conformance.spec import build_schedule_from_spec
from contingency.errors import ScheduleConfigError
from contingency.schedules import FT, RT, VT


def _grid(dt: float, until: float) -> list[float]:
    return [i * dt for i in range(round(until / dt) + 1)]


def _fire_times(schedule: object, steps: list[float]) -> list[float]:
    out = []
    for t in steps:
        o = schedule.step(t)  # type: ignore[attr-defined]
        if o.reinforced:
            out.append(o.reinforcer.time)
    return out


def test_ft_default_excludes_reinforcer_time_from_the_interval() -> None:
    s = FT(10.0, reinforcer_duration=3.0)
    got = _fire_times(s, _grid(0.5, 55.0))
    assert got == pytest.approx([10.0, 23.0, 36.0, 49.0])
    session = [t - 3.0 * k for k, t in enumerate(got)]
    assert session == pytest.approx([10.0, 20.0, 30.0, 40.0])


def test_ft_default_lets_late_steps_accumulate() -> None:
    assert _fire_times(FT(10.0), _grid(3.0, 60.0)) == pytest.approx(
        [12.0, 24.0, 36.0, 48.0, 60.0]
    )


def test_ft_by_the_clock_holds_coarse_steps_and_reinforcer_time_to_the_grid() -> None:
    s = FT(10.0, timing="by_the_clock", reinforcer_duration=3.0)
    assert _fire_times(s, _grid(3.0, 60.0)) == pytest.approx(
        [12.0, 21.0, 30.0, 42.0, 51.0, 60.0]
    )
    s = FT(10.0, timing="by_the_clock", reinforcer_duration=3.0)
    assert _fire_times(s, _grid(0.5, 45.0)) == pytest.approx([10.0, 20.0, 30.0, 40.0])


def test_ft_by_the_clock_gives_a_zero_interval_when_t_is_shorter_than_the_reinforcer() -> None:
    # Due at 8, 12, 16 while the previous reinforcer is still presented:
    # each comes as soon as that reinforcer ends.
    s = FT(4.0, timing="by_the_clock", reinforcer_duration=5.0)
    assert _fire_times(s, _grid(0.5, 20.0)) == pytest.approx([4.0, 9.0, 14.0, 19.0])


def test_ft_by_the_clock_delivers_once_for_grid_points_one_step_passes() -> None:
    s = FT(10.0, timing="by_the_clock")
    assert _fire_times(s, [0.0, 35.0, 39.0, 40.0, 49.0, 50.0]) == pytest.approx(
        [35.0, 40.0, 50.0]
    )


@pytest.mark.parametrize("cls", [VT, RT])
def test_by_the_clock_does_not_accumulate_lag(cls: type) -> None:
    # The same seed stepped finely (0.001 s) and coarsely (1.5 s). By the
    # clock the due times do not depend on the steps, so each coarse
    # reinforcer is the first coarse step at or after a fine one, and
    # fine reinforcers that share a coarse step collapse into one.
    fine = _fire_times(cls(10.0, seed=3, timing="by_the_clock"), _grid(0.001, 300.0))
    coarse = _fire_times(cls(10.0, seed=3, timing="by_the_clock"), _grid(1.5, 300.0))
    assert len(fine) >= 15
    expected = sorted({math.ceil(round(f / 1.5, 6)) * 1.5 for f in fine})
    assert coarse == pytest.approx([t for t in expected if t <= 300.0])
    default = _fire_times(cls(10.0, seed=3), _grid(1.5, 300.0))
    assert default != pytest.approx(coarse)


@pytest.mark.parametrize("cls", [VT, RT])
def test_default_reinforcer_duration_delays_by_the_reinforcer_time(cls: type) -> None:
    # Stepped every 0.25 s, the default with a 2-s reinforcer reaches the
    # k-th reinforcer about 2 s * k later than with no reinforcer time.
    # The steps fall on a 0.25-s grid and 2 s is a multiple of it, so each
    # interval ends on the same step offset in both runs and the k-th
    # reinforcer is exactly 2 s * k later.
    plain = _fire_times(cls(10.0, seed=3), _grid(0.25, 400.0))
    held = _fire_times(cls(10.0, seed=3, reinforcer_duration=2.0), _grid(0.25, 300.0))
    assert len(held) >= 10
    assert held == pytest.approx([plain[k] + 2.0 * k for k in range(len(held))])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"timing": "clock"}, "timing"),
        ({"reinforcer_duration": -1.0}, "reinforcer_duration"),
        ({"reinforcer_duration": float("nan")}, "reinforcer_duration"),
        ({"reinforcer_duration": True}, "reinforcer_duration"),
    ],
)
@pytest.mark.parametrize(
    "make",
    [lambda **kw: FT(5.0, **kw), lambda **kw: VT(5.0, **kw), lambda **kw: RT(5.0, **kw)],
)
def test_rejects_bad_timing_and_duration(make: object, kwargs: dict, match: str) -> None:
    with pytest.raises(ScheduleConfigError, match=match):
        make(**kwargs)  # type: ignore[operator]


def test_properties_report_the_configuration() -> None:
    s = VT(5.0, seed=1, timing="by_the_clock", reinforcer_duration=2.0)
    assert (s.timing, s.reinforcer_duration) == ("by_the_clock", 2.0)
    assert (FT(5.0).timing, FT(5.0).reinforcer_duration) == ("from_reinforcer", 0.0)
    assert RT(5.0, seed=1).timing == "from_reinforcer"


def test_spec_passes_timing_through() -> None:
    s = build_schedule_from_spec(
        {"type": "FT", "params": {"interval": 10.0, "timing": "by_the_clock"}}
    )
    assert _fire_times(s, _grid(3.0, 30.0)) == pytest.approx([12.0, 21.0, 30.0])


def test_an_engine_without_timing_is_refused_rather_than_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contingency.schedules.time_based as tb

    monkeypatch.setattr(tb, "_RUST_TIME_ORIGIN", {"FT": False, "VT": False})
    with pytest.raises(ScheduleConfigError, match="contingency_core"):
        FT(5.0, timing="by_the_clock")
    with pytest.raises(ScheduleConfigError, match="contingency_core"):
        VT(5.0, seed=1, reinforcer_duration=1.0)
    assert FT(5.0).timing == "from_reinforcer"  # the defaults need nothing new


def test_the_installed_engine_reads_timing() -> None:
    import contingency.schedules.time_based as tb

    for kind in ("FT", "VT", "RT", "FI", "VI"):
        assert tb._rust_has_time_origin(kind) is True
