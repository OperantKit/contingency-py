"""Timeouts after the errors of ``MatchingToSample`` and ``GoNoGo``.

Ferster and Appel (1961, p. 46): during a time-out after a nonmatching
response the keys were disconnected and the programmer of the variable
interval of the matching responses stopped. Terman and Terman (1973, p. 440):
a false alarm started a 5-s timeout and a miss had no consequence.

References
----------
Ferster, C. B., & Appel, J. B. (1961). Punishment of S-delta responding in
matching to sample by time out from positive reinforcement. *Journal of the
Experimental Analysis of Behavior*, 4(1), 45-56.
https://doi.org/10.1901/jeab.1961.4-45

Terman, M., & Terman, J. S. (1973). Latency differentiation of hits and false
alarms in an operant-psychophysical test. *Journal of the Experimental
Analysis of Behavior*, 20(3), 439-445. https://doi.org/10.1901/jeab.1973.20-439
"""

from __future__ import annotations

import math

import pytest

from contingency.bridge import from_dsl, to_spec
from contingency.engine import from_spec
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules import EXT, FI, FT, GoNoGo, MatchingToSample

contingency_dsl = pytest.importorskip("contingency_dsl")


def _parse(source: str) -> object:
    return contingency_dsl.parse(source).schedule


def _respond(schedule: object, now: float, operandum: str = "main") -> object:
    return schedule.step(now, ResponseEvent(time=now, operandum=operandum))  # type: ignore[attr-defined]


def _gonogo(go: bool, **kwargs: object) -> GoNoGo:
    for seed in range(100):
        schedule = GoNoGo(response_window=2.0, iti=1.0, seed=seed, **kwargs)  # type: ignore[arg-type]
        if schedule.current_is_go is go:
            return schedule
    raise AssertionError("no seed")


@pytest.mark.unit
def test_a_false_alarm_starts_a_timeout_and_then_the_iti() -> None:
    schedule = _gonogo(False, false_alarm_duration=10.0)
    schedule.step(0.0, None)
    outcome = _respond(schedule, 0.5)
    assert outcome.meta["trial_outcome"] == "false_alarm"
    for now in (1.0, 10.4):
        assert not _respond(schedule, now).reinforced
        assert schedule.phase == "consequence"
    schedule.step(10.5, None)
    assert schedule.phase == "iti"
    schedule.step(11.5, None)
    assert schedule.trial_index == 1


@pytest.mark.unit
def test_a_miss_starts_a_timeout_at_the_end_of_the_window() -> None:
    schedule = _gonogo(True, miss_duration=4.0, miss=EXT())
    schedule.step(0.0, None)
    outcome = schedule.step(2.5, None)
    assert outcome.meta["trial_outcome"] == "incorrect"
    assert outcome.meta["phase"] == "consequence"
    schedule.step(6.0, None)
    assert schedule.phase == "iti"


@pytest.mark.unit
def test_the_durations_survive_a_reset() -> None:
    schedule = _gonogo(False, false_alarm_duration=10.0, miss_duration=10.0)
    schedule.reset()
    schedule.step(0.0, None)
    _respond(schedule, 0.5) if not schedule.current_is_go else schedule.step(2.0, None)
    assert schedule.phase == "consequence"


@pytest.mark.unit
@pytest.mark.parametrize("name", ["miss_duration", "false_alarm_duration"])
@pytest.mark.parametrize("value", [-1.0, math.inf, True, "1"])
def test_a_bad_duration_is_rejected(name: str, value: object) -> None:
    with pytest.raises(ScheduleConfigError, match=name):
        GoNoGo(**{name: value})  # type: ignore[arg-type]


@pytest.mark.unit
def test_the_clock_of_the_consequence_stops_during_a_timeout() -> None:
    def reinforced_at(incorrect_duration: float) -> float:
        schedule = MatchingToSample(
            2, consequence=FI(20.0), incorrect_duration=incorrect_duration, iti=1.0, seed=1
        )
        trials = 0
        for step in range(2000):
            now = step * 0.5
            if schedule.phase != "choice":
                schedule.step(now, None)
            if schedule.phase == "choice":
                right = schedule.correct_operandum
                wrong = "choice_1" if right == "choice_0" else "choice_0"
                outcome = _respond(schedule, now, wrong if trials < 2 else right)
                trials += 1
                if outcome.reinforced:
                    assert outcome.reinforcer.time == now
                    return now
        raise AssertionError("no reinforcer")

    assert reinforced_at(10.0) == reinforced_at(0.0) + 20.0


@pytest.mark.unit
def test_dsl_fixed_time_after_an_error_is_a_timeout() -> None:
    node = _parse("GoNoGo(responseWindow=2s, consequence=CRF, incorrect=FT10s, ITI=1s)")
    spec = to_spec(node)["params"]
    assert (spec["miss_duration"], spec["false_alarm_duration"]) == (10.0, 10.0)
    assert not {"miss", "false_alarm"} & set(spec)

    schedule = from_dsl(node)
    schedule.step(0.0, None)
    if schedule.current_is_go:
        schedule.step(2.0, None)
    else:
        _respond(schedule, 1.0)
    assert schedule.phase == "consequence"


@pytest.mark.unit
def test_dsl_time_unit_scales_the_timeout() -> None:
    node = _parse("MTS(comparisons=2, consequence=CRF, incorrect=FT10s, ITI=1s)")
    assert to_spec(node, time_unit_seconds=0.001)["params"][
        "incorrect_duration"
    ] == pytest.approx(0.01)


@pytest.mark.unit
@pytest.mark.parametrize("build", [from_dsl, lambda node: from_spec(to_spec(node))])
@pytest.mark.parametrize(
    "source",
    [
        "MTS(comparisons=2, consequence=EXT, incorrect=FT10s, ITI=5s)",
        "GoNoGo(responseWindow=2s, consequence=EXT, incorrect=FT10s, ITI=5s)",
        "GoNoGo(responseWindow=2s, consequence=EXT, incorrect=EXT, falseAlarm=FT10s, ITI=5s)",
    ],
)
def test_dsl_errors_followed_by_a_fixed_time_are_never_reinforced(
    source: str, build: object
) -> None:
    for respond in (True, False):
        schedule = build(_parse(source))  # type: ignore[operator]
        for step in range(400):
            now = step * 0.5
            event = ResponseEvent(time=now, operandum="choice_0") if respond else None
            assert not schedule.step(now, event).reinforced


@pytest.mark.unit
@pytest.mark.parametrize("translate", [from_dsl, to_spec])
@pytest.mark.parametrize(
    "schedule",
    [
        "VT10s",
        "RT10s",
        "FT10s TO(duration=5s, reset_on_response=false)",
        "FR2(FT10s)",
        "FT10s(FR2)",
        "FI30s(VT10s)",
    ],
)
@pytest.mark.parametrize(
    "source",
    [
        "MTS(comparisons=2, consequence=CRF, incorrect={}, ITI=1s)",
        "GoNoGo(responseWindow=2s, consequence=CRF, incorrect={}, falseAlarm=EXT, ITI=1s)",
        "GoNoGo(responseWindow=2s, consequence=CRF, falseAlarm={}, ITI=1s)",
    ],
)
def test_dsl_other_time_schedules_after_an_error_are_rejected(
    source: str, schedule: str, translate: object
) -> None:
    with pytest.raises(ScheduleConfigError, match="timeout"):
        translate(_parse(source.format(schedule)))  # type: ignore[operator]


@pytest.mark.unit
@pytest.mark.parametrize("translate", [from_dsl, to_spec])
@pytest.mark.parametrize(
    "source",
    [
        "MTS(comparisons=2, consequence=CRF, incorrect=FT0s, ITI=1s)",
        "GoNoGo(responseWindow=2s, consequence=CRF, falseAlarm=FT0s, ITI=1s)",
    ],
)
def test_dsl_timeout_of_zero_is_rejected(source: str, translate: object) -> None:
    with pytest.raises(ScheduleConfigError, match="interval > 0"):
        translate(_parse(source))  # type: ignore[operator]


@pytest.mark.unit
def test_time_schedules_elsewhere_stay_schedules() -> None:
    spec = to_spec(_parse("MTS(comparisons=2, consequence=FT10s, incorrect=RR5, ITI=1s)"))
    assert spec["params"]["consequence"]["type"] == "FT"
    assert spec["params"]["incorrect"]["type"] == "RR"
    # A schedule handed to the class is used as it is.
    schedule = GoNoGo(false_alarm=FT(10.0))
    assert schedule._rust_spec()["params"]["false_alarm"]["type"] == "FT"
