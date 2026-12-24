"""ProbabilisticReversal: within-session reversal on consecutive choices.

The engine is compared with :func:`reference`, a plain Python version of
the rules written here on ``random.Random``. The rules follow Bari et al.
(2010, https://doi.org/10.1038/npp.2009.233), Dalton et al. (2016,
https://doi.org/10.1523/JNEUROSCI.3366-15.2016) and Verharen et al.
(2020, https://doi.org/10.1007/s00213-020-05454-7).
"""

from __future__ import annotations

import copy
import math
import random
from typing import Any

import pytest

pytest.importorskip("contingency_core")

from contingency import ResponseEvent, ScheduleConfigError, ScheduleStateError  # noqa: E402
from contingency.conformance.spec import build_schedule_from_spec  # noqa: E402
from contingency.schedules import FR, Alternative, ProbabilisticReversal  # noqa: E402

TOL = 1e-9
Step = tuple[float, str | None]


def reference(params: dict[str, Any], steps: list[Step]) -> list[dict[str, Any]]:
    """The expected ``meta`` and ``reinforced`` of each step."""
    rng = random.Random(params["seed"])
    high = params.get("initial_high")
    if high is None:
        high = 0 if rng.random() < 0.5 else 1
    limit = params.get("max_reversals")
    timeout = params.get("choice_timeout", math.inf)
    run = reversals = omissions = index = 0
    started = steps[0][0]
    ended: dict[str, Any] | None = None
    next_start = math.inf

    out: list[dict[str, Any]] = []
    for now, operandum in steps:
        while True:
            if ended is not None and now + TOL >= next_start:
                high = 1 - high if ended["reversed"] else high
                index, started, ended = index + 1, next_start, None
            elif ended is None and now + TOL >= started + timeout:
                omissions += 1
                run = 0 if params.get("omission_resets_count") else run
                end = started + timeout
                ended = {"trial_ended": end, "trial_outcome": "omission", "reversed": False}
                next_start = end + params["iti"] + params.get("omission_timeout", 0.0)
            else:
                break
        reinforced = False
        if ended is None and operandum in ("choice_0", "choice_1"):
            is_high = operandum == f"choice_{high}"
            p = params["high_probability"] if is_high else params["low_probability"]
            reinforced = rng.random() < p
            run = run + 1 if is_high else 0
            reverse = run >= params["criterion"] and (limit is None or reversals < limit)
            if reverse:
                reversals, run = reversals + 1, 0
            ended = {
                "trial_ended": now,
                "trial_outcome": "high" if is_high else "low",
                "reversed": reverse,
                "choice": operandum,
            }
            extra = 0.0 if reinforced else params.get("nonreinforcement_timeout", 0.0)
            next_start = now + params["iti"] + extra
        out.append(
            {
                "reinforced": reinforced,
                "phase": "trial" if ended is None else "iti",
                "trial_index": index,
                "trial_started": started,
                "high_operandum": f"choice_{high}",
                "consecutive_high": run,
                "reversals": reversals,
                "omissions": omissions,
                **(ended or {}),
            }
        )
    return out


@pytest.mark.parametrize(
    "extra",
    [
        {},
        {"initial_high": 1, "max_reversals": 3},
        {"choice_timeout": 3.0},
        {"choice_timeout": 3.0, "omission_resets_count": True, "omission_timeout": 5.0},
        {"choice_timeout": 6.0, "nonreinforcement_timeout": 2.5, "omission_timeout": 5.0},
    ],
)
@pytest.mark.parametrize("iti", [0.0, 4.0])
@pytest.mark.parametrize(("high", "low"), [(0.8, 0.2), (1.0, 0.0), (0.6, 0.4)])
def test_engine_follows_the_rules(
    extra: dict[str, Any], iti: float, high: float, low: float
) -> None:
    seen = 0
    for seed in range(5):
        params = {
            "high_probability": high,
            "low_probability": low,
            "criterion": 3,
            "iti": iti,
            "seed": seed,
            **extra,
        }
        source = random.Random(1000 + seed)
        now, steps = 3.0, []
        for _ in range(1000):
            operandum = source.choice([None, None, "choice_0", "choice_0", "choice_1", "main"])
            steps.append((now, operandum))
            now += source.uniform(0.1, 4.0)
        schedule = ProbabilisticReversal(**params)
        for (now, operandum), want in zip(steps, reference(params, steps), strict=True):
            event = None if operandum is None else ResponseEvent(now, operandum=operandum)
            outcome = schedule.step(now, event)
            got = {"reinforced": outcome.reinforced, **outcome.meta}
            assert got == pytest.approx(want, abs=1e-6), (seed, now)
        seen += schedule.reversals
    assert seen > 0


def _session(schedule: ProbabilisticReversal, n: int = 60) -> list[tuple[bool, str]]:
    out = []
    for t in range(n):
        outcome = schedule.step(float(t), ResponseEvent(float(t), operandum="choice_0"))
        out.append((outcome.reinforced, outcome.meta["high_operandum"]))
    return out


def test_state_properties() -> None:
    schedule = ProbabilisticReversal(
        iti=5, high_probability=1, low_probability=0, criterion=1, choice_timeout=10, initial_high=1
    )
    assert (schedule.engine, schedule.phase, schedule.trial_index) == ("rust", "trial", 0)
    assert (schedule.high_operandum, schedule.reversals, schedule.omissions) == ("choice_1", 0, 0)
    outcome = schedule.step(0.0, ResponseEvent(0.0, operandum="choice_1"))
    assert outcome.reinforced and outcome.reinforcer is not None and outcome.meta["reversed"]
    assert (schedule.phase, schedule.high_operandum, schedule.reversals) == ("iti", "choice_1", 1)
    assert schedule.consecutive_high == 0
    schedule.step(5.0)
    assert (schedule.phase, schedule.high_operandum) == ("trial", "choice_0")
    schedule.step(15.0)
    assert schedule.omissions == 1


def test_reset_repeats_a_seeded_sequence_and_renews_an_unseeded_one() -> None:
    seeded = ProbabilisticReversal(iti=1.0, seed=3)
    first = _session(seeded)
    seeded.reset()
    assert _session(seeded) == first
    unseeded = ProbabilisticReversal(iti=1.0)
    first = _session(unseeded)
    unseeded.reset()
    assert _session(unseeded) != first


def test_copy_and_use_as_a_component() -> None:
    original = ProbabilisticReversal(iti=1.0, seed=3)
    original.step(0.0)
    assert _session(copy.deepcopy(original)) == _session(original)

    alone = ProbabilisticReversal(iti=3.0, criterion=2, seed=3)
    compound = Alternative(ProbabilisticReversal(iti=3.0, criterion=2, seed=3), FR(10**6))
    for t in range(1000):
        event = ResponseEvent(float(t), operandum="choice_0" if t % 7 < 4 else "choice_1")
        assert compound.step(float(t), event).reinforced == alone.step(float(t), event).reinforced


@pytest.mark.parametrize(
    "change",
    [
        {"high_probability": 1.1},
        {"high_probability": 0.2},
        {"high_probability": math.nan},
        {"low_probability": -0.1},
        {"low_probability": 0.9},
        {"criterion": 0},
        {"criterion": 1.5},
        {"criterion": True},
        {"max_reversals": -1},
        {"iti": -1.0},
        {"iti": math.inf},
        {"iti": None},
        {"choice_timeout": 0.0},
        {"choice_timeout": 1e-9},
        {"nonreinforcement_timeout": -1.0},
        {"omission_timeout": math.nan},
        {"omission_resets_count": 1},
        {"initial_high": 2},
        {"initial_high": "choice_0"},
        {"seed": "x"},
    ],
)
def test_rejects_bad_arguments(change: dict[str, Any]) -> None:
    with pytest.raises(ScheduleConfigError):
        ProbabilisticReversal(**{"iti": 5.0, **change})


def test_spec_builds_the_class_with_every_parameter() -> None:
    params = {
        "iti": 15.0,
        "high_probability": 0.7,
        "low_probability": 0.3,
        "criterion": 5,
        "max_reversals": 9,
        "choice_timeout": 10.0,
        "nonreinforcement_timeout": 2.5,
        "omission_timeout": 5.0,
        "omission_resets_count": True,
        "initial_high": 1,
        "seed": 1,
    }
    schedule = build_schedule_from_spec({"type": "ProbabilisticReversal", "params": params})
    assert isinstance(schedule, ProbabilisticReversal)
    assert schedule._rust_spec()["params"] == params
    bare = build_schedule_from_spec({"type": "ProbabilisticReversal", "params": {"iti": 1.0}})
    assert isinstance(bare, ProbabilisticReversal)
    assert bare._params == ProbabilisticReversal(iti=1.0)._params
    assert {key: bare._params[key] for key in ("high_probability", "low_probability")} == {
        "high_probability": 0.8,
        "low_probability": 0.2,
    }
    assert bare._params["criterion"] == 8


def test_old_core_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    import contingency_core  # type: ignore[import-untyped]

    monkeypatch.setattr(contingency_core, "SPEC_TYPES", ("FI",))
    with pytest.raises(ScheduleConfigError, match="too old.*no ProbabilisticReversal"):
        ProbabilisticReversal(iti=1.0)


def test_a_step_over_too_many_trials_is_an_error() -> None:
    schedule = ProbabilisticReversal(iti=5.0, choice_timeout=10.0, seed=1)
    schedule.step(0.0)
    with pytest.raises(ScheduleStateError, match="more than 1000000 trials"):
        schedule.step(1e12)
