"""The retention interval of delayed matching-to-sample.

``retention_interval`` is the time from the end of the sample to the
onset of the comparisons; neither is on and responses have no effect.

Berryman, R., Cumming, W. W., & Nevin, J. A. (1963). Acquisition of
delayed matching in the pigeon. *Journal of the Experimental Analysis of
Behavior, 6*(1), 101-107. https://doi.org/10.1901/jeab.1963.6-101

White, K. G. (1985). Characteristics of forgetting functions in delayed
matching to sample. *Journal of the Experimental Analysis of Behavior,
44*(1), 15-34. https://doi.org/10.1901/jeab.1985.44-15
"""

from __future__ import annotations

import math

import pytest

from contingency import ResponseEvent
from contingency.conformance.spec import build_schedule_from_spec
from contingency.engine import rust_engine_available
from contingency.entities import Outcome
from contingency.errors import ScheduleConfigError
from contingency.schedules import FR, MatchingToSample

pytestmark = pytest.mark.skipif(
    not rust_engine_available(), reason="contingency_core is not installed"
)


def _mts(**overrides: object) -> MatchingToSample:
    kwargs: dict[str, object] = {
        "n_comparisons": 2,
        "choice_timeout": 3.0,
        "iti": 1.0,
        "seed": 7,
        "retention_interval": 4.0,
    }
    kwargs.update(overrides)
    return MatchingToSample(**kwargs)  # type: ignore[arg-type]


def _press(m: MatchingToSample, op: str, t: float) -> Outcome:
    return m.step(t, ResponseEvent(time=t, operandum=op))


def _wrong(m: MatchingToSample) -> str:
    return "choice_1" if m.correct_operandum == "choice_0" else "choice_0"


def test_the_interval_lies_between_the_sample_and_the_choice() -> None:
    m = _mts(sample_duration=2.0)
    assert m.retention_interval == 4.0
    for t, phase in (
        (0.0, "sample"),
        (1.9, "sample"),
        (2.0, "retention"),
        (5.9, "retention"),
        (6.0, "choice"),
    ):
        assert m.step(t).meta["phase"] == phase
        assert m.phase == phase


def test_responses_during_the_interval_have_no_effect() -> None:
    m = _mts(consequence=FR(2), incorrect=FR(1))
    m.step(0.0)
    for op, t in ((m.correct_operandum, 1.0), (_wrong(m), 2.0), ("sample", 3.0)):
        out = _press(m, op, t)
        assert not out.reinforced
        assert out.meta["trial_outcome"] is None
        assert m.phase == "retention"
    # The first correct choice of FR 2: none of the above was counted.
    out = _press(m, m.correct_operandum, 4.5)
    assert out.meta["trial_outcome"] == "correct"
    assert not out.reinforced


def test_a_response_at_the_end_of_the_interval_is_a_choice() -> None:
    m = _mts()
    m.step(0.0)
    assert _press(m, m.correct_operandum, 4.0).reinforced


def test_an_observing_response_starts_the_interval() -> None:
    m = _mts(observing_response=True)
    m.step(30.0)
    assert m.phase == "sample"
    _press(m, "sample", 31.0)
    assert m.phase == "retention"
    _press(m, "sample", 33.0)
    m.step(34.9)
    assert m.phase == "retention"
    m.step(35.0)
    assert m.phase == "choice"


def test_a_correction_trial_has_the_interval() -> None:
    m = _mts(correction=True)
    m.step(0.0)
    correct = m.correct_operandum
    _press(m, _wrong(m), 4.0)
    out = m.step(5.0)
    assert out.meta["correction_trial"] is True
    assert m.phase == "retention"
    m.step(8.9)
    assert m.phase == "retention"
    assert m.correct_operandum == correct
    assert _press(m, correct, 9.0).reinforced


def test_the_outcome_of_a_trial_reports_its_interval() -> None:
    m = _mts()
    assert "retention_interval" not in m.step(0.0).meta
    assert _press(m, m.correct_operandum, 4.5).meta["retention_interval"] == 4.0


def test_an_interval_of_0_leaves_the_spec_and_the_trials_as_they_were() -> None:
    plain = MatchingToSample(2, sample_duration=1.0, seed=7)
    zero = MatchingToSample(2, sample_duration=1.0, seed=7, retention_interval=0)
    assert plain.retention_interval == zero.retention_interval == 0.0
    assert zero._rust_spec() == plain._rust_spec()
    assert "retention_interval" not in zero._rust_spec()["params"]
    zero.step(0.0)
    zero.step(1.0)
    assert zero.phase == "choice"
    assert "retention_interval" not in _press(zero, "choice_0", 1.5).meta


def test_reset_starts_again_with_the_interval() -> None:
    m = _mts()
    m.step(0.0)
    m.step(4.0)
    assert m.phase == "choice"
    m.reset()
    assert m.phase == "retention"


def test_the_conformance_spec_reads_the_interval() -> None:
    m = _mts(sample_duration=2.0)
    built = build_schedule_from_spec(m._rust_spec())
    assert isinstance(built, MatchingToSample)
    assert built.retention_interval == 4.0
    assert built._rust_spec() == m._rust_spec()


@pytest.mark.parametrize("bad", [-1.0, math.inf, math.nan, "4", True, None])
def test_a_bad_interval_is_rejected(bad: object) -> None:
    with pytest.raises(ScheduleConfigError, match="retention_interval"):
        _mts(retention_interval=bad)


def test_a_core_without_the_interval_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    from contingency.schedules import trial_based

    real = trial_based.rust_schedule

    def ignoring(spec: dict[str, object]) -> object:
        params = dict(spec["params"])  # type: ignore[call-overload]
        params.pop("retention_interval", None)
        return real({**spec, "params": params})

    monkeypatch.setattr(trial_based, "rust_schedule", ignoring)
    with pytest.raises(ScheduleConfigError, match="retention interval"):
        _mts()
    MatchingToSample(2, seed=7)
