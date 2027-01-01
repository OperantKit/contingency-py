"""MatchingToSample run as Cumming & Berryman (1961) ran it.

Cumming, W. W., & Berryman, R. (1961). Some data on matching behavior in
the pigeon. *Journal of the Experimental Analysis of Behavior, 4*(3),
281-284. https://doi.org/10.1901/jeab.1961.4-281 (pp. 281-282): a
response to the sample presents the comparisons; with the comparisons
lit, a further response to the sample key has no effect; the comparisons
stay lit until a choice; 3 s of grain (matching) or of blackout
(nonmatching) follow, and the 25 s ITI starts at its end; each of the 12
conditions of their Table 1 (sample hue, nonmatching hue, side of the
matching key) is presented once per randomized block.
"""

from __future__ import annotations

import math

import pytest

from contingency import ResponseEvent
from contingency.engine import rust_engine_available
from contingency.errors import ScheduleConfigError
from contingency.schedules import MatchingToSample, TrialType

pytestmark = pytest.mark.skipif(
    not rust_engine_available(), reason="contingency_core is not installed"
)

# Table 1: (sample, left comparison, right comparison).
_TABLE_1 = [
    ("red", "blue", "red"),
    ("red", "red", "blue"),
    ("red", "green", "red"),
    ("red", "red", "green"),
    ("blue", "red", "blue"),
    ("blue", "blue", "red"),
    ("blue", "green", "blue"),
    ("blue", "blue", "green"),
    ("green", "red", "green"),
    ("green", "green", "red"),
    ("green", "blue", "green"),
    ("green", "green", "blue"),
]
_TYPES = [TrialType(sample=s, correct=s, comparisons=(left, right)) for s, left, right in _TABLE_1]


def _original(**overrides: object) -> MatchingToSample:
    kwargs: dict[str, object] = {
        "n_comparisons": 2,
        "choice_timeout": None,
        "iti": 25.0,
        "seed": 3,
        "trial_types": _TYPES,
        "observing_response": True,
        "ignore_noncomparison_responses": True,
        "consequence_duration": 3.0,
        "incorrect_duration": 3.0,
        "shuffle_positions": False,
    }
    kwargs.update(overrides)
    return MatchingToSample(**kwargs)  # type: ignore[arg-type]


def _press(m: MatchingToSample, op: str, t: float):  # noqa: ANN202
    return m.step(t, ResponseEvent(time=t, operandum=op))


def _wrong(m: MatchingToSample) -> str:
    return "choice_1" if m.correct_operandum == "choice_0" else "choice_0"


def test_comparisons_appear_only_after_a_response_to_the_sample() -> None:
    m = _original()
    for t in (0.0, 2.0, 7.0):
        m.step(t)
        assert m.phase == "sample"
    out = _press(m, "choice_0", 7.0)
    assert not out.reinforced
    assert out.meta.get("trial_outcome") is None
    _press(m, "sample", 7.5)
    assert m.phase == "choice"


def test_a_response_to_the_center_key_during_the_choice_has_no_effect() -> None:
    m = _original()
    _press(m, "sample", 1.0)
    for op, t in (("sample", 2.0), ("main", 2.5), ("choice_2", 3.0)):
        out = _press(m, op, t)
        assert not out.reinforced
        assert out.meta.get("trial_outcome") is None
        assert m.phase == "choice"
    assert _press(m, m.correct_operandum, 4.0).reinforced


@pytest.mark.parametrize("correct", [True, False])
def test_the_next_trial_starts_at_t_33(correct: bool) -> None:
    m = _original()
    _press(m, "sample", 1.0)
    op = m.correct_operandum if correct else _wrong(m)
    out = _press(m, op, 5.0)
    assert out.reinforced is correct
    assert m.phase == "consequence"
    m.step(7.9)
    assert m.phase == "consequence"
    m.step(8.0)
    assert m.phase == "iti"
    m.step(32.9)
    assert (m.phase, m.trial_index) == ("iti", 0)
    m.step(33.0)
    assert (m.phase, m.trial_index) == ("sample", 1)


def test_the_comparisons_stay_lit_until_a_choice() -> None:
    m = _original()
    assert m.choice_timeout is None
    _press(m, "sample", 1.0)
    for t in (10.0, 1000.0, 10_000.0):
        out = m.step(t)
        assert out.meta.get("trial_outcome") is None
        assert m.phase == "choice"
    assert _press(m, m.correct_operandum, 10_001.0).reinforced


def test_math_inf_is_the_same_as_none() -> None:
    assert _original(choice_timeout=math.inf).choice_timeout is None


def test_each_condition_of_table_1_once_per_block_with_its_sides() -> None:
    m = _original()
    t = 0.0
    seen = []
    for _ in range(24):
        _press(m, "sample", t)
        tt = m.current_trial_type
        assert tt is not None
        assert tuple(m.current_comparisons) == tt.comparisons
        seen.append(_TYPES.index(tt))
        _press(m, m.correct_operandum, t + 1.0)
        t += 1.0 + 3.0 + 25.0
        m.step(t)
    assert sorted(seen[:12]) == list(range(12))
    assert sorted(seen[12:]) == list(range(12))


def test_the_defaults_are_unchanged() -> None:
    m = MatchingToSample(n_comparisons=2, sample_duration=2.0, iti=25.0, seed=3)
    assert m.choice_timeout == 5.0
    m.step(0.0)
    m.step(2.0)
    assert m.phase == "choice"
    out = _press(m, "sample", 3.0)
    assert out.meta["trial_outcome"] == "incorrect"
    m.step(27.9)
    assert m.phase == "iti"
    m.step(28.0)
    assert m.phase == "sample"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"observing_response": True, "sample_duration": 2.0},
        {"consequence_duration": -1.0},
        {"incorrect_duration": math.inf},
        {"observing_response": 1},
        {"shuffle_positions": "no"},
        {"choice_timeout": 0.0},
        {"shuffle_positions": False},
    ],
)
def test_bad_settings_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ScheduleConfigError):
        MatchingToSample(n_comparisons=2, **kwargs)  # type: ignore[arg-type]


def test_the_conformance_spec_builder_reads_the_settings() -> None:
    from contingency.conformance.spec import build_schedule_from_spec

    m = build_schedule_from_spec(
        {
            "type": "MatchingToSample",
            "params": {
                "n_comparisons": 2,
                "observing_response": True,
                "ignore_noncomparison_responses": True,
                "consequence_duration": 3.0,
                "incorrect_duration": 3.0,
                "unlimited_choice": True,
                "iti": 25.0,
                "seed": 3,
                "trial_types": [
                    {"sample": s, "correct": s, "comparisons": [left, right]}
                    for s, left, right in _TABLE_1
                ],
                "shuffle_positions": False,
            },
        }
    )
    assert isinstance(m, MatchingToSample)
    assert m.choice_timeout is None
    m.step(0.0)
    m.step(9.0)
    assert m.phase == "sample"
    _press(m, "sample", 1.0 + 9.0)
    _press(m, "sample", 11.0)
    assert m.phase == "choice"
    _press(m, m.correct_operandum, 12.0)
    m.step(39.9)
    assert m.phase == "iti"
    m.step(40.0)
    assert m.phase == "sample"


def test_the_conformance_spec_builder_rejects_both_choice_limits() -> None:
    from contingency.conformance.spec import build_schedule_from_spec

    with pytest.raises(ScheduleConfigError):
        build_schedule_from_spec(
            {
                "type": "MatchingToSample",
                "params": {"n_comparisons": 2, "unlimited_choice": True, "choice_timeout": 5.0},
            }
        )


def test_a_correct_choice_left_unreinforced_starts_the_iti_at_once() -> None:
    from contingency.schedules import FR

    m = _original(consequence=FR(2))
    _press(m, "sample", 0.0)
    out = _press(m, m.correct_operandum, 1.0)
    assert not out.reinforced
    assert m.phase == "iti"
    m.step(26.0)
    assert m.phase == "sample"
    _press(m, "sample", 27.0)
    assert _press(m, m.correct_operandum, 28.0).reinforced
    assert m.phase == "consequence"
    m.step(56.0)
    assert m.phase == "sample"


# One order of the trial types, repeated through the session
# (``reshuffle_blocks=False``).


def _run_trials(m: MatchingToSample, n: int, t: float = 0.0) -> list[tuple[int, tuple[str, ...]]]:
    """Trial type index and comparison positions of ``n`` correct trials."""
    seen = []
    for _ in range(n):
        _press(m, "sample", t)
        index = m._rust.state()["current_type_index"]
        seen.append((index, m.current_comparisons))
        _press(m, m.correct_operandum, t + 1.0)
        t += 1.0 + 3.0 + 25.0
        m.step(t)
    return seen


def _order(seen: list[tuple[int, tuple[str, ...]]]) -> list[int]:
    return [index for index, _ in seen]


def test_the_order_of_the_first_block_is_repeated_through_the_session() -> None:
    seen = _order(_run_trials(_original(reshuffle_blocks=False), 140))
    assert sorted(seen[:12]) == list(range(12))
    assert seen == [seen[trial % 12] for trial in range(140)]


def test_by_default_each_block_is_shuffled_anew() -> None:
    seen = _run_trials(_original(), 36)
    order = _order(seen)
    assert order[:12] != order[12:24]
    assert order[12:24] != order[24:]
    assert _run_trials(_original(reshuffle_blocks=True), 36) == seen
    assert _run_trials(_original(reshuffle_blocks=False), 12) == seen[:12]


def test_reset_starts_the_repeated_order_from_its_beginning() -> None:
    m = _original(reshuffle_blocks=False)
    first = _run_trials(m, 24)
    m.reset()
    _run_trials(m, 5)
    m.reset()
    assert _run_trials(m, 24) == first


def test_reset_without_a_seed_draws_a_new_order_to_repeat() -> None:
    m = _original(reshuffle_blocks=False, seed=None)
    days = []
    for _ in range(5):
        seen = _order(_run_trials(m, 24))
        assert seen[:12] == seen[12:]
        days.append(tuple(seen[:12]))
        m.reset()
    assert len(set(days)) > 1


@pytest.mark.parametrize(("conditions", "length"), [(4, 20), (12, 84)])
def test_a_longer_table_lists_each_trial_type_several_times(conditions: int, length: int) -> None:
    """A program of 20 trials (Blough, 1959) and one order of 84 trials."""
    table = [_TYPES[i % conditions] for i in range(length)]
    seen = _order(_run_trials(_original(trial_types=table, reshuffle_blocks=False), 3 * length))
    assert sorted(seen[:length]) == list(range(length))
    assert seen == seen[:length] * 3


def test_the_positions_are_still_shuffled_on_each_trial() -> None:
    seen = _run_trials(_original(shuffle_positions=True, reshuffle_blocks=False), 60)
    order = _order(seen)
    assert order == order[:12] * 5
    assert seen != seen[:12] * 5


def test_a_repeated_order_without_trial_types_is_rejected() -> None:
    with pytest.raises(ScheduleConfigError, match="reshuffle_blocks=False requires trial_types"):
        MatchingToSample(n_comparisons=2, reshuffle_blocks=False)
    with pytest.raises(ScheduleConfigError, match="reshuffle_blocks"):
        _original(reshuffle_blocks=0)


def test_the_conformance_spec_builder_reads_reshuffle_blocks() -> None:
    from contingency.conformance.spec import build_schedule_from_spec

    spec = _original(reshuffle_blocks=False)._rust_spec()
    assert spec["params"]["reshuffle_blocks"] is False
    assert "reshuffle_blocks" not in _original()._rust_spec()["params"]
    m = build_schedule_from_spec(spec)
    assert isinstance(m, MatchingToSample)
    seen = _order(_run_trials(m, 24))
    assert seen[:12] == seen[12:]


def test_an_engine_that_shuffles_every_block_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """An engine without the setting reads past its key."""
    from contingency.schedules import trial_based

    def without_the_key(spec: dict) -> dict:
        params = {k: v for k, v in spec["params"].items() if k != "reshuffle_blocks"}
        return {**spec, "params": params}

    build = trial_based.rust_schedule
    monkeypatch.setattr(trial_based, "rust_schedule", lambda spec: build(without_the_key(spec)))
    _original()
    with pytest.raises(ScheduleConfigError, match="too old"):
        _original(reshuffle_blocks=False)
