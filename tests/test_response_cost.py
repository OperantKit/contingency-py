"""Tests for :class:`contingency.schedules.ResponseCost`.

Each response deducts ``amount`` from the subject's score and each
reinforcer credits ``payoff`` to it (Weiner, 1962, p. 202: one counter,
-1 per observer response, +100 per detected signal). Every response
reaches the inner schedule whatever the score. Unlimited balance
(``initial_balance=None``) leaves deductions purely nominal.

References
----------
Hackenberg, T. D. (2009). Token reinforcement: A review and analysis.
*Journal of the Experimental Analysis of Behavior*, 91(2), 257-286.
https://doi.org/10.1901/jeab.2009.91-257

Pietras, C. J., Brandt, A. E., & Searcy, G. D. (2010). Human responding
on random-interval schedules of response-cost punishment: The role of
reduced reinforcement density. *Journal of the Experimental Analysis of
Behavior*, 93(1), 5-26. https://doi.org/10.1901/jeab.2010.93-5

Weiner, H. (1962). Some effects of response cost upon human operant
behavior. *Journal of the Experimental Analysis of Behavior*, 5(2),
201-208. https://doi.org/10.1901/jeab.1962.5-201
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from contingency.conformance.spec import build_schedule_from_spec
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.schedules import FR, Overlay, ResponseCost, Tandem, response_cost


@pytest.mark.unit
def test_response_cost_responses_count_after_score_runs_out() -> None:
    """Weiner (1962): an observer response produced a scheduled signal
    whatever the score. With balance 5 and cost 1, the 6th and later
    responses are still reinforced on FR(1)."""
    s = ResponseCost(FR(1), amount=1.0, initial_balance=5.0)
    for t in range(1, 11):
        out = s.step(float(t), ResponseEvent(time=float(t)))
        assert out.reinforced is True, t
        assert "cost_insufficient" not in out.meta
    assert s.balance == pytest.approx(-5.0)


@pytest.mark.unit
def test_response_cost_low_score_still_steps_inner() -> None:
    """A response the score cannot cover still advances the inner FR."""
    s = ResponseCost(FR(2), amount=2.0, initial_balance=3.0)
    assert s.step(1.0, ResponseEvent(time=1.0)).reinforced is False
    assert s.balance == pytest.approx(1.0)
    assert s.step(2.0, ResponseEvent(time=2.0)).reinforced is True
    assert s.balance == pytest.approx(-1.0)


@pytest.mark.unit
def test_response_cost_reinforcer_credits_payoff() -> None:
    """Weiner (1962): cost/payoff = 1/100 on one counter."""
    s = ResponseCost(FR(2), amount=1.0, initial_balance=0.0, payoff=100.0)
    assert s.payoff == pytest.approx(100.0)
    s.step(1.0, ResponseEvent(time=1.0))
    assert s.balance == pytest.approx(-1.0)
    assert s.step(2.0, ResponseEvent(time=2.0)).reinforced is True
    assert s.balance == pytest.approx(98.0)


@pytest.mark.unit
def test_response_cost_payoff_defaults_to_zero() -> None:
    s = ResponseCost(FR(1), amount=1.0, initial_balance=2.0)
    assert s.payoff == pytest.approx(0.0)
    s.step(1.0, ResponseEvent(time=1.0))
    assert s.balance == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_response_cost_config_error_payoff_invalid(bad: float) -> None:
    with pytest.raises(ScheduleConfigError, match="payoff >= 0"):
        ResponseCost(FR(1), amount=1.0, payoff=bad)


@pytest.mark.unit
def test_response_cost_config_error_payoff_bool_rejected() -> None:
    with pytest.raises(ScheduleConfigError, match="numeric payoff"):
        ResponseCost(FR(1), amount=1.0, payoff=True)  # type: ignore[arg-type]


@pytest.mark.unit
def test_response_cost_unlimited_balance_never_skips() -> None:
    """``initial_balance=None`` means cost is informational only."""
    s = ResponseCost(FR(1), amount=100.0)  # unlimited by default.
    assert s.balance is None
    for t in range(1, 11):
        out = s.step(float(t), ResponseEvent(time=float(t)))
        assert out.reinforced is True
    assert s.balance is None


@pytest.mark.unit
def test_response_cost_wrapping_fr3_reinforces_every_third() -> None:
    """Wrapping FR(3) with a cost of 1 and balance 10: three responses
    deliver one reinforcer, deducting 3 from the balance."""
    s = ResponseCost(FR(3), amount=1.0, initial_balance=10.0)
    assert s.step(1.0, ResponseEvent(time=1.0)).reinforced is False
    assert s.step(2.0, ResponseEvent(time=2.0)).reinforced is False
    out = s.step(3.0, ResponseEvent(time=3.0))
    assert out.reinforced is True
    assert s.balance == pytest.approx(7.0)


@pytest.mark.unit
def test_response_cost_tick_without_event_propagates_to_inner() -> None:
    """A pure tick is delegated to the inner schedule with no deduction."""
    s = ResponseCost(FR(1), amount=1.0, initial_balance=3.0)
    s.step(0.5, None)
    assert s.balance == pytest.approx(3.0)


@pytest.mark.unit
def test_response_cost_reset_restores_initial_balance() -> None:
    s = ResponseCost(FR(1), amount=1.0, initial_balance=2.0)
    s.step(1.0, ResponseEvent(time=1.0))
    s.step(2.0, ResponseEvent(time=2.0))
    assert s.balance == pytest.approx(0.0)
    s.reset()
    assert s.balance == pytest.approx(2.0)
    # Inner FR(1) is also reset.
    out = s.step(1.0, ResponseEvent(time=1.0))
    assert out.reinforced is True


@pytest.mark.unit
def test_response_cost_reset_with_unlimited_balance_stays_unlimited() -> None:
    s = ResponseCost(FR(1), amount=1.0)
    s.step(1.0, ResponseEvent(time=1.0))
    s.reset()
    assert s.balance is None


@pytest.mark.unit
def test_response_cost_non_monotonic_time_raises() -> None:
    s = ResponseCost(FR(1), amount=1.0)
    s.step(2.0, None)
    with pytest.raises(ScheduleStateError, match="(?i)non-monotonic"):
        s.step(1.0, None)


@pytest.mark.unit
def test_response_cost_event_mismatch_raises() -> None:
    s = ResponseCost(FR(1), amount=1.0)
    with pytest.raises(ScheduleStateError, match="event.time"):
        s.step(1.0, ResponseEvent(time=2.0))


@pytest.mark.unit
def test_response_cost_config_error_amount_zero() -> None:
    with pytest.raises(ScheduleConfigError, match="amount > 0"):
        ResponseCost(FR(1), amount=0.0)


@pytest.mark.unit
def test_response_cost_config_error_amount_negative() -> None:
    with pytest.raises(ScheduleConfigError, match="amount > 0"):
        ResponseCost(FR(1), amount=-1.0)


@pytest.mark.unit
def test_response_cost_config_error_amount_non_numeric() -> None:
    with pytest.raises(ScheduleConfigError, match="numeric amount"):
        ResponseCost(FR(1), amount="one")  # type: ignore[arg-type]


@pytest.mark.unit
def test_response_cost_config_error_amount_bool_rejected() -> None:
    with pytest.raises(ScheduleConfigError, match="numeric amount"):
        ResponseCost(FR(1), amount=True)  # type: ignore[arg-type]


@pytest.mark.unit
def test_response_cost_config_error_initial_balance_negative() -> None:
    with pytest.raises(ScheduleConfigError, match="initial_balance >= 0"):
        ResponseCost(FR(1), amount=1.0, initial_balance=-1.0)


@pytest.mark.unit
def test_response_cost_config_error_initial_balance_non_numeric() -> None:
    with pytest.raises(ScheduleConfigError, match="numeric initial_balance"):
        ResponseCost(FR(1), amount=1.0, initial_balance="five")  # type: ignore[arg-type]


@pytest.mark.unit
def test_response_cost_config_error_initial_balance_bool_rejected() -> None:
    with pytest.raises(ScheduleConfigError, match="numeric initial_balance"):
        ResponseCost(FR(1), amount=1.0, initial_balance=True)  # type: ignore[arg-type]


@pytest.mark.unit
def test_response_cost_properties() -> None:
    s = ResponseCost(FR(2), amount=0.5, unit="credit", initial_balance=10.0)
    assert s.amount == pytest.approx(0.5)
    assert s.unit == "credit"
    assert s.balance == pytest.approx(10.0)


@pytest.mark.unit
def test_response_cost_initial_balance_zero_still_reinforces() -> None:
    s = ResponseCost(FR(1), amount=1.0, initial_balance=0.0)
    out = s.step(1.0, ResponseEvent(time=1.0))
    assert out.reinforced is True
    assert s.balance == pytest.approx(-1.0)


@pytest.mark.unit
def test_response_cost_refuses_a_core_that_drops_responses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A core from before ``payoff`` answers the response that the score does
    not cover without stepping the inner schedule, and leaves the score."""

    class OldCore:
        def step(self, now: float, event: ResponseEvent | None = None) -> None:
            return None

        def state(self) -> dict[str, float]:
            return {"balance": 0.0}

    monkeypatch.setattr(response_cost, "rust_schedule", lambda spec: OldCore())
    with pytest.raises(ScheduleConfigError, match="too old.*ResponseCost"):
        ResponseCost(FR(1), amount=1.0, initial_balance=5.0)
    # No score is kept, so there is nothing that could go wrong.
    assert ResponseCost(FR(1), amount=1.0).balance is None


@pytest.mark.unit
def test_response_cost_spec_passes_payoff_on() -> None:
    s = build_schedule_from_spec(
        {
            "type": "ResponseCost",
            "params": {
                "inner": {"type": "FR", "params": {"n": 1}},
                "amount": 1.0,
                "initial_balance": 0.0,
                "payoff": 100.0,
            },
        }
    )
    assert isinstance(s, ResponseCost)
    s.step(1.0, ResponseEvent(time=1.0))
    assert s.balance == pytest.approx(99.0)


@pytest.mark.unit
def test_response_cost_punisher_credits_nothing() -> None:
    """Every response is punished; the third is reinforced too."""
    s = ResponseCost(Overlay(FR(3), FR(1)), 1.0, initial_balance=10.0, payoff=100.0)
    seen = []
    for t in (1.0, 2.0, 3.0):
        assert s.step(t, ResponseEvent(time=t)).reinforced is True
        seen.append(s.balance)
    assert seen == [9.0, 8.0, 107.0]


def _run(s: ResponseCost, n: int) -> tuple[list[float | None], list[bool]]:
    balances: list[float | None] = []
    reinforced: list[bool] = []
    for t in range(1, n + 1):
        out = s.step(float(t), ResponseEvent(time=float(t)))
        balances.append(s.balance)
        reinforced.append(out.reinforced)
    return balances, reinforced


@pytest.mark.unit
def test_response_cost_floor_stops_the_score_and_responses_count() -> None:
    """Pietras et al. (2010): the total never goes negative and is reduced
    only while above zero. Responses at zero still count on FR(3)."""
    s = ResponseCost(FR(3), amount=1.0, initial_balance=2.0, floor_at_zero=True)
    assert s.floor_at_zero is True
    balances, reinforced = _run(s, 6)
    assert balances == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert reinforced == [False, False, True, False, False, True]


@pytest.mark.unit
def test_response_cost_floor_takes_what_is_left() -> None:
    s = ResponseCost(FR(10), amount=5.0, initial_balance=3.0, floor_at_zero=True)
    assert _run(s, 1)[0] == [0.0]


@pytest.mark.unit
def test_response_cost_floor_payoff_raises_the_score_from_zero() -> None:
    """The cost is taken before the payoff, so the reinforced response at
    zero is credited the whole payoff."""
    s = ResponseCost(
        FR(2), amount=2.0, initial_balance=0.0, payoff=5.0, floor_at_zero=True
    )
    assert _run(s, 3)[0] == [0.0, 5.0, 3.0]


@pytest.mark.unit
def test_response_cost_floor_holds_after_reset() -> None:
    s = ResponseCost(FR(10), amount=5.0, initial_balance=3.0, floor_at_zero=True)
    assert _run(s, 1)[0] == [0.0]
    s.reset()
    assert s.balance == pytest.approx(3.0)
    assert _run(s, 1)[0] == [0.0]


@pytest.mark.unit
def test_response_cost_floor_defaults_to_off() -> None:
    s = ResponseCost(FR(10), amount=5.0, initial_balance=3.0)
    assert s.floor_at_zero is False
    assert _run(s, 1)[0] == [-2.0]


@pytest.mark.unit
def test_response_cost_floor_needs_initial_balance() -> None:
    with pytest.raises(ScheduleConfigError, match="requires initial_balance"):
        ResponseCost(FR(1), amount=1.0, floor_at_zero=True)
    assert ResponseCost(FR(1), amount=1.0, floor_at_zero=False).balance is None


@pytest.mark.unit
@pytest.mark.parametrize("bad", [1, "yes", None])
def test_response_cost_floor_must_be_bool(bad: object) -> None:
    with pytest.raises(ScheduleConfigError, match="floor_at_zero"):
        ResponseCost(FR(1), amount=1.0, initial_balance=1.0, floor_at_zero=bad)  # type: ignore[arg-type]


@pytest.mark.unit
@pytest.mark.parametrize(("floor", "expected"), [(True, 0.0), (False, -2.0), (None, -2.0)])
def test_response_cost_spec_reads_floor_at_zero(floor: bool | None, expected: float) -> None:
    params: dict[str, object] = {
        "inner": {"type": "FR", "params": {"n": 1}},
        "amount": 5.0,
        "initial_balance": 3.0,
    }
    if floor is not None:
        params["floor_at_zero"] = floor
    s = build_schedule_from_spec({"type": "ResponseCost", "params": params})
    assert isinstance(s, ResponseCost)
    assert _run(s, 1)[0] == [expected]


class _OldCore:
    """A core that ignores ``floor_at_zero``.

    ``drops`` is the older of the two: a response the score cannot cover
    is dropped and costs nothing. The other one lets the score go
    negative.
    """

    def __init__(self, spec: dict[str, Any], drops: bool) -> None:
        self._amount = spec["params"]["amount"]
        self._balance = spec["params"]["initial_balance"]
        self._drops = drops

    def step(self, now: float, event: ResponseEvent | None = None) -> None:
        if event is not None and not (self._drops and self._balance < self._amount):
            self._balance -= self._amount

    def state(self) -> dict[str, float]:
        return {"balance": self._balance}


@pytest.mark.unit
@pytest.mark.parametrize("drops", [True, False])
def test_response_cost_floor_rejects_a_core_that_ignores_it(
    drops: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(response_cost, "rust_schedule", lambda spec: _OldCore(spec, drops))
    with pytest.raises(ScheduleConfigError, match="too old .*floor_at_zero"):
        ResponseCost(FR(1), amount=1.0, initial_balance=1.0, floor_at_zero=True)


@pytest.mark.unit
def test_response_cost_floor_survives_deepcopy() -> None:
    s = ResponseCost(FR(10), amount=5.0, initial_balance=8.0, floor_at_zero=True)
    assert _run(s, 1)[0] == [3.0]
    twin = copy.deepcopy(s)
    for each in (s, twin):
        each.step(2.0, ResponseEvent(time=2.0))
        assert each.balance == 0.0


@pytest.mark.unit
def test_response_cost_floor_reaches_an_enclosing_compound() -> None:
    inner = ResponseCost(FR(1), amount=5.0, initial_balance=3.0, floor_at_zero=True)
    component, _ = Tandem([inner, FR(1)])._rust_spec()["params"]["components"]
    assert component["params"]["floor_at_zero"] is True
