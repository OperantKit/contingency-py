"""Response-cost schedule wrapper.

A response cost is a punishment procedure in which each target response
debits a fixed amount from the subject's accumulated reinforcers (or a
symbolic token economy). Weiner (1962) showed that introducing a
response cost on a concurrent schedule of human button-pressing
produced systematic reductions in response rate; Hackenberg (2009)
reviews the broader token-reinforcement literature in which response
cost is one member of a family of token-economic contingencies.

The wrapper tracks a numeric score (``balance``) as Weiner (1962,
p. 202) did: one counter added 100 points for each detected signal and,
in the cost condition, subtracted one point for each observer response
(cost/payoff = 1/100). Each response here debits ``amount`` and each
reinforcer from the inner schedule credits ``payoff`` (default 0); a
shock or a punisher credits nothing. Every response reaches the inner
schedule whatever the score; Weiner describes no rule that makes a
response ineffective when the score is low. Weiner
does not say what happened below zero, so the score is plain arithmetic
and may become negative. When ``initial_balance`` is ``None``, no score
is kept and the cost is nominal.

References
----------
Hackenberg, T. D. (2009). Token reinforcement: A review and analysis.
*Journal of the Experimental Analysis of Behavior*, 91(2), 257-286.
https://doi.org/10.1901/jeab.2009.91-257

Weiner, H. (1962). Some effects of response cost upon human operant
behavior. *Journal of the Experimental Analysis of Behavior*, 5(2),
201-208. https://doi.org/10.1901/jeab.1962.5-201
"""

from __future__ import annotations

import math
from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.interfaces import Schedule
from contingency.schedules._rust import (
    component_specs,
    compound_schedule,
    core_too_old,
    rust_schedule,
)

__all__ = ["ResponseCost"]


def _require_score() -> None:
    """Raise if the installed core does not keep the score as this class does.

    A core from before ``payoff`` drops the response that the score does not
    cover, which leaves 0 here instead of 0 - 1 + 2.
    """
    probe = rust_schedule(
        {
            "type": "ResponseCost",
            "params": {
                "inner": {"type": "FR", "params": {"n": 1}},
                "amount": 1.0,
                "initial_balance": 0.0,
                "payoff": 2.0,
            },
        }
    )
    probe.step(0.0, ResponseEvent(time=0.0))
    if probe.state().get("balance") != 1.0:
        raise core_too_old("ResponseCost drops responses that the score does not cover")


class ResponseCost:
    """Response-cost wrapper — Weiner (1962); Hackenberg (2009).

    Each response costs ``amount`` and is always passed to the inner
    schedule, whatever the score. Each reinforcer from the inner
    schedule credits ``payoff`` to the same score and is passed through
    unchanged. The score may become negative.

    Parameters
    ----------
    inner:
        The schedule to wrap.
    amount:
        Cost per response (must be > 0).
    unit:
        Name of the resource being deducted (informational only).
    initial_balance:
        Starting balance; ``None`` means unlimited (cost is purely
        nominal).
    payoff:
        Score credited per reinforcer (must be >= 0; default 0);
        a shock or a punisher credits nothing. Weiner
        (1962) used 100 against a cost of 1.

    Notes
    -----
    The compound runs on the Rust engine. Its components must be
    schedules of this package that run there, not yet stepped, and
    distinct objects; otherwise the constructor raises
    :class:`ScheduleConfigError`.

    References
    ----------
    Hackenberg, T. D. (2009). Token reinforcement: A review and
    analysis. *Journal of the Experimental Analysis of Behavior*,
    91(2), 257-286. https://doi.org/10.1901/jeab.2009.91-257

    Weiner, H. (1962). Some effects of response cost upon human
    operant behavior. *Journal of the Experimental Analysis of
    Behavior*, 5(2), 201-208. https://doi.org/10.1901/jeab.1962.5-201
    """

    __slots__ = (
        "_inner",
        "_amount",
        "_unit",
        "_initial_balance",
        "_payoff",
        "_rust",
    )

    def __init__(
        self,
        inner: Schedule,
        amount: float,
        unit: str = "token",
        initial_balance: float | None = None,
        payoff: float = 0.0,
    ) -> None:
        if isinstance(amount, bool) or not isinstance(amount, (int, float)):
            raise ScheduleConfigError(
                f"ResponseCost requires a numeric amount, got {type(amount).__name__}"
            )
        if not (amount > 0):
            raise ScheduleConfigError(
                f"ResponseCost requires amount > 0, got {amount!r}"
            )
        if initial_balance is not None:
            if isinstance(initial_balance, bool) or not isinstance(
                initial_balance, (int, float)
            ):
                raise ScheduleConfigError(
                    f"ResponseCost requires a numeric initial_balance or None, "
                    f"got {type(initial_balance).__name__}"
                )
            if initial_balance < 0:
                raise ScheduleConfigError(
                    f"ResponseCost requires initial_balance >= 0, "
                    f"got {initial_balance!r}"
                )
        if isinstance(payoff, bool) or not isinstance(payoff, (int, float)):
            raise ScheduleConfigError(
                f"ResponseCost requires a numeric payoff, got {type(payoff).__name__}"
            )
        if not (math.isfinite(payoff) and payoff >= 0):
            raise ScheduleConfigError(
                f"ResponseCost requires payoff >= 0, got {payoff!r}"
            )
        self._inner: Schedule = inner
        self._amount: float = float(amount)
        self._unit: str = str(unit)
        self._initial_balance: float | None = (
            float(initial_balance) if initial_balance is not None else None
        )
        self._payoff: float = float(payoff)
        if self._initial_balance is not None:
            _require_score()
        self._rust: Any = compound_schedule(self._rust_spec(), needs_state=True)

    @property
    def payoff(self) -> float:
        return self._payoff

    @property
    def amount(self) -> float:
        return self._amount

    @property
    def unit(self) -> str:
        return self._unit

    @property
    def balance(self) -> float | None:
        balance = self._rust.state().get("balance")
        return None if balance is None else float(balance)

    def _rust_spec(self) -> dict[str, Any]:
        (inner,) = component_specs("ResponseCost", [self._inner])
        params: dict[str, Any] = {"inner": inner, "amount": self._amount, "unit": self._unit}
        if self._initial_balance is not None:
            params["initial_balance"] = self._initial_balance
        if self._payoff:
            params["payoff"] = self._payoff
        return {"type": "ResponseCost", "params": params}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._inner.reset()
        self._rust = compound_schedule(self._rust_spec(), needs_state=True)
