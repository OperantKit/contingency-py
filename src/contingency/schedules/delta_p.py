"""Response-reinforcer contingency schedule (Hammond, 1980).

The session is divided into a repeating cycle of fixed length. At the
end of each cycle a reinforcer is delivered with one probability if at
least one response occurred during the cycle, and with a second,
independent probability if none did::

    delta_p = p(reinforcer | response) - p(reinforcer | no response)

``delta_p`` is positive when responding raises the probability of
reinforcement, zero when responding makes no difference, and negative
when responding lowers it. The cycles are not signaled.

Hammond (1980) used a 1-sec cycle, and decided the reinforcers of each
cycle in advance on a two-channel paper tape (one channel for cycles
with a response, one for cycles without). Here one random number is
drawn per cycle and compared with the probability that applies, which
gives each cycle the same probabilities. With ``p_nor == 0`` the
procedure is a random-interval schedule in the sense of Hammond (1980):
a cycle of length T, and a probability for the cycles with a response.
It is not the ``RI`` class of this package, which draws exponential
intervals and holds an arranged reinforcer until the next response.

References
----------
Hammond, L. J. (1980). The effect of contingency upon the appetitive
conditioning of free-operant behavior. *Journal of the Experimental
Analysis of Behavior*, 34(3), 297-304.
https://doi.org/10.1901/jeab.1980.34-297
"""

from __future__ import annotations

import math
from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules._rust import core_too_old, fresh_seed, rust_schedule

__all__ = ["DeltaP"]


def _probability(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScheduleConfigError(f"DeltaP requires a numeric {name}, got {type(value).__name__}")
    if not 0 <= value <= 1:
        raise ScheduleConfigError(f"DeltaP requires {name} in [0, 1], got {value!r}")
    return float(value)


def _cycle_length(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScheduleConfigError(f"DeltaP requires a numeric interval, got {type(value).__name__}")
    if not (math.isfinite(value) and value > 0):
        raise ScheduleConfigError(f"DeltaP requires a finite interval > 0, got {value!r}")
    return float(value)


def _core_lacks_delta_p() -> bool:
    """Whether an installed ``contingency_core`` predates the DeltaP schedule."""
    try:
        import contingency_core  # type: ignore[import-untyped]
    except ImportError:
        return False
    return "DeltaP" not in getattr(contingency_core, "SPEC_TYPES", ())


def _resolved_seed(seed: int | None) -> int:
    if seed is None:
        return fresh_seed()
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ScheduleConfigError(f"DeltaP requires an int seed in [0, 2**64), got {seed!r}")
    return seed


class DeltaP:
    """Reinforce each cycle with a probability that depends on responding in it.

    Parameters
    ----------
    interval:
        The cycle length ``t``, finite and ``> 0``, in the caller's time
        unit (1 sec in Hammond, 1980).
    p_r:
        Probability of a reinforcer at the end of a cycle with at least
        one response, in ``[0, 1]``.
    p_nor:
        Probability of a reinforcer at the end of a cycle without a
        response, in ``[0, 1]``.
    seed:
        Optional RNG seed, an int in ``[0, 2**64)``. Without it a fresh
        seed is drawn at construction. :meth:`reset` returns to the
        start of the same sequence in both cases.

    Notes
    -----
    The first :meth:`step` anchors the cycles: cycle ``k`` covers
    ``[start + k * interval, start + (k + 1) * interval)``, so a response
    exactly on a boundary belongs to the cycle that begins there. Times
    within ``1e-6 * interval`` before a boundary are read as the boundary.
    A ``now`` whose floating-point spacing exceeds ``1e-3 * interval``
    raises :class:`~contingency.errors.ScheduleStateError`. A
    response on any operandum counts, and more than one response in a
    cycle has the effect of one.

    A cycle is decided on the first :meth:`step` at or after its end, and
    the reinforcer carries the time of that step. Tick the schedule at
    the cycle ends; the response on a step that closes a cycle does not
    take part in the decision for that cycle. One random number is drawn
    per cycle whatever the responses were, so two sessions with the same
    ``seed`` use the same number in the same cycle.

    A step that arrives late decides every cycle that has ended (cycles
    after the first had no response, because a response is a step) but
    delivers at most one reinforcer, as the time-based schedules do; its
    work is proportional to the number of cycles that ended. The
    ``meta`` of a reinforced :class:`Outcome` has ``cycle`` (index of the
    first cycle reinforced on this step), ``cycle_responded`` (whether
    that cycle had a response) and ``cycles_due`` (the number of cycles
    that called for a reinforcer on this step; above 1 means that
    reinforcers were lost to late stepping).

    The Rust engine runs the schedule; the constructor checks the
    arguments and keeps them in Python. As a component of a compound,
    the compound decides what reaches the schedule and what it
    delivers: in ``Concurrent`` only responses on the component's own
    operandum count, and the changeover delay and the other components
    can hold back or replace its reinforcer; ``Alternative`` and
    ``Conjunctive`` return their own ``meta``, without ``cycle`` and the
    other keys above. As a component of ``Alternative`` or
    ``Conjunctive``, a reinforcer of the compound returns the schedule to
    its post-construction state, as it does an ``RT`` or ``VT``
    component: the next step anchors a new cycle and the draws start
    again from the beginning of the sequence, so the cycles from one
    compound reinforcer to the next repeat the same draws.
    """

    __slots__ = ("_interval", "_p_r", "_p_nor", "_seed", "_rust")

    def __init__(
        self,
        interval: float,
        p_r: float,
        p_nor: float,
        seed: int | None = None,
    ) -> None:
        self._interval: float = _cycle_length(interval)
        self._p_r: float = _probability("p_r", p_r)
        self._p_nor: float = _probability("p_nor", p_nor)
        self._seed: int = _resolved_seed(seed)
        params: dict[str, Any] = {
            "interval": self._interval,
            "p_r": self._p_r,
            "p_nor": self._p_nor,
            "seed": self._seed,
        }
        try:
            self._rust = rust_schedule({"type": "DeltaP", "params": params})
        except ScheduleConfigError as exc:
            if _core_lacks_delta_p():
                raise core_too_old("it has no DeltaP schedule") from exc
            raise

    @property
    def interval(self) -> float:
        """The cycle length."""
        return self._interval

    @property
    def p_r(self) -> float:
        """Probability of a reinforcer for a cycle with a response."""
        return self._p_r

    @property
    def p_nor(self) -> float:
        """Probability of a reinforcer for a cycle without a response."""
        return self._p_nor

    @property
    def delta_p(self) -> float:
        """The programmed contingency, ``p_r - p_nor``."""
        return self._p_r - self._p_nor

    @property
    def seed(self) -> int:
        """The seed the schedule runs on, also when the caller gave none."""
        return self._seed

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        """Return to the post-construction state, with the same random sequence."""
        self._rust.reset()
