"""Interlocking schedule (Ferster & Skinner, 1957).

Under an interlocking schedule the number of responses required for
reinforcement decreases linearly with the time since the last
reinforcement and reaches 1 at the end of the time window ``T``
(Ferster & Skinner, 1957, p. 222).

The decision follows the apparatus of Berryman and Nevin (1962,
p. 214): a response arm advances one step per response, a time arm is
driven by a motor, and the contingency is set up when the two arms
meet. With ``n`` responses and elapsed time ``t`` since the last
reinforcement they meet when ``n / R_0 + t / T >= 1``, that is when
``n * T >= R_0 * (T - t)``, and the response that makes them meet is
reinforced. As a whole number of responses the requirement is::

    R(t) = max(1, ceil(R_0 * (1 - t / T)))

and it is 1 once ``t >= T``. With the motor stopped the schedule is
FR ``R_0``; with responses ignored the first response after ``T`` is
reinforced, as on FI ``T``.

The first step a subject takes anchors the "time of last
reinforcement" — there is no implicit reinforcement at ``t = 0``.

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of
reinforcement* (p. 222). Appleton-Century-Crofts.

Berryman, R., & Nevin, J. A. (1962). Interlocking schedules of
reinforcement. *Journal of the Experimental Analysis of Behavior*,
5(2), 213-223. https://doi.org/10.1901/jeab.1962.5-213
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules._rust import rust_state_schedule

__all__ = ["InterlockingSchedule"]


def _decimal_fraction(value: float) -> Fraction:
    """Return the decimal number that ``value`` prints as, exactly.

    In floating point ``10 * (1 - 8/10)`` is slightly below 2. The
    decimal form is used rather than the binary value of the float
    because the binary value of ``0.1`` is slightly above one tenth, so
    ``10 * (1 - 0.9)`` would be slightly above 1 and round up to 2.
    """
    return Fraction(repr(value))


class InterlockingSchedule:
    """Linearly-decaying interlocking ratio/interval schedule.

    Decided in Rust (InterlockingSchedule): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interlocking.rs#L120

    Parameters
    ----------
    initial_ratio:
        The requirement ``R_0`` at the moment of the last reinforcer.
        Must be an ``int >= 1``.
    decay_time:
        The time window ``T`` after which the requirement is 1.
        Must be strictly positive.

    Notes
    -----
    The effective requirement at elapsed time ``t`` since the last
    reinforcer (or, on the very first step, since the schedule's
    first tick) is ``R(t) = max(1, ceil(R_0 * (1 - t/T)))``, the
    smallest ``n >= 1`` with ``n * T >= R_0 * (T - t)``. A response
    reinforces when the response count since the last reinforcer,
    including that response, reaches the requirement at its time.

    Once ``t >= T`` the next response reinforces; the schedule is
    still gated by the presence of a response (a bare tick with
    ``event is None`` never reinforces).

    The emitted :class:`Reinforcer` timestamp equals ``now``; the
    schedule then re-anchors the response counter and the
    last-reinforcement time to ``now``.
    """

    __slots__ = ("_rust", "_R0", "_T")

    def __init__(self, initial_ratio: int, decay_time: float) -> None:
        if not isinstance(initial_ratio, int) or isinstance(initial_ratio, bool):
            raise ScheduleConfigError(
                f"InterlockingSchedule requires an int initial_ratio, got "
                f"{type(initial_ratio).__name__}"
            )
        if initial_ratio < 1:
            raise ScheduleConfigError(
                f"InterlockingSchedule requires initial_ratio >= 1, got "
                f"{initial_ratio}"
            )
        if isinstance(decay_time, bool) or not isinstance(
            decay_time, (int, float)
        ):
            raise ScheduleConfigError(
                f"InterlockingSchedule requires a numeric decay_time, got "
                f"{type(decay_time).__name__}"
            )
        if not (decay_time > 0):
            raise ScheduleConfigError(
                f"InterlockingSchedule requires decay_time > 0, got "
                f"{decay_time!r}"
            )

        self._R0: int = initial_ratio
        self._T: float = float(decay_time)
        self._rust: Any = rust_state_schedule(self._rust_spec(), "response_count")

    def _rust_spec(self) -> dict[str, Any]:
        return {
            "type": "InterlockingSchedule",
            "params": {"initial_ratio": self._R0, "decay_time": self._T},
        }

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    # --- Properties -------------------------------------------------------

    @property
    def initial_ratio(self) -> int:
        """The ratio requirement ``R_0`` at ``t = 0`` since last reinforcement."""
        return self._R0

    @property
    def decay_time(self) -> float:
        """The time ``T`` after which the requirement is 1."""
        return self._T

    @property
    def response_count(self) -> int:
        """Responses emitted since the last reinforcement (or anchor)."""
        return int(self._rust.state()["response_count"])

    def current_requirement(self, now: float) -> int:
        """Return the effective requirement at ``now``.

        Before any step has anchored the schedule the reference time
        is implicitly ``now`` (elapsed ``0``) so ``R_0`` is returned.
        The times are taken as the decimal numbers they print as, so at
        ``R_0 = 10, T = 10`` the requirement is 2 at ``t = 8`` and 3 at
        ``t = 7.5``.
        """
        now = float(now)
        stored = self._rust.state().get("anchor")
        if stored is None:
            return self._R0
        anchor = float(stored)
        elapsed = now - anchor
        if elapsed < 0:
            # Guard: should not happen in practice because step() enforces
            # monotonic ``now``, but ``current_requirement`` is callable
            # directly (e.g. for instrumentation).
            return self._R0
        if not math.isfinite(elapsed):
            # An infinite or NaN time: past any window.
            return 1
        # Compared with T exactly, not as the rounded ``elapsed``.
        exact_elapsed = _decimal_fraction(now) - _decimal_fraction(anchor)
        needed = self._R0 * (1 - exact_elapsed / _decimal_fraction(self._T))
        return max(1, math.ceil(needed))

    # --- Schedule protocol -----------------------------------------------

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust.reset()
