"""Lag schedule — differential reinforcement of response variability.

A *unit* is ``length`` consecutive responses, read as the sequence of
the operanda they were emitted on. Units do not overlap: every
``length``-th response closes a unit. At the end of a unit the schedule
reinforces iff the unit differs from each of the previous ``n`` units.
While fewer than ``n`` units have been completed, the unit is compared
with the ones there are (the first unit is always reinforced). Every
completed unit enters the comparison list, reinforced or not.
``Lag 0`` reinforces every unit. Responses inside a unit are never
reinforced; ticks without a response do nothing.

On a single operandum every unit is the same, so ``Lag n`` with
``n >= 1`` reinforces only the first unit.

Sessions: :meth:`Lag.reset` forgets every unit, so each session is
compared only within itself (the first phases of Page & Neuringer,
1985). :meth:`Lag.new_session` keeps the last ``n`` completed units, so
the comparison set is continuous over sessions, as in the later phases
of their Experiment 1 and in Experiments 3 and 5. ``step``, ``reset``
and ``new_session`` run on the Rust engine (``contingency_core``).

Inside a compound: a reinforcer of an enclosing ``Alternative`` or
``Conjunctive``, or a completion of the unit of a ``SecondOrder``, keeps
the last ``n`` completed units too, since the comparison set is the
previous ``n`` units whether or not they were reinforced:
``Alternative(Lag(1), EXT())`` decides as ``Lag(1)`` alone. The responses
of a unit left open, as when the other component delivers the reinforcer,
are dropped, as FR and VR drop their count. Responses that the compound
does not pass on, such as those a ``Conjunctive`` receives after its Lag
has been satisfied, are in no unit.

References
----------
Page, S., & Neuringer, A. (1985). Variability is an operant. *Journal
of Experimental Psychology: Animal Behavior Processes*, 11(3), 429-452.
https://doi.org/10.1037/0097-7403.11.3.429
"""

from __future__ import annotations

from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules._rust import rust_schedule

__all__ = ["Lag"]

#: Largest ``n`` and ``length`` accepted (the Rust engine's bound).
LAG_MAX = 2**32 - 1


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ScheduleConfigError(f"Lag {name} must be an int, got {type(value).__name__}")
    if not minimum <= value <= LAG_MAX:
        raise ScheduleConfigError(
            f"Lag {name} must be in [{minimum}, {LAG_MAX}], got {value}"
        )
    return value


class Lag:
    """Lag ``n`` schedule over units of ``length`` responses.

    Decided in Rust (Lag): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/lag.rs#L105

    Parameters
    ----------
    n:
        Number of previous units the current unit must differ from
        (``0 <= n <= LAG_MAX``).
    length:
        Number of responses in one unit (``1 <= length <= LAG_MAX``).
        Defaults to 1.
    """

    __slots__ = ("_rust", "_n", "_length")

    def __init__(self, n: int, length: int = 1) -> None:
        self._n: int = _check_int("n", n, 0)
        self._length: int = _check_int("length", length, 1)
        self._rust: Any = rust_schedule(self._rust_spec())

    def _rust_spec(self) -> dict[str, Any]:
        return {"type": "Lag", "params": {"n": self._n, "length": self._length}}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    @property
    def n(self) -> int:
        """Number of previous units the current unit must differ from."""
        return self._n

    @property
    def length(self) -> int:
        """Number of responses in one unit."""
        return self._length

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        """Clear the current unit, the comparison list and the clock."""
        self._rust.reset()

    def new_session(self) -> None:
        """Close the session and start the next one, keeping the comparison list.

        The last ``n`` completed units stay, the responses of a unit left
        open are dropped, and the clock starts again at 0. Under Lag 50
        the 10th trial of the new session must then differ from its 9
        previous trials and the last 41 completed trials of the previous
        session (Page & Neuringer, 1985, pp. 432, 442). :meth:`reset`
        instead compares each session only within itself.
        """
        self._rust.new_session()
