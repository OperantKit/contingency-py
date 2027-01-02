"""Conjunctive compound schedule (``CONJ``).

A conjunctive schedule reinforces when **both** component schedules
have been satisfied since the preceding reinforcement, in either
order. Ferster and Skinner (1957) give the example of a response
reinforced "when at least 5 minutes have elapsed since the preceding
reinforcement and after at least 300 responses"; Herrnstein and Morse
(1958) state it as a response reinforced after time *t* and *n* - 1
unreinforced responses; Zeiler (1976) notes that the order in which
the requirements are met is irrelevant. ``Conj(FR3, FI5)`` with one
response per second from ``t = 0`` reinforces at 5 s, 10 s, 15 s, ...

Contrast with related compounds
-------------------------------
* :class:`~contingency.schedules.Alternative` (OR) — reinforces on the
  first component to satisfy its criterion; both start their next cycle.
* :class:`~contingency.schedules.Concurrent` — components are
  independent and each maintains its own reinforcement stream.
* :class:`Conjunctive` (AND) — reinforcement is delivered when the
  second of the two components is satisfied; both start their next
  cycle.

Binary shape
------------
``Conjunctive`` is strictly binary. To compose three or more
conjuncts, nest: ``Conjunctive(Conjunctive(a, b), c)``. A satisfied
inner conjunctive marks its slot in the outer one, so the grouping
does not change the outcome.

Event forwarding & held requirements
------------------------------------
Each :meth:`step` forwards ``(now, event)`` to every component that
has not yet been satisfied since the preceding reinforcement. A
component that reinforces is marked satisfied and receives no further
steps until the conjunctive reinforces, so a random series (VR, VI,
RR, RI) advances once per reinforcer. When the last unsatisfied
component is satisfied the conjunctive reinforces on that step, even a
step without a response when that component is a time schedule (FT,
VT, RT): Zeiler (1976) reports that when the ratio was completed
first, food occurred as soon as the time elapsed. Both components then
start their next cycle at the reinforcer: FI, VI and RI, with or without
a limited hold, and FT, VT, RT and DRO, also inside a component that is
itself a compound, are timed from it; VR, RR, VI, VT and RT go on with
their series; a progressive ratio keeps the requirement it has reached;
Lag keeps the completed units it compares with and drops the responses
of a unit left open;
every other schedule returns to its post-construction state. A satisfied
mark is kept until the reinforcer, also for a component with a limited
hold.

As a component of :class:`~contingency.schedules.Multiple` or
:class:`~contingency.schedules.Mixed`, a conjunctive schedule keeps what
has been satisfied until its next presentation. Those schedules refuse
``at_end="finish"`` and ``unobtained="cancel"`` for it, because it does
not tell whether a reinforcer is set up.

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts. https://doi.org/10.1037/10627-000

Herrnstein, R. J., & Morse, W. H. (1958). A conjunctive schedule of
reinforcement. *Journal of the Experimental Analysis of Behavior,
1*(1), 15-24. https://doi.org/10.1901/jeab.1958.1-15

Zeiler, M. D. (1976). Conjunctive schedules of response-dependent and
response-independent reinforcement. *Journal of the Experimental
Analysis of Behavior, 26*(3), 505-521.
https://doi.org/10.1901/jeab.1976.26-505
"""

from __future__ import annotations

from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.interfaces import Schedule
from contingency.schedules._rust import component_specs, compound_schedule

__all__ = ["Conjunctive"]

class Conjunctive:
    """Conjunctive (AND) compound schedule of two components.

    Decided in Rust (Conjunctive): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/conjunctive.rs#L120

    Parameters
    ----------
    first:
        The first component schedule.
    second:
        The second component schedule.

    Notes
    -----
    Each component is stepped until it is satisfied and then held as
    satisfied. Reinforcement is delivered on the step that satisfies
    the last unsatisfied component; both then start their next cycle.
    See the module docstring for the held requirements.

    The compound runs on the Rust engine. Its components must be
    schedules of this package that run there, not yet stepped, and
    distinct objects; otherwise the constructor raises
    :class:`ScheduleConfigError`.

    References
    ----------
    Herrnstein, R. J., & Morse, W. H. (1958). A conjunctive schedule of
    reinforcement. *Journal of the Experimental Analysis of Behavior,
    1*(1), 15-24. https://doi.org/10.1901/jeab.1958.1-15
    """

    __slots__ = ("_first", "_second", "_rust")

    def __init__(self, first: Schedule, second: Schedule) -> None:
        if not isinstance(first, Schedule):
            raise ScheduleConfigError(
                f"Conjunctive requires first to implement Schedule, "
                f"got {type(first).__name__}"
            )
        if not isinstance(second, Schedule):
            raise ScheduleConfigError(
                f"Conjunctive requires second to implement Schedule, "
                f"got {type(second).__name__}"
            )
        self._first: Schedule = first
        self._second: Schedule = second
        self._rust: Any = compound_schedule(self._rust_spec())

    @property
    def first(self) -> Schedule:
        """The first component schedule."""
        return self._first

    @property
    def second(self) -> Schedule:
        """The second component schedule."""
        return self._second

    def _rust_spec(self) -> dict[str, Any]:
        first, second = component_specs("Conjunctive", [self._first, self._second])
        return {"type": "Conjunctive", "params": {"first": first, "second": second}}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        for component in (self._first, self._second):
            component.reset()
        self._rust = compound_schedule(self._rust_spec())
