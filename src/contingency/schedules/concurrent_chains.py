"""Concurrent chains: two or more chained schedules, one of which is entered at a time.

:class:`ConcurrentChains` is the concurrent-chains procedure of Fantino
(1969). In the *initial links* every key is lit and a schedule on each
key arranges entries to that key's *terminal link*. An entry darkens the
other keys: they become inoperative and their timers stop. Responses on
the remaining key are reinforced by the schedule of its terminal link,
and after food the initial links return. Choice is measured by the
responses in the initial links.

A ``Concurrent`` of ``Chained`` schedules is a different procedure: its
chains are independent, so a second chain can be in its terminal link at
the same time as the first.

References
----------
Fantino, E. (1969). Choice and rate of reinforcement. *Journal of the
Experimental Analysis of Behavior*, 12(5), 723-730.
https://doi.org/10.1901/jeab.1969.12-723

Squires, N., & Fantino, E. (1971). A model for choice in simple
concurrent and concurrent-chains schedules. *Journal of the Experimental
Analysis of Behavior*, 15(1), 27-38.
https://doi.org/10.1901/jeab.1971.15-27
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator, Mapping
from dataclasses import replace
from typing import Any, Literal

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.interfaces import Schedule
from contingency.schedules._rust import component_specs
from contingency.schedules.concurrent import Concurrent

__all__ = ["ConcurrentChains"]

_TIME_TOL = 1e-9
_PUNISHING = frozenset({"Overlay", "Sidman", "DiscriminatedAvoidance", "Escape"})

Link = Literal["initial", "terminal", "reinforcer"]


class _Clock:
    """A clock that stands still from its last reading until :meth:`start`."""

    __slots__ = ("_origin", "_reading")

    def __init__(self) -> None:
        self._origin = 0.0
        self._reading = 0.0

    def start(self, now: float) -> None:
        self._origin = now - self._reading

    def read(self, now: float) -> float:
        # max(): rounding in the origin must not turn the clock back.
        self._reading = max(self._reading, now - self._origin)
        return self._reading


class ConcurrentChains:
    """Concurrent chained schedules with mutually exclusive terminal links.

    Parameters
    ----------
    initial:
        The initial links: a :class:`Concurrent` whose reinforcers are
        entries to the terminal link of their operandum. Its COD and
        FRCO apply to the entries.
    terminal:
        The schedule of each operandum's terminal link, for the same
        operanda as ``initial``. Only that operandum works in the link,
        so the schedule is not itself a :class:`Concurrent`.
    reinforcer_duration:
        How long each reinforcer is presented, finite and ``>= 0``. The
        initial links return when it is over; until then every clock
        stands still and responses have no effect. The default is 0.

    Notes
    -----
    Clocks. The initial links share one clock, which runs only while
    they are in force; each terminal link has its own, which runs only
    while that link is in force. A timer that has set up an entry waits
    for a response while the timers of the other operanda go on. An
    entry that is set up when another operandum is entered is still
    there when the initial links return.

    The next interval of an initial link starts when the initial links
    return, and that of a terminal link at its next entry. An interval
    with ``timing="by_the_clock"`` starts where the preceding one ended
    on the clock of its link. Give the time of the reinforcers here and
    not to the components, which would leave it out a second time: a
    ``reinforcer_duration`` anywhere in them is an error.

    End of a terminal link. The link ends with its first reinforcer.

    Punishers. A schedule that can deliver one (:class:`Overlay`, the
    avoidance and escape schedules, a :class:`Concurrent` with
    ``punish``) is an error anywhere in the links: an outcome does not
    always tell a punisher from a reinforcer that coincides with one.

    Meta. ``meta["link"]`` is the link in which the step was taken:
    ``"initial"``, ``"terminal"``, or ``"reinforcer"`` while the
    reinforcer is presented. Count the responses with
    ``meta["link"] == "initial"`` for the choice proportion; they include
    the one that produces the entry. That step has ``meta["entry"]`` and
    is not reinforced. ``meta["operandum"]`` is the operandum entered,
    and on every step of a terminal link the operandum of that link.
    What is in force after the step, and so which stimuli to present, is
    in :attr:`link` and :attr:`operandum`.

    The class is written in Python around schedules that run on the Rust
    engine. It has no DSL notation and no schedule spec.
    """

    __slots__ = (
        "_initial",
        "_terminal",
        "_reinforcer_duration",
        "_initial_clock",
        "_terminal_clocks",
        "_link",
        "_entered",
        "_held",
        "_reinforcer_end",
        "_last_now",
    )

    def __init__(
        self,
        initial: Concurrent,
        terminal: Mapping[str, Schedule],
        *,
        reinforcer_duration: float = 0.0,
    ) -> None:
        _check_links(initial, terminal)
        if (
            isinstance(reinforcer_duration, bool)
            or not isinstance(reinforcer_duration, int | float)
            or not math.isfinite(reinforcer_duration)
            or reinforcer_duration < 0
        ):
            raise ScheduleConfigError(
                f"reinforcer_duration must be finite and >= 0, got {reinforcer_duration!r}"
            )
        self._initial = initial
        self._terminal: dict[str, Schedule] = {k: terminal[k] for k in initial.components}
        self._reinforcer_duration = float(reinforcer_duration)
        self._start()

    def _start(self) -> None:
        self._initial_clock = _Clock()
        self._terminal_clocks: dict[str, _Clock] = {}
        self._link: Link = "initial"
        self._entered: str | None = None
        self._held: deque[Outcome] = deque()
        self._reinforcer_end = 0.0
        self._last_now: float | None = None

    @property
    def components(self) -> dict[str, Schedule]:
        """The schedules of the initial links, by operandum."""
        return self._initial.components

    @property
    def initial(self) -> Concurrent:
        """The schedule of the initial links."""
        return self._initial

    @property
    def terminal(self) -> dict[str, Schedule]:
        """The schedules of the terminal links, by operandum."""
        return dict(self._terminal)

    @property
    def reinforcer_duration(self) -> float:
        """The configured reinforcer duration."""
        return self._reinforcer_duration

    @property
    def link(self) -> Link:
        """What is in force after the last step."""
        return self._link

    @property
    def operandum(self) -> str | None:
        """The operandum of the terminal link in force after the last step, if any."""
        return self._entered

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        self._check_step(now, event)
        self._last_now = now
        if self._link == "reinforcer" and now >= self._reinforcer_end - _TIME_TOL:
            self._return_to_initial(self._reinforcer_end)
        if self._link == "initial":
            return self._step_initial(now, event)
        if self._link == "terminal":
            return self._step_terminal(now, event)
        return Outcome(meta={"link": "reinforcer"})

    def _check_step(self, now: float, event: ResponseEvent | None) -> None:
        if self._last_now is not None and now < self._last_now - _TIME_TOL:
            raise ScheduleStateError(
                f"Non-monotonic time: new now={now!r} precedes previous now={self._last_now!r}"
            )
        if event is None:
            return
        if abs(event.time - now) > _TIME_TOL:
            raise ScheduleStateError(
                f"event.time ({event.time!r}) must equal now ({now!r}) within {_TIME_TOL}"
            )
        if event.operandum not in self._terminal:
            raise ScheduleConfigError(
                f"Response event references unknown operandum {event.operandum!r}; "
                f"known operanda: {sorted(self._terminal)!r}"
            )

    def _step_initial(self, now: float, event: ResponseEvent | None) -> Outcome:
        local = self._initial_clock.read(now)
        out = self._initial.step(local, None if event is None else replace(event, time=local))
        if self._held:
            # The entry of the response goes first, then those that wait, oldest first.
            by_response = event is not None and out.meta.get("operandum") == event.operandum
            if out.reinforced and not by_response:
                self._held.append(out)
            if not (out.reinforced and by_response):
                out = self._held.popleft()
        if not out.reinforced:
            return Outcome(meta={**out.meta, "link": "initial"})
        # Not event.operandum: time can complete the component of another key.
        self._enter(str(out.meta["operandum"]), now)
        return Outcome(meta={**out.meta, "link": "initial", "entry": True})

    def _enter(self, operandum: str, now: float) -> None:
        self._link = "terminal"
        self._entered = operandum
        clock = self._terminal_clocks.setdefault(operandum, _Clock())
        clock.start(now)
        # FT, VT, RT and DRO can count from their next step: make it the entry.
        self._terminal[operandum].step(clock.read(now))

    def _step_terminal(self, now: float, event: ResponseEvent | None) -> Outcome:
        operandum = self._entered
        assert operandum is not None
        local = self._terminal_clocks[operandum].read(now)
        response = (
            replace(event, time=local)
            if event is not None and event.operandum == operandum
            else None
        )
        out = self._terminal[operandum].step(local, response)
        reinforcer = out.reinforcer
        if reinforcer is not None:
            reinforcer = replace(reinforcer, time=now - (local - reinforcer.time))
            self._end_terminal(now)
        return Outcome(
            reinforced=out.reinforced,
            reinforcer=reinforcer,
            meta={**out.meta, "link": "terminal", "operandum": operandum},
        )

    def _end_terminal(self, now: float) -> None:
        self._entered = None
        if self._reinforcer_duration > 0:
            self._link = "reinforcer"
            self._reinforcer_end = now + self._reinforcer_duration
        else:
            self._return_to_initial(now)

    def _return_to_initial(self, at: float) -> None:
        self._link = "initial"
        self._initial_clock.start(at)
        # As in _enter. A Concurrent can deliver here an entry that time set up
        # on the same step as the last one; a later step makes it.
        out = self._initial.step(self._initial_clock.read(at))
        if out.reinforced:
            self._held.append(out)

    def reset(self) -> None:
        self._initial.reset()
        for schedule in self._terminal.values():
            schedule.reset()
        self._start()


def _check_links(initial: Concurrent, terminal: Mapping[str, Schedule]) -> None:
    """Check the ``initial`` and ``terminal`` arguments of :class:`ConcurrentChains`."""
    if not isinstance(initial, Concurrent):
        raise ScheduleConfigError(
            f"initial must be a Concurrent schedule, got {type(initial).__name__}"
        )
    if not isinstance(terminal, Mapping):
        raise ScheduleConfigError(
            f"terminal must be a mapping from operandum to schedule, got {type(terminal).__name__}"
        )
    links = initial.components
    if set(terminal) != set(links):
        raise ScheduleConfigError(
            f"the operanda of terminal {sorted(map(str, terminal))!r} differ from those of "
            f"initial {sorted(links)!r}"
        )
    for key, schedule in terminal.items():
        if not isinstance(schedule, Schedule):
            raise ScheduleConfigError(
                f"terminal[{key!r}] must implement Schedule, got {type(schedule).__name__}"
            )
        if isinstance(schedule, Concurrent):
            raise ScheduleConfigError(
                f"terminal[{key!r}] is a Concurrent, but only one operandum works "
                "in a terminal link"
            )
    schedules = [*links.values(), *terminal.values()]
    if len({id(s) for s in schedules}) != len(schedules):
        raise ScheduleConfigError("the schedules of the links must be distinct objects")
    # A Schedule written in Python has no spec to look into.
    on_rust = [initial, *(s for s in terminal.values() if getattr(s, "_rust", None) is not None)]
    for spec in component_specs("ConcurrentChains", on_rust):
        for kind, params in _walk(spec):
            _check_link_schedule(kind, params)


def _check_link_schedule(kind: str, params: Mapping[str, Any]) -> None:
    if kind in _PUNISHING or any(key.startswith("punish") for key in params):
        raise ScheduleConfigError(
            f"ConcurrentChains does not run links with punishment, and {kind} delivers punishers"
        )
    if _is_nonzero(params.get("reinforcer_duration")):
        raise ScheduleConfigError(
            f"{kind} has a reinforcer_duration: give the time of the reinforcers to the "
            "reinforcer_duration of ConcurrentChains instead"
        )


def _walk(spec: object) -> Iterator[tuple[str, Mapping[str, Any]]]:
    """The type and the parameters of every schedule in a spec, at any depth."""
    if isinstance(spec, Mapping):
        if isinstance(spec.get("type"), str):
            yield spec["type"], spec.get("params", {})
        for value in spec.values():
            yield from _walk(value)
    elif isinstance(spec, list | tuple):
        for value in spec:
            yield from _walk(value)


def _is_nonzero(duration: object) -> bool:
    return any(duration) if isinstance(duration, list | tuple) else bool(duration)
