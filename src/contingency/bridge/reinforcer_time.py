"""``@reinforcer(duration=, clock_resume=)``: when the clock of a schedule
runs again after a reinforcer.

* ``"post_consumption"``: when the reinforcer is over. Its duration is left
  out of the schedule: ``reinforcer_duration`` of the interval and time
  schedules, or of the outermost ``Mult`` / ``Mix``, which stops its whole
  components.
* ``"availability"``: when the reinforcer became available, so each interval
  is timed from the end of the preceding one (Cumming & Schoenfeld, 1958):
  ``timing="by_the_clock"``.
* ``"delivery"``: when the reinforcer is delivered. The schedules do this
  without a setting.

The nearest ``@reinforcer`` decides. In ``Conc`` the reinforcers of a
component stop only its own clock; in any other compound a reinforcer is the
compound's, so its parts must agree on it.

References
----------
Cumming, W. W., & Schoenfeld, W. N. (1958). Behavior under extended exposure
to a high-value fixed interval reinforcement schedule. *Journal of the
Experimental Analysis of Behavior*, 1(3), 245-263.
https://doi.org/10.1901/jeab.1958.1-245
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from contingency.errors import ScheduleConfigError, SpecUnrepresentableError

__all__ = [
    "Time",
    "check",
    "clock_of",
    "is_reinforcer",
    "nodes",
    "param",
    "peel",
    "read_time",
    "stopped_by",
    "stops_clock",
    "under",
]

#: A time as written: the value and its unit.
Time = tuple[float, "str | None"]

_NONE: Time = (0.0, None)
_ALTERNATING = ("Mult", "Mix")


@dataclasses.dataclass(frozen=True)
class _Clock:
    """What a ``@reinforcer`` asks of the clock."""

    #: ``clock_resume="availability"``.
    by_the_clock: bool = False
    duration: Time = _NONE

    @property
    def asks(self) -> bool:
        return self.by_the_clock or self.duration[0] != 0


@dataclasses.dataclass(frozen=True)
class _Around:
    """What is around the expression being translated."""

    #: The annotations, the outermost first.
    path: tuple[Sequence[Any], ...] = ()
    #: Whether a ``Mult`` or ``Mix`` stops the whole expression.
    stopped: bool = False
    #: Whether a ``@reinforcer`` of the program asks anything of the clock.
    asked: bool = False


_NOTHING = _Around()
_AROUND: ContextVar[_Around] = ContextVar("_AROUND", default=_NOTHING)


# --- The schedule tree -----------------------------------------------------


def nodes(node: Any) -> Iterator[Any]:
    """``node`` and every AST node inside it."""
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from nodes(item)
    elif isinstance(node, dict):
        yield from nodes(tuple(node.values()))
    elif dataclasses.is_dataclass(node) and not isinstance(node, type):
        yield node
        for field in dataclasses.fields(node):
            yield from nodes(getattr(node, field.name))


def peel(expr: Any) -> tuple[list[Sequence[Any]], Any]:
    """The annotations around ``expr`` (the outermost first), and what they
    are around."""
    from contingency_dsl.ast import AnnotatedSchedule

    levels: list[Sequence[Any]] = []
    while isinstance(expr, AnnotatedSchedule):
        levels.append(expr.annotations)
        expr = expr.expr
    return levels, expr


def _is_extinction(expr: Any) -> bool:
    return getattr(expr, "kind", None) == "EXT"


# --- The annotation --------------------------------------------------------


def is_reinforcer(node: Any) -> bool:
    # ``@punisher`` is an alias of ``@reinforcer`` that keeps its name in
    # ``label``.
    return (
        getattr(node, "keyword", None) == "reinforcer"
        and getattr(node, "label", None) != "punisher"
    )


def param(annotation: Any, key: str) -> Any:
    return (annotation.params or {}).get(key)


def stops_clock(node: Any) -> bool:
    return is_reinforcer(node) and param(node, "clock_resume") == "post_consumption"


def _asks(node: Any) -> bool:
    return stops_clock(node) or (
        is_reinforcer(node) and param(node, "clock_resume") == "availability"
    )


def read_time(value: Any) -> Time | None:
    """A number, with its time unit if it has one."""
    unit: str | None = None
    if isinstance(value, dict):
        unit = value.get("time_unit")
        if not isinstance(unit, str):
            return None
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value), unit


def _nearest(path: Sequence[Sequence[Any]]) -> Any:
    """The nearest ``@reinforcer`` of ``path`` (the outermost first)."""
    level = next(
        (found for around in reversed(path) if (found := [a for a in around if is_reinforcer(a)])),
        [None],
    )
    if len(level) > 1:
        raise SpecUnrepresentableError(
            "clock_resume with more than one @reinforcer: which one a schedule delivers is not "
            "known"
        )
    return level[0]


def _clock(path: Sequence[Sequence[Any]]) -> _Clock:
    """What the nearest ``@reinforcer`` of ``path`` asks of the clock."""
    annotation = _nearest(path)
    resume = None if annotation is None else param(annotation, "clock_resume")
    if resume is None:
        raise ScheduleConfigError(
            "clock_resume on the reinforcer of some components only: write clock_resume for each"
        )
    if resume == "delivery":
        return _Clock()
    if resume not in ("availability", "post_consumption"):
        raise ScheduleConfigError(
            '@reinforcer clock_resume must be "delivery", "availability" or '
            f'"post_consumption", got {resume!r}'
        )
    raw = param(annotation, "duration")
    if raw is None:
        if resume == "availability":
            return _Clock(by_the_clock=True)
        raise ScheduleConfigError(
            '@reinforcer(clock_resume="post_consumption") needs duration, the time to leave out'
        )
    time = read_time(raw)
    if time is None or not time[0] >= 0:
        raise ScheduleConfigError(f"@reinforcer duration must be a time >= 0, got {raw!r}")
    # The duration of a reinforcer without a unit is in seconds.
    duration = (time[0], time[1] or "s") if time[0] else _NONE
    return _Clock(resume == "availability", duration)


# --- For the translators ---------------------------------------------------


@contextmanager
def under(annotations: Sequence[Any]) -> Iterator[None]:
    """Translate what the ``annotations`` are around."""
    around = _AROUND.get()
    token = _AROUND.set(dataclasses.replace(around, path=(*around.path, annotations)))
    try:
        yield
    finally:
        _AROUND.reset(token)


@contextmanager
def check(program: Sequence[Any], root: Any) -> Iterator[None]:
    """Translate ``root``, the whole schedule of a program, after refusing
    what the schedules cannot do."""
    asked = any(_asks(node) for node in nodes((tuple(program), root)))
    if asked:
        _check(root, (program,))
    token = _AROUND.set(_Around(path=(program,), asked=asked))
    try:
        yield
    finally:
        _AROUND.reset(token)


@contextmanager
def stopped_by(alternation: Any) -> Iterator[tuple[Time, ...] | None]:
    """Translate the components of a ``Mult`` or ``Mix``. Gives how long it
    stops after a reinforcer of each component, if it does."""
    around = _AROUND.get()
    durations: tuple[Time, ...] | None = None
    if around.asked and not around.stopped:
        found = [clock.duration if not clock.by_the_clock else _NONE
                 for clock in _component_clocks(alternation, around.path)]
        durations = tuple(found) if any(value for value, _ in found) else None
    token = _AROUND.set(
        dataclasses.replace(around, stopped=around.stopped or durations is not None)
    )
    try:
        yield durations
    finally:
        _AROUND.reset(token)


def clock_of() -> tuple[str | None, Time | None]:
    """``timing`` and ``reinforcer_duration`` of the interval or time
    schedule being translated, each ``None`` for the default."""
    around = _AROUND.get()
    if not around.asked:
        return None, None
    clock = _clock(around.path)
    if clock.by_the_clock:
        return "by_the_clock", clock.duration if clock.duration[0] else None
    if around.stopped or not clock.asks:
        return None, None
    return None, clock.duration


# --- What the schedules cannot do ------------------------------------------


def _component_clocks(alternation: Any, path: Sequence[Sequence[Any]]) -> list[_Clock]:
    """What the ``@reinforcer`` of each component of a ``Mult`` or ``Mix``
    asks."""
    clocks = []
    for component in alternation.components:
        own, bare = peel(component)
        if any(
            is_reinforcer(node)
            and (param(node, "clock_resume") is not None or param(node, "duration") is not None)
            for node in nodes(bare)
        ):
            raise SpecUnrepresentableError(
                "@reinforcer with a duration or clock_resume inside a component of a Mult or Mix: "
                "write it on the component"
            )
        around = [*path, *own]
        if _is_extinction(bare) and (
            (nearest := _nearest(around)) is None or param(nearest, "clock_resume") is None
        ):
            clocks.append(_Clock())  # it delivers nothing
        else:
            clocks.append(_clock(around))
    return clocks


#: What a part of a schedule says about its reinforcer: what the nearest
#: ``@reinforcer`` asks, or ``None`` when that says nothing of the clock.
_Said = set["_Clock | None"]


def _said(path: Sequence[Sequence[Any]]) -> _Said:
    annotation = _nearest(path)
    if annotation is None or param(annotation, "clock_resume") is None:
        return {None}
    return {_clock(path)}


def _refuse(what: str, said: _Said) -> None:
    if any(clock is not None and clock.asks for clock in said):
        raise SpecUnrepresentableError(
            f"@reinforcer(clock_resume=) on {what}: its clock has no such setting"
        )


def _check(
    expr: Any, path: tuple[Sequence[Any], ...], *, stopped: bool = False
) -> tuple[_Said, bool]:
    """Refuse what the schedules cannot do in ``expr``. Returns what its
    parts say about their reinforcer, and whether one of them keeps time.

    ``stopped``: a ``Mult`` or ``Mix`` stops the whole of ``expr``.
    """
    from contingency_dsl.ast import (
        AdjustingSchedule,
        Atomic,
        AversiveSchedule,
        Compound,
        InterlockingSchedule,
        LimitedHold,
        Modifier,
        ResponseCostWrapped,
        SecondOrder,
        Special,
        TimeoutWrapped,
        TrialBased,
    )
    from contingency_dsl.enums import Combinator, Distribution, Domain

    levels, node = peel(expr)
    path = (*path, *levels)

    def refuse(what: str, said: _Said) -> None:
        # A Mult or Mix that stops for the reinforcer stops this too, but it
        # does not change what an interval is timed from.
        if stopped:
            said = {clock for clock in said if clock is not None and clock.by_the_clock}
        _refuse(what, said)

    def agree(parts: Sequence[Any]) -> tuple[_Said, bool]:
        """The parts of a schedule that delivers one reinforcer."""
        found = [_check(part, path, stopped=stopped) for part in parts]
        said: _Said = set().union(*(one for one, _ in found))
        timed = any(one for _, one in found)
        if timed and not stopped and len(said) > 1:
            raise SpecUnrepresentableError(
                "@reinforcer(clock_resume=) that differs between the parts of a schedule with one "
                "reinforcer: write it on the whole"
            )
        return said, timed

    if isinstance(node, Special):
        return (set() if _is_extinction(node) else _said(path)), False

    if isinstance(node, Atomic):
        said = _said(path)
        if node.domain is Domain.RATIO:
            return said, False
        if node.dist is Distribution.RANDOM and node.domain is Domain.INTERVAL:
            refuse("RI", said)
        return said, True

    if isinstance(node, Compound):
        params = node.params or {}
        if node.combinator.value in _ALTERNATING:
            if stopped:
                return agree(node.components)
            clocks = _component_clocks(node, path)
            stops = any(not c.by_the_clock and c.duration[0] for c in clocks)
            for component in node.components:
                _check(component, path, stopped=stops)
            return set(clocks), True
        if node.combinator is Combinator.CONC:
            punishers = [one for key, value in params.items() if key == "PUNISH"
                         for one in _schedules_in(value)]
            _check_punishers(punishers, path, refuse)
            found = [_check(one, path, stopped=stopped) for one in node.components]
            return set().union(*(one for one, _ in found)), any(one for _, one in found)
        if node.combinator is Combinator.OVERLAY:
            _check_punishers(node.components[1:], path, refuse)
            return agree(node.components[:1])
        result = agree(node.components)
        if node.combinator in (Combinator.INTERPOLATE, Combinator.INTERP):
            refuse("Interpolate", result[0])
        return result

    if isinstance(node, LimitedHold):
        return agree([node.inner])
    if isinstance(node, ResponseCostWrapped):
        return agree([node.inner])
    if isinstance(node, TimeoutWrapped):
        result = agree([node.inner])
        refuse("a timeout", result[0])
        return result
    if isinstance(node, SecondOrder):
        return agree([node.overall, node.unit])

    if isinstance(node, Modifier) and node.modifier == "Repeat" and node.inner is not None:
        return agree([node.inner])
    said = _said(path)
    if isinstance(node, Modifier) and node.modifier in ("PR", "Lag"):
        return said, False
    if isinstance(node, AdjustingSchedule) and node.adj_target == "ratio":
        return said, False
    name = {
        Modifier: getattr(node, "modifier", ""),
        AdjustingSchedule: "Adj",
        InterlockingSchedule: "Interlock",
        AversiveSchedule: getattr(node, "kind", ""),
        TrialBased: getattr(node, "trial_type", ""),
    }.get(type(node), type(node).__name__)
    refuse(str(name), said)
    return said, True


def _schedules_in(value: Any) -> list[Any]:
    """The outermost schedules of a ``PUNISH`` value."""
    from contingency_dsl.ast import PunishParam

    payload = dict(value.payload) if isinstance(value, PunishParam) else dict(value)
    found = [payload["changeover"]] if "changeover" in payload else []
    for key in ("directional", "component"):
        found += [entry["schedule"] for entry in payload.get(key) or ()]
    return found


def _check_punishers(punishers: Sequence[Any], path: Any, refuse: Any) -> None:
    """The clock of a punisher runs on during a reinforcer."""
    for punisher in punishers:
        said, timed = _check(punisher, path)
        if timed:
            refuse("a baseline whose punisher keeps time", said)
