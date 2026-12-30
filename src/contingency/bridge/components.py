"""``@components``: how ``Mult`` or ``Mix`` presents its components.

The expression says which schedules alternate and leaves open when they
change. The annotation says that, and its parameters go to
:class:`~contingency.schedules.Multiple` and
:class:`~contingency.schedules.Mixed`.

With ``@components``, ``@reinforcer(duration=,
clock_resume="post_consumption")`` becomes ``reinforcer_duration``: the
time of the reinforcers is not part of the duration of a component or of
its intervals.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from contingency.errors import ScheduleConfigError, SpecUnrepresentableError

__all__ = ["Presentation", "annotate", "components_of", "in_program", "take"]

#: A time as written: the value and its unit.
Time = tuple[float, "str | None"]

_ALTERNATING = ("Mult", "Mix")


@dataclasses.dataclass(frozen=True)
class Presentation:
    """What the annotation asks of one ``Mult`` or ``Mix``."""

    duration: Time | None
    random: bool
    max_in_a_row: int | None = None
    per_session: int | None = None
    #: ``at_end="finish"``.
    finish: bool = False
    #: ``unobtained="cancel"``.
    cancel: bool = False
    #: Time left out after a reinforcer of each component.
    reinforcers: tuple[Time, ...] | None = None


@dataclasses.dataclass
class _Components:
    """The ``@components`` of a program on its way to its ``Mult`` or ``Mix``."""

    program: Sequence[Any]
    root: Any
    #: No ``@components`` read yet.
    first: bool = True
    #: Read, and not yet taken by its ``Mult`` or ``Mix``.
    pending: Presentation | None = None


_COMPONENTS: ContextVar[_Components | None] = ContextVar("_COMPONENTS", default=None)


def in_program() -> bool:
    """Whether a program is being translated."""
    return _COMPONENTS.get() is not None


@contextmanager
def components_of(program_annotations: Sequence[Any], root: Any) -> Iterator[None]:
    """Translate ``root``, the whole schedule of a program."""
    token = _COMPONENTS.set(_Components(program_annotations, root))
    try:
        yield
    finally:
        _COMPONENTS.reset(token)


def take() -> Presentation | None:
    """The settings for the ``Mult`` or ``Mix`` being translated."""
    state = _COMPONENTS.get()
    if state is None:
        return None
    presentation, state.pending = state.pending, None
    return presentation


def annotate(annotations: Sequence[Any], expr: Any) -> None:
    """Read the ``@components`` among the ``annotations`` of ``expr``.

    It applies to ``expr`` when that is a ``Mult`` or ``Mix``, and otherwise
    to the only one inside it.
    """
    found = [a for a in annotations if a.keyword == "components"]
    if not found:
        return
    state = _COMPONENTS.get()
    assert state is not None  # set by from_dsl / to_spec
    if len(found) > 1 or state.pending is not None:
        raise ScheduleConfigError("@components: more than one for the same Mult or Mix")
    presentation = _read(found[0], state.program)
    target = _bare(expr)
    if not _alternates(target):
        n = sum(1 for node in _nodes(target) if _alternates(node))
        if n == 0:
            raise ScheduleConfigError("@components applies to Mult and Mix")
        if n > 1:
            raise SpecUnrepresentableError(
                f"@components: there are {n} Mult or Mix here; write it on the one it is for"
            )
    # The presentations of a session are counted once, so nothing may restart
    # or leave the schedule that counts them.
    if presentation.per_session is not None and target is not _bare(state.root):
        raise SpecUnrepresentableError(
            "@components per_session on a Mult or Mix that is not the whole schedule"
        )
    if presentation.finish:
        _check_finish(state)
    if state.first:
        state.first = False
        presentation = dataclasses.replace(
            presentation, reinforcers=_reinforcers(state, target)
        )
    state.pending = presentation


# --- The schedule tree -----------------------------------------------------


def _nodes(node: Any) -> Iterator[Any]:
    """``node`` and every AST node inside it."""
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _nodes(item)
    elif isinstance(node, dict):
        yield from _nodes(tuple(node.values()))
    elif dataclasses.is_dataclass(node) and not isinstance(node, type):
        yield node
        for field in dataclasses.fields(node):
            yield from _nodes(getattr(node, field.name))


def _alternates(node: Any) -> bool:
    from contingency_dsl.ast import Compound

    return isinstance(node, Compound) and node.combinator.value in _ALTERNATING


def _levels(expr: Any) -> tuple[list[Sequence[Any]], Any]:
    """The annotations around ``expr`` (the outermost first), and what they
    are around."""
    from contingency_dsl.ast import AnnotatedSchedule

    levels: list[Sequence[Any]] = []
    while isinstance(expr, AnnotatedSchedule):
        levels.append(expr.annotations)
        expr = expr.expr
    return levels, expr


def _bare(expr: Any) -> Any:
    return _levels(expr)[1]


# --- The time of the reinforcers -------------------------------------------


def _is_reinforcer(node: Any) -> bool:
    # ``@punisher`` is an alias of ``@reinforcer`` that keeps its name in
    # ``label``.
    return (
        getattr(node, "keyword", None) == "reinforcer"
        and getattr(node, "label", None) != "punisher"
    )


def _param(annotation: Any, key: str) -> Any:
    return (annotation.params or {}).get(key)


def _stops_clock(node: Any) -> bool:
    return _is_reinforcer(node) and _param(node, "clock_resume") == "post_consumption"


def _reinforcers(state: _Components, target: Any) -> tuple[Time, ...] | None:
    """How long the clocks stop after a reinforcer of each component of
    ``target``: the duration of its ``@reinforcer`` with
    ``clock_resume="post_consumption"``.

    The clocks stop at the reinforcers that the ``Mult`` or ``Mix``
    delivers, so it must be the whole schedule: inside another one, a
    completion may deliver nothing (a link of a chain), or a reinforcer may
    come from elsewhere (``Conc``).
    """
    if not any(_stops_clock(node) for node in _nodes((tuple(state.program), state.root))):
        return None
    levels, whole = _levels(state.root)
    if target is not whole or not _alternates(target):
        raise SpecUnrepresentableError(
            '@reinforcer(clock_resume="post_consumption") with @components on a Mult or Mix '
            "that is not the whole schedule"
        )
    durations: list[Time] = []
    for component in target.components:
        own, bare = _levels(component)
        if any(
            _is_reinforcer(node)
            and (_param(node, "clock_resume") is not None or _param(node, "duration") is not None)
            for node in _nodes(bare)
        ):
            raise SpecUnrepresentableError(
                "@reinforcer with a duration or clock_resume inside a component of a Mult or Mix "
                "with @components: write it on the component"
            )
        extinction = getattr(bare, "kind", None) == "EXT"
        durations.append(_left_out([state.program, *levels, *own], extinction))
    return tuple(durations) if any(value for value, _ in durations) else None


def _check_finish(state: _Components) -> None:
    """``at_end="finish"`` keeps a component until its reinforcer is over. The
    schedules know how long that is only when it stops their clocks."""
    if any(
        _is_reinforcer(node) and _param(node, "duration") is not None and not _stops_clock(node)
        for node in _nodes((tuple(state.program), state.root))
    ):
        raise SpecUnrepresentableError(
            '@components at_end="finish" with a @reinforcer(duration=) that does not stop the '
            'clock: write clock_resume="post_consumption"'
        )


def _left_out(path: Sequence[Sequence[Any]], extinction: bool) -> Time:
    """The time to leave out after a reinforcer, from the nearest
    ``@reinforcer`` of ``path`` (the outermost first)."""
    level = next(
        (found for around in reversed(path) if (found := [a for a in around if _is_reinforcer(a)])),
        [],
    )
    if len(level) > 1:
        raise SpecUnrepresentableError(
            'clock_resume="post_consumption" with more than one @reinforcer: which one a '
            "component delivers is not known"
        )
    resume = _param(level[0], "clock_resume") if level else None
    if resume is None:
        if extinction:  # it delivers nothing
            return 0.0, None
        raise ScheduleConfigError(
            'clock_resume="post_consumption" on the reinforcer of some components only: write '
            "clock_resume for each"
        )
    if resume in ("delivery", "availability"):
        return 0.0, None
    if resume != "post_consumption":
        raise ScheduleConfigError(
            '@reinforcer clock_resume must be "delivery", "availability" or '
            f'"post_consumption", got {resume!r}'
        )
    raw = _param(level[0], "duration")
    if raw is None:
        raise ScheduleConfigError(
            '@reinforcer(clock_resume="post_consumption") needs duration, the time to leave out'
        )
    time = _time(raw)
    if time is None or not time[0] >= 0:
        raise ScheduleConfigError(f"@reinforcer duration must be a time >= 0, got {raw!r}")
    # The duration of a reinforcer without a unit is in seconds.
    return time[0], time[1] or "s"


# --- The parameters --------------------------------------------------------


def _time(value: Any) -> Time | None:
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


_PARAMETERS = {"duration", "order", "max_in_a_row", "per_session", "at_end", "unobtained"}


def _read(annotation: Any, program: Sequence[Any]) -> Presentation:
    params = annotation.params or {}
    if not params:
        raise ScheduleConfigError("@components needs at least one parameter")
    refused = sorted(set(params) - _PARAMETERS)
    if refused:
        raise SpecUnrepresentableError(
            f"@components parameter(s) {refused!r}: the schedule has no such setting"
        )
    duration: Time | None = None
    if "duration" in params:
        duration = _time(params["duration"])
        if duration is None or not duration[0] > 0:
            raise ScheduleConfigError(
                f"@components duration must be a time > 0, got {params['duration']!r}"
            )
        if duration[1] is None:
            _check_clock(program)
    random = _is_second(params, "order", ("fixed", "random"))
    max_in_a_row = _count(params, "max_in_a_row")
    if max_in_a_row is not None and not random:
        raise ScheduleConfigError('@components max_in_a_row needs order="random"')
    return Presentation(
        duration=duration,
        random=random,
        max_in_a_row=max_in_a_row,
        per_session=_count(params, "per_session"),
        finish=_is_second(params, "at_end", ("cut", "finish")),
        cancel=_is_second(params, "unobtained", ("keep", "cancel")),
    )


def _is_second(params: Any, key: str, choices: tuple[str, str]) -> bool:
    """Whether ``key`` names the second of two ``choices``. The first is what
    the schedules do when it is left out."""
    value = params.get(key, choices[0])
    if value not in choices:
        raise ScheduleConfigError(
            f'@components {key} must be "{choices[1]}" or "{choices[0]}", got {value!r}'
        )
    return bool(value == choices[1])


def _count(params: Any, key: str) -> int | None:
    """An integer parameter of at least 1."""
    if key not in params:
        return None
    value = params[key]
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value < 2**32:
        raise ScheduleConfigError(f"@components {key} must be an integer >= 1, got {value!r}")
    return int(value)


def _check_clock(program: Sequence[Any]) -> None:
    """A duration without a unit is in the unit of ``@clock``, which the
    bridge does not apply to the schedules. In seconds the two agree."""
    if any(a.keyword == "clock" and _param(a, "unit") != "s" for a in program):
        raise SpecUnrepresentableError(
            "@components duration without a unit under a @clock that is not in seconds: write "
            "the unit"
        )
