"""Sequence-family compound schedules: Multiple, Chained, and Tandem.

All three schedules compose a list of component schedules and expose the
same :class:`~contingency.interfaces.Schedule` protocol as their primitive
constituents. They differ in *what happens when the active component
reinforces*:

* :class:`Multiple` — components alternate. Each carries its own
  discriminative stimulus (S^D). By default, when the active component
  produces a reinforcer, the primary reinforcer is delivered and the
  next component in cyclic order becomes active; components can instead
  change every fixed time and follow each other at random.
* :class:`Chained` — components form a chain with distinct S^Ds. Only the
  terminal component produces primary reinforcement. Completing a
  non-terminal component is a *conditioned* reinforcement event: the S^D
  changes but no :class:`~contingency.entities.Reinforcer` is delivered.
* :class:`Tandem` — the chained topology but **without** distinctive
  stimuli. The subject receives no external cue that a link has
  advanced; only the experimenter's record (the ``current_component``
  index in ``meta``) tracks link transitions.

Time-stepping inactive components
---------------------------------
Inactive components are *not* stepped. Only the active component receives
:meth:`Schedule.step` calls. This matches the operant-chamber convention
that inactive components are "off": their clocks do not advance while
another S^D is in effect.

Each component therefore runs on its own clock, which advances only
while that component is active. The compound translates ``now`` into
the component's clock before stepping it and translates the reinforcer
time back. A newly-activated component's clock resumes at the
transition (the time of the step on which the preceding component
completed or reinforced), at the time it had accumulated while active
(0 on its first activation). Interval schedules (FI, VI, RI) therefore
count from the transition, not from the next step after it, whether or
not the caller steps in between: "In tand FR 300 FI 5 a response is
reinforced after the lapse of 5 seconds, timed from the completion of
300 responses" (Ferster & Skinner, 1957, ch. 2, def. H). Schedules that
start their own clock (FT, VT, RT, DRO) count from the transition as
well, on their first activation as on later ones. The first component
runs as a standalone schedule does: from time 0, or from its first step
for FT, VT, RT and DRO.

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts.

Kelleher, R. T., & Gollub, L. R. (1962). A review of positive
conditioned reinforcement. *Journal of the Experimental Analysis of
Behavior*, 5(4 Suppl), 543-597.
https://doi.org/10.1901/jeab.1962.5-s543

Reynolds, G. S. (1961). Behavioral contrast. *Journal of the
Experimental Analysis of Behavior*, 4(1), 57-71.
https://doi.org/10.1901/jeab.1961.4-57
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.interfaces import Schedule
from contingency.schedules._rust import (
    component_specs,
    compound_schedule,
    core_too_old,
)

__all__ = ["Multiple", "Chained", "Tandem"]

def _validate_components(components: Sequence[Schedule]) -> list[Schedule]:
    if not isinstance(components, Sequence) or isinstance(components, (str, bytes)):
        raise ScheduleConfigError(
            f"components must be a sequence of schedules, got {type(components).__name__}"
        )
    comp_list = list(components)
    if len(comp_list) < 2:
        raise ScheduleConfigError(
            f"compound schedule requires >= 2 components, got {len(comp_list)}"
        )
    for i, c in enumerate(comp_list):
        if not isinstance(c, Schedule):
            raise ScheduleConfigError(
                f"component {i} does not satisfy the Schedule protocol: {type(c).__name__}"
            )
    return comp_list


def _validate_component_duration(duration: float | None) -> float | None:
    if duration is None:
        return None
    if isinstance(duration, bool) or not isinstance(duration, (int, float)):
        raise ScheduleConfigError(
            f"component_duration must be a number, got {type(duration).__name__}"
        )
    if not (math.isfinite(duration) and duration > 0):
        raise ScheduleConfigError(
            f"component_duration must be finite and > 0, got {duration!r}"
        )
    return float(duration)


def _validate_reinforcer_duration(
    duration: float | Sequence[float] | None, n_components: int
) -> tuple[float, ...] | None:
    """One duration per component, or ``None``."""
    if duration is None:
        return None
    if isinstance(duration, Sequence) and not isinstance(duration, (str, bytes)):
        values = list(duration)
        if len(values) != n_components:
            raise ScheduleConfigError(
                f"reinforcer_duration has {len(values)} values for {n_components} components"
            )
    else:
        values = [duration] * n_components  # type: ignore[list-item]
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ScheduleConfigError(
                "reinforcer_duration must be a number or one number per component, "
                f"got {type(value).__name__}"
            )
        if not (math.isfinite(value) and value >= 0):
            raise ScheduleConfigError(
                f"reinforcer_duration must be finite and >= 0, got {value!r}"
            )
    return tuple(float(value) for value in values)


def _validate_order(order: str, seed: int | None) -> str:
    if order not in ("cyclic", "random"):
        raise ScheduleConfigError(
            f'order must be "cyclic" or "random", got {order!r}'
        )
    if seed is not None:
        if order != "random":
            raise ScheduleConfigError('seed needs order="random"')
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ScheduleConfigError(
                f"seed must be a non-negative integer, got {seed!r}"
            )
    return order


def _validate_stimuli(
    stimuli: Sequence[str] | None, n_components: int
) -> list[str]:
    if stimuli is None:
        return [f"comp_{i}" for i in range(n_components)]
    if isinstance(stimuli, (str, bytes)) or not isinstance(stimuli, Sequence):
        raise ScheduleConfigError(
            f"stimuli must be a sequence of strings, got {type(stimuli).__name__}"
        )
    names = list(stimuli)
    if len(names) != n_components:
        raise ScheduleConfigError(
            f"stimuli length ({len(names)}) must equal components length ({n_components})"
        )
    for i, s in enumerate(names):
        if not isinstance(s, str):
            raise ScheduleConfigError(
                f"stimulus {i} must be a string, got {type(s).__name__}"
            )
    if len(set(names)) != len(names):
        raise ScheduleConfigError(
            f"stimulus names must be unique, got {names!r}"
        )
    return names


class Multiple:
    """Multiple (``mult``) compound schedule.

    Two or more independent component schedules alternate in the presence
    of distinctive discriminative stimuli (S^D). Exactly one component is
    active at a time; responses are routed only to that component. By
    default, when the active component produces a reinforcer, the
    primary reinforcer is delivered and the active index advances
    (wrapping to 0 after the last component).

    Parameters
    ----------
    components:
        Two or more schedules, each satisfying the
        :class:`~contingency.interfaces.Schedule` protocol.
    stimuli:
        Optional sequence of unique string labels naming the S^D that
        accompanies each component. Defaults to ``["comp_0", "comp_1", ...]``.
    component_duration:
        If given (finite, > 0), components change every that many time
        units instead of after each reinforcement: each component stays
        in force for ``component_duration`` from the time it was entered,
        whatever reinforcers it delivers, and the change takes effect at
        the end of the period even when no step falls on it. A step
        exactly at the end belongs to the next component. Reynolds
        (1961, p. 58) alternated 3 min of each component.
    order:
        ``"cyclic"`` (default): the components follow in the order given.
        ``"random"``: each next component is drawn with equal
        probability from all components, the one just left included, so
        a component can follow itself (Ferster & Skinner, 1957: the
        components alternate "usually at random"). The first component
        is always the first one given.
    seed:
        Seed of the random order (only with ``order="random"``);
        :meth:`reset` replays the same order.
    reinforcer_duration:
        If given (finite, >= 0; one number, or one per component), the
        clocks of the schedule stop for that long after each reinforcer
        it delivers: the periods of ``component_duration`` and the clocks
        of the components. A component then lasts its duration without
        the time of its reinforcers, and the next interval of a component
        starts when the reinforcer is over (Harper & McLean, 1992:
        "Component and VI timing was suspended during reinforcement"). The
        components need no setting of their own. A response during the
        reinforcer is not passed on to the component. Do not use it when
        the times passed to :meth:`step` already leave the reinforcers
        out, or on a schedule whose completion delivers no reinforcer (a
        link of a chain that is not the last, the unit of a second-order
        schedule); in nested multiple schedules, set it on one of them
        only.

    Notes
    -----
    Inactive components are not stepped; see the module docstring.

    The compound runs on the Rust engine. Its components must be
    schedules of this package that run there, not yet stepped, and
    distinct objects; otherwise the constructor raises
    :class:`ScheduleConfigError`.

    References
    ----------
    Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
    Appleton-Century-Crofts.

    Harper, D. N., & McLean, A. P. (1992). Resistance to change and the
    law of effect. *Journal of the Experimental Analysis of Behavior*,
    57(3), 317-337. https://doi.org/10.1901/jeab.1992.57-317

    Reynolds, G. S. (1961). Behavioral contrast. *Journal of the
    Experimental Analysis of Behavior*, 4(1), 57-71.
    https://doi.org/10.1901/jeab.1961.4-57
    """

    __slots__ = (
        "_components",
        "_stimuli",
        "_component_duration",
        "_order",
        "_seed",
        "_reinforcer_duration",
        "_rust",
    )

    def __init__(
        self,
        components: Sequence[Schedule],
        stimuli: Sequence[str] | None = None,
        *,
        component_duration: float | None = None,
        order: Literal["cyclic", "random"] = "cyclic",
        seed: int | None = None,
        reinforcer_duration: float | Sequence[float] | None = None,
    ) -> None:
        self._components: list[Schedule] = _validate_components(components)
        self._stimuli: list[str] = _validate_stimuli(
            stimuli, len(self._components)
        )
        self._component_duration = _validate_component_duration(component_duration)
        self._order = _validate_order(order, seed)
        self._seed = seed
        self._reinforcer_duration = _validate_reinforcer_duration(
            reinforcer_duration, len(self._components)
        )
        self._rust: Any = self._build_rust()

    def _build_rust(self) -> Any:
        rust = compound_schedule(self._rust_spec(), needs_state=True)
        if (
            self._component_duration is not None or self._order != "cyclic"
        ) and "random_order" not in rust.state():
            raise core_too_old("Multiple ignores component_duration and order")
        if self._reinforcer_duration is not None and "reinforcer_duration" not in rust.state():
            raise core_too_old("Multiple ignores reinforcer_duration")
        return rust

    @property
    def n_components(self) -> int:
        return len(self._components)

    @property
    def component_duration(self) -> float | None:
        """Time each component stays in force, or ``None`` (the component
        changes after each reinforcement)."""
        return self._component_duration

    @property
    def order(self) -> str:
        """``"cyclic"`` or ``"random"``."""
        return self._order

    @property
    def reinforcer_duration(self) -> tuple[float, ...] | None:
        """How long the clocks stop after a reinforcer of each component,
        or ``None`` (they do not stop)."""
        return self._reinforcer_duration

    @property
    def active_index(self) -> int:
        return int(self._rust.state()["active_index"])

    @property
    def current_stimulus(self) -> str:
        return self._stimuli[self.active_index]

    def _rust_spec(self) -> dict[str, Any]:
        specs = component_specs("Multiple", self._components)
        params: dict[str, Any] = {"components": specs, "stimuli": list(self._stimuli)}
        if self._component_duration is not None:
            params["component_duration"] = self._component_duration
        if self._order != "cyclic":
            params["order"] = self._order
        if self._seed is not None:
            params["seed"] = self._seed
        if self._reinforcer_duration is not None:
            params["reinforcer_duration"] = list(self._reinforcer_duration)
        return {"type": "Multiple", "params": params}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        for component in self._components:
            component.reset()
        self._rust = self._build_rust()


class Chained:
    """Chained (``chain``) compound schedule.

    A sequence of N components (links). Each non-terminal link carries a
    distinctive S^D; completing a non-terminal link produces a *conditioned*
    reinforcement event (the S^D changes, signalling access to the next
    link) but delivers no primary :class:`~contingency.entities.Reinforcer`.
    Only the terminal (last) link produces primary reinforcement. After
    primary reinforcement the active link resets to 0.

    Parameters
    ----------
    components:
        Two or more schedules.
    stimuli:
        Optional sequence of unique string labels. Defaults to
        ``["comp_0", "comp_1", ...]``.

    Notes
    -----
    Inactive components are not stepped; see the module docstring.

    The compound runs on the Rust engine. Its components must be
    schedules of this package that run there, not yet stepped, and
    distinct objects; otherwise the constructor raises
    :class:`ScheduleConfigError`.

    References
    ----------
    Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
    Appleton-Century-Crofts.

    Kelleher, R. T., & Gollub, L. R. (1962). A review of positive
    conditioned reinforcement. *Journal of the Experimental Analysis of
    Behavior*, 5(4 Suppl), 543-597.
    https://doi.org/10.1901/jeab.1962.5-s543
    """

    __slots__ = ("_components", "_stimuli", "_rust")

    def __init__(
        self,
        components: Sequence[Schedule],
        stimuli: Sequence[str] | None = None,
    ) -> None:
        self._components: list[Schedule] = _validate_components(components)
        self._stimuli: list[str] = _validate_stimuli(
            stimuli, len(self._components)
        )
        self._rust: Any = compound_schedule(self._rust_spec(), needs_state=True)

    @property
    def n_components(self) -> int:
        return len(self._components)

    @property
    def active_index(self) -> int:
        return int(self._rust.state()["active_index"])

    @property
    def current_stimulus(self) -> str:
        return self._stimuli[self.active_index]

    @property
    def is_terminal(self) -> bool:
        return self.active_index == len(self._components) - 1

    def _rust_spec(self) -> dict[str, Any]:
        specs = component_specs("Chained", self._components)
        return {"type": "Chained", "params": {"components": specs, "stimuli": list(self._stimuli)}}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        for component in self._components:
            component.reset()
        self._rust = compound_schedule(self._rust_spec(), needs_state=True)


class Tandem:
    """Tandem (``tand``) compound schedule.

    Structurally identical to :class:`Chained`, but without distinctive
    stimuli. Link transitions are invisible to the subject — only the
    experimenter's record (the integer ``current_component`` index in
    ``meta``) tracks the active link. Primary reinforcement occurs only
    on the terminal link.

    Parameters
    ----------
    components:
        Two or more schedules.

    Notes
    -----
    Inactive components are not stepped; see the module docstring.

    The compound runs on the Rust engine. Its components must be
    schedules of this package that run there, not yet stepped, and
    distinct objects; otherwise the constructor raises
    :class:`ScheduleConfigError`.

    References
    ----------
    Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
    Appleton-Century-Crofts.

    Kelleher, R. T., & Gollub, L. R. (1962). A review of positive
    conditioned reinforcement. *Journal of the Experimental Analysis of
    Behavior*, 5(4 Suppl), 543-597.
    https://doi.org/10.1901/jeab.1962.5-s543
    """

    __slots__ = ("_components", "_rust")

    def __init__(self, components: Sequence[Schedule]) -> None:
        self._components: list[Schedule] = _validate_components(components)
        self._rust: Any = compound_schedule(self._rust_spec(), needs_state=True)

    @property
    def n_components(self) -> int:
        return len(self._components)

    @property
    def active_index(self) -> int:
        return int(self._rust.state()["active_index"])

    @property
    def is_terminal(self) -> bool:
        return self.active_index == len(self._components) - 1

    def _rust_spec(self) -> dict[str, Any]:
        specs = component_specs("Tandem", self._components)
        return {"type": "Tandem", "params": {"components": specs}}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        for component in self._components:
            component.reset()
        self._rust = compound_schedule(self._rust_spec(), needs_state=True)
