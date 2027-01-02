"""Mixed compound schedule (``MIX``).

A mixed schedule (Ferster & Skinner, 1957, pp. 623-626) alternates
between two or more component schedules on each reinforcement,
exactly like :class:`~contingency.schedules.Multiple` — but **without
distinctive stimuli**. The subject receives no external cue indicating
which component is currently in effect; only the experimenter's
record (the integer ``current_component`` index in ``meta``) tracks
the active component.

Relation to :class:`Multiple` and :class:`Tandem`
-------------------------------------------------
* :class:`~contingency.schedules.Multiple` alternates components with
  distinctive S^Ds and reports ``current_component`` as the string
  stimulus name.
* :class:`~contingency.schedules.Tandem` is the chained (sequential)
  counterpart of :class:`~contingency.schedules.Chained` without
  S^Ds — primary reinforcement only on the terminal link.
* :class:`Mixed` is the alternating (multiple) counterpart of
  :class:`~contingency.schedules.Multiple` without S^Ds — every
  component's reinforcement is a primary reinforcer.

The runtime logic is identical to :class:`Multiple` with
``stimuli=None``; only the ``meta`` payload differs. :class:`Mixed`
reports the active index as an ``int`` (matching :class:`Tandem`'s
convention) rather than a ``str``, so a downstream consumer can
distinguish "discriminated alternation" from "undiscriminated
alternation" purely from the ``meta`` type.

References
----------
Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*
(pp. 623-626). Appleton-Century-Crofts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.interfaces import Schedule
from contingency.schedules._alternation import Alternating, AlternationSettings
from contingency.schedules._rust import component_specs, compound_schedule

__all__ = ["Mixed"]

def _validate_components(components: Sequence[Schedule]) -> list[Schedule]:
    if not isinstance(components, Sequence) or isinstance(components, (str, bytes)):
        raise ScheduleConfigError(
            f"components must be a sequence of schedules, got {type(components).__name__}"
        )
    comp_list = list(components)
    if len(comp_list) < 2:
        raise ScheduleConfigError(
            f"Mixed requires >= 2 components, got {len(comp_list)}"
        )
    for i, c in enumerate(comp_list):
        if not isinstance(c, Schedule):
            raise ScheduleConfigError(
                f"component {i} does not satisfy the Schedule protocol: "
                f"{type(c).__name__}"
            )
    return comp_list


class Mixed(Alternating):
    """Mixed (``mix``) compound schedule.

    Decided in Rust (Mixed): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1186

    Two or more independent component schedules alternate on
    reinforcement, with no distinctive stimuli exposed to the subject.
    Exactly one component is active at a time; responses route only
    to that component. By default, when the active component produces a
    reinforcer, the primary reinforcer is delivered and the active
    index advances (wrapping to 0 after the last component).

    Parameters
    ----------
    components:
        Two or more schedules, each satisfying the
        :class:`~contingency.interfaces.Schedule` protocol.
    component_duration, order, seed, reinforcer_duration, max_in_a_row, \
per_session, at_end, unobtained, blackout:
        When the components change and in what order, how long the clocks
        stop after a reinforcer, how often a component is presented, what
        happens at its end, and how long the blackout after it lasts, as in
        :class:`~contingency.schedules.Multiple`.

    Notes
    -----
    Inactive components are **not** stepped, and each component runs on
    its own clock that stops while it is inactive (matching
    :class:`~contingency.schedules.Multiple`). The entered component's
    clock resumes at the reinforcer that switched to it, so an FI
    component is timed from the preceding reinforcement, including one
    the other component produced (Ferster & Skinner, 1957, ch. 2, defs. C
    and L): in ``mix FR 3 FI 4`` with one response per second the
    reinforcers come at 3, 7, 10 and 14 s. The integer active
    index is reported in ``Outcome.meta["current_component"]`` on
    every step; this is the key difference from :class:`Multiple`,
    which reports a string stimulus name.

    The compound runs on the Rust engine. Its components must be
    schedules of this package that run there, not yet stepped, and
    distinct objects; otherwise the constructor raises
    :class:`ScheduleConfigError`.

    References
    ----------
    Ferster, C. B., & Skinner, B. F. (1957). *Schedules of
    reinforcement* (pp. 623-626). Appleton-Century-Crofts.
    """

    __slots__ = (
        "_components",
        "_settings",
        "_rust",
    )

    def __init__(
        self,
        components: Sequence[Schedule],
        *,
        component_duration: float | None = None,
        order: Literal["cyclic", "random"] = "cyclic",
        seed: int | None = None,
        reinforcer_duration: float | Sequence[float] | None = None,
        max_in_a_row: int | None = None,
        per_session: int | None = None,
        at_end: Literal["cut", "finish"] = "cut",
        unobtained: Literal["keep", "cancel"] = "keep",
        blackout: float | None = None,
    ) -> None:
        self._components: list[Schedule] = _validate_components(components)
        self._settings = AlternationSettings.checked(
            len(self._components),
            component_duration=component_duration,
            order=order,
            seed=seed,
            reinforcer_duration=reinforcer_duration,
            max_in_a_row=max_in_a_row,
            per_session=per_session,
            at_end=at_end,
            unobtained=unobtained,
            blackout=blackout,
        )
        self._rust: Any = self._build_rust()

    def _build_rust(self) -> Any:
        rust = compound_schedule(self._rust_spec(), needs_state=True)
        self._settings.check_core("Mixed", rust.state())
        return rust

    @property
    def n_components(self) -> int:
        """Number of component schedules."""
        return len(self._components)

    @property
    def active_index(self) -> int:
        """Index of the currently active component."""
        return int(self._rust.state()["active_index"])

    def _rust_spec(self) -> dict[str, Any]:
        specs = component_specs("Mixed", self._components)
        params: dict[str, Any] = {"components": specs}
        return {"type": "Mixed", "params": {**params, **self._settings.params()}}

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
