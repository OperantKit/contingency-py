"""The settings that ``Multiple`` and ``Mixed`` share: when the components
change, in what order, and how often each of them is presented."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

from contingency.errors import ScheduleConfigError
from contingency.schedules._rust import core_too_old

__all__ = ["AlternationSettings", "Alternating"]


def _duration(name: str, value: Any, *, zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScheduleConfigError(f"{name} must be a number, got {type(value).__name__}")
    if not (math.isfinite(value) and (value >= 0 if zero else value > 0)):
        raise ScheduleConfigError(
            f"{name} must be finite and {'>=' if zero else '>'} 0, got {value!r}"
        )
    return float(value)


def _reinforcer_duration(value: Any, n_components: int) -> tuple[float, ...]:
    """One duration per component."""
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        values = list(value)
        if len(values) != n_components:
            raise ScheduleConfigError(
                f"reinforcer_duration has {len(values)} values for {n_components} components"
            )
    else:
        values = [value] * n_components
    return tuple(_duration("reinforcer_duration", v, zero=True) for v in values)


def _count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value < 2**32:
        raise ScheduleConfigError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


@dataclasses.dataclass(frozen=True)
class AlternationSettings:
    """The checked settings. ``None`` is what the schedule does by default."""

    component_duration: float | None
    order: str
    seed: int | None
    reinforcer_duration: tuple[float, ...] | None
    max_in_a_row: int | None
    per_session: int | None
    at_end: str
    unobtained: str
    blackout: float | None

    @classmethod
    def checked(
        cls,
        n_components: int,
        *,
        component_duration: float | None,
        order: str,
        seed: int | None,
        reinforcer_duration: float | Sequence[float] | None,
        max_in_a_row: int | None,
        per_session: int | None,
        at_end: str,
        unobtained: str,
        blackout: float | None,
    ) -> AlternationSettings:
        for name, value, choices in (
            ("order", order, ("cyclic", "random")),
            ("at_end", at_end, ("cut", "finish")),
            ("unobtained", unobtained, ("keep", "cancel")),
        ):
            if value not in choices:
                raise ScheduleConfigError(
                    f'{name} must be "{choices[0]}" or "{choices[1]}", got {value!r}'
                )
        if seed is not None:
            if order != "random":
                raise ScheduleConfigError('seed needs order="random"')
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ScheduleConfigError(f"seed must be a non-negative integer, got {seed!r}")
        if max_in_a_row is not None and order != "random":
            raise ScheduleConfigError('max_in_a_row needs order="random"')
        return cls(
            component_duration=None
            if component_duration is None
            else _duration("component_duration", component_duration, zero=False),
            order=order,
            seed=seed,
            reinforcer_duration=None
            if reinforcer_duration is None
            else _reinforcer_duration(reinforcer_duration, n_components),
            max_in_a_row=None if max_in_a_row is None else _count("max_in_a_row", max_in_a_row),
            per_session=None if per_session is None else _count("per_session", per_session),
            at_end=at_end,
            unobtained=unobtained,
            # 0 is the same as no blackout.
            blackout=(None if blackout is None else _duration("blackout", blackout, zero=True))
            or None,
        )

    def params(self) -> dict[str, Any]:
        """The settings as params of the schedule spec; defaults are left out."""
        params = {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(self)
            if getattr(self, field.name) not in (None, "cyclic", "cut", "keep")
        }
        if self.reinforcer_duration is not None:
            params["reinforcer_duration"] = list(self.reinforcer_duration)
        return params

    def check_core(self, name: str, state: dict[str, Any]) -> None:
        """Raise if the installed ``contingency_core`` ignores a setting,
        which the state of the schedule tells."""
        ignored = [
            key
            for key in self.params()
            if key != "seed"
            and ("random_order" if key in ("component_duration", "order") else key) not in state
        ]
        if ignored:
            raise core_too_old(f"{name} ignores {', '.join(ignored)}")


class Alternating:
    """What ``Multiple`` and ``Mixed`` tell about their settings."""

    __slots__ = ()

    _settings: AlternationSettings
    _rust: Any

    @property
    def component_duration(self) -> float | None:
        """Time each component stays in force, or ``None`` (the component
        changes after each reinforcement)."""
        return self._settings.component_duration

    @property
    def order(self) -> str:
        """``"cyclic"`` or ``"random"``."""
        return self._settings.order

    @property
    def reinforcer_duration(self) -> tuple[float, ...] | None:
        """How long the clocks stop after a reinforcer of each component,
        or ``None`` (they do not stop)."""
        return self._settings.reinforcer_duration

    @property
    def max_in_a_row(self) -> int | None:
        """How many times in a row a component can be presented, or
        ``None`` (no limit)."""
        return self._settings.max_in_a_row

    @property
    def per_session(self) -> int | None:
        """Presentations of each component, or ``None`` (no end)."""
        return self._settings.per_session

    @property
    def at_end(self) -> str:
        """``"cut"`` or ``"finish"``."""
        return self._settings.at_end

    @property
    def unobtained(self) -> str:
        """``"keep"`` or ``"cancel"``."""
        return self._settings.unobtained

    @property
    def blackout(self) -> float | None:
        """Time between two components, or ``None`` (no blackout)."""
        return self._settings.blackout

    @property
    def finished(self) -> bool:
        """Whether every component has been presented ``per_session`` times."""
        return bool(self._rust.state().get("finished", False))
