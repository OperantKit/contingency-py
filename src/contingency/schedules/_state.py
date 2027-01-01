"""Save and restore a schedule as its spec and the steps it has taken.

The counters, sequences and RNG of a schedule live in the Rust engine,
which does not give them out. A schedule is instead rebuilt from its
spec (with the seed it runs on) and stepped again through the steps
since its last ``reset``: the engine is deterministic, so the rebuilt
schedule continues as the saved one would.
"""

from __future__ import annotations

import copy
from typing import Any

from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.schedules._rust import rust_schedule

__all__ = ["check_keys", "check_seed", "replay", "saved_state", "same_params"]


def saved_state(rust: Any) -> dict[str, Any]:
    """The spec of ``rust`` and its steps since the last reset, as JSON values.

    Raises
    ------
    ScheduleStateError
        When ``rust`` has started a new session since the last reset: the
        saved form has no place for a session boundary.
    """
    if any(entry is None for entry in rust._history):
        raise ScheduleStateError(
            "cannot save the state of a schedule after new_session(); reset it first"
        )
    return {
        "spec": copy.deepcopy(rust._spec),
        "steps": [
            [float(now), None if event is None else [float(event.time), str(event.operandum)]]
            for now, event in rust._history
        ],
    }


def check_keys(kind: str, state: Any, keys: set[str]) -> None:
    """Raise unless ``state`` is a dict with exactly ``keys`` and a ``kind`` spec."""
    if not isinstance(state, dict) or set(state) != keys:
        got = list(state) if isinstance(state, dict) else type(state).__name__
        raise ScheduleConfigError(
            f"{kind}.restore requires a dict with the keys {sorted(keys)}, got {got}"
        )
    spec = state["spec"]
    if (
        not isinstance(spec, dict)
        or set(spec) != {"type", "params"}
        or not isinstance(spec["params"], dict)
    ):
        raise ScheduleConfigError(f"{kind}.restore got a malformed spec: {spec!r}")
    if spec["type"] != kind:
        raise ScheduleConfigError(f"{kind}.restore got the state of a {spec['type']!r} schedule")


def same_params(kind: str, own: dict[str, Any], saved: dict[str, Any]) -> None:
    """Raise unless the saved parameters are those of the schedule."""
    if own != saved:
        raise ScheduleConfigError(
            f"{kind}.restore got the state of a schedule with other parameters: "
            f"{saved!r}, not {own!r}"
        )


def check_seed(kind: str, seed: Any) -> None:
    """Raise unless ``seed`` is an int the Rust engine takes."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ScheduleConfigError(
            f"{kind}.restore requires an int seed in [0, 2**64) in the spec, got {seed!r}"
        )


def _number(kind: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScheduleConfigError(f"{kind}.restore requires numeric times, got {value!r}")
    try:
        return float(value)
    except OverflowError as exc:
        raise ScheduleConfigError(f"{kind}.restore got a time beyond float: {exc}") from exc


def _event(kind: str, value: Any) -> ResponseEvent | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not isinstance(value[1], str):
        raise ScheduleConfigError(
            f"{kind}.restore requires a response to be [time, operandum], got {value!r}"
        )
    return ResponseEvent(_number(kind, value[0]), value[1])


def replay(kind: str, spec: dict[str, Any], steps: Any) -> Any:
    """Build ``spec`` anew and step it through ``steps``; return the Rust schedule."""
    if not isinstance(steps, (list, tuple)):
        raise ScheduleConfigError(
            f"{kind}.restore requires a list of steps, got {type(steps).__name__}"
        )
    rust = rust_schedule(spec)
    for step in steps:
        if not isinstance(step, (list, tuple)) or len(step) != 2:
            raise ScheduleConfigError(
                f"{kind}.restore requires a step to be [now, response], got {step!r}"
            )
        try:
            rust.step(_number(kind, step[0]), _event(kind, step[1]))
        except ScheduleStateError as exc:
            raise ScheduleConfigError(
                f"{kind}.restore got a step the schedule does not take, {step!r}: {exc}"
            ) from exc
    return rust
