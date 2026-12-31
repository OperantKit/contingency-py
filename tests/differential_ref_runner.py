"""Run specs on the Python implementation and print every step, one JSON line per case.

The differential test compares the Rust engine with the Python
implementation of an earlier commit of this package, which lives in a
virtual environment of its own. This file is run by the interpreter of that
environment, so it imports nothing but the standard library,
``contingency.conformance.spec``, ``contingency.entities`` and
``contingency.schedules._rust``. That environment does not need
``contingency_core``.

Each line on stdin is ``{"spec": <spec>, "steps": [[now, operandum, reset],
...]}``; each line on stdout is the list of observations of that case (see
:func:`run_side`). The first line on stdout, before any input is read, says
where the package was imported from.

``tests/test_differential_rs.py`` imports :func:`run_side` as well, so both
sides are observed by the same code.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Iterable
from functools import partial
from typing import Any

from contingency.entities import ResponseEvent

Observation = tuple[Any, ...]


def norm(value: Any) -> Any:
    """JSON-safe form that keeps bool, int and float apart and floats bit-exact."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return ["NaN", math.copysign(1.0, value) < 0]
        return ["float", value.hex()]
    if isinstance(value, int):
        return ["int", value]
    if isinstance(value, dict):
        return [
            "dict",
            [[norm(k), norm(v)] for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))],
        ]
    if isinstance(value, list | tuple):
        return [norm(v) for v in value]
    return ["repr", type(value).__name__, repr(value)]


def observe(outcome: Any) -> Observation:
    """One step's output in a form that compares bit-for-bit."""
    r = outcome.reinforcer
    reinforcer = None if r is None else [norm(r.time), norm(r.magnitude), r.label]
    meta = {k: norm(v) for k, v in dict(outcome.meta).items() if v is not None}
    return ("ok", bool(outcome.reinforced), reinforcer, json.dumps(meta, sort_keys=True))


def run_side(make: Callable[[], Any], steps: Iterable[Any]) -> list[Observation]:
    """Build with ``make`` and step through ``steps``; stop at the first exception."""
    try:
        schedule = make()
    except Exception as exc:  # noqa: BLE001 - the class name is the observation
        return [("build_error", type(exc).__name__)]
    out: list[Observation] = []
    for now, operandum, reset in steps:
        try:
            if reset:
                schedule.reset()
            event = None if operandum is None else ResponseEvent(now, operandum)
            out.append(observe(schedule.step(now, event)))
        except Exception as exc:  # noqa: BLE001
            out.append(("step_error", type(exc).__name__))
            break
    return out


def main() -> int:
    import contingency
    from contingency.conformance.spec import build_schedule_from_spec
    from contingency.schedules import _rust

    _rust._FORCE_PYTHON = True
    print(json.dumps({"package": contingency.__file__}), flush=True)
    for line in sys.stdin:
        case = json.loads(line)
        observations = run_side(partial(build_schedule_from_spec, case["spec"]), case["steps"])
        print(json.dumps(observations), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
