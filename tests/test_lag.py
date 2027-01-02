"""Lag schedule: the class (run on the Rust engine) and the DSL bridge.

A unit is ``length`` consecutive responses read as their operanda; units
do not overlap. At the end of a unit the schedule reinforces iff the unit
differs from each of the previous ``n`` units (fewer while fewer have
been emitted). Unreinforced units stay in the comparison list.
"""

from __future__ import annotations

from typing import Any

import pytest
from contingency_dsl import parse

from contingency import ResponseEvent
from contingency.bridge import from_dsl, to_spec
from contingency.engine import RustSchedule, from_spec, rust_engine_available
from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.schedules import (
    EXT,
    FR,
    FT,
    Alternative,
    Conjunctive,
    Lag,
    Multiple,
    SecondOrder,
    Timeout,
)

requires_rust = pytest.mark.skipif(
    not rust_engine_available(), reason="contingency_core is not installed"
)


def _run(schedule: Any, ops: list[str]) -> list[bool]:
    out = []
    for i, op in enumerate(ops):
        now = float(i + 1)
        out.append(schedule.step(now, ResponseEvent(now, op)).reinforced)
    return out


_CASES = [
    (1, 1, ["L", "R", "R", "L"], [True, True, False, True]),
    (2, 1, ["L", "L", "R", "L"], [True, False, True, False]),
    (
        2,
        2,
        ["L", "L", "L", "R", "L", "L", "R", "R", "L", "L"],
        [False, True, False, True, False, False, False, True, False, False],
    ),
    (0, 1, ["L", "L", "L"], [True, True, True]),
    (0, 2, ["L", "L", "L", "L"], [False, True, False, True]),
    (1, 1, ["main"] * 4, [True, False, False, False]),
]


@requires_rust
@pytest.mark.unit
@pytest.mark.parametrize(("n", "length", "ops", "expected"), _CASES)
def test_rust_engine(n: int, length: int, ops: list[str], expected: list[bool]) -> None:
    lag = Lag(n, length=length)
    assert lag.engine == "rust"
    assert _run(lag, ops) == expected
    assert _run(from_spec({"type": "Lag", "params": {"n": n, "length": length}}), ops) == expected


@requires_rust
@pytest.mark.unit
def test_reset_ticks_and_time() -> None:
    lag = Lag(1)
    assert not lag.step(0.5).reinforced
    assert lag.step(1.0, ResponseEvent(1.0, "L")).reinforced
    assert not lag.step(2.0, ResponseEvent(2.0, "L")).reinforced
    lag.reset()
    assert lag.step(0.1, ResponseEvent(0.1, "L")).reinforced
    with pytest.raises(ScheduleStateError):
        lag.step(0.05, ResponseEvent(0.05, "L"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("args", "kwargs"),
    [((-1,), {}), ((1.0,), {}), ((True,), {}), ((1,), {"length": 0}), ((1,), {"length": 2.0})],
)
def test_constructor_rejects(args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
    with pytest.raises(ScheduleConfigError):
        Lag(*args, **kwargs)


@pytest.mark.unit
def test_attributes() -> None:
    lag = Lag(5, length=8)
    assert (lag.n, lag.length) == (5, 8)


# --- DSL bridge --------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "spec"),
    [
        ("Lag 1", {"type": "Lag", "params": {"n": 1, "length": 1}}),
        ("Lag5", {"type": "Lag", "params": {"n": 5, "length": 1}}),
        ("Lag(50, length=8)", {"type": "Lag", "params": {"n": 50, "length": 8}}),
        ("Lag 0", {"type": "Lag", "params": {"n": 0, "length": 1}}),
    ],
)
def test_from_dsl_and_to_spec(source: str, spec: dict[str, Any]) -> None:
    program = parse(source)
    lag = from_dsl(program)
    assert isinstance(lag, Lag)
    assert (lag.n, lag.length) == (spec["params"]["n"], spec["params"]["length"])
    assert to_spec(program) == spec


@pytest.mark.unit
def test_to_spec_inside_compound() -> None:
    spec = to_spec(parse("Mult(FR5, Lag5)"))
    assert spec["params"]["components"][1] == {"type": "Lag", "params": {"n": 5, "length": 1}}


@requires_rust
@pytest.mark.unit
def test_from_dsl_matches_rust_from_spec() -> None:
    program = parse("Lag(2, length=2)")
    ops = ["L", "L", "L", "R", "L", "L", "R", "R", "L", "L"]
    rs = from_dsl(program, engine="rust")
    assert isinstance(rs, RustSchedule)
    assert _run(from_dsl(program), ops) == _run(rs, ops) == _CASES[2][3]


@pytest.mark.unit
@pytest.mark.parametrize(("n", "length"), [(2**32, 1), (1, 2**32), (2**64, 1)])
def test_constructor_rejects_values_over_the_bound(n: int, length: int) -> None:
    with pytest.raises(ScheduleConfigError):
        Lag(n, length=length)


@pytest.mark.unit
@pytest.mark.parametrize("value", [True, "3", 1.5, -1.0, 1e300, float(2**32)])
def test_bridge_rejects_hand_built_values(value: Any) -> None:
    import dataclasses

    node = parse("Lag 1").schedule
    bad = dataclasses.replace(node, value=value)
    with pytest.raises(ScheduleConfigError):
        from_dsl(bad)
    with pytest.raises(ScheduleConfigError):
        to_spec(bad)


@pytest.mark.unit
def test_bridge_rejects_bad_length() -> None:
    import dataclasses

    node = parse("Lag 1").schedule
    for length in (0, True, 2.0, 2**32):
        bad = dataclasses.replace(node, length=length)
        with pytest.raises(ScheduleConfigError):
            from_dsl(bad)


# ---------------------------------------------------------------------
# Comparison continuous over sessions (Page & Neuringer, 1985, pp. 432,
# 442): ``new_session`` closes a session but keeps the completed units.
# ---------------------------------------------------------------------


def _seq8(k: int) -> list[str]:
    return ["R" if (k >> b) & 1 else "L" for b in range(7, -1, -1)]


def _units(schedule: Any, start: float, ks: list[int]) -> tuple[list[bool], float]:
    now = start
    out = []
    for k in ks:
        last = False
        for op in _seq8(k):
            last = schedule.step(now, ResponseEvent(now, op)).reinforced
            now += 1.0
        out.append(last)
    return out, now


@requires_rust
@pytest.mark.unit
@pytest.mark.parametrize(
    "make",
    [
        lambda: Lag(50, length=8),
        lambda: from_spec({"type": "Lag", "params": {"n": 50, "length": 8}}),
    ],
)
def test_lag50_new_session_compares_with_the_previous_session(make: Any) -> None:
    # Session 1 emits sequences 0..99 (100 trials). In session 2, trial 10
    # must differ from its 9 previous trials and the last 41 completed
    # trials of session 1 (59..99); 58 is the 42nd from the end.
    def tenth(k: int) -> bool:
        s = make()
        got, _ = _units(s, 0.0, list(range(100)))
        assert all(got)
        s.new_session()
        got, now = _units(s, 0.0, list(range(200, 209)))
        assert all(got)
        return _units(s, now, [k])[0][0]

    assert tenth(59) is False
    assert tenth(58) is True


@requires_rust
@pytest.mark.unit
def test_lag50_first_trial_of_a_new_session() -> None:
    s = Lag(50, length=8)
    _units(s, 0.0, list(range(50)))
    s.new_session()
    assert _units(s, 0.0, [10])[0] == [False]
    t = Lag(50, length=8)
    _units(t, 0.0, list(range(50)))
    t.reset()
    assert _units(t, 0.0, [10])[0] == [True]


@requires_rust
@pytest.mark.unit
def test_new_session_drops_an_unfinished_unit_and_survives_deepcopy() -> None:
    import copy

    s = Lag(50, length=8)
    _units(s, 0.0, [0])
    for i, op in enumerate(["R", "R", "R"]):
        s.step(100.0 + i, ResponseEvent(100.0 + i, op))
    s.new_session()
    c = copy.deepcopy(s)
    for sched in (s, c):
        got = [
            sched.step(float(i), ResponseEvent(float(i), op)).reinforced
            for i, op in enumerate(_seq8(0))
        ]
        assert got == [False] * 8


@requires_rust
@pytest.mark.unit
def test_saved_state_refuses_a_session_boundary() -> None:
    from contingency.schedules import FR
    from contingency.schedules._state import saved_state

    f = FR(3)
    f.step(0.0, ResponseEvent(0.0, "a"))
    f._rust.new_session()
    with pytest.raises(ScheduleStateError):
        saved_state(f._rust)


@pytest.mark.unit
def test_new_session_on_an_old_core_raises_config_error() -> None:
    class _OldInner:
        def reset(self) -> None:
            pass

    s = RustSchedule(_OldInner(), None, {"type": "Lag", "params": {"n": 1, "length": 1}})
    with pytest.raises(ScheduleConfigError):
        s.new_session()


# --- Inside the compounds that restart their components ---------------------

_TRANSPARENT: dict[str, Any] = {
    "Alternative": lambda: Alternative(Lag(1), EXT()),
    "Alternative, second": lambda: Alternative(EXT(), Lag(1)),
    "Conjunctive": lambda: Conjunctive(Lag(1), FR(1)),
    "SecondOrder": lambda: SecondOrder(FR(1), Lag(1)),
    "nested": lambda: Alternative(Alternative(Lag(1), EXT()), EXT()),
    "Multiple inside": lambda: Alternative(Multiple([Lag(1), Lag(1)]), EXT()),
    "Timeout inside": lambda: Alternative(Timeout(Lag(1), 0.5), EXT()),
}


@requires_rust
@pytest.mark.parametrize("name", _TRANSPARENT)
def test_lag_in_a_compound_decides_as_it_does_alone(name: str) -> None:
    """A reinforcer does not empty the comparison set; ``reset`` does."""
    ops = list("aaabba")
    expected = [True, False, False, True, False, True]
    assert _run(Lag(1), ops) == expected
    s = _TRANSPARENT[name]()
    assert _run(s, ops) == expected
    s.reset()
    assert _run(s, ops) == expected


@requires_rust
def test_all_n_units_outlive_the_restart() -> None:
    expected = [True, True, False, True, True, False, True]
    assert _run(Lag(2), list("abacbca")) == expected
    assert _run(Alternative(Lag(2), EXT()), list("abacbca")) == expected


@requires_rust
def test_reinforcer_of_the_other_component_keeps_the_comparison_set() -> None:
    s = Alternative(Lag(1), FT(10.0))
    assert s.step(1.0, ResponseEvent(1.0, "a")).reinforced
    assert not s.step(2.0).reinforced
    assert s.step(12.0).reinforced
    assert not s.step(13.0, ResponseEvent(13.0, "a")).reinforced
    assert s.step(14.0, ResponseEvent(14.0, "b")).reinforced


@requires_rust
def test_reinforcer_inside_a_unit_drops_the_open_unit() -> None:
    s = Alternative(Lag(1, 2), FT(10.0))

    def emit(start: float, ops: str) -> list[bool]:
        return [
            s.step(start + i, ResponseEvent(start + i, op)).reinforced for i, op in enumerate(ops)
        ]

    assert emit(1.0, "LR") == [False, True]
    assert emit(3.0, "L") == [False]
    assert s.step(13.0).reinforced
    assert emit(14.0, "RLLRLR") == [False, True, False, True, False, False]
