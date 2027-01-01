"""The compound schedule classes run only on the Rust engine.

They have no Python implementation of their own: their trajectories are
checked against traces recorded from the Python implementation they used
to have (``fixtures/compound_traces/compound.json``; when it was
recorded, the Python implementation and the Rust engine gave the same
traces), except ``Alternative`` and ``Conjunctive``, whose traces are
computed from the definitions: a response is reinforced when it is the
5th since the preceding reinforcer or comes at least 2.0 after it, and
when it is the 3rd or a later one and comes at least 2.0 after it. The
trace of ``Concurrent`` with FRCO is computed from the definition too:
the first of the two responses of a changeover does not reach the
component. A component that cannot run on the Rust engine, one already stepped, and
one object used twice are rejected at construction.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import contingency.engine as engine
from contingency import ResponseEvent
from contingency.engine import rust_engine_available
from contingency.errors import ScheduleConfigError
from contingency.schedules import (
    EXT,
    FI,
    FR,
    FT,
    VI,
    Alternative,
    Chained,
    Concurrent,
    Conjunctive,
    DiscriminatedAvoidance,
    Escape,
    Interpolate,
    Mixed,
    Multiple,
    Overlay,
    ResponseCost,
    SecondOrder,
    Sidman,
    Tandem,
    Timeout,
)

pytestmark = pytest.mark.skipif(
    not rust_engine_available(), reason="contingency_core is not installed"
)

Factory = Callable[[], Any]

# (name, factory, operanda the trajectory responds on, public state attributes)
CASES: list[tuple[str, Factory, tuple[str, ...], tuple[str, ...]]] = [
    (
        "Multiple",
        lambda: Multiple([FR(2), FI(1.5)], stimuli=["red", "green"]),
        ("main",),
        ("active_index", "current_stimulus"),
    ),
    (
        "Chained",
        lambda: Chained([FR(2), FR(3)]),
        ("main",),
        ("active_index", "current_stimulus", "is_terminal"),
    ),
    ("Tandem", lambda: Tandem([FR(2), FI(1.0)]), ("main",), ("active_index", "is_terminal")),
    ("Mixed", lambda: Mixed([FR(2), FR(3)]), ("main",), ("active_index",)),
    (
        "Concurrent-COD",
        lambda: Concurrent({"left": VI(3.0, seed=5), "right": FR(4)}, cod=0.5),
        ("left", "left", "right"),
        (),
    ),
    (
        "Concurrent-FRCO-directional-punish",
        lambda: Concurrent(
            {"left": FR(2), "right": FI(1.0)},
            cod=0.5,
            frco=2,
            cod_directional={("left", "right"): 1.5},
            punish={"left": FR(3)},
        ),
        ("left", "right", "right", "left"),
        (),
    ),
    ("Alternative", lambda: Alternative(FR(5), FI(2.0)), ("main",), ()),
    ("Conjunctive", lambda: Conjunctive(FR(3), FI(2.0)), ("main",), ()),
    ("Overlay", lambda: Overlay(FR(2), FR(3)), ("main",), ()),
    (
        "Interpolate",
        lambda: Interpolate(FR(2), EXT(), interval=5.0, probe_duration=2.0),
        ("main",),
        (),
    ),
    (
        "Interpolate-first-probe",
        lambda: Interpolate(FR(2), FT(0.5), interval=4.0, probe_duration=1.0, first_probe_at=1.0),
        ("main",),
        (),
    ),
    ("SecondOrder", lambda: SecondOrder(FR(3), FR(2)), ("main",), ("unit_completions",)),
    ("Timeout", lambda: Timeout(FR(3), 2.0), ("main",), ("in_timeout",)),
    (
        "Timeout-reset-on-response",
        lambda: Timeout(FR(3), 2.0, reset_on_response=True),
        ("main",),
        ("in_timeout",),
    ),
    (
        "ResponseCost-limited",
        lambda: ResponseCost(FR(5), 1.0, initial_balance=10.0),
        ("main",),
        ("balance",),
    ),
    ("ResponseCost-unlimited", lambda: ResponseCost(FR(5), 1.0), ("main",), ("balance",)),
    (
        "nested",
        lambda: Multiple([Tandem([FR(1), FR(2)]), Timeout(FR(2), 1.0)]),
        ("main",),
        ("active_index",),
    ),
]

IDS = [c[0] for c in CASES]


_RECORDED: dict[str, Any] = json.loads(
    (Path(__file__).parent / "fixtures" / "compound_traces" / "compound.json").read_text(
        encoding="utf-8"
    )
)


def _trace(schedule: Any, operanda: tuple[str, ...], attrs: tuple[str, ...]) -> list[Any]:
    out: list[Any] = []
    for i in range(1, 161):
        now = i * 0.25
        event = None
        if i % 3 != 0:
            event = ResponseEvent(time=now, operandum=operanda[(i // 3) % len(operanda)])
        o = schedule.step(now, event)
        r = o.reinforcer
        out.append(
            (
                o.reinforced,
                None if r is None else (r.time, round(r.magnitude, 9), r.label),
                dict(o.meta),
                tuple(getattr(schedule, a) for a in attrs),
            )
        )
    return out


def _as_recorded(trace: list[Any]) -> list[Any]:
    """``trace`` in the JSON shape of the recorded traces."""
    return json.loads(
        json.dumps(
            [
                [reinforced, None if r is None else list(r), meta, list(state)]
                for reinforced, r, meta, state in trace
            ]
        )
    )


@pytest.mark.parametrize(("name", "factory", "operanda", "attrs"), CASES, ids=IDS)
def test_compound_runs_on_rust(
    name: str, factory: Factory, operanda: tuple[str, ...], attrs: tuple[str, ...]
) -> None:
    assert factory().engine == "rust", name


def test_every_recorded_trace_has_a_case() -> None:
    assert sorted(_RECORDED) == sorted(IDS)


@pytest.mark.parametrize(("name", "factory", "operanda", "attrs"), CASES, ids=IDS)
def test_matches_the_recorded_trace(
    name: str, factory: Factory, operanda: tuple[str, ...], attrs: tuple[str, ...]
) -> None:
    trace = _trace(factory(), operanda, attrs)
    assert any(step[0] for step in trace), name
    assert _as_recorded(trace) == _RECORDED[name], name


@pytest.mark.parametrize(("name", "factory", "operanda", "attrs"), CASES, ids=IDS)
def test_reset_replays_the_same_trace(
    name: str, factory: Factory, operanda: tuple[str, ...], attrs: tuple[str, ...]
) -> None:
    schedule = factory()
    first = _trace(schedule, operanda, attrs)
    schedule.reset()
    assert _trace(schedule, operanda, attrs) == first, name


@pytest.mark.parametrize(("name", "factory", "operanda", "attrs"), CASES, ids=IDS)
def test_deepcopy_continues_from_the_same_point(
    name: str, factory: Factory, operanda: tuple[str, ...], attrs: tuple[str, ...]
) -> None:
    schedule = factory()
    _trace(schedule, operanda, attrs)
    clone = copy.deepcopy(schedule)
    for i in range(161, 181):
        now = i * 0.25
        event = ResponseEvent(time=now, operandum=operanda[0])
        assert schedule.step(now, event) == clone.step(now, event), name


class _Custom:
    """A Schedule written in Python."""

    def step(self, now: float, event: ResponseEvent | None = None) -> Any:
        return FR(1).step(now, event)

    def reset(self) -> None:
        pass


@pytest.mark.parametrize(
    "build",
    [
        lambda c: Alternative(c, FR(2)),
        lambda c: Multiple([FR(2), c]),
        lambda c: Timeout(c, 1.0),
        lambda c: Concurrent({"a": FR(1), "b": FR(2)}, punish={"a": c}),
        lambda c: Concurrent({"a": FR(1), "b": FR(2)}, punish_changeover=c),
        lambda c: Multiple([FR(2), Tandem([FR(1), c])]),
    ],
    ids=[
        "Alternative",
        "Multiple",
        "Timeout",
        "Concurrent-punish",
        "Concurrent-changeover",
        "nested",
    ],
)
def test_a_component_written_in_python_is_rejected(build: Callable[[Any], Any]) -> None:
    with pytest.raises(ScheduleConfigError, match="run on the Rust engine"):
        build(_Custom())


def test_without_the_extension_compounds_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    fr2, fr3 = FR(2), FR(3)
    monkeypatch.setattr(engine, "rust_engine_available", lambda: False)
    with pytest.raises(ScheduleConfigError, match="contingency_core"):
        Multiple([fr2, fr3])
    with pytest.raises(ScheduleConfigError, match="contingency_core"):
        Timeout(fr2, 1.0)


def test_an_old_extension_without_state_raises_for_stateful_compounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fr2, fr3 = FR(2), FR(3)
    monkeypatch.setattr(engine.RustSchedule, "has_state", lambda self: False)
    with pytest.raises(ScheduleConfigError, match="too old"):
        Multiple([fr2, fr3])
    with pytest.raises(ScheduleConfigError, match="too old"):
        SecondOrder(fr3, fr2)
    # Compounds without a position do not read state().
    assert Alternative(fr2, fr3).engine == "rust"


def test_reset_of_a_seedless_component_draws_a_new_sequence() -> None:
    # As in Python: resetting the compound resets the components, and a
    # VI without a seed draws a new sequence of intervals.
    schedule = Mixed([VI(2.0), VI(2.0)])
    first = _trace(schedule, ("main",), ())
    schedule.reset()
    second = _trace(schedule, ("main",), ())
    assert first != second


def test_a_component_already_stepped_is_rejected() -> None:
    # The spec of a component describes it as built; a component stepped
    # before it is wrapped has moved on from there.
    fr = FR(3)
    fr.step(1.0, ResponseEvent(time=1.0))
    fr.step(2.0, ResponseEvent(time=2.0))
    with pytest.raises(ScheduleConfigError, match="reset"):
        Alternative(fr, EXT())


def test_a_component_reset_after_stepping_is_accepted() -> None:
    fr = FR(3)
    fr.step(1.0, ResponseEvent(time=1.0))
    fr.reset()
    assert Alternative(fr, EXT()).engine == "rust"


@pytest.mark.parametrize(
    "build",
    [
        lambda x, y: Tandem([x, x]),
        lambda x, y: Alternative(x, x),
        lambda x, y: Concurrent({"a": x, "b": y}, punish={"a": y}),
        lambda x, y: Concurrent({"a": x, "b": y}, punish_changeover=x),
    ],
    ids=["Tandem", "Alternative", "Concurrent-punish", "Concurrent-changeover"],
)
def test_the_same_object_twice_is_rejected(build: Callable[[Any, Any], Any]) -> None:
    with pytest.raises(ScheduleConfigError, match="separate object"):
        build(FR(2), FR(3))


def test_stepping_a_component_after_wrapping_does_not_affect_the_compound() -> None:
    # The engine runs its own copy of each component.
    fr = FR(2)
    alt = Alternative(fr, EXT())
    fr.step(1.0, ResponseEvent(time=1.0))
    assert not alt.step(1.0, ResponseEvent(time=1.0)).reinforced
    assert alt.step(2.0, ResponseEvent(time=2.0)).reinforced


def test_classes_nest_past_the_depth_of_json_text() -> None:
    schedule: Any = FR(1)
    for _ in range(150):
        schedule = Alternative(FR(9), schedule)
    assert schedule.step(1.0, ResponseEvent(1.0)).reinforced


def test_a_spec_nests_past_the_recursion_limit() -> None:
    spec: dict[str, Any] = {"type": "FR", "params": {"n": 2}}
    for _ in range(5_000):
        spec = {
            "type": "Tandem",
            "params": {"components": [{"type": "FR", "params": {"n": 1}}, spec]},
        }
    schedule = engine.from_spec(spec)
    assert not schedule.step(1.0, ResponseEvent(1.0)).reinforced
    schedule.reset()
    assert not schedule.step(0.0).reinforced


def test_what_is_left_of_a_reinforcer_goes_on_after_a_restart() -> None:
    unit = {
        "components": [
            {"type": "RR", "params": {"probability": 0.4, "seed": 525}},
            {"type": "EXT", "params": {}},
        ],
        "seed": 92,
        "order": "random",
        "reinforcer_duration": 0.4,
    }
    overall = {"type": "FI", "params": {"interval": 2.0, "timing": "by_the_clock"}}
    second_order = {"overall": overall, "unit": {"type": "Mixed", "params": unit}}
    schedule = engine.from_spec(
        {
            "type": "Alternative",
            "params": {
                "first": {"type": "SecondOrder", "params": second_order},
                "second": {"type": "CRF", "params": {}},
            },
        }
    )
    times = [1.1, 2.18, 3.31, 3.92, 4.42, 5.62, 6.17, 6.27, 6.57, 6.87, 7.81, 8.31]
    outcomes = {now: schedule.step(now, ResponseEvent(now)) for now in times}
    first = [now for now, out in outcomes.items() if out.meta["alternative_winner"] == "first"]
    assert first == [6.17, 8.31]


def _shocks(schedule: Any, responses: set[float], end: float) -> list[float]:
    """Times of the shocks, with a step every 0.5."""
    shocks = []
    for i in range(int(end * 2) + 1):
        now = i * 0.5
        out = schedule.step(now, ResponseEvent(now) if now in responses else None)
        if out.reinforcer is not None and out.reinforcer.label == "SR-":
            shocks.append(now)
    return shocks


@pytest.mark.parametrize(
    "aversive",
    [
        lambda: Sidman(5.0, 2.0),
        lambda: DiscriminatedAvoidance(2.0, 3.0),
        lambda: Escape(2.0, 3.0),
    ],
    ids=["Sidman", "DiscriminatedAvoidance", "Escape"],
)
@pytest.mark.parametrize("responses", [set(), {3.5, 11.0, 11.5, 27.0}])
def test_ext_changes_no_shock_of_an_alternative(aversive: Factory, responses: set[float]) -> None:
    alone = _shocks(aversive(), responses, 60.0)
    assert len(alone) > 5
    assert _shocks(Alternative(aversive(), EXT()), responses, 60.0) == alone
    assert _shocks(Alternative(EXT(), aversive()), responses, 60.0) == alone


def test_the_next_shock_is_timed_from_the_reinforcer_of_the_other_component() -> None:
    # Food at 7.0; the response at 3.0 or 4.0 postpones the first shock past it.
    assert _shocks(Alternative(Sidman(5.0, 8.0), FT(7.0)), {3.0}, 13.0) == [12.0]
    avoidance = Alternative(DiscriminatedAvoidance(2.0, 3.0), FT(7.0))
    assert _shocks(avoidance, {4.0}, 12.5) == [12.0]
    # A reinforced response postpones the shock, and ends that of Escape.
    assert _shocks(Alternative(FR(1), Sidman(5.0, 8.0)), {2.0}, 16.0) == [10.0, 15.0]
    escape = Alternative(Escape(1.5, 3.0), FR(1))
    assert _shocks(escape, {1.0}, 7.0) == [0.0, 0.5, 4.0, 4.5, 5.0]
