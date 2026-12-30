"""DeltaP: reinforcement probabilities per cycle with and without a response."""

from __future__ import annotations

import copy
import itertools
import math
import random
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import contingency.engine as engine
from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.interfaces import Schedule
from contingency.schedules import EXT, FR, Alternative, Concurrent, Conjunctive, DeltaP

pytestmark = pytest.mark.unit


def run_cycles(schedule: Schedule, responded: list[bool], interval: float = 1.0) -> list[bool]:
    """Step one cycle per element; return whether each cycle was reinforced.

    A response is emitted in the middle of every cycle that has one, and the
    schedule is ticked at the end of each cycle.
    """
    schedule.step(0.0)
    reinforced = []
    for k, respond in enumerate(responded):
        if respond:
            mid = (k + 0.5) * interval
            assert not schedule.step(mid, ResponseEvent(mid)).reinforced
        reinforced.append(schedule.step((k + 1) * interval).reinforced)
    return reinforced


def random_responses(n: int, p: float, seed: int) -> list[bool]:
    rng = random.Random(seed)
    return [rng.random() < p for _ in range(n)]


# --- the contingency -----------------------------------------------------


def test_zero_contingency_reinforces_the_same_cycles_whatever_the_responses() -> None:
    n = 5000
    always = run_cycles(DeltaP(1.0, 0.2, 0.2, seed=3), [True] * n)
    never = run_cycles(DeltaP(1.0, 0.2, 0.2, seed=3), [False] * n)
    mixed = run_cycles(DeltaP(1.0, 0.2, 0.2, seed=3), random_responses(n, 0.5, 9))
    assert always == never == mixed
    # 5 standard errors of a proportion of 0.2 over 5000 cycles: 0.028.
    assert sum(always) / n == pytest.approx(0.2, abs=0.03)


def test_zero_contingency_rate_is_the_same_in_cycles_with_and_without_a_response() -> None:
    responded = random_responses(20_000, 0.5, 1)
    reinforced = run_cycles(DeltaP(1.0, 0.3, 0.3, seed=2), responded)
    rates = {
        flag: sum(r for r, x in zip(reinforced, responded, strict=True) if x is flag)
        / responded.count(flag)
        for flag in (True, False)
    }
    # 5 standard errors of a proportion of 0.3 over about 10000 cycles: 0.023.
    assert rates[True] == pytest.approx(0.3, abs=0.025)
    assert rates[False] == pytest.approx(0.3, abs=0.025)


def test_p_nor_zero_reinforces_only_cycles_with_a_response() -> None:
    responded = random_responses(5000, 0.3, 4)
    reinforced = run_cycles(DeltaP(1.0, 0.5, 0.0, seed=5), responded)
    assert any(reinforced)
    assert all(x for r, x in zip(reinforced, responded, strict=True) if r)


def test_p_r_zero_reinforces_only_cycles_without_a_response() -> None:
    responded = random_responses(5000, 0.3, 4)
    reinforced = run_cycles(DeltaP(1.0, 0.0, 0.5, seed=5), responded)
    assert any(reinforced)
    assert not any(x for r, x in zip(reinforced, responded, strict=True) if r)


@pytest.mark.parametrize(("p_r", "p_nor"), [(0.6, 0.2), (0.2, 0.6), (0.05, 0.0), (0.12, 0.08)])
def test_each_probability_is_the_rate_of_its_cycles(p_r: float, p_nor: float) -> None:
    responded = random_responses(40_000, 0.5, 11)
    reinforced = run_cycles(DeltaP(1.0, p_r, p_nor, seed=12), responded)
    for flag, p in ((True, p_r), (False, p_nor)):
        n = responded.count(flag)
        hits = sum(r for r, x in zip(reinforced, responded, strict=True) if x is flag)
        assert hits / n == pytest.approx(p, abs=5 * math.sqrt(p * (1 - p) / n))


@given(responded=st.lists(st.booleans(), max_size=60))
def test_probabilities_one_and_zero_are_deterministic(responded: list[bool]) -> None:
    assert run_cycles(DeltaP(1.0, 1.0, 0.0), responded) == responded
    assert run_cycles(DeltaP(1.0, 0.0, 1.0), responded) == [not x for x in responded]
    assert run_cycles(DeltaP(1.0, 1.0, 1.0), responded) == [True] * len(responded)
    assert run_cycles(DeltaP(1.0, 0.0, 0.0), responded) == [False] * len(responded)


# --- cycles --------------------------------------------------------------


def test_response_is_not_reinforced_before_the_cycle_ends() -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    s.step(0.0)
    assert not s.step(0.3, ResponseEvent(0.3)).reinforced
    assert not s.step(0.99).reinforced
    out = s.step(1.0)
    assert out.reinforced
    assert out.reinforcer is not None
    assert out.reinforcer.time == 1.0
    assert out.meta == {"cycle": 0, "cycle_responded": True, "cycles_due": 1}


def test_several_responses_in_a_cycle_give_one_reinforcer() -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    s.step(0.0)
    for t in (0.2, 0.4, 0.6):
        assert not s.step(t, ResponseEvent(t)).reinforced
    assert s.step(1.0).reinforced
    assert not s.step(2.0).reinforced


def test_response_on_the_boundary_belongs_to_the_new_cycle() -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    s.step(0.0)
    assert not s.step(1.0, ResponseEvent(1.0)).reinforced
    out = s.step(2.0)
    assert out.reinforced
    assert out.meta["cycle"] == 1


def test_first_step_anchors_the_cycles_and_its_response_counts() -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    assert not s.step(10.4, ResponseEvent(10.4)).reinforced
    assert not s.step(11.3).reinforced
    assert s.step(11.4).reinforced


def test_any_operandum_counts_as_a_response() -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    s.step(0.0)
    s.step(0.5, ResponseEvent(0.5, "left"))
    assert s.step(1.0).reinforced


def test_a_late_step_closes_every_elapsed_cycle_and_delivers_once() -> None:
    s = DeltaP(1.0, 0.0, 1.0)
    s.step(0.0)
    s.step(0.5, ResponseEvent(0.5))
    out = s.step(3.2)
    assert out.reinforced
    # Cycle 0 had the response; cycles 1 and 2 came due together.
    assert out.meta == {"cycle": 1, "cycle_responded": False, "cycles_due": 2}
    assert not s.step(3.9).reinforced
    assert s.step(4.0).meta == {"cycle": 3, "cycle_responded": False, "cycles_due": 1}


def test_the_reinforcer_of_a_late_step_carries_the_time_of_the_step() -> None:
    s = DeltaP(1, 0.0, 1.0)
    s.step(0)
    out = s.step(3)
    assert out.reinforcer is not None
    assert out.reinforcer.time == 3.0
    assert isinstance(out.reinforcer.time, float)


@given(p=st.sampled_from([0.0, 0.3, 1.0]), prefix=st.lists(st.booleans(), max_size=30))
def test_every_cycle_draws_one_number_also_with_probability_zero_or_one(
    p: float, prefix: list[bool]
) -> None:
    # The numbers of the cycles without a response do not depend on what the
    # response cycles before them were reinforced with.
    plain = run_cycles(DeltaP(1.0, 0.5, 0.5, seed=6), [False] * (len(prefix) + 40))
    other = run_cycles(DeltaP(1.0, p, 0.5, seed=6), [*prefix, *([False] * 40)])
    assert other[len(prefix) :] == plain[len(prefix) :]


def test_a_rejected_step_leaves_the_schedule_unchanged() -> None:
    s = DeltaP(1.0, 0.0, 1.0)
    with pytest.raises(ScheduleStateError):
        s.step(7.0, ResponseEvent(6.0))
    s.step(0.0)
    with pytest.raises(ScheduleStateError):
        s.step(1.0, ResponseEvent(0.9))
    assert s.step(1.0).meta == {"cycle": 0, "cycle_responded": False, "cycles_due": 1}


def test_time_tolerances_are_small() -> None:
    s = DeltaP(1.0, 0.0, 1.0)
    s.step(0.5)
    with pytest.raises(ScheduleStateError):
        s.step(0.5 - 1e-6)
    with pytest.raises(ScheduleStateError):
        s.step(0.6, ResponseEvent(0.6 + 1e-6))
    assert not s.step(1.5 - 1e-4).reinforced


def test_the_draw_of_a_cycle_does_not_depend_on_how_often_the_schedule_is_stepped() -> None:
    fine = DeltaP(1.0, 0.4, 0.4, seed=7)
    coarse = DeltaP(1.0, 0.4, 0.4, seed=7)
    fine.step(0.0)
    coarse.step(0.0)
    due_fine = sum(fine.step(i / 4).reinforced for i in range(1, 401))
    due_coarse = 0
    for end in range(10, 101, 10):
        out = coarse.step(float(end))
        due_coarse += int(str(out.meta.get("cycles_due", 0)))
    assert due_fine == due_coarse


@pytest.mark.parametrize("dt", [0.1, 0.01])
def test_a_clock_that_adds_up_ticks_keeps_the_cycle_boundaries(dt: float) -> None:
    # Adding 0.1 up is off by more than 1e-9 after about 2300 time units.
    per_cycle = round(1 / dt)
    s = DeltaP(1.0, 1.0, 0.0)
    s.step(0.0)
    now = 0.0
    for k in range(3600):
        # Respond on the boundary that opens odd cycles, and not in even ones.
        for i in range(per_cycle):
            now += dt
            tick_closes = i == per_cycle - 1
            opens_odd = tick_closes and (k + 1) % 2 == 1
            out = s.step(now, ResponseEvent(now) if opens_odd else None)
            assert out.reinforced == (tick_closes and k % 2 == 1), (k, now)
            assert not out.reinforced or out.meta["cycle"] == k


def test_a_clock_too_coarse_for_the_cycle_raises() -> None:
    with pytest.raises(ScheduleStateError, match="resolve"):
        DeltaP(1e-9, 0.0, 1.0).step(1.7e9)
    with pytest.raises(ScheduleStateError, match="resolve"):
        DeltaP(1.0, 0.0, 1.0).step(1e16)
    # Seconds since the epoch are fine for cycles of a second and of 10 ms.
    for interval in (1.0, 0.01):
        s = DeltaP(interval, 0.0, 1.0)
        assert not s.step(1.7e9).reinforced
        assert not s.step(1.7e9 + interval / 2).reinforced
        assert s.step(1.7e9 + interval).reinforced


@pytest.mark.parametrize("interval", [0.1, 0.3, 1 / 3, 1e-6, 1000])
def test_multiples_of_the_interval_hit_every_boundary(interval: float) -> None:
    s = DeltaP(interval, 0.0, 1.0)
    s.step(0.0)
    cycles = []
    for k in range(1, 201):
        out = s.step(k * interval)
        assert out.meta["cycles_due"] == 1
        cycles.append(out.meta["cycle"])
    assert cycles == list(range(200))


@given(step=st.floats(0.01, 0.9), n=st.integers(1, 300))
@settings(max_examples=50)
def test_cycles_are_closed_in_order_without_gaps(step: float, n: int) -> None:
    s = DeltaP(1.0, 0.0, 1.0)
    s.step(0.0)
    cycles = [out.meta["cycle"] for i in range(1, n + 1) if (out := s.step(i * step)).reinforced]
    assert cycles == list(range(len(cycles)))
    assert abs(len(cycles) - n * step) < 1 + 1e-6


# --- seed, reset, copies -------------------------------------------------


def test_same_seed_reproduces_and_another_seed_differs() -> None:
    responded = random_responses(500, 0.5, 1)
    a = run_cycles(DeltaP(1.0, 0.5, 0.2, seed=42), responded)
    b = run_cycles(DeltaP(1.0, 0.5, 0.2, seed=42), responded)
    c = run_cycles(DeltaP(1.0, 0.5, 0.2, seed=43), responded)
    assert a == b
    assert a != c


@pytest.mark.parametrize("seed", [42, None])
def test_reset_returns_to_the_start_of_the_sequence(seed: int | None) -> None:
    s = DeltaP(1.0, 0.5, 0.2, seed=seed)
    responded = random_responses(300, 0.5, 1)
    first = run_cycles(s, responded)
    s.reset()
    assert run_cycles(s, responded) == first


def test_reset_drops_the_response_of_the_open_cycle_and_the_anchor() -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    s.step(5.0)
    s.step(5.5, ResponseEvent(5.5))
    s.reset()
    s.step(0.2)
    assert not s.step(1.2).reinforced


def test_unseeded_schedules_differ_and_leave_the_global_random_alone() -> None:
    random.seed(1)
    state = random.getstate()
    a = run_cycles(DeltaP(1.0, 0.5, 0.5), [False] * 200)
    b = run_cycles(DeltaP(1.0, 0.5, 0.5), [False] * 200)
    assert a != b
    assert random.getstate() == state


def test_deepcopy_continues_independently() -> None:
    s = DeltaP(1.0, 0.5, 0.2, seed=8)
    run_cycles(s, [True] * 20)
    clone = copy.deepcopy(s)
    rest = [s.step(float(t)).reinforced for t in range(21, 121)]
    assert [clone.step(float(t)).reinforced for t in range(21, 121)] == rest


# --- interface and validation --------------------------------------------


def test_attributes_and_protocol() -> None:
    s = DeltaP(1, 0.5, 0.2, seed=1)
    assert isinstance(s, Schedule)
    assert (s.interval, s.p_r, s.p_nor, s.seed) == (1.0, 0.5, 0.2, 1)
    assert s.delta_p == pytest.approx(0.3)
    assert s.engine == "rust"
    assert s.step(0.0) == Outcome()


@pytest.mark.parametrize("bad", [0, -1.0, math.inf, math.nan, True, "1", None])
def test_bad_interval_raises(bad: Any) -> None:
    with pytest.raises(ScheduleConfigError, match="interval"):
        DeltaP(bad, 0.5, 0.5)


@pytest.mark.parametrize("bad", [-0.01, 1.01, math.nan, math.inf, True, "0.5", None])
def test_bad_probability_raises(bad: Any) -> None:
    with pytest.raises(ScheduleConfigError, match="p_r"):
        DeltaP(1.0, bad, 0.5)
    with pytest.raises(ScheduleConfigError, match="p_nor"):
        DeltaP(1.0, 0.5, bad)


@pytest.mark.parametrize("seed", [0, 2**32 + 1, 2**63 + 5, 2**64 - 1])
def test_seed_draws_the_sequence_of_random_random(seed: int) -> None:
    # Without responses and with p_r == p_nor == p, cycle k is reinforced
    # exactly when the k-th draw of random.Random(seed) is below p.
    rng = random.Random(seed)
    expected = [rng.random() < 0.5 for _ in range(200)]
    assert run_cycles(DeltaP(1.0, 0.5, 0.5, seed=seed), [False] * 200) == expected


@pytest.mark.parametrize("bad", [True, 1.0, "1", -1, 2**64])
def test_bad_seed_raises(bad: Any) -> None:
    with pytest.raises(ScheduleConfigError, match="seed"):
        DeltaP(1.0, 0.5, 0.5, seed=bad)


def test_time_moving_backwards_raises_and_changes_nothing() -> None:
    s = DeltaP(1.0, 0.0, 1.0)
    s.step(0.0)
    s.step(0.5)
    with pytest.raises(ScheduleStateError, match="monotonic"):
        s.step(0.4)
    assert s.step(1.0).reinforced


def test_event_time_must_match_now() -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    s.step(0.0)
    with pytest.raises(ScheduleStateError, match="event.time"):
        s.step(0.5, ResponseEvent(0.4))
    assert not s.step(1.0).reinforced


def test_nan_event_time_is_rejected_and_not_counted() -> None:
    s = DeltaP(1.0, 1.0, 0.0, seed=1)
    s.step(0.0)
    with pytest.raises(ScheduleStateError, match="event.time"):
        s.step(0.5, ResponseEvent(float("nan")))
    assert not s.step(1.0).reinforced


@pytest.mark.parametrize("bad", [math.inf, -math.inf, math.nan])
def test_non_finite_time_raises(bad: float) -> None:
    s = DeltaP(1.0, 1.0, 0.0)
    with pytest.raises(ScheduleStateError, match="finite"):
        s.step(bad)
    s.step(0.0)
    with pytest.raises(ScheduleStateError, match="finite"):
        s.step(bad)


def test_building_without_the_extension_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(engine, "rust_engine_available", lambda: False)
    with pytest.raises(ScheduleConfigError, match="contingency_core"):
        DeltaP(1.0, 0.5, 0.5)


def test_an_engine_without_delta_p_says_how_to_install(monkeypatch: pytest.MonkeyPatch) -> None:
    core = pytest.importorskip("contingency_core")

    def unknown_type(spec: dict[str, Any]) -> Any:
        if spec["type"] == "DeltaP":
            raise ValueError("unknown schedule type: DeltaP")
        return real_from_spec(spec)

    real_from_spec = engine.from_spec
    monkeypatch.setattr(engine, "from_spec", unknown_type)
    monkeypatch.setattr(core, "SPEC_TYPES", tuple(t for t in core.SPEC_TYPES if t != "DeltaP"))
    with pytest.raises(ScheduleConfigError, match="too old.*no DeltaP schedule.*pip install"):
        DeltaP(1.0, 0.5, 0.5)


# --- as a component of a compound ---------------------------------------


def _cycle_ends(schedule: Schedule, n: int) -> list[Outcome]:
    """Tick ``schedule`` at 0 and at the end of ``n`` cycles of 1.0, without responses."""
    schedule.step(0.0)
    return [schedule.step(float(k + 1)) for k in range(n)]


def test_it_runs_as_a_component_of_alternative() -> None:
    # FR 1000 never completes, so the compound reinforces exactly the
    # cycles that DeltaP alone reinforces up to its first reinforcer.
    alone = _cycle_ends(DeltaP(1.0, 0.0, 0.3, seed=5), 40)
    first = next(k for k, o in enumerate(alone) if o.reinforced)
    compound = _cycle_ends(Alternative(FR(1000), DeltaP(1.0, 0.0, 0.3, seed=5)), 40)
    assert compound[first].reinforced
    assert not any(o.reinforced for o in compound[:first])


def test_it_runs_as_a_component_of_conjunctive() -> None:
    # Conjunctive reinforces when both components reinforce on one step:
    # FR 1 on the response, DeltaP on the step that closes a cycle. With
    # p_nor = 0 that happens only when the closed cycle had a response.
    def closed_by_a_response(respond_in_cycle: bool) -> bool:
        compound = Conjunctive(FR(1), DeltaP(1.0, 1.0, 0.0, seed=1))
        compound.step(0.0)
        if respond_in_cycle:
            compound.step(0.5, ResponseEvent(0.5))
        return compound.step(1.0, ResponseEvent(1.0)).reinforced

    assert closed_by_a_response(True)
    assert not closed_by_a_response(False)


def test_in_concurrent_a_component_counts_only_its_own_operandum() -> None:
    # On its own DeltaP counts a response on any operandum; in Concurrent
    # it receives only the responses on its own key. p_nor = 0 on the left
    # key, so its cycle is reinforced only after a left response.
    conc = Concurrent({"left": DeltaP(1.0, 1.0, 0.0, seed=2), "right": EXT()})
    conc.step(0.0)
    conc.step(0.5, ResponseEvent(0.5, "left"))
    first = conc.step(1.0)
    assert first.reinforced
    assert first.meta["cycle_responded"] is True
    conc.step(1.5, ResponseEvent(1.5, "right"))
    assert not conc.step(2.0).reinforced


def test_the_component_object_is_not_stepped_by_the_compound() -> None:
    component = DeltaP(1.0, 0.0, 1.0, seed=4)
    compound = Alternative(FR(1000), component)
    _cycle_ends(compound, 3)
    # The component still anchors its cycles on its own first step.
    assert not component.step(10.0).reinforced
    assert component.step(11.0).reinforced


def test_it_reinforces_the_same_cycles_as_alone() -> None:
    # FR 10**6 never completes, so the compound reinforces what DeltaP does.
    def reinforced(schedule: Schedule) -> list[int]:
        steps = []
        for i in range(4001):
            now = i * 0.25
            event = ResponseEvent(now) if i % 6 == 0 else None
            if schedule.step(now, event).reinforced:
                steps.append(i)
        return steps

    alone = reinforced(DeltaP(1.0, 0.6, 0.2, seed=11))
    assert len(alone) > 100
    assert reinforced(Alternative(DeltaP(1.0, 0.6, 0.2, seed=11), FR(10**6))) == alone
    assert reinforced(Alternative(FR(10**6), DeltaP(1.0, 0.6, 0.2, seed=11))) == alone


def test_a_component_keeps_drawing_after_a_compound_reinforcer() -> None:
    # p_r = p_nor = 0.5 with no responses: a component that restarted its
    # draws after each reinforcer would repeat one gap.
    out = _cycle_ends(Alternative(FR(10**6), DeltaP(1.0, 0.5, 0.5, seed=11)), 400)
    reinforced = [k for k, o in enumerate(out) if o.reinforced]
    gaps = {b - a for a, b in itertools.pairwise(reinforced)}
    assert len(gaps) > 1
