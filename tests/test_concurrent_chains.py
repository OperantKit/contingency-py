"""ConcurrentChains: the concurrent-chains procedure of Fantino (1969).

The expected times are worked out by hand from the rules of the procedure:
a timer that has set up an entry waits for a response while the other goes
on; an entry stops the other key and its timer; food returns both initial
links.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.interfaces import Schedule
from contingency.schedules import (
    DRL,
    DRO,
    EXT,
    FI,
    FR,
    FT,
    RI,
    VI,
    VR,
    VT,
    Alternative,
    Chained,
    Concurrent,
    DiscriminatedAvoidance,
    Escape,
    LimitedHold,
    Overlay,
    ProgressiveRatio,
    Sidman,
    Tandem,
)
from contingency.schedules.concurrent_chains import ConcurrentChains


def _peck(schedule: Schedule, now: float, key: str) -> Outcome:
    return schedule.step(now, ResponseEvent(time=now, operandum=key))


def _fi_chains(**kwargs: Any) -> ConcurrentChains:
    return ConcurrentChains(
        Concurrent({"left": FI(10), "right": FI(20)}),
        {"left": FI(5), "right": FI(8)},
        **kwargs,
    )


def test_is_a_schedule() -> None:
    assert isinstance(_fi_chains(), Schedule)


def test_entry_is_not_a_reinforcer_and_food_ends_the_terminal_link() -> None:
    s = _fi_chains()
    out = _peck(s, 9.0, "left")
    assert (out.reinforced, out.meta) == (False, {"link": "initial"})
    out = _peck(s, 10.0, "left")
    assert not out.reinforced
    assert out.meta == {"link": "initial", "entry": True, "operandum": "left"}
    assert (s.link, s.operandum) == ("terminal", "left")
    out = _peck(s, 14.0, "left")
    assert (out.reinforced, out.meta) == (False, {"link": "terminal", "operandum": "left"})
    out = _peck(s, 15.0, "left")
    assert out.reinforced
    assert out.reinforcer is not None
    assert out.reinforcer.time == 15.0
    assert out.meta == {"link": "terminal", "operandum": "left"}
    assert (s.link, s.operandum) == ("initial", None)


def test_other_key_is_inoperative_during_a_terminal_link() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FI(10), "right": FI(10)}), {"left": FI(5), "right": FI(5)}
    )
    _peck(s, 10.0, "left")
    # The right timer has set up an entry too, but the key is dark.
    out = _peck(s, 12.0, "right")
    assert out.meta == {"link": "terminal", "operandum": "left"}
    assert not _peck(s, 15.5, "right").reinforced
    assert _peck(s, 16.0, "left").reinforced
    # The entry that was set up is still there when the initial links return.
    assert _peck(s, 16.5, "right").meta["entry"] is True


def test_other_initial_timer_stops_during_the_terminal_link() -> None:
    s = _fi_chains()
    _peck(s, 10.0, "left")
    _peck(s, 15.0, "left")
    # The right timer had run 10 of its 20 s; the 5 s of the terminal link do not count.
    assert "entry" not in _peck(s, 24.9, "right").meta
    assert _peck(s, 25.0, "right").meta["entry"] is True


def test_other_initial_timer_goes_on_while_an_entry_waits() -> None:
    s = _fi_chains()
    # Left is set up at 10 and not collected; right is set up at 20 all the same.
    assert _peck(s, 20.0, "right").meta["entry"] is True


def test_entered_keys_next_initial_interval_starts_when_the_initial_links_return() -> None:
    s = _fi_chains()
    _peck(s, 10.0, "left")
    _peck(s, 15.0, "left")
    assert "entry" not in _peck(s, 24.9, "left").meta
    assert _peck(s, 25.0, "left").meta["entry"] is True


def test_terminal_interval_is_timed_from_each_entry() -> None:
    s = _fi_chains()
    _peck(s, 13.0, "left")
    assert not _peck(s, 17.9, "left").reinforced
    assert _peck(s, 18.0, "left").reinforced
    _peck(s, 40.0, "left")
    assert not _peck(s, 44.9, "left").reinforced
    assert _peck(s, 45.0, "left").reinforced


def test_reinforcer_duration_stops_every_clock_and_every_key() -> None:
    s = _fi_chains(reinforcer_duration=4.0)
    _peck(s, 10.0, "left")
    assert _peck(s, 15.0, "left").reinforced
    assert (s.link, s.operandum) == ("reinforcer", None)
    for key in ("left", "right"):
        out = _peck(s, 18.9, key)
        assert (out.reinforced, out.meta) == (False, {"link": "reinforcer"})
    # The initial links return at 19; the right timer has 10 of its 20 s left.
    assert s.step(19.0).meta == {"link": "initial"}
    assert "entry" not in _peck(s, 28.9, "right").meta
    assert _peck(s, 29.0, "right").meta["entry"] is True


def test_the_return_does_not_need_a_step_of_its_own() -> None:
    s = _fi_chains(reinforcer_duration=4.0)
    _peck(s, 10.0, "left")
    _peck(s, 15.0, "left")
    assert _peck(s, 29.0, "right").meta["entry"] is True


def test_changeover_delay_gates_the_entry() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FI(5), "right": FI(5)}, cod=2.0), {"left": FI(1), "right": FI(1)}
    )
    _peck(s, 1.0, "left")
    out = _peck(s, 6.0, "right")
    assert out.meta == {"link": "initial", "cod_suppressed": True, "operandum": "right"}
    assert s.link == "initial"
    assert _peck(s, 8.0, "right").meta["entry"] is True


def test_terminal_ft_is_timed_from_the_entry_and_needs_no_response() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FR(1), "right": FR(1)}), {"left": FT(5), "right": EXT()}
    )
    _peck(s, 3.0, "left")
    assert not s.step(7.9).reinforced
    out = s.step(8.0)
    assert out.reinforced
    assert out.meta == {"link": "terminal", "operandum": "left"}


def test_entry_by_time_goes_to_the_key_that_time_completed() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FR(5), "right": FT(5)}), {"left": FI(1), "right": FI(1)}
    )
    s.step(0.0)
    assert s.step(5.0).meta["operandum"] == "right"
    assert s.operandum == "right"


def test_entry_by_time_is_not_credited_to_the_key_of_the_response() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FR(5), "right": FT(5)}), {"left": FI(1), "right": FI(1)}
    )
    s.step(0.0)
    assert _peck(s, 5.0, "left").meta["operandum"] == "right"
    assert s.operandum == "right"


def test_entries_that_time_sets_up_on_the_same_step_are_all_made() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FT(5), "centre": FT(5), "right": FT(5)}),
        {"left": FR(1), "centre": FR(1), "right": FR(1)},
    )
    s.step(0.0)
    entered = [s.step(5.0).meta["operandum"]]
    for t in (6.0, 7.0):
        assert _peck(s, t, str(entered[-1])).reinforced
        entered.append(s.step(t + 0.5).meta["operandum"])
    assert entered == ["left", "centre", "right"]


def test_the_entry_of_the_response_goes_before_one_that_waits() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FT(5), "centre": FR(1), "right": FT(5)}),
        {"left": FR(1), "centre": FR(1), "right": FR(1)},
    )
    s.step(0.0)
    assert s.step(5.0).meta["operandum"] == "left"
    _peck(s, 6.0, "left")
    assert _peck(s, 6.5, "centre").meta["operandum"] == "centre"
    _peck(s, 7.0, "centre")
    assert s.step(7.5).meta["operandum"] == "right"
    s.reset()
    assert s.step(0.0).meta == {"link": "initial"}


def test_interval_by_the_clock_is_timed_on_the_clock_of_its_link() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FR(1), "right": FR(1)}),
        {"left": FI(5, timing="by_the_clock"), "right": EXT()},
    )
    _peck(s, 0.0, "left")
    assert _peck(s, 8.0, "left").reinforced  # set up at 5, so 3 s of the next interval are over
    _peck(s, 20.0, "left")
    assert not _peck(s, 21.9, "left").reinforced
    assert _peck(s, 22.0, "left").reinforced


@pytest.mark.parametrize(
    "punishing",
    [
        lambda: Overlay(FI(10), FR(1)),
        lambda: Sidman(3, 5),
        lambda: DiscriminatedAvoidance(3, 5),
        lambda: Escape(3, 5),
        lambda: Alternative(Overlay(FR(2), FR(2)), FR(50)),
    ],
)
def test_punishers_in_a_link_are_rejected(punishing: Callable[[], Schedule]) -> None:
    with pytest.raises(ScheduleConfigError, match="punish"):
        ConcurrentChains(
            Concurrent({"left": punishing(), "right": FR(1)}), {"left": FR(1), "right": FR(1)}
        )
    with pytest.raises(ScheduleConfigError, match="punish"):
        ConcurrentChains(_conc(), {"left": punishing(), "right": FR(1)})


@pytest.mark.parametrize(
    "setting",
    [
        lambda: {"punish": {"left": FR(1)}},
        lambda: {"punish_changeover": FR(1)},
        lambda: {"punish_directional": {("left", "right"): FR(1)}},
    ],
)
def test_punishment_of_the_initial_links_is_rejected(
    setting: Callable[[], dict[str, Any]],
) -> None:
    with pytest.raises(ScheduleConfigError, match="punish"):
        ConcurrentChains(
            Concurrent({"left": FR(1), "right": FR(1)}, **setting()),
            {"left": FR(1), "right": FR(1)},
        )


def test_terminal_schedule_written_in_python() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FR(1), "right": FR(1)}),
        {"left": ProgressiveRatio(lambda i: i + 2), "right": FR(1)},
    )
    food = [t for t in range(1, 9) if _peck(s, float(t), "left").reinforced]
    assert food == [3, 7]  # 1 entry + 2 responses, 1 entry + 3 responses


def test_end_of_the_reinforcer_allows_for_rounding() -> None:
    s = ConcurrentChains(
        Concurrent({"left": FR(1), "right": FR(1)}),
        {"left": FR(1), "right": FR(1)},
        reinforcer_duration=0.2,
    )
    _peck(s, 0.05, "left")
    _peck(s, 0.1, "left")
    assert 0.1 + 0.2 > 0.3  # the end computed in floating point is a little later
    assert _peck(s, 0.3, "left").meta["entry"] is True


@pytest.mark.parametrize("entry", [0.1, 0.2, 0.3, 0.7])
def test_rounding_does_not_turn_a_stopped_clock_back(entry: float) -> None:
    # At 1e9 a float resolves about 1e-7, so the clock stopped at ``entry``
    # cannot be set going again at exactly that reading.
    s = ConcurrentChains(
        Concurrent({"left": FR(1), "right": FR(1)}), {"left": FR(1), "right": FR(1)}
    )
    _peck(s, entry, "left")
    assert _peck(s, 1e9, "left").reinforced
    assert _peck(s, 1e9, "left").meta["entry"] is True


@given(
    gaps=st.lists(st.integers(1, 4000), min_size=1, max_size=60),
    initial=st.integers(1, 20),
    terminal=st.integers(1, 20),
)
def test_with_one_key_it_is_a_chained_schedule(
    gaps: list[int], initial: int, terminal: int
) -> None:
    chains = ConcurrentChains(
        Concurrent({"left": FI(initial), "right": EXT()}),
        {"left": FI(terminal), "right": EXT()},
    )
    chained = Chained([FI(initial), FI(terminal)])
    now = 0
    for gap in gaps:
        now += gap
        t = now / 1000
        a, b = _peck(chains, t, "left"), chained.step(t, ResponseEvent(t))
        assert a.reinforced == b.reinforced
        assert a.meta.get("entry") == b.meta.get("chain_transition")


# One chain of each pair has the schedule in the initial link, the other in the terminal.
LINKS: dict[str, Callable[[], Schedule]] = {
    "FR": lambda: FR(3),
    "VR": lambda: VR(3, seed=1),
    "VI": lambda: VI(6, seed=1),
    "RI": lambda: RI(5, seed=1),
    "FT": lambda: FT(6),
    "VT": lambda: VT(6, seed=1),
    "DRO": lambda: DRO(4),
    "DRL": lambda: DRL(3),
    "LimitedHold": lambda: LimitedHold(FI(5), 3),
    "Alternative": lambda: Alternative(FR(5), FT(6)),
    "Tandem": lambda: Tandem([FR(2), FT(3)]),
}


@pytest.mark.parametrize("place", ["initial", "terminal"])
@pytest.mark.parametrize("name", LINKS)
def test_every_schedule_runs_in_a_link_as_in_a_chained_schedule(name: str, place: str) -> None:
    rng = random.Random(7)
    for _ in range(20):
        links = [LINKS[name](), FR(2)] if place == "initial" else [FR(2), LINKS[name]()]
        twins = [LINKS[name](), FR(2)] if place == "initial" else [FR(2), LINKS[name]()]
        chains = ConcurrentChains(
            Concurrent({"left": links[0], "right": EXT()}), {"left": links[1], "right": EXT()}
        )
        chained = Chained(twins)
        now = 0.0
        for step in range(150):
            now += rng.choice([0.25, 0.5, 1.0, 2.5, 7.0]) if step else 0.0
            pecks = rng.random() < 0.6
            a = chains.step(now, ResponseEvent(now, "left") if pecks else None)
            b = chained.step(now, ResponseEvent(now) if pecks else None)
            assert (a.reinforced, a.reinforcer) == (b.reinforced, b.reinforcer), now


# --- The conditions of Fantino (1969) ----------------------------------------

# (left initial, left terminal, right initial, right terminal), VI in seconds.
FANTINO_1969 = {
    "unequal": (30.0, 90.0, 90.0, 30.0),
    "equal 40": (40.0, 30.0, 40.0, 90.0),
    "equal 120": (120.0, 90.0, 120.0, 30.0),
    "equal 600": (600.0, 30.0, 600.0, 90.0),
}


def _fantino(condition: str, seed: int) -> ConcurrentChains:
    il, tl, ir, tr = FANTINO_1969[condition]
    return ConcurrentChains(
        Concurrent({"left": VI(il, seed=seed), "right": VI(ir, seed=seed + 1)}),
        {"left": VI(tl, seed=seed + 2), "right": VI(tr, seed=seed + 3)},
        reinforcer_duration=4.0,
    )


def _session(s: ConcurrentChains, reinforcers: int) -> list[tuple[float, str]]:
    """One peck per second, left and right in turn; the key and time of each food."""
    food: list[tuple[float, str]] = []
    second = 0
    while len(food) < reinforcers:
        second += 1
        key = "left" if second % 2 else "right"
        if s.link == "terminal":
            assert s.operandum is not None
            key = s.operandum
        if _peck(s, float(second), key).reinforced:
            food.append((float(second), key))
    return food


@pytest.mark.parametrize("condition", FANTINO_1969)
def test_session_of_fantino_is_the_same_on_every_run(condition: str) -> None:
    s = _fantino(condition, seed=1969)
    first = _session(s, 40)
    s.reset()
    assert _session(s, 40) == first
    assert _session(_fantino(condition, seed=1969), 40) == first


@pytest.mark.parametrize("condition", FANTINO_1969)
def test_entries_follow_the_rates_of_the_initial_links(condition: str) -> None:
    il, _, ir, _ = FANTINO_1969[condition]
    keys = Counter(key for seed in range(5) for _, key in _session(_fantino(condition, seed), 200))
    assert keys["left"] / keys.total() == pytest.approx(ir / (il + ir), abs=0.03)


# --- Errors --------------------------------------------------------------------


def _conc() -> Concurrent:
    return Concurrent({"left": FI(10), "right": FI(10)})


_SHARED = FI(5)


@pytest.mark.parametrize(
    ("initial", "terminal", "kwargs", "message"),
    [
        (FI(10), {"left": FI(5), "right": FI(5)}, {}, "Concurrent"),
        (_conc(), [FI(5), FI(5)], {}, "mapping"),
        (_conc(), {"left": FI(5)}, {}, "operanda"),
        (_conc(), {"left": FI(5), "centre": FI(5)}, {}, "operanda"),
        (_conc(), {"left": FI(5), "right": 5}, {}, "Schedule"),
        (_conc(), {"left": _SHARED, "right": _SHARED}, {}, "distinct"),
        (_conc(), {"left": FI(5), "right": FI(5)}, {"reinforcer_duration": -1}, "duration"),
        (
            _conc(),
            {"left": FI(5), "right": FI(5)},
            {"reinforcer_duration": float("inf")},
            "duration",
        ),
        (_conc(), {"left": FI(5), "right": FI(5)}, {"reinforcer_duration": True}, "duration"),
        (
            _conc(),
            {"left": FI(5, reinforcer_duration=4), "right": FI(5)},
            {},
            "reinforcer_duration of ConcurrentChains",
        ),
        (
            Concurrent({"left": FI(5, reinforcer_duration=4), "right": FI(5)}),
            {"left": FI(5), "right": FI(5)},
            {},
            "reinforcer_duration of ConcurrentChains",
        ),
        (
            _conc(),
            {"left": LimitedHold(FI(5, reinforcer_duration=4), 2), "right": FI(5)},
            {},
            "reinforcer_duration of ConcurrentChains",
        ),
        (_conc(), {"left": _conc(), "right": FI(5)}, {}, "one operandum"),
        (_conc(), {"left": FI(5), "right": FI(5)}, {"reinforcer_duration": "4"}, "duration"),
    ],
)
def test_invalid_arguments_are_rejected(
    initial: Any, terminal: Any, kwargs: dict[str, Any], message: str
) -> None:
    with pytest.raises(ScheduleConfigError, match=message):
        ConcurrentChains(initial, terminal, **kwargs)


def test_a_schedule_already_stepped_is_rejected() -> None:
    used = FI(5)
    used.step(3.0)
    with pytest.raises(ScheduleConfigError, match="already been stepped"):
        ConcurrentChains(_conc(), {"left": used, "right": FI(5)})


@pytest.mark.parametrize("at", [5.0, 12.0, 16.0])
def test_unknown_operandum_is_an_error_in_every_link(at: float) -> None:
    s = _fi_chains(reinforcer_duration=4.0)
    if at > 10:
        _peck(s, 10.0, "left")
    if at > 15:
        _peck(s, 15.0, "left")
    with pytest.raises(ScheduleConfigError, match="centre"):
        _peck(s, at, "centre")


def test_time_must_not_move_backwards() -> None:
    s = _fi_chains()
    _peck(s, 10.0, "left")
    with pytest.raises(ScheduleStateError):
        s.step(9.0)


def test_event_time_must_be_now() -> None:
    with pytest.raises(ScheduleStateError):
        _fi_chains().step(5.0, ResponseEvent(4.0, "left"))


def test_properties() -> None:
    s = _fi_chains(reinforcer_duration=4.0)
    assert set(s.components) == {"left", "right"}
    assert s.initial.components == s.components
    assert set(s.terminal) == {"left", "right"}
    assert s.reinforcer_duration == 4.0
