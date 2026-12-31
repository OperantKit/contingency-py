"""Tests for the Conjunctive (CONJ, AND) compound schedule.

A conjunctive schedule reinforces when BOTH component schedules have
been satisfied since the preceding reinforcement, in either order.
Contrast with :class:`Alternative` (OR).

References
----------
Herrnstein, R. J., & Morse, W. H. (1958). A conjunctive schedule of
reinforcement. *Journal of the Experimental Analysis of Behavior,
1*(1), 15-24. https://doi.org/10.1901/jeab.1958.1-15
"""

from __future__ import annotations

import pytest

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError, ScheduleStateError
from contingency.interfaces import Schedule
from contingency.schedules import FI, FR, FT, Conjunctive


def _respond(s: Schedule, now: float) -> Outcome:
    return s.step(now, ResponseEvent(time=now))


class TestProtocolCompliance:
    def test_conjunctive_satisfies_schedule_protocol(self) -> None:
        assert isinstance(Conjunctive(FR(3), FI(5.0)), Schedule)


class TestConstruction:
    def test_accepts_two_schedule_components(self) -> None:
        conj = Conjunctive(FR(3), FI(5.0))
        assert isinstance(conj, Schedule)

    def test_component_properties_expose_originals(self) -> None:
        first = FR(3)
        second = FI(5.0)
        conj = Conjunctive(first, second)
        assert conj.first is first
        assert conj.second is second

    def test_rejects_non_schedule_first_component(self) -> None:
        with pytest.raises(ScheduleConfigError):
            Conjunctive("not a schedule", FI(5.0))  # type: ignore[arg-type]

    def test_rejects_non_schedule_second_component(self) -> None:
        with pytest.raises(ScheduleConfigError):
            Conjunctive(FR(3), 42)  # type: ignore[arg-type]

    def test_rejects_both_non_schedule(self) -> None:
        with pytest.raises(ScheduleConfigError):
            Conjunctive(None, None)  # type: ignore[arg-type]


class TestFRFI:
    def test_no_reinforcement_until_both_criteria_met(self) -> None:
        """Conj(FR3, FI5): nothing before 3 responses AND 5 s elapsed."""
        conj = Conjunctive(FR(3), FI(5.0))
        # Anchor FI clock.
        conj.step(0.0)
        # Three responses quickly — FR3 would fire, but FI5 hasn't elapsed.
        for t in (1.0, 2.0, 3.0):
            out = _respond(conj, t)
            assert out.reinforced is False

    def test_reinforces_when_both_fire_same_step(self) -> None:
        """Conj(FR3, FI5): the 3rd response at t=5 s meets both → reinforced."""
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(0.0)
        # Two responses during the FI interval — FR counts to 2 but does
        # not reinforce; FI does not reinforce (interval not yet elapsed).
        _respond(conj, 1.0)
        _respond(conj, 2.0)
        # Third response at t=5.0: FR fires on response 3 AND FI fires
        # (5.0 >= arm_time). Both reinforced → Conj reinforces.
        out = _respond(conj, 5.0)
        assert out.reinforced is True
        assert out.reinforcer is not None
        assert out.reinforcer.time == 5.0
        assert out.meta.get("conjunctive") is True

    def test_does_not_reinforce_when_only_fi_fires(self) -> None:
        """A plain step after FI elapses with no response → no FR satisfaction."""
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(0.0)
        # No responses; FI can't fire without a response either, but a
        # plain tick past 5 s certainly does not produce reinforcement.
        out = conj.step(6.0)
        assert out.reinforced is False


class TestHeldRequirements:
    """Requirements met on different steps are held until the reinforcer."""

    def test_fr3_fi5_one_response_per_second_reinforces_at_5s(self) -> None:
        """Herrnstein & Morse (1958, p. 15): after t and n - 1 responses."""
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(0.0)
        got = [t for t in range(1, 8) if _respond(conj, float(t)).reinforced]
        assert got == [5]

    def test_fr3_fi5_reinforces_every_5s(self) -> None:
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(0.0)
        got = [t for t in range(1, 31) if _respond(conj, float(t)).reinforced]
        assert got == [5, 10, 15, 20, 25, 30]

    def test_interval_met_first_waits_for_the_ratio(self) -> None:
        """Herrnstein & Morse (1958, p. 16): via the ratio component."""
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(0.0)
        got = [t for t in (6.0, 7.0, 8.0, 9.0) if _respond(conj, t).reinforced]
        assert got == [8.0]

    def test_two_ratios_are_a_ratio_of_the_larger(self) -> None:
        conj = Conjunctive(FR(3), FR(5))
        got = [t for t in range(1, 16) if _respond(conj, float(t)).reinforced]
        assert got == [5, 10, 15]

    def test_time_component_met_last_reinforces_without_a_response(self) -> None:
        """Zeiler (1976): with the responses made, food as soon as the time elapsed."""
        conj = Conjunctive(FR(3), FT(5.0))
        conj.step(0.0)
        got = []
        for cycle in range(3):
            start = 5.0 * cycle
            for t in (start + 1.0, start + 2.0, start + 3.0):
                assert _respond(conj, t).reinforced is False
            assert conj.step(start + 4.0).reinforced is False
            out = conj.step(start + 5.0)
            assert out.meta.get("conjunctive") is True
            got.append(out.reinforcer.time if out.reinforcer else None)
        # The time of every cycle is counted from the reinforcer before it.
        assert got == [5.0, 10.0, 15.0]


def _reinforced_times(conj: Schedule, steps: list[tuple[float, bool]]) -> list[float]:
    got = []
    for now, responded in steps:
        out = _respond(conj, now) if responded else conj.step(now)
        if out.reinforced:
            got.append(now)
    return got


class TestNesting:
    """The way the components are grouped does not change the schedule."""

    def test_three_ratios_in_either_grouping(self) -> None:
        steps = [(float(t), True) for t in range(1, 21)]
        left = Conjunctive(Conjunctive(FR(2), FR(3)), FR(5))
        right = Conjunctive(FR(2), Conjunctive(FR(3), FR(5)))
        assert _reinforced_times(left, steps) == [5.0, 10.0, 15.0, 20.0]
        assert _reinforced_times(right, steps) == [5.0, 10.0, 15.0, 20.0]

    def test_a_time_component_in_either_grouping(self) -> None:
        # One response every 2 s, a tick in between: 4 responses take 7 s,
        # the 3 s of the FT are met first.
        steps = [(0.0, False)] + [(t / 2, t % 4 == 2) for t in range(1, 49)]
        left = Conjunctive(Conjunctive(FR(2), FT(3.0)), FR(4))
        right = Conjunctive(FR(2), Conjunctive(FT(3.0), FR(4)))
        flat = _reinforced_times(left, steps)
        assert flat == _reinforced_times(right, steps)
        assert flat == [7.0, 15.0, 23.0]

    def test_a_time_component_met_last_in_either_grouping(self) -> None:
        # Three responses at the start of every 5 s, a tick every 0.5 s:
        # the FT is met last, on a tick, timed from the reinforcer before it.
        steps = [(t / 2, t % 2 == 0 and (t // 2) % 5 in (1, 2, 3)) for t in range(31)]
        left = Conjunctive(Conjunctive(FR(2), FT(5.0)), FR(3))
        right = Conjunctive(FR(2), Conjunctive(FT(5.0), FR(3)))
        flat = _reinforced_times(left, steps)
        assert flat == _reinforced_times(right, steps)
        assert flat == [5.0, 10.0, 15.0]


class TestFRFT:
    def test_fr_alone_firing_is_suppressed(self) -> None:
        """Conj(FR3, FT5): FR met on response 3 before FT elapses → not yet."""
        conj = Conjunctive(FR(3), FT(5.0))
        conj.step(0.0)
        _respond(conj, 1.0)
        _respond(conj, 2.0)
        out = _respond(conj, 3.0)
        # FR met and held, FT not yet → no reinforcement.
        assert out.reinforced is False

    def test_ft_alone_firing_is_suppressed(self) -> None:
        """Conj(FR10, FT1): FT elapses, but FR not met → not yet."""
        conj = Conjunctive(FR(10), FT(1.0))
        conj.step(0.0)
        out = _respond(conj, 1.0)
        # FT would fire (1.0 s elapsed), FR has only 1 response < 10.
        assert out.reinforced is False


class TestResetSemantics:
    def test_both_components_reset_after_joint_win(self) -> None:
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(0.0)
        _respond(conj, 1.0)
        _respond(conj, 2.0)
        win = _respond(conj, 5.0)
        assert win.reinforced is True

        # After a win, FR's counter is cleared; we need 3 new responses
        # AND a fresh FI interval.
        out = _respond(conj, 6.0)
        assert out.reinforced is False
        out = _respond(conj, 7.0)
        assert out.reinforced is False
        # Third new response at t=11.0: FR=3 AND FI elapsed (5.0+5.0=10.0).
        out = _respond(conj, 11.0)
        assert out.reinforced is True

    def test_explicit_reset_clears_internal_state(self) -> None:
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(0.0)
        _respond(conj, 1.0)
        _respond(conj, 2.0)

        conj.reset()

        # After reset, monotonic-time bookkeeping is cleared — a step at
        # a time earlier than the previous one should not raise.
        conj.step(0.0)
        _respond(conj, 1.0)
        _respond(conj, 2.0)
        # Third response at t=5.0: both fire.
        out = _respond(conj, 5.0)
        assert out.reinforced is True


class TestEventForwarding:
    def test_event_forwarded_to_both_components(self) -> None:
        """Each unsatisfied component sees every response."""
        # FR on both sides: both counters reach 3 on the same response.
        conj = Conjunctive(FR(3), FR(3))
        _respond(conj, 1.0)
        _respond(conj, 2.0)
        out = _respond(conj, 3.0)
        # Both FRs are met on the 3rd response.
        assert out.reinforced is True


class TestStateErrors:
    def test_non_monotonic_now_raises(self) -> None:
        conj = Conjunctive(FR(3), FI(5.0))
        conj.step(1.0)
        with pytest.raises(ScheduleStateError, match="monotonic"):
            conj.step(0.5)

    def test_event_time_mismatch_raises(self) -> None:
        conj = Conjunctive(FR(3), FI(5.0))
        with pytest.raises(ScheduleStateError, match="event.time"):
            conj.step(1.0, ResponseEvent(time=2.0))


class TestMeta:
    def test_reinforced_outcome_has_conjunctive_flag(self) -> None:
        conj = Conjunctive(FR(1), FR(1))
        out = _respond(conj, 1.0)
        assert out.reinforced is True
        assert out.meta.get("conjunctive") is True

    def test_non_reinforced_outcome_has_empty_meta(self) -> None:
        conj = Conjunctive(FR(3), FI(5.0))
        out = conj.step(0.0)
        assert out.reinforced is False
        assert "conjunctive" not in out.meta


class TestChainingConjunctives:
    def test_three_component_conjunctive_via_nesting(self) -> None:
        """Conj(Conj(FR1, FR1), FR1): all three are met by the first response."""
        conj = Conjunctive(Conjunctive(FR(1), FR(1)), FR(1))
        out = _respond(conj, 1.0)
        # The first response meets all three FR(1)s.
        assert out.reinforced is True
