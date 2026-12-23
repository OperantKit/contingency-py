"""The Rust engine draws the values of the running Python's ``random.Random``.

The seeded conformance fixtures hold values recorded once. These tests
compute the expected values with the interpreter that runs them, so they
also check the Python versions the fixtures were not recorded on. Python
documents only the ``random()`` sequence under the compatible seeder as
stable across versions; ``randrange``, ``shuffle``, ``expovariate`` and
``getrandbits`` may change.

``contingency_core`` does not expose its generator, so each value is read
through a schedule that draws it:

================================  =============================================
``random.Random`` call            read through
================================  =============================================
``random()``                      ``RR``: a response is reinforced if the draw
                                  is below the probability
``expovariate(1 / mean)``         ``RT``: the time of the next reinforcer
``getrandbits(64)``               ``VI``: the seed that shuffles each cycle
``randrange(0, 2**31 - 1)``       ``VR``: the seed that shuffles each cycle
``randrange(n)``                  ``MatchingToSample``: the correct operandum
``shuffle(x)``                    ``MatchingToSample`` with one trial type: the
                                  positions of the comparisons
================================  =============================================

``random()`` and the first ``expovariate`` of a seed are compared to the last
bit, the later ``expovariate`` draws to 1e-6. The seeds drawn with
``getrandbits(64)`` and ``randrange(0, 2**31 - 1)`` are compared through the
order they give the cycle, not as numbers.
"""

from __future__ import annotations

import math
import random

import pytest

from contingency.entities import ResponseEvent
from contingency.helpers.fleshler_hoffman import generate_intervals, generate_ratios
from contingency.interfaces import Schedule
from contingency.schedules import RR, RT, VI, VR, MatchingToSample, TrialType

core = pytest.importorskip("contingency_core")

# One- and two-word seeds, with both sides of the 32-bit boundary and the
# largest seed the engine takes.
SEEDS = [0, 1, 7, 42, 2**32 - 1, 2**32, 2**63 + 1, 2**64 - 1]

# The time comparisons of the engine allow 1e-9. Beyond this time that is below
# half the spacing of floats, so adding it changes nothing.
EXACT_FROM = 2.0**25
LONG_MEAN = 1e12

each_seed = pytest.mark.parametrize("seed", SEEDS)


def _respond(schedule: Schedule, now: float) -> bool:
    return schedule.step(now, ResponseEvent(time=now)).reinforced


@each_seed
def test_random(seed: int) -> None:
    # Built with the engine's own constructor: the class ``RR`` hands its
    # probability over as JSON text, which can change the last bit.
    rng = random.Random(seed)
    for i in range(50):
        value = rng.random()
        # The draw is below the next float up from it, and not below itself.
        for probability, expected in ((value, False), (math.nextafter(value, 1.0), True)):
            schedule = core.Schedule.rr(probability, seed=seed)
            for t in range(i + 1):
                outcome = schedule.step(float(t), core.ResponseEvent(float(t)))
            assert outcome.reinforced is expected, f"draw {i}"


@each_seed
def test_random_past_the_first_state_update(seed: int) -> None:
    # random() takes two of the 624 words the generator makes at a time.
    rng = random.Random(seed)
    schedule = RR(0.5, seed=seed)
    observed = [_respond(schedule, float(t)) for t in range(1000)]
    assert observed == [rng.random() < 0.5 for _ in range(1000)]


def test_first_expovariate() -> None:
    for seed in [*SEEDS, *range(1000)]:
        due = random.Random(seed).expovariate(1.0 / LONG_MEAN)
        assert due > EXACT_FROM
        for now, expected in ((math.nextafter(due, 0.0), False), (due, True)):
            schedule = RT(LONG_MEAN, seed=seed)
            schedule.step(0.0)  # starts the clock
            assert schedule.step(now).reinforced is expected, f"seed {seed}"


@each_seed
def test_expovariate(seed: int) -> None:
    rng = random.Random(seed)
    schedule = RT(100.0, seed=seed)
    now = 0.0
    schedule.step(now)
    for i in range(200):
        due = now + rng.expovariate(1.0 / 100.0)
        if due - 1e-6 > now:
            assert not schedule.step(due - 1e-6).reinforced, f"interval {i} is shorter"
        now = due + 1e-6
        assert schedule.step(now).reinforced, f"interval {i} is longer"


@each_seed
def test_getrandbits_64(seed: int) -> None:
    rng = random.Random(seed)
    expected = [
        interval
        for _ in range(4)
        for interval in generate_intervals(100.0, 12, seed=rng.getrandbits(64))
    ]
    schedule = VI(100.0, 12, seed=seed)
    now = 0.0
    for i, interval in enumerate(expected):
        due = now + interval
        assert not _respond(schedule, due - 1e-6), f"interval {i} is shorter"
        now = due + 1e-6
        assert _respond(schedule, now), f"interval {i} is longer"


@each_seed
def test_randrange_of_a_31_bit_range(seed: int) -> None:
    rng = random.Random(seed)
    expected = [
        ratio
        for _ in range(4)
        for ratio in generate_ratios(20, 12, seed=rng.randrange(0, 2**31 - 1))
    ]
    schedule = VR(20, 12, seed=seed)
    observed = []
    count = 0
    for t in range(sum(expected)):
        count += 1
        if _respond(schedule, float(t)):
            observed.append(count)
            count = 0
    assert observed == expected


# Powers of two and their neighbours: the number of bits drawn, and how often
# a draw is rejected, change there.
@pytest.mark.parametrize("n", [2, 3, 4, 5, 7, 8, 9, 1000, 1024, 1025])
@each_seed
def test_randrange(seed: int, n: int) -> None:
    rng = random.Random(seed)
    schedule = MatchingToSample(n, sample_duration=0, choice_timeout=5, iti=1, seed=seed)
    observed = []
    for t in range(50):
        schedule.step(float(t))
        observed.append(schedule.correct_operandum)
        schedule.step(float(t), ResponseEvent(time=float(t), operandum="choice_0"))
    assert observed == [f"choice_{rng.randrange(n)}" for _ in range(50)]


@pytest.mark.parametrize("n", [2, 3, 8, 50])
@each_seed
def test_shuffle(seed: int, n: int) -> None:
    rng = random.Random(seed)
    items = tuple(f"B{i}" for i in range(n))
    schedule = MatchingToSample(
        n,
        sample_duration=0,
        choice_timeout=5,
        iti=1,
        seed=seed,
        trial_types=[TrialType(sample="A", comparisons=items, correct="B0")],
    )
    for t in range(20):
        schedule.step(float(t))
        expected = list(items)
        rng.shuffle(expected)
        assert schedule.current_comparisons == tuple(expected), f"trial {t}"
        schedule.step(float(t), ResponseEvent(time=float(t), operandum="choice_0"))
