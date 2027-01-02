"""``default_seed``: a seed for the draws the schedule gives no seed for."""

from __future__ import annotations

import pytest
from contingency_dsl import parse
from contingency_dsl.annotations.temporal.extension import TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry

from contingency import from_dsl, to_spec
from contingency.bridge import draws_without_seed
from contingency.entities import ResponseEvent
from contingency.errors import ScheduleConfigError

_REGISTRY = ExtensionRegistry.build(TemporalExtension())


def _parse(source: str):
    return parse(source, extensions=_REGISTRY)


def _reinforced(schedule, operanda=("main",)) -> list[int]:
    return [
        i
        for i in range(1, 800)
        if schedule.step(
            i * 0.5, ResponseEvent(time=i * 0.5, operandum=operanda[i % len(operanda)])
        ).reinforced
    ]


_DRAWING = ["VI 10-s", "RI 10-s", "VR 5", "RR 5", "VT 10-s", "Tand(VI 5-s, VR 3)"]


@pytest.mark.parametrize("engine", ["python", "rust"])
@pytest.mark.parametrize("source", _DRAWING)
def test_equals_an_algorithm_around_the_schedule(source: str, engine: str) -> None:
    written = _parse(f'@algorithm("fleshler-hoffman", seed=7)\n{source}')
    assert to_spec(_parse(source), default_seed=7) == to_spec(written)
    given = from_dsl(_parse(source), engine=engine, default_seed=7)
    assert _reinforced(given) == _reinforced(from_dsl(written, engine=engine))
    assert draws_without_seed(_parse(source))


def test_components_draw_different_values() -> None:
    spec = to_spec(_parse("Conc(VI 10-s, VI 10-s, COD=2-s)"), default_seed=7)
    seeds = [c["params"]["seed"] for c in spec["params"]["components"].values()]
    assert seeds == [7, 8]


def test_a_seed_in_the_schedule_goes_first() -> None:
    seeded = _parse('VI 10-s @algorithm("fleshler-hoffman", seed=3)')
    assert to_spec(seeded, default_seed=7) == to_spec(seeded)
    assert not draws_without_seed(seeded)
    assert draws_without_seed(_parse('VI 10-s @algorithm("fleshler-hoffman", n=6)'))


@pytest.mark.parametrize("source", ["FR 3", "Conc(FR 3, FI 10-s, COD=0-s)", "EXT"])
def test_a_schedule_without_draws_is_unchanged(source: str) -> None:
    assert to_spec(_parse(source), default_seed=7) == to_spec(_parse(source))
    assert not draws_without_seed(_parse(source))


def test_the_seed_does_not_outlast_the_call() -> None:
    from_dsl(_parse("VI 10-s"), default_seed=7)
    assert to_spec(_parse("VI 10-s"))["params"].get("seed") is None


@pytest.mark.parametrize("seed", [-1, 2**63, 1.0, True])
def test_a_seed_out_of_range_is_refused(seed) -> None:
    with pytest.raises(ScheduleConfigError, match="default_seed"):
        from_dsl(_parse("FR 3"), default_seed=seed)
