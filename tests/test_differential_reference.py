"""Differential test: the Python implementation of an earlier commit against the Rust engine.

The schedule classes of this package run on the Rust engine, so inside one
process there is no second implementation to compare the engine with
(``tests/test_differential_rs.py`` checks that the classes and
:func:`contingency.engine.from_spec` give the same steps). This test runs
the Python implementation of the commit in ``tests/differential_reference.txt``
in another process (``tests/differential_ref_runner.py``), feeds both sides
the same random specs and responses and compares every step without
rounding. ``scripts/run_differential.sh`` makes the environment of that
commit and runs both differential tests; CI runs it, here and in
contingency-rs. Without ``DIFFERENTIAL_REFERENCE_PYTHON`` the tests that need the other
process are skipped.

The engine has changed on purpose since that commit (CHANGELOG.md), and in
two places the two sides round differently. There the reference says nothing
about the engine, so :func:`comparable` rewrites a
drawn spec into one that none of the changes touches: every case is
compared, none is dropped. :data:`CHANGES` has one probe per change, a spec
that is not rewritten and on which the two sides still differ. A probe on
which they agree fails: the rewriting is not needed any more. The
conformance fixtures, not this test, pin what the engine does in the places
that are rewritten.

After an intended change of the engine this test fails with the spec and the
step. Add the change to :data:`CHANGES` and to :func:`comparable`.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("contingency_core")

from hypothesis import HealthCheck, event, given, settings  # noqa: E402

from contingency.engine import from_spec  # noqa: E402

from .differential_ref_runner import Observation, run_side  # noqa: E402
from .strategies_spec import SPEC_TYPES_COVERED, Spec, Step, cases_of_type  # noqa: E402
from .test_differential_rs import CI, EXAMPLES, PHASES, first_difference, has_nan  # noqa: E402

pytestmark = pytest.mark.differential

REFERENCE_PYTHON = os.environ.get("DIFFERENTIAL_REFERENCE_PYTHON")
RUNNER = Path(__file__).with_name("differential_ref_runner.py")


# -- the two sides --------------------------------------------------------------


class Reference:
    """The Python implementation of the reference commit, in its own process."""

    def __init__(self, python: str, cwd: Path) -> None:
        # Another directory and no PYTHONPATH: the package of this checkout
        # must not be the one that is imported.
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        self._process = subprocess.Popen(
            [os.path.abspath(python), str(RUNNER)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=cwd,
            env=env,
        )
        self.package = Path(self._read()["package"])

    def _read(self) -> Any:
        assert self._process.stdout is not None
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError(f"the reference process ended (exit {self._process.wait()})")
        return json.loads(line)

    def run(self, spec: Spec, steps: list[Step]) -> list[Observation]:
        assert self._process.stdin is not None
        self._process.stdin.write(json.dumps({"spec": spec, "steps": steps}) + "\n")
        self._process.stdin.flush()
        return [tuple(o) for o in self._read()]

    def close(self) -> None:
        self._process.communicate()


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Reference]:
    if not REFERENCE_PYTHON:
        pytest.skip("DIFFERENTIAL_REFERENCE_PYTHON is not set (see the module docstring)")
    ref = Reference(REFERENCE_PYTHON, tmp_path_factory.mktemp("reference"))
    yield ref
    ref.close()


def run_engine(spec: Spec, steps: list[Step]) -> list[Observation]:
    return run_side(lambda: from_spec(spec), steps)


def same_meta(
    old: list[Observation], new: list[Observation]
) -> tuple[list[Observation], list[Observation]]:
    """Both sides without the two ``meta`` keys that only one of them has.

    The reference copies the ``meta`` of the schedule of a trial's outcome
    as ``inner_meta``; the engine names the component of ``Concurrent`` that
    reinforced as ``operandum`` where the reference has no such key.
    """
    a, b = list(old), list(new)
    for i, (x, y) in enumerate(zip(old, new, strict=False)):
        if x[0] != "ok" or y[0] != "ok":
            break
        mx, my = json.loads(x[3]), json.loads(y[3])
        mx.pop("inner_meta", None)
        if "operandum" not in mx:
            my.pop("operandum", None)
        a[i] = (*x[:3], json.dumps(mx, sort_keys=True))
        b[i] = (*y[:3], json.dumps(my, sort_keys=True))
    return a, b


# -- specs that no change touches ---------------------------------------------

ANY = SPEC_TYPES_COVERED
# Types the reference does not have, and types that decide differently now.
NEW_TYPES = frozenset({"DeltaP", "ProbabilisticReversal"})
CHANGED_TYPES = frozenset({"InterlockingSchedule"})
# Keys that the reference ignores.
NEW_KEYS = {"MatchingToSample": {"retention_interval"}, "GoNoGo": {"miss"}}

# Nothing in these depends on the time.
TIMELESS = frozenset(
    {
        "FR",
        "CRF",
        "EXT",
        "VR",
        "RR",
        "ProgressiveRatio",
        "Lag",
        "Alternative",
        "Conjunctive",
        "SecondOrder",
        "Tandem",
        "Chained",
        "Mixed",
        "Multiple",
        "Overlay",
        "ResponseCost",
    }
)
# These start again at a reinforcer as they started at first.
RESTARTED_ALIKE = frozenset({"FR", "CRF", "EXT"})
# These reinforce only on a response.
ON_RESPONSE = TIMELESS | {"FI", "VI", "RI", "LimitedHold", "DRL", "DRH", "Percentile"}

# What a component may be, by the compound it is in.
COMPONENTS = {
    "Tandem": TIMELESS,
    "Chained": TIMELESS,
    "Mixed": TIMELESS,
    "Multiple": TIMELESS,
    "Alternative": RESTARTED_ALIKE,
    "Conjunctive": RESTARTED_ALIKE,
    "SecondOrder": RESTARTED_ALIKE,
    "Concurrent": ON_RESPONSE,
    "GoNoGo": TIMELESS,
    "Timeout": TIMELESS,
}
RESPONSE_FORM = {"FT": "FI", "VT": "VI", "RT": "RI", "DRO": "DRL"}


def comparable(spec: Spec, allowed: frozenset[str] = ANY) -> Spec:
    """``spec`` with everything that a change in :data:`CHANGES` touches replaced."""
    kind, params = spec["type"], dict(spec["params"])
    if kind not in allowed or kind in NEW_TYPES | CHANGED_TYPES:
        form = RESPONSE_FORM.get(kind)
        if form not in allowed or form is None:
            return {"type": "FR", "params": {"n": 1 + len(json.dumps(spec)) % 6}}
        kind = form
        params.pop("dro_type", None)
    if kind == "ProgressiveRatio" and params["step"] == "richardson_roberts":
        params = {"step": "arithmetic"}
    for key in NEW_KEYS.get(kind, ()):
        params.pop(key, None)
    inside = allowed & COMPONENTS.get(kind, ANY)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "type" in node and "params" in node:
                return comparable(node, inside)
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    params = walk(params)
    if kind == "Concurrent":
        params.pop("frco", None)
    if kind == "ResponseCost":
        params.pop("initial_balance", None)
    if kind == "Interpolate":
        # No drawn step falls on the edge of a probe window then.
        params["first_probe_at"] = params.get("first_probe_at", params["interval"]) + 1 / 7919
    if kind == "Conjunctive":
        params["second"] = {"type": "CRF", "params": {}}
    return {"type": kind, "params": params}


# -- the changes ----------------------------------------------------------------


@dataclass(frozen=True)
class Change:
    key: str
    reason: str
    probe: tuple[Spec, list[Step]]


def _spec(kind: str, **params: Any) -> Spec:
    return {"type": kind, "params": params}


def _responses(n: int, *operanda: str) -> list[Step]:
    """One response per second from 1 s, on ``operanda`` in turn."""
    names = operanda or ("main",)
    return [(float(i + 1), names[i % len(names)], False) for i in range(n)]


def _ticks(n: int) -> list[Step]:
    return [(float(i + 1), None, False) for i in range(n)]


GO_NOGO_RESPONSES = (
    21.25,
    22.53125,
    23.53125,
    24.630140905907624,
    25.731952198516726,
    27.49506200930104,
    30.50983829837197,
    31.697539454609103,
    33.02952309542215,
    34.05146639770929,
    35.05146639770929,
    36.05146639770929,
    37.97944188859305,
    41.045101925268206,
    44.44430192686986,
    49.899864956178355,
    50.57683051847468,
    56.720294327439085,
)

CHANGES: tuple[Change, ...] = (
    Change(
        "delta-p",
        "DeltaP is newer than the reference",
        (_spec("DeltaP", interval=2.0, p_r=0.5, p_nor=0.5, seed=1), _responses(3)),
    ),
    Change(
        "probabilistic-reversal",
        "ProbabilisticReversal is newer than the reference",
        (
            _spec(
                "ProbabilisticReversal",
                iti=1.0,
                high_probability=0.8,
                low_probability=0.2,
                criterion=2,
                seed=1,
            ),
            _responses(3, "left"),
        ),
    ),
    Change(
        "retention-interval",
        "the reference ignores the retention_interval of MatchingToSample",
        (_spec("MatchingToSample", n_comparisons=2, retention_interval=2.0, seed=1), _ticks(4)),
    ),
    Change(
        "miss",
        "the reference ignores the miss of GoNoGo",
        (
            _spec(
                "GoNoGo",
                go_probability=0.98,
                response_window=1.5,
                iti=1.0,
                miss=_spec("FT", interval=0.1),
                seed=1,
            ),
            _ticks(12),
        ),
    ),
    Change(
        "interlocking-comparison",
        "the requirement is the ceiling of R0 * (1 - t / T), not its whole part "
        "(Berryman & Nevin, 1962)",
        (
            _spec("InterlockingSchedule", initial_ratio=10, decay_time=10.0),
            [(0.0, None, False), (7.4, "main", False), (7.5, "main", False)],
        ),
    ),
    Change(
        "richardson-roberts-values",
        "the values follow the equation, not a table (Richardson & Roberts, 1996)",
        (_spec("ProgressiveRatio", step="richardson_roberts"), _responses(60)),
    ),
    Change(
        "component-clock-from-transition",
        "the clock of a component of Tandem, Chained, Mixed and Multiple starts at the "
        "transition, not at the next step (Ferster & Skinner, 1957)",
        (
            _spec("Tandem", components=[_spec("FR", n=3), _spec("FI", interval=5.0)]),
            [(t, "main", False) for t in (0.0, 1.0, 2.0, 3.0, 6.0, 7.5, 8.5)],
        ),
    ),
    Change(
        "interval-from-reinforcer",
        "an interval in Alternative, Conjunctive and the unit of SecondOrder is timed from "
        "the last reinforcer, not from the start of the session",
        (
            _spec("Alternative", first=_spec("FR", n=5), second=_spec("FI", interval=2.0)),
            _responses(8),
        ),
    ),
    Change(
        "series-goes-on",
        "VR, RR, VT and RT there go on with their series after a reinforcer",
        (
            _spec("SecondOrder", overall=_spec("FR", n=2), unit=_spec("VR", mean=5.0, seed=1)),
            _responses(60),
        ),
    ),
    Change(
        "progressive-ratio-goes-on",
        "ProgressiveRatio there keeps the requirement it has reached",
        (
            _spec(
                "Alternative",
                first=_spec("ProgressiveRatio", step="arithmetic", start=1, step_size=5),
                second=_spec("EXT"),
            ),
            _responses(4),
        ),
    ),
    Change(
        "conjunctive-holds",
        "Conjunctive keeps a requirement that has been met until the reinforcer",
        (_spec("Conjunctive", first=_spec("FR", n=3), second=_spec("FR", n=5)), _responses(10)),
    ),
    Change(
        "concurrent-same-step",
        "Concurrent delivers every reinforcer that falls on one step, one per step",
        (
            _spec(
                "Concurrent",
                components={"left": _spec("FT", interval=5.0), "right": _spec("FT", interval=5.0)},
            ),
            _ticks(8),
        ),
    ),
    Change(
        "frco-per-operandum",
        "the run of responses that FRCO asks for is counted on one operandum",
        (
            _spec(
                "Concurrent",
                components={k: _spec("CRF") for k in ("left", "right", "center")},
                cod=2.0,
                frco=2,
            ),
            _responses(6, "left", "right", "center"),
        ),
    ),
    Change(
        "frco-before-reinforcement",
        "the responses before the FRCO-th one after a switch are not reinforced "
        "(Dreyfus et al., 1993)",
        (
            _spec("Concurrent", components={k: _spec("CRF") for k in ("left", "right")}, frco=3),
            [(t, k, False) for t, k in ((1.0, "left"), (2.0, "right"), (3.0, "right"))],
        ),
    ),
    Change(
        "response-cost-below-the-cost",
        "a response that the balance does not cover reaches the inner schedule (Weiner, 1962)",
        (
            _spec("ResponseCost", inner=_spec("CRF"), amount=1.0, initial_balance=0.0),
            _responses(1),
        ),
    ),
    Change(
        "timeout-stops-the-clock",
        "the clock of the schedule inside Timeout stands still during the timeout "
        "(Ferster & Skinner, 1957)",
        (_spec("Timeout", inner=_spec("FI", interval=3.0), duration=5.0), _responses(12)),
    ),
    Change(
        "probe-window-edge",
        "a step on the edge of a probe window of Interpolate is put on either side of it by "
        "the rounding of a division, which the two sides do not do in the same way",
        (
            _spec(
                "Interpolate",
                base=_spec("EXT"),
                probe=_spec("EXT"),
                interval=0.3,
                probe_duration=0.1,
            ),
            [(0.3 * i, None, False) for i in range(40)],
        ),
    ),
    Change(
        "go-nogo-trial-end",
        "the end of a GoNoGo trial, the time of the reinforcer of its correct_nogo_schedule, "
        "can differ in the last digit when one step passes several trials",
        (
            _spec(
                "GoNoGo",
                response_window=1.9657419576690813,
                iti=0.5,
                correct_nogo_schedule=_spec("FT", interval=0.5),
                seed=0,
            ),
            [(t, "main", False) for t in GO_NOGO_RESPONSES] + [(64.72029432743909, None, False)],
        ),
    ),
)


# -- the tests ------------------------------------------------------------------

TYPES = sorted(SPEC_TYPES_COVERED - NEW_TYPES - CHANGED_TYPES)
PER_TYPE = max(5, -(-EXAMPLES // len(TYPES)))


def check_case(reference: Reference, spec: Spec, steps: list[Step]) -> list[Observation]:
    """Fail unless both sides agree; the observations they agree on."""
    old, new = same_meta(reference.run(spec, steps), run_engine(spec, steps))
    assert not has_nan(old + new), f"NaN in output for {json.dumps(spec)}"
    diff = first_difference(old, new)
    assert diff is None, (
        f"the reference and the Rust engine differ at step {diff.index} ({diff.item})\n"
        f"spec={json.dumps(spec)}\nsteps={json.dumps(steps[: diff.index + 1])}\n"
        f"reference={diff.python}\nengine={diff.rust}"
    )
    return new


@pytest.mark.parametrize("outer", TYPES)
def test_the_engine_agrees_with_the_reference(
    reference: Reference, outer: str, record_property: Callable[[str, int], None]
) -> None:
    cases = 0

    @settings(
        max_examples=PER_TYPE,
        deadline=None,
        database=None,
        derandomize=CI,
        phases=PHASES,
        suppress_health_check=[
            HealthCheck.too_slow,
            HealthCheck.filter_too_much,
            HealthCheck.data_too_large,
        ],
    )
    @given(cases_of_type(outer))
    def run(case: tuple[Spec, list[Step]]) -> None:
        nonlocal cases
        cases += 1
        spec, steps = case
        seen = check_case(reference, comparable(spec), steps)
        event("reinforced" if any(o[0] == "ok" and o[1] for o in seen) else "no reinforcement")
        if seen[-1][0] != "ok":
            event("exception")

    run()
    record_property("cases", cases)  # read by scripts/run_differential.sh


@pytest.mark.parametrize("change", CHANGES, ids=lambda c: c.key)
def test_the_change_is_still_there(reference: Reference, change: Change) -> None:
    """The sides differ on the probe, and agree on what :func:`comparable` makes of it."""
    spec, steps = change.probe
    old, new = same_meta(reference.run(spec, steps), run_engine(spec, steps))
    assert first_difference(old, new) is not None, (
        f"the sides agree now, so comparable() need not avoid this: {change.reason}"
    )
    rewritten = comparable(spec)
    assert rewritten != spec
    check_case(reference, rewritten, steps)


def test_the_meta_keys_of_one_side(reference: Reference) -> None:
    """What :func:`same_meta` drops is there, on the side it is dropped from."""
    chain = _spec("Chained", components=[_spec("CRF"), _spec("CRF")])
    trial = _spec(
        "MatchingToSample", n_comparisons=2, sample_duration=0.0, consequence=chain, seed=1
    )
    steps: list[Step] = [(float(i + 1), f"choice_{i % 2}", False) for i in range(20)]
    conc = _spec("Concurrent", components={"left": _spec("FR", n=1), "right": _spec("EXT")})

    def keys(observations: list[Observation]) -> set[str]:
        return {k for o in observations if o[0] == "ok" for k in json.loads(o[3])}

    assert "inner_meta" in keys(reference.run(trial, steps))
    assert "inner_meta" not in keys(run_engine(trial, steps))
    assert "operandum" not in keys(reference.run(conc, _responses(3, "left")))
    assert "operandum" in keys(run_engine(conc, _responses(3, "left")))


def test_the_reference_is_another_package(reference: Reference) -> None:
    """The process runs its own copy, whose schedule classes have a Python implementation."""
    import contingency

    assert contingency.__file__ is not None
    assert reference.package.resolve() != Path(contingency.__file__).resolve()
    source = (reference.package.parent / "schedules" / "ratio.py").read_text(encoding="utf-8")
    assert "_rust is None" in source or "_rust is not None" in source


def test_comparable_leaves_a_single_schedule_alone() -> None:
    spec = _spec("VI", mean_interval=30.0, n_intervals=12, seed=1)
    assert comparable(spec) == spec


def test_comparable_keeps_concurrent_vi_vi_with_a_changeover_delay() -> None:
    spec = _spec(
        "Concurrent",
        components={
            "left": _spec("VI", mean_interval=30.0, seed=1),
            "right": _spec("VI", mean_interval=60.0, seed=2),
        },
        cod=2.0,
    )
    assert comparable(spec) == spec
