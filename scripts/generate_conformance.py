"""Generate the cross-language conformance corpus.

Runs each fixture's event sequence against the Python runtime and
captures the produced Outcomes as the authoritative expectation.
Re-running this script must produce byte-identical JSON, so:

- Use ``json.dump(..., indent=2)`` with every object's keys sorted, except
  the keys of a ``components`` object, which keep the order they are
  written in (it decides which ``Concurrent`` component wins a tie).
- Round floats to a fixed number of digits when writing to JSON so
  platform float formatting does not cause diffs.
- Use only JSON-primitive meta values (bool/int/str).

Usage::

    .venv/bin/python scripts/generate_conformance.py
    .venv/bin/python scripts/generate_conformance.py --check

``--check`` writes nothing and exits 1 if a committed fixture or the
index differs from what the script would write, or a fixture outside
``respondent/`` and ``dsl/`` is not one the script writes.

Writes ``conformance/**/*.json`` and ``conformance-index.json``. The
generated files are the authoritative conformance corpus and are
committed to the repository. The spec-to-schedule mapping lives in
:mod:`contingency.conformance.spec`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contingency.conformance import is_stochastic
from contingency.conformance.spec import build_schedule_from_spec
from contingency.entities import Outcome, ResponseEvent

__all__ = ["build_schedule_from_spec", "define_fixtures", "main"]

ROOT = Path(__file__).resolve().parents[1]
CONFORMANCE_DIR = ROOT / "conformance"
# Kept beside (not inside) conformance/ so harnesses that treat every
# ``*.json`` under conformance/ as a fixture are not disturbed. The wheel
# ships it as ``contingency/conformance/index.json``.
INDEX_PATH = ROOT / "conformance-index.json"
INDEX_SCHEMA = 1

# Float precision when serialising observed numeric outcomes. Chosen
# to be tight enough for determinism checks while loose enough that
# trivial float-format differences across platforms cannot cause diffs.
FLOAT_NDIGITS = 9


# ---------------------------------------------------------------------------
# Fixture execution
# ---------------------------------------------------------------------------


@dataclass
class FixtureSpec:
    """In-memory description of a fixture before Outcomes are filled in."""

    name: str
    schedule: dict[str, Any]
    steps: list[dict[str, Any]] = field(default_factory=list)
    description: str | None = None

    def add(
        self,
        now: float,
        event: dict[str, Any] | None = None,
    ) -> FixtureSpec:
        self.steps.append({"now": now, "event": event})
        return self


def _round(x: float) -> float:
    return round(x, FLOAT_NDIGITS)


def _serialize_outcome(o: Outcome) -> dict[str, Any]:
    """Convert an Outcome into the JSON ``expect`` dict.

    Only JSON-primitive meta values (bool/int/str/float) are preserved.
    """
    out: dict[str, Any] = {"reinforced": o.reinforced}
    if o.reinforcer is not None:
        out["reinforcer"] = {
            "time": _round(o.reinforcer.time),
            "magnitude": _round(o.reinforcer.magnitude),
            "label": o.reinforcer.label,
        }
    if o.meta:
        meta_out: dict[str, Any] = {}
        for k, v in o.meta.items():
            if isinstance(v, (bool, int, str)):
                meta_out[k] = v
            elif isinstance(v, float):
                meta_out[k] = _round(v)
            else:
                # Skip non-primitive meta to keep the corpus
                # language-neutral. Document any such meta in the
                # schedule's algorithm doc.
                continue
        if meta_out:
            out["meta"] = meta_out
    return out


def _run_fixture(fx: FixtureSpec) -> dict[str, Any]:
    schedule = build_schedule_from_spec(fx.schedule)
    serialized_steps: list[dict[str, Any]] = []
    for step in fx.steps:
        event_dict = step["event"]
        event = (
            ResponseEvent(
                time=event_dict["time"],
                operandum=event_dict.get("operandum", "main"),
            )
            if event_dict is not None
            else None
        )
        outcome = schedule.step(step["now"], event)
        serialized_steps.append(
            {
                "now": _round(step["now"]),
                "event": (
                    {
                        "time": _round(event_dict["time"]),
                        "operandum": event_dict.get("operandum", "main"),
                    }
                    if event_dict is not None
                    else None
                ),
                "expect": _serialize_outcome(outcome),
            }
        )
    payload: dict[str, Any] = {
        "name": fx.name,
        "schedule": fx.schedule,
        "steps": serialized_steps,
    }
    if fx.description is not None:
        payload["description"] = fx.description
    return payload


def _sort_keys(value: Any, *, keep_order: bool = False) -> Any:
    """Sort every object's keys except a ``components`` object's own keys."""
    if isinstance(value, dict):
        keys = list(value) if keep_order else sorted(value)
        return {k: _sort_keys(value[k], keep_order=k == "components") for k in keys}
    if isinstance(value, list):
        return [_sort_keys(v) for v in value]
    return value


def _render(payload: dict[str, Any]) -> str:
    return json.dumps(_sort_keys(payload), indent=2) + "\n"


# ---------------------------------------------------------------------------
# Fixture definitions
# ---------------------------------------------------------------------------


def _response_seq(times: Iterable[float]) -> list[dict[str, Any]]:
    return [{"time": t, "operandum": "main"} for t in times]


def _reversal_fixtures() -> list[tuple[Path, FixtureSpec]]:
    """Probabilistic reversal: the criterion with certain outcomes, and the draws."""
    certain = FixtureSpec(
        name="reversal-certain-criterion3",
        description=(
            "ProbabilisticReversal(high_probability=1, low_probability=0, "
            "criterion=3, max_reversals=2, iti=5, choice_timeout=10, "
            "nonreinforcement_timeout=2, omission_timeout=1, initial_high=0, "
            "seed=1). Trials 0 and 1: two choices of the high side; trial 2: a "
            "choice of the low side sets the count to 0, and the response at "
            "t=18, in the ITI, has no effect. Trials 3 and 4: two choices of "
            "the high side; trial 5 is omitted: the response at t=52, the end "
            "of the time to choose, is too late, and the count stays at 2. "
            "Trial 6: the choice at t=59 is the third one, is reinforced and "
            "reverses the sides from trial 7 on. Trial 7: choice_0 is not "
            "reinforced any more. Trials 8 to 10 reverse again; after the "
            "second reversal, trials 11 to 14, the sides stay as they are. "
            "Each reversal is reported by the step of the choice that "
            "completes the criterion, so a session may end there."
        ),
        schedule={
            "type": "ProbabilisticReversal",
            "params": {
                "high_probability": 1.0,
                "low_probability": 0.0,
                "criterion": 3,
                "max_reversals": 2,
                "iti": 5.0,
                "choice_timeout": 10.0,
                "nonreinforcement_timeout": 2.0,
                "omission_timeout": 1.0,
                "initial_high": 0,
                "seed": 1,
            },
        },
    )
    certain_steps: list[tuple[float, int | None]] = [
        (0.0, None),
        (1.0, 0),
        (6.0, None),
        (8.0, 0),
        (16.0, 1),
        (18.0, 0),
        (22.5, None),
        (23.0, None),
        (25.0, 0),
        (37.0, 0),
        (42.0, None),
        (51.5, None),
        (52.0, 0),
        (57.5, None),
        (58.0, None),
        (59.0, 0),
        (64.0, 0),
        (71.0, None),
        (72.0, 1),
        (80.0, 1),
        (87.0, 1),
        (92.0, 0),
        (97.0, 0),
        (102.0, 0),
        (107.0, 0),
    ]
    for now, side in certain_steps:
        certain.add(
            now, None if side is None else {"time": now, "operandum": f"choice_{side}"}
        )

    draws = FixtureSpec(
        name="reversal-p80-criterion8-seed5",
        description=(
            "ProbabilisticReversal(high_probability=0.8, low_probability=0.2, "
            "criterion=8, iti=15, choice_timeout=10, "
            "omission_resets_count=true, seed=5). Order of the draws: the "
            "first high side, then one draw per choice. Each trial has one "
            "tick 1 after its start or a choice; the side chosen changes "
            "every eleven trials, and every nineteenth trial is omitted, "
            "which sets the count to 0."
        ),
        schedule={
            "type": "ProbabilisticReversal",
            "params": {
                "high_probability": 0.8,
                "low_probability": 0.2,
                "criterion": 8,
                "iti": 15.0,
                "choice_timeout": 10.0,
                "omission_resets_count": True,
                "seed": 5,
            },
        },
    )
    now = 0.0
    for trial in range(120):
        if trial % 19 == 18:
            draws.add(now + 1.0, None)
            now += 25.0
        else:
            event = {"time": now + 1.0, "operandum": f"choice_{trial // 11 % 2}"}
            draws.add(now + 1.0, event)
            now += 16.0

    trial_dir = CONFORMANCE_DIR / "trial"
    return [
        (trial_dir / "reversal_certain_criterion3.json", certain),
        (trial_dir / "reversal_p80_criterion8_seed5.json", draws),
    ]


def define_fixtures() -> list[tuple[Path, FixtureSpec]]:
    """Define every fixture in the corpus.

    Returns a list of ``(relative_path, FixtureSpec)`` pairs.
    """
    fixtures: list[tuple[Path, FixtureSpec]] = []

    # --- Atomic / deterministic ---------------------------------------

    fr5 = FixtureSpec(
        name="fr5-basic",
        description="FR 5: every 5th response produces a reinforcer.",
        schedule={"type": "FR", "params": {"n": 5}},
    )
    for i, t in enumerate([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]):
        event = {"time": t, "operandum": "main"} if i > 0 else None
        fr5.add(now=t, event=event)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "fr_basic.json", fr5))

    crf = FixtureSpec(
        name="crf-basic",
        description="CRF (FR 1): every response reinforces.",
        schedule={"type": "CRF", "params": {}},
    )
    for t in [0.0, 1.0, 2.0, 3.0]:
        crf.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append((CONFORMANCE_DIR / "atomic" / "crf_basic.json", crf))

    ext = FixtureSpec(
        name="ext-basic",
        description="EXT: no response is ever reinforced.",
        schedule={"type": "EXT", "params": {}},
    )
    for t in [0.0, 1.0, 2.0, 3.0]:
        ext.add(now=t, event={"time": t, "operandum": "main"})
    ext.add(now=4.0, event=None)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "ext_basic.json", ext))

    fi10 = FixtureSpec(
        name="fi10-basic",
        description=(
            "FI 10: response after 10s elapsed reinforces; responses "
            "before the interval do not reset the clock."
        ),
        schedule={"type": "FI", "params": {"interval": 10.0}},
    )
    for t in [0.0, 5.0, 9.0, 10.0, 15.0, 20.0, 21.0]:
        fi10.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append((CONFORMANCE_DIR / "atomic" / "fi_basic.json", fi10))

    ft5 = FixtureSpec(
        name="ft5-basic",
        description=(
            "FT 5: response-independent, reinforces every 5s from the "
            "first step anchor."
        ),
        schedule={"type": "FT", "params": {"interval": 5.0}},
    )
    for t in [0.0, 2.5, 5.0, 7.5, 10.0, 12.5]:
        ft5.add(now=t, event=None)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "ft_basic.json", ft5))

    # --- Stochastic / seeded ------------------------------------------

    vr5_seeded = FixtureSpec(
        name="vr5-seeded-42",
        description=(
            "VR 5, n_intervals=12, seed=42. Deterministic trajectory "
            "pinned by the Python Random(seed) stream."
        ),
        schedule={
            "type": "VR",
            "params": {"mean": 5, "n_intervals": 12, "seed": 42},
        },
    )
    # 100 responses at t = 1..100; covers >= one full cycle of 12.
    for t in [float(i) for i in range(1, 101)]:
        vr5_seeded.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append((CONFORMANCE_DIR / "atomic" / "vr_seeded_42.json", vr5_seeded))

    vi10_seeded = FixtureSpec(
        name="vi10-seeded-7",
        description="VI 10, n_intervals=12, seed=7. Deterministic trajectory.",
        schedule={
            "type": "VI",
            "params": {"mean_interval": 10.0, "n_intervals": 12, "seed": 7},
        },
    )
    # Step every 1.0 time units with a response each step for 80 s.
    for t in [float(i) for i in range(0, 81)]:
        vi10_seeded.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append((CONFORMANCE_DIR / "atomic" / "vi_seeded_7.json", vi10_seeded))

    vt10_seeded = FixtureSpec(
        name="vt10-seeded-3",
        description="VT 10, n_intervals=12, seed=3. Response-independent.",
        schedule={
            "type": "VT",
            "params": {"mean_interval": 10.0, "n_intervals": 12, "seed": 3},
        },
    )
    for t in [float(i) for i in range(0, 81)]:
        vt10_seeded.add(now=t, event=None)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "vt_seeded_3.json", vt10_seeded))

    rr_seeded = FixtureSpec(
        name="rr-seeded-99",
        description="RR p=0.2 seeded via Random(99) for deterministic draws.",
        schedule={
            "type": "RR",
            "params": {"probability": 0.2, "seed": 99},
        },
    )
    for t in [float(i) for i in range(1, 61)]:
        rr_seeded.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append((CONFORMANCE_DIR / "atomic" / "rr_seeded_99.json", rr_seeded))

    ri_seeded = FixtureSpec(
        name="ri-seeded-5",
        description="RI mean=5s, Random(5). Responses every 1s.",
        schedule={
            "type": "RI",
            "params": {"mean_interval": 5.0, "seed": 5},
        },
    )
    for t in [float(i) for i in range(0, 61)]:
        ri_seeded.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append((CONFORMANCE_DIR / "atomic" / "ri_seeded_5.json", ri_seeded))

    rt_seeded = FixtureSpec(
        name="rt-seeded-11",
        description="RT mean=3s, Random(11). Pure ticks.",
        schedule={
            "type": "RT",
            "params": {"mean_interval": 3.0, "seed": 11},
        },
    )
    for t in [float(i) * 0.5 for i in range(0, 81)]:  # 0..40 s, 0.5s ticks
        rt_seeded.add(now=t, event=None)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "rt_seeded_11.json", rt_seeded))

    # --- DeltaP (Hammond, 1980) ---------------------------------------
    #
    # The cycles are anchored at the first step and decided on the first
    # step at or after their end, so every fixture ticks at the cycle ends.

    def delta_p_session(fx: FixtureSpec, responses: set[float], end: float) -> None:
        """Tick every 0.5 and respond at ``responses`` (none on a tick)."""
        times = sorted({i * 0.5 for i in range(int(end * 2) + 1)} | set(responses))
        for t in times:
            fx.add(now=t, event={"time": t, "operandum": "main"} if t in responses else None)

    # Responses in the even cycles only, at 0.3 s into the cycle.
    alternate = {float(k) + 0.3 for k in range(0, 40, 2)}

    dp_zero = FixtureSpec(
        name="delta-p-zero-seed1",
        description=(
            "DeltaP t=1, p_r=p_nor=0.3, seed=1: zero contingency. Responses in "
            "the even cycles only; a cycle is reinforced with the same "
            "probability whether or not it had a response."
        ),
        schedule={
            "type": "DeltaP",
            "params": {"interval": 1.0, "p_r": 0.3, "p_nor": 0.3, "seed": 1},
        },
    )
    delta_p_session(dp_zero, alternate, 40.0)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "delta_p_zero_seed1.json", dp_zero))

    dp_zero_other_seed = FixtureSpec(
        name="delta-p-zero-seed7",
        description=(
            "DeltaP t=1, p_r=p_nor=0.3, seed=7: the delta-p-zero-seed1 session "
            "with another seed, which reinforces other cycles."
        ),
        schedule={
            "type": "DeltaP",
            "params": {"interval": 1.0, "p_r": 0.3, "p_nor": 0.3, "seed": 7},
        },
    )
    delta_p_session(dp_zero_other_seed, alternate, 40.0)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "delta_p_zero_seed7.json", dp_zero_other_seed))

    dp_pnor0 = FixtureSpec(
        name="delta-p-pnor0-seed2",
        description=(
            "DeltaP t=1, p_r=0.5, p_nor=0, seed=2: only cycles with a response "
            "are reinforced. Responses in the even cycles only."
        ),
        schedule={
            "type": "DeltaP",
            "params": {"interval": 1.0, "p_r": 0.5, "p_nor": 0.0, "seed": 2},
        },
    )
    delta_p_session(dp_pnor0, alternate, 40.0)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "delta_p_pnor0_seed2.json", dp_pnor0))

    dp_boundary = FixtureSpec(
        name="delta-p-boundary-seed3",
        description=(
            "DeltaP t=2, p_r=1, p_nor=0, seed=3: a response exactly on a cycle "
            "boundary, or less than 1e-6 cycle lengths (here 2e-6) before it, "
            "belongs to the cycle that begins there, and the step that closes "
            "a cycle does not count its own response for that cycle. Cycle "
            "[0,2) has no response (2.0 closes it unreinforced); cycle [2,4) "
            "has the response at 2.0 (4.0 reinforces); 5.9999999 is read as "
            "6.0, so cycle [4,6) has none and cycle [6,8) has one (8.0); "
            "9.99999 (1e-5 before 10) stays in cycle [8,10) (10.0 "
            "reinforces); 11.9999985 (1.5e-6 before 12) is read as 12.0, so "
            "cycle [10,12) has none and cycle [12,14) has one (14.0)."
        ),
        schedule={
            "type": "DeltaP",
            "params": {"interval": 2.0, "p_r": 1.0, "p_nor": 0.0, "seed": 3},
        },
    )
    dp_boundary.add(now=0.0)
    dp_boundary.add(now=2.0, event={"time": 2.0, "operandum": "main"})
    dp_boundary.add(now=3.0)
    dp_boundary.add(now=4.0)
    dp_boundary.add(now=5.9999999, event={"time": 5.9999999, "operandum": "main"})
    dp_boundary.add(now=6.0)
    dp_boundary.add(now=8.0)
    dp_boundary.add(now=9.99999, event={"time": 9.99999, "operandum": "main"})
    dp_boundary.add(now=10.0)
    dp_boundary.add(now=11.9999985, event={"time": 11.9999985, "operandum": "main"})
    dp_boundary.add(now=12.0)
    dp_boundary.add(now=14.0)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "delta_p_boundary_seed3.json", dp_boundary))

    dp_late = FixtureSpec(
        name="delta-p-late-step-seed4",
        description=(
            "DeltaP t=0.25, p_r=0.9, p_nor=0.6, seed=4: steps that arrive late "
            "decide every cycle that ended, deliver at most one reinforcer, "
            "and report in meta the first reinforced cycle, whether it had a "
            "response, and cycles_due (above 1 when reinforcers were lost)."
        ),
        schedule={
            "type": "DeltaP",
            "params": {"interval": 0.25, "p_r": 0.9, "p_nor": 0.6, "seed": 4},
        },
    )
    for t, responds in [
        (0.0, False),
        (0.1, True),
        (1.3, False),
        (1.4, True),
        (1.5, False),
        (3.0, True),
        (3.25, False),
        (5.0, False),
        (5.1, True),
        (7.75, False),
    ]:
        dp_late.add(now=t, event={"time": t, "operandum": "main"} if responds else None)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "delta_p_late_step_seed4.json", dp_late))

    dp_negative = FixtureSpec(
        name="delta-p-negative-seed-2p40",
        description=(
            "DeltaP t=1, p_r=0.1, p_nor=0.6, seed=2**40+5: negative contingency "
            "(a cycle without a response is reinforced more often). The seed "
            "needs two 32-bit words, as Python's Random(seed) splits it. "
            "Responses in the even cycles only."
        ),
        schedule={
            "type": "DeltaP",
            "params": {"interval": 1.0, "p_r": 0.1, "p_nor": 0.6, "seed": 2**40 + 5},
        },
    )
    delta_p_session(dp_negative, alternate, 40.0)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "delta_p_negative_seed_2p40.json", dp_negative))

    ft10_held = FixtureSpec(
        name="ft10-reinforcer-duration-3",
        description=(
            "FT 10 with a 3s reinforcer, default timing: the timer stops "
            "while the reinforcer is presented, so reinforcers come at "
            "10, 23, 36 (session time excluding reinforcer time 10, 20, 30)."
        ),
        schedule={
            "type": "FT",
            "params": {"interval": 10.0, "reinforcer_duration": 3.0},
        },
    )
    for t in [float(i) * 0.5 for i in range(0, 81)]:  # 0..40 s, 0.5s ticks
        ft10_held.add(now=t, event=None)
    fixtures.append(
        (CONFORMANCE_DIR / "atomic" / "ft_reinforcer_duration.json", ft10_held)
    )

    ft10_clock = FixtureSpec(
        name="ft10-by-the-clock",
        description=(
            "FT 10 timed by the clock with a 3s reinforcer and 3s steps: "
            "the reinforcer comes on the first step at or after 10, 20, "
            "30, ... (12, 21, 30, 42, 51, 60); neither the reinforcer time "
            "nor the late steps accumulate."
        ),
        schedule={
            "type": "FT",
            "params": {
                "interval": 10.0,
                "timing": "by_the_clock",
                "reinforcer_duration": 3.0,
            },
        },
    )
    for t in [float(i) * 3.0 for i in range(0, 21)]:  # 0..60 s, 3s ticks
        ft10_clock.add(now=t, event=None)
    fixtures.append((CONFORMANCE_DIR / "atomic" / "ft_by_the_clock.json", ft10_clock))

    # --- Interval origin of FI and VI ----------------------------------

    fi_params = {"interval": 10.0, "reinforcer_duration": 4.0}
    interval_origin = [
        (
            "atomic/fi_reinforcer_duration.json",
            "fi10-reinforcer-duration-4",
            "FI 10 with a 4s reinforcer, default timing, a response every "
            "second: each interval begins when the reinforcer ends, so "
            "reinforcers come at 10, 24, 38, 52.",
            {"type": "FI", "params": fi_params},
        ),
        (
            "atomic/fi_by_the_clock.json",
            "fi4-by-the-clock-reinforcer-5",
            "FI 4 timed by the clock with a 5s reinforcer, a response every "
            "second: the opportunities that come due during a reinforcer "
            "wait for its end, so reinforcers come at 4, 9, 14, 19, ...",
            {
                "type": "FI",
                "params": {
                    "interval": 4.0,
                    "timing": "by_the_clock",
                    "reinforcer_duration": 5.0,
                },
            },
        ),
        (
            "atomic/vi_reinforcer_duration_seeded_3.json",
            "vi10-seed3-reinforcer-duration-4",
            "VI 10 with a 4s reinforcer, default timing, a response every second.",
            {
                "type": "VI",
                "params": {
                    "mean_interval": 10.0,
                    "n_intervals": 6,
                    "seed": 3,
                    "reinforcer_duration": 4.0,
                },
            },
        ),
        (
            "compound/second_order_fr2_fi5_reinforcer_duration.json",
            "second-order-fr2-fi5-reinforcer-duration-4",
            "FR 2 (FI 5) with a 4s reinforcer, a response every second: the "
            "unit that ends without a reinforcer adds no reinforcer time, so "
            "units end at 5, 10 (reinforced), 19, 24 (reinforced), ...",
            {
                "type": "SecondOrder",
                "params": {
                    "overall": {"type": "FR", "params": {"n": 2}},
                    "unit": {
                        "type": "FI",
                        "params": {"interval": 5.0, "reinforcer_duration": 4.0},
                    },
                },
            },
        ),
        (
            "compound/multiple_reinforcer_duration_of_both.json",
            "multiple-fi5-ext-10-reinforcer-duration-4-of-both",
            "Multiple FI(5), EXT changing every 10, with a 4s reinforcer given "
            "to both the Multiple and the FI: the same reinforcer is left out "
            "once. The component ends at 14 and comes back at 24.",
            {
                "type": "Multiple",
                "params": {
                    "components": [
                        {
                            "type": "FI",
                            "params": {"interval": 5.0, "reinforcer_duration": 4.0},
                        },
                        {"type": "EXT", "params": {}},
                    ],
                    "component_duration": 10.0,
                    "reinforcer_duration": 4.0,
                },
            },
        ),
    ]
    for path, name, description, schedule in interval_origin:
        origin_spec = FixtureSpec(name=name, description=description, schedule=schedule)
        for t in [float(i) for i in range(1, 61)]:
            origin_spec.add(now=t, event={"time": t, "operandum": "main"})
        fixtures.append((CONFORMANCE_DIR / path, origin_spec))

    # --- LimitedHold --------------------------------------------------

    lh_fi = FixtureSpec(
        name="limited-hold-fi5-hold2",
        description=(
            "LimitedHold wrapping FI 5 with a 2s availability window. "
            "A response at t=6 reinforces; a response at t=8 (outside "
            "the window opened at t=10) does not; ticks at later times "
            "withdraw expired opportunities."
        ),
        schedule={
            "type": "LimitedHold",
            "params": {
                "hold": 2.0,
                "inner": {"type": "FI", "params": {"interval": 5.0}},
            },
        },
    )
    # Initial arm_time = 5.0.
    for t in [0.0, 1.0, 4.0]:
        lh_fi.add(now=t, event={"time": t, "operandum": "main"})
    lh_fi.add(now=6.0, event={"time": 6.0, "operandum": "main"})   # reinforce
    # Next arm_time = 6.0 + 5.0 = 11.0. Hold window = [11, 13].
    lh_fi.add(now=10.0, event={"time": 10.0, "operandum": "main"})  # no
    lh_fi.add(now=11.5, event={"time": 11.5, "operandum": "main"})  # reinforce
    # New arm_time = 16.5. Hold = [16.5, 18.5].
    lh_fi.add(now=20.0, event=None)     # expiry on tick: inner rearmed at 20
    # New arm_time after expiry = 20 + 5 = 25. No response before 30 -> expiry
    lh_fi.add(now=30.0, event={"time": 30.0, "operandum": "main"})  # no (outside)
    fixtures.append(
        (CONFORMANCE_DIR / "atomic" / "limited_hold_fi.json", lh_fi)
    )

    # --- Wrappers: Timeout and ResponseCost ---------------------------

    timeout = FixtureSpec(
        name="timeout-fr2-to3",
        description=(
            "Timeout(FR(2), duration=3, reset_on_response=false): the "
            "reinforcer at t=2 starts a timeout ending at t=5. The response "
            "at t=3 and the tick at t=4 fall inside it and are dropped "
            "(timeout_active); with reset_on_response=false the response "
            "does not extend it. The response at t=5 is at the boundary and "
            "counts toward the next FR(2), which reinforces at t=6."
        ),
        schedule={
            "type": "Timeout",
            "params": {
                "inner": {"type": "FR", "params": {"n": 2}},
                "duration": 3.0,
                "reset_on_response": False,
            },
        },
    )
    for t in [1.0, 2.0, 3.0]:
        timeout.add(now=t, event={"time": t, "operandum": "main"})
    timeout.add(now=4.0, event=None)
    for t in [5.0, 6.0, 7.0]:
        timeout.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "wrapper" / "timeout_fr2_to3.json", timeout)
    )

    timeout_fi = FixtureSpec(
        name="timeout-fi10-to5",
        description=(
            "Timeout(FI(10), duration=5, reset_on_response=false): the clock "
            "of the FI stands still during the timeout. The reinforcer at "
            "t=10 starts a timeout ending at t=15, and the next interval is "
            "over at t=25, not at t=20."
        ),
        schedule={
            "type": "Timeout",
            "params": {
                "inner": {"type": "FI", "params": {"interval": 10.0}},
                "duration": 5.0,
                "reset_on_response": False,
            },
        },
    )
    for t in [0.0, 10.0, 12.0, 15.0, 20.0, 24.5, 25.0, 39.5, 40.0]:
        timeout_fi.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "wrapper" / "timeout_fi10_to5.json", timeout_fi)
    )

    rcost = FixtureSpec(
        name="response-cost-fr2-balance3",
        description=(
            "ResponseCost(FR(2), amount=1, initial_balance=3): every "
            "response reaches FR(2) whatever the score (Weiner, 1962). The "
            "score goes 2, 1, 0, -1, -2; the 4th response, made with a "
            "score of 0, is reinforced, and the 5th starts the next ratio. "
            "A tick passes through."
        ),
        schedule={
            "type": "ResponseCost",
            "params": {
                "inner": {"type": "FR", "params": {"n": 2}},
                "amount": 1.0,
                "unit": "token",
                "initial_balance": 3.0,
            },
        },
    )
    for t in [1.0, 2.0, 3.0, 4.0]:
        rcost.add(now=t, event={"time": t, "operandum": "main"})
    rcost.add(now=5.0, event=None)
    rcost.add(now=6.0, event={"time": 6.0, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "wrapper" / "response_cost_fr2.json", rcost)
    )

    # --- Compound: Concurrent + COD -----------------------------------

    conc_cod = FixtureSpec(
        name="concurrent-fr3-fr3-cod1",
        description=(
            "Concurrent FR(3)/FR(3) with COD=1.0: after switching, no "
            "response on the new operandum is reinforced for 1s; a ratio "
            "completed inside the COD is held and paid on the first "
            "response after it, and the next ratio starts from that delivery."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "FR", "params": {"n": 3}},
                    "right": {"type": "FR", "params": {"n": 3}},
                },
                "cod": 1.0,
                "frco": 0,
            },
        },
    )
    # Left 3 responses -> reinforcer on left.
    for t in [1.0, 2.0, 3.0]:
        conc_cod.add(now=t, event={"time": t, "operandum": "left"})
    # Switch to right; the 3rd response completes the ratio within 1s of
    # the switch (the COD is anchored at the first right-press), so the
    # reinforcer is held rather than delivered.
    conc_cod.add(now=4.0, event={"time": 4.0, "operandum": "right"})
    conc_cod.add(now=4.3, event={"time": 4.3, "operandum": "right"})
    conc_cod.add(now=4.6, event={"time": 4.6, "operandum": "right"})  # held
    # First right response after the COD collects the held reinforcer.
    conc_cod.add(now=10.0, event={"time": 10.0, "operandum": "right"})
    # The next FR3 counts from that delivery.
    conc_cod.add(now=10.2, event={"time": 10.2, "operandum": "right"})
    conc_cod.add(now=10.4, event={"time": 10.4, "operandum": "right"})
    conc_cod.add(now=10.6, event={"time": 10.6, "operandum": "right"})  # reinforced
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "concurrent_cod.json", conc_cod)
    )

    conc_cod_tick = FixtureSpec(
        name="concurrent-ft5-fi3-cod2",
        description=(
            "Concurrent FT(5)/FI(3) with COD=2.0: on a step where the COD "
            "holds the FI reinforcer on the responded operandum, the "
            "reinforcer FT delivers on its tick at the same step is still "
            "returned; the held FI reinforcer is paid on the first "
            "response after the COD."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "a": {"type": "FT", "params": {"interval": 5.0}},
                    "b": {"type": "FI", "params": {"interval": 3.0}},
                },
                "cod": 2.0,
                "frco": 0,
            },
        },
    )
    conc_cod_tick.add(now=0.0, event={"time": 0.0, "operandum": "a"})
    # Switch to b at 4.0: FI(3) is set up, so its reinforcer is held.
    conc_cod_tick.add(now=4.0, event={"time": 4.0, "operandum": "b"})
    # Still inside the COD; FT(5) on a fires on its tick and is returned.
    conc_cod_tick.add(now=5.0, event={"time": 5.0, "operandum": "b"})
    # First b response after the COD collects the held FI reinforcer.
    conc_cod_tick.add(now=7.0, event={"time": 7.0, "operandum": "b"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "concurrent_cod_tick.json", conc_cod_tick)
    )

    conc_cod_dir = FixtureSpec(
        name="concurrent-fr2-fr2-cod1-left-to-right-cod3",
        description=(
            "Concurrent FR(2)/FR(2) with COD=1.0 and a directional COD of "
            "3.0 for left -> right: a switch to right holds the ratio "
            "completed 1.5 s after it, still holds it at 2.5 s, and pays it "
            "on the first right response after 3 s; a switch back to left "
            "uses the base COD of 1 s."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "FR", "params": {"n": 2}},
                    "right": {"type": "FR", "params": {"n": 2}},
                },
                "cod": 1.0,
                "frco": 0,
                "cod_directional": [{"from": "left", "to": "right", "cod": 3.0}],
            },
        },
    )
    for t in [1.0, 2.0]:  # FR2 on left -> reinforced at 2.0
        conc_cod_dir.add(now=t, event={"time": t, "operandum": "left"})
    # left -> right at 3.0: the 3 s directional COD applies.
    for t in [3.0, 4.5, 5.5]:  # ratio completes at 4.5 (held), still held at 5.5
        conc_cod_dir.add(now=t, event={"time": t, "operandum": "right"})
    conc_cod_dir.add(now=6.5, event={"time": 6.5, "operandum": "right"})  # paid
    # right -> left at 7.0: no directional entry, so the base 1 s COD.
    for t in [7.0, 7.5, 8.5]:  # completes at 7.5 (held), paid at 8.5
        conc_cod_dir.add(now=t, event={"time": t, "operandum": "left"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "concurrent_cod_directional.json", conc_cod_dir)
    )

    conc_punish = FixtureSpec(
        name="concurrent-fr3-fr3-punish-left-fr2",
        description=(
            "Concurrent FR(3)/FR(3) with an FR(2) punisher on left: every "
            "second left response delivers an SR- of magnitude -1; on a "
            "response where both the FR(3) and the punisher complete, the "
            "net magnitude is returned. Right responses reach neither the "
            "left punisher nor its count."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "FR", "params": {"n": 3}},
                    "right": {"type": "FR", "params": {"n": 3}},
                },
                "cod": 0.0,
                "frco": 0,
                "punish": {"left": {"type": "FR", "params": {"n": 2}}},
            },
        },
    )
    for t in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        conc_punish.add(now=t, event={"time": t, "operandum": "left"})
    for t in [7.0, 8.0, 9.0]:
        conc_punish.add(now=t, event={"time": t, "operandum": "right"})
    conc_punish.add(now=10.0, event={"time": 10.0, "operandum": "left"})
    conc_punish.add(now=11.0, event={"time": 11.0, "operandum": "left"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "concurrent_punish.json", conc_punish)
    )

    conc_tie = FixtureSpec(
        name="concurrent-tick-tie-insertion-order",
        description=(
            "Concurrent with the components written right (FT 0.5) before "
            "center (Sidman SSI 0.5, RSI 0.5); the keys are deliberately not "
            "in ascending order. At t=0.5 only the Sidman shock is due. From "
            "t=1.0 both components are due on the same tick, and they are "
            "delivered in the order the spec lists them: the FT's SR+ at "
            "t=1.0, then the Sidman shock on the next step, before the "
            "reinforcers due on that step. The shock would come first if "
            "the keys were read in ascending order. Runners must keep the "
            "object's key order when they read this fixture."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "right": {"type": "FT", "params": {"interval": 0.5}},
                    "center": {
                        "type": "Sidman",
                        "params": {
                            "shock_shock_interval": 0.5,
                            "response_shock_interval": 0.5,
                        },
                    },
                },
            },
        },
    )
    for t in [0.5, 1.0, 1.5]:
        conc_tie.add(now=t, event=None)
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "concurrent_tick_tie_insertion_order.json",
            conc_tie,
        )
    )

    conc_same_step = FixtureSpec(
        name="concurrent-ft5-fr2-ft5-same-step",
        description=(
            "Concurrent FT(5)/FR(2)/FT(5): at t=5 the response on right "
            "completes the ratio while both FT reinforcers are due. The "
            "response's reinforcer takes the step, and the FT reinforcers "
            "are delivered one per step at t=6 (an unreinforced response) "
            "and t=7 (a tick), with the time of that step. The FT clocks do "
            "not wait, so both are due again at t=10."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "FT", "params": {"interval": 5.0}},
                    "right": {"type": "FR", "params": {"n": 2}},
                    "center": {"type": "FT", "params": {"interval": 5.0}},
                },
            },
        },
    )
    for t, op in [
        (0.0, None),
        (4.0, "right"),
        (5.0, "right"),  # ratio completed; both FT due
        (6.0, "right"),
        (7.0, None),
        (8.0, None),  # nothing left
        (10.0, None),
        (11.0, None),
        (12.0, None),
    ]:
        conc_same_step.add(
            now=t, event=None if op is None else {"time": t, "operandum": op}
        )
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "concurrent_same_step.json", conc_same_step)
    )

    conc_cod_limited_hold = FixtureSpec(
        name="concurrent-ext-limited-hold-fi10-hold2-cod3",
        description=(
            "Concurrent EXT/LimitedHold(FI(10), 2) with COD 3. The hold keeps "
            "running during the COD. The switch at t=9.5 gates right until "
            "12.5, so the window 10-12 closes inside the COD: the response at "
            "t=11 is suppressed; the one at t=12.2, still inside the COD, "
            "has no reinforcer to suppress and starts the next interval. "
            "After the reinforcer at t=22.2 the switch at t=30.5 gates right "
            "until 33.5, inside the window 32.2-34.2: the response at t=33 "
            "is suppressed and the one at t=34 is reinforced."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "EXT", "params": {}},
                    "right": {
                        "type": "LimitedHold",
                        "params": {
                            "inner": {"type": "FI", "params": {"interval": 10.0}},
                            "hold": 2.0,
                        },
                    },
                },
                "cod": 3.0,
            },
        },
    )
    for t, op in [
        (1.0, "left"),
        (9.5, "right"),
        (11.0, "right"),
        (12.2, "right"),
        (13.0, "right"),
        (22.2, "right"),
        (24.0, "left"),
        (30.5, "right"),
        (33.0, "right"),
        (34.0, "right"),
        (34.1, "right"),
    ]:
        conc_cod_limited_hold.add(now=t, event={"time": t, "operandum": op})
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "concurrent_cod_limited_hold.json",
            conc_cod_limited_hold,
        )
    )

    conc_punish_same_step = FixtureSpec(
        name="concurrent-ft5-ext-punish-fr1-same-step",
        description=(
            "Concurrent FT(5)/EXT with every right response punished: at t=5 "
            "the punisher takes the step on which the FT reinforcer is due, "
            "and the FT reinforcer is delivered on the next step without a "
            "punisher (t=7), not on the punished response at t=6."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "FT", "params": {"interval": 5.0}},
                    "right": {"type": "EXT", "params": {}},
                },
                "punish": {"right": {"type": "FR", "params": {"n": 1}}},
            },
        },
    )
    for t, op in [(0.0, None), (5.0, "right"), (6.0, "right"), (7.0, None), (8.0, None)]:
        conc_punish_same_step.add(
            now=t, event=None if op is None else {"time": t, "operandum": op}
        )
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "concurrent_punish_same_step.json",
            conc_punish_same_step,
        )
    )

    conc_punish_co = FixtureSpec(
        name="concurrent-fr2-fr2-cod1-punish-changeover-fr2",
        description=(
            "Concurrent FR(2)/FR(2) with COD 1 and one FR(2) punisher shared "
            "by every changeover direction: the punisher counts only "
            "responses that change over, so every second changeover "
            "(whatever its direction) delivers an SR- of magnitude -1 with "
            "changeover_punished. Responses that stay on an operandum do not "
            "reach the punisher."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "FR", "params": {"n": 2}},
                    "right": {"type": "FR", "params": {"n": 2}},
                },
                "cod": 1.0,
                "frco": 0,
                "punish_changeover": {"type": "FR", "params": {"n": 2}},
            },
        },
    )
    for t, op in [
        (1.0, "left"), (2.0, "left"), (3.0, "right"), (3.5, "right"),
        (4.5, "right"), (5.0, "left"), (6.5, "left"), (7.0, "right"),
        (8.0, "left"), (8.5, "left"), (9.5, "left"),
    ]:
        conc_punish_co.add(now=t, event={"time": t, "operandum": op})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "concurrent_punish_changeover.json", conc_punish_co)
    )

    conc_punish_dir = FixtureSpec(
        name="concurrent-fr3-fr3-frco2-punish-left-to-right-fr1",
        description=(
            "Concurrent FR(3)/FR(3) with FRCO 2 and an FR(1) punisher on the "
            "left -> right direction only: the second consecutive right "
            "response confirms the changeover and is punished "
            "(changeover_punished). The first right response does not reach "
            "the right FR(3), so at 5 s the FR is not complete and the "
            "magnitude is that of the punisher alone; at 10 s the confirming "
            "response completes it, and the net magnitude is 0 (SR0). A "
            "single right response between left responses is not a "
            "changeover, and right -> left changeovers are not punished."
        ),
        schedule={
            "type": "Concurrent",
            "params": {
                "components": {
                    "left": {"type": "FR", "params": {"n": 3}},
                    "right": {"type": "FR", "params": {"n": 3}},
                },
                "cod": 0.0,
                "frco": 2,
                "punish_directional": [
                    {"from": "left", "to": "right",
                     "schedule": {"type": "FR", "params": {"n": 1}}},
                ],
            },
        },
    )
    for t, op in [
        (1.0, "left"), (2.0, "right"), (3.0, "left"), (4.0, "right"),
        (5.0, "right"), (6.0, "right"), (7.0, "left"), (8.0, "left"),
        (9.0, "right"), (10.0, "right"),
    ]:
        conc_punish_dir.add(now=t, event={"time": t, "operandum": op})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "concurrent_punish_directional.json", conc_punish_dir)
    )

    # --- Compound: Chained --------------------------------------------

    chained = FixtureSpec(
        name="chained-fr2-fr3",
        description=(
            "Chained FR(2) -> FR(3): 2 responses complete the first link "
            "(conditioned reinforcement, no primary), 3 more responses "
            "complete the terminal and deliver primary SR+."
        ),
        schedule={
            "type": "Chained",
            "params": {
                "components": [
                    {"type": "FR", "params": {"n": 2}},
                    {"type": "FR", "params": {"n": 3}},
                ],
                "stimuli": ["s0", "s1"],
            },
        },
    )
    # Link 0: 2 responses -> transition, no primary.
    chained.add(now=1.0, event={"time": 1.0, "operandum": "main"})
    chained.add(now=2.0, event={"time": 2.0, "operandum": "main"})
    # Link 1: 3 responses -> primary SR+.
    chained.add(now=3.0, event={"time": 3.0, "operandum": "main"})
    chained.add(now=4.0, event={"time": 4.0, "operandum": "main"})
    chained.add(now=5.0, event={"time": 5.0, "operandum": "main"})
    # Cycle back: 2 responses -> transition again.
    chained.add(now=6.0, event={"time": 6.0, "operandum": "main"})
    chained.add(now=7.0, event={"time": 7.0, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "chained_fr2_fr3.json", chained)
    )

    chained_fi = FixtureSpec(
        name="chained-fr2-fi5",
        description=(
            "Chained FR(2) -> FI(5): the FI link is timed from the "
            "completion of the FR link (Ferster & Skinner, 1957, def. H), "
            "and its clock stops while the FR link is active."
        ),
        schedule={
            "type": "Chained",
            "params": {
                "components": [
                    {"type": "FR", "params": {"n": 2}},
                    {"type": "FI", "params": {"interval": 5.0}},
                ],
                "stimuli": ["s0", "s1"],
            },
        },
    )
    # Link 0 completes at t=2; the FI link starts there and arms at 7.
    for t in (1.0, 2.0, 3.0, 6.5, 7.0):
        chained_fi.add(now=t, event={"time": t, "operandum": "main"})
    # Link 0 again completes at t=9; the FI link resumes there and arms
    # at 14 (at 12 if its clock had run during link 0).
    for t in (8.0, 9.0, 10.0, 13.5, 14.0):
        chained_fi.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "chained_fr2_fi5.json", chained_fi)
    )

    # --- Compound: Multiple -------------------------------------------

    multiple = FixtureSpec(
        name="multiple-fr2-fr3",
        description=(
            "Multiple FR(2) / FR(3): each component has its own S^D and "
            "produces primary reinforcement when its ratio is met. On "
            "reinforcement the active index advances (wraps after the "
            "terminal component)."
        ),
        schedule={
            "type": "Multiple",
            "params": {
                "components": [
                    {"type": "FR", "params": {"n": 2}},
                    {"type": "FR", "params": {"n": 3}},
                ],
                "stimuli": ["s0", "s1"],
            },
        },
    )
    # Component 0 (FR 2) active: responses 1, 2 -> 2nd reinforces; advance to
    # component 1.
    multiple.add(now=1.0, event={"time": 1.0, "operandum": "main"})
    multiple.add(now=2.0, event={"time": 2.0, "operandum": "main"})
    # Component 1 (FR 3) active: responses 3, 4, 5 -> 5th reinforces; wrap
    # back to component 0.
    multiple.add(now=3.0, event={"time": 3.0, "operandum": "main"})
    multiple.add(now=4.0, event={"time": 4.0, "operandum": "main"})
    multiple.add(now=5.0, event={"time": 5.0, "operandum": "main"})
    # Cycle back: first response of the new cycle on component 0.
    multiple.add(now=6.0, event={"time": 6.0, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "multiple_fr_fr.json", multiple)
    )

    multiple_presented = FixtureSpec(
        name="multiple-reinforcer-duration",
        description=(
            "Multiple FT(5), FI(5) changing every 10: the component and "
            "schedule clocks stop for the reinforcer, 4 in the first "
            "component and 2 in the second (Harper & McLean, 1992), so the "
            "components change at 14 and 26, and a response during a "
            "reinforcer does nothing."
        ),
        schedule={
            "type": "Multiple",
            "params": {
                "components": [
                    {"type": "FT", "params": {"interval": 5.0}},
                    {"type": "FI", "params": {"interval": 5.0}},
                ],
                "stimuli": ["red", "green"],
                "component_duration": 10.0,
                "reinforcer_duration": [4.0, 2.0],
            },
        },
    )
    for t in range(41):
        multiple_presented.add(
            now=float(t), event={"time": float(t), "operandum": "main"}
        )
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "multiple_reinforcer_duration.json",
            multiple_presented,
        )
    )

    # Mult(FI 5-s, EXT) @components(duration=60-s).
    multiple_timed = FixtureSpec(
        name="multiple-component-duration",
        description=(
            "Multiple FI(5), EXT changing every 60: extinction ends at 120 "
            "although it delivers no reinforcer. A response at the moment "
            "of a change belongs to the next component, so the interval that "
            "ran out at 60 reinforces at the return, at 120."
        ),
        schedule={
            "type": "Multiple",
            "params": {
                "components": [
                    {"type": "FI", "params": {"interval": 5.0}},
                    {"type": "EXT", "params": {}},
                ],
                "stimuli": ["s0", "s1"],
                "component_duration": 60.0,
            },
        },
    )
    for t in range(1, 186):
        multiple_timed.add(
            now=float(t), event={"time": float(t), "operandum": "main"}
        )
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "multiple_component_duration.json",
            multiple_timed,
        )
    )

    # Mult(Mix(FT 2.75-s, EXT) @components(duration=3-s), EXT)
    # @components(duration=10-s)
    nested_periods = FixtureSpec(
        name="multiple-nested-periods-first-step-22",
        description=(
            "Multiple changing every 10 of a Mixed FT(2.75), EXT changing "
            "every 3, and EXT. Nobody steps before 22. The Mixed is in force "
            "from 0 to 10 and from 20 on, and its FT from 0 to 3, 6 to 9 and "
            "22 to 25. Without a step before it, the interval begins when FT is "
            "entered at 6. It has run 3 at 9, so it is over at the first step."
        ),
        schedule={
            "type": "Multiple",
            "params": {
                "components": [
                    {
                        "type": "Mixed",
                        "params": {
                            "components": [
                                {"type": "FT", "params": {"interval": 2.75}},
                                {"type": "EXT", "params": {}},
                            ],
                            "component_duration": 3.0,
                        },
                    },
                    {"type": "EXT", "params": {}},
                ],
                "component_duration": 10.0,
            },
        },
    )
    for t in (22.0, 24.0, 25.0, 40.0, 45.0, 50.0, 70.0, 100.0):
        nested_periods.add(now=t)
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "multiple_nested_periods.json",
            nested_periods,
        )
    )

    # Mult(Tand(FI 5-s, FT 3-s), EXT, BO=3-s) @components(duration=6-s,
    # order="random", max_in_a_row=2, per_session=4, at_end="finish")
    multiple_limits = FixtureSpec(
        name="multiple-limits-finish-blackout-seed3",
        description=(
            "Multiple tandem FI(5) FT(3), EXT of 6 each, separated by a "
            "blackout of 3: four presentations of each in a random order "
            "(seed 3), the same one at most twice in a row. A delay in "
            "progress at the end is finished, with the reinforcer of 2, "
            "which is left out of the times."
        ),
        schedule={
            "type": "Multiple",
            "params": {
                "components": [
                    {
                        "type": "Tandem",
                        "params": {
                            "components": [
                                {"type": "FI", "params": {"interval": 5.0}},
                                {"type": "FT", "params": {"interval": 3.0}},
                            ]
                        },
                    },
                    {"type": "EXT", "params": {}},
                ],
                "stimuli": ["s0", "s1"],
                "component_duration": 6.0,
                "order": "random",
                "seed": 3,
                "max_in_a_row": 2,
                "per_session": 4,
                "at_end": "finish",
                "reinforcer_duration": 2.0,
                "blackout": 3.0,
            },
        },
    )
    for t in range(0, 91):
        multiple_limits.add(
            now=float(t), event={"time": float(t), "operandum": "main"}
        )
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "multiple_limits_seeded_3.json",
            multiple_limits,
        )
    )

    # Mix(FI 5-s, EXT) @components(duration=10-s, unobtained="cancel")
    mixed_cancel = FixtureSpec(
        name="mixed-unobtained-cancel",
        description=(
            "Mixed FI(5), EXT changing every 10. No response comes before "
            "11, so the reinforcer set up at 5 is cancelled at 10, and the "
            "next interval runs from the return at 20."
        ),
        schedule={
            "type": "Mixed",
            "params": {
                "components": [
                    {"type": "FI", "params": {"interval": 5.0}},
                    {"type": "EXT", "params": {}},
                ],
                "component_duration": 10.0,
                "unobtained": "cancel",
            },
        },
    )
    for t in range(1, 51):
        mixed_cancel.add(
            now=float(t),
            event={"time": float(t), "operandum": "main"} if t >= 11 else None,
        )
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "mixed_unobtained_cancel.json",
            mixed_cancel,
        )
    )

    # --- Compound: Mixed ----------------------------------------------

    # Mix(FI 5-s, EXT, FI 3-s) @components(duration=10-s, order="random")
    # with a 4-s reinforcer left out.
    mixed_random = FixtureSpec(
        name="mixed-random-order-reinforcer-duration-seed7",
        description=(
            "Mixed FI(5), EXT, FI(3) changing every 10 in a random order "
            "(seed 7), with the clocks stopped for the 4 of each reinforcer."
        ),
        schedule={
            "type": "Mixed",
            "params": {
                "components": [
                    {"type": "FI", "params": {"interval": 5.0}},
                    {"type": "EXT", "params": {}},
                    {"type": "FI", "params": {"interval": 3.0}},
                ],
                "component_duration": 10.0,
                "order": "random",
                "seed": 7,
                "reinforcer_duration": 4.0,
            },
        },
    )
    for t in range(1, 201):
        mixed_random.add(
            now=float(t), event={"time": float(t), "operandum": "main"}
        )
    fixtures.append(
        (
            CONFORMANCE_DIR / "compound" / "mixed_random_order_seeded_7.json",
            mixed_random,
        )
    )

    mixed = FixtureSpec(
        name="mixed-fr2-fr3",
        description=(
            "Mixed FR(2) / FR(3): the same component sequence as Multiple "
            "but with no S^D. On reinforcement the active index advances "
            "and wraps after the last component; current_component is the "
            "integer index."
        ),
        schedule={
            "type": "Mixed",
            "params": {
                "components": [
                    {"type": "FR", "params": {"n": 2}},
                    {"type": "FR", "params": {"n": 3}},
                ],
            },
        },
    )
    # Component 0 (FR 2) reinforces at t=2, component 1 (FR 3) at t=5,
    # then the index wraps back to component 0.
    for t in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]:
        mixed.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "mixed_fr2_fr3.json", mixed)
    )

    # --- Compound: Conjunctive ----------------------------------------

    conj = FixtureSpec(
        name="conjunctive-fr3-fi5",
        description=(
            "Conjunctive FR(3) AND FI(5): reinforcement once both requirements "
            "have been met since the preceding reinforcement, in either order "
            "(Herrnstein & Morse, 1958). FR(3) is met at t=3 and held; FI(5) "
            "is met by the response at t=6, which is reinforced and restarts "
            "both. FR(3) is met again at t=9 and FI(5), timed from t=6, by "
            "the response at t=12."
        ),
        schedule={
            "type": "Conjunctive",
            "params": {
                "first": {"type": "FR", "params": {"n": 3}},
                "second": {"type": "FI", "params": {"interval": 5.0}},
            },
        },
    )
    conj.add(now=0.0, event=None)  # anchors FI at 0 (arms at 5)
    for t in [1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 12.0]:
        conj.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "conjunctive_fr3_fi5.json", conj)
    )

    # --- Compound: Tandem ---------------------------------------------

    tandem = FixtureSpec(
        name="tandem-fr2-fr3",
        description=(
            "Tandem FR(2) -> FR(3): structurally a chain but with no "
            "distinctive stimuli. The non-terminal FR(2) transitions "
            "silently (no primary SR+); the terminal FR(3) delivers "
            "primary SR+ on the 5th response overall."
        ),
        schedule={
            "type": "Tandem",
            "params": {
                "components": [
                    {"type": "FR", "params": {"n": 2}},
                    {"type": "FR", "params": {"n": 3}},
                ],
            },
        },
    )
    # Link 0 (FR 2): 2 responses -> silent transition to link 1.
    tandem.add(now=1.0, event={"time": 1.0, "operandum": "main"})
    tandem.add(now=2.0, event={"time": 2.0, "operandum": "main"})
    # Link 1 (FR 3): 3 responses -> primary SR+ on the 5th overall.
    tandem.add(now=3.0, event={"time": 3.0, "operandum": "main"})
    tandem.add(now=4.0, event={"time": 4.0, "operandum": "main"})
    tandem.add(now=5.0, event={"time": 5.0, "operandum": "main"})
    # Cycle back: 2 responses -> silent transition again.
    tandem.add(now=6.0, event={"time": 6.0, "operandum": "main"})
    tandem.add(now=7.0, event={"time": 7.0, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "tandem_fr_fr.json", tandem)
    )

    # --- Compound: SecondOrder ----------------------------------------

    second_order = FixtureSpec(
        name="second-order-fr2-fr3",
        description=(
            "SecondOrder(overall=FR(2), unit=FR(3)): each completion of the "
            "FR(3) unit is fed to the overall as one synthetic response "
            "(operandum __unit_completion__) and the unit is reset. The first "
            "unit completion at t=3 carries unit_completed with no SR+; the "
            "second at t=6 completes the overall FR(2) and delivers SR+ with "
            "second_order. A tick between them changes nothing."
        ),
        schedule={
            "type": "SecondOrder",
            "params": {
                "overall": {"type": "FR", "params": {"n": 2}},
                "unit": {"type": "FR", "params": {"n": 3}},
            },
        },
    )
    for t in [1.0, 2.0, 3.0]:
        second_order.add(now=t, event={"time": t, "operandum": "main"})
    second_order.add(now=3.5, event=None)
    for t in [4.0, 5.0, 6.0, 7.0]:
        second_order.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "second_order_fr2_fr3.json", second_order)
    )

    # --- Compound: Overlay --------------------------------------------

    overlay = FixtureSpec(
        name="overlay-fr2-fr3",
        description=(
            "Overlay(base=FR(2), punisher=FR(3)): both components see every "
            "response. Base alone fires at t=2 and t=4 (SR+, magnitude 1); "
            "the punisher alone fires at t=3 (SR-, magnitude -1). At t=6 "
            "both fire on the same step, so the surfaced reinforcer carries "
            "net_magnitude = 1 - 1 = 0 and label SR0. A tick changes nothing."
        ),
        schedule={
            "type": "Overlay",
            "params": {
                "base": {"type": "FR", "params": {"n": 2}},
                "punisher": {"type": "FR", "params": {"n": 3}},
            },
        },
    )
    for t in [1.0, 2.0, 3.0, 4.0]:
        overlay.add(now=t, event={"time": t, "operandum": "main"})
    overlay.add(now=4.5, event=None)
    for t in [5.0, 6.0]:
        overlay.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "overlay_fr2_fr3.json", overlay)
    )

    # --- Compound: Interpolate ----------------------------------------

    interp = FixtureSpec(
        name="interpolate-fr2-ext-i10-p4",
        description=(
            "Interpolate(base=FR(2), probe=EXT, interval=10, "
            "probe_duration=4, first_probe_at=5): the first step anchors the "
            "session at t=0, so probe windows are [5, 9) and [15, 19). Base "
            "FR(2) reinforces at t=2; the response at t=3 leaves its count "
            "at 1. Responses at t=6 and t=8 fall in the probe (EXT, "
            "in_probe=true) and do not advance base. At t=9 the window has "
            "closed (half-open end), base resumes from count 1 and "
            "reinforces. The same repeats around the second window: t=15 "
            "probe, t=19 and t=20 base, reinforced at t=20."
        ),
        schedule={
            "type": "Interpolate",
            "params": {
                "base": {"type": "FR", "params": {"n": 2}},
                "probe": {"type": "EXT", "params": {}},
                "interval": 10.0,
                "probe_duration": 4.0,
                "first_probe_at": 5.0,
            },
        },
    )
    interp.add(now=0.0, event=None)
    for t in [1.0, 2.0, 3.0, 6.0, 8.0, 9.0, 15.0, 19.0, 20.0]:
        interp.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "interpolate_fr2_ext.json", interp)
    )

    # --- Compound: Alternative ----------------------------------------

    alt = FixtureSpec(
        name="alternative-fr5-ft10",
        description=(
            "Alternative(FR(5), FT(10)): whichever fires first wins, and "
            "both start again at the reinforcer. FR(5) wins at t=5, so "
            "FT(10) wins at t=15, whenever the steps between fall."
        ),
        schedule={
            "type": "Alternative",
            "params": {
                "first": {"type": "FR", "params": {"n": 5}},
                "second": {"type": "FT", "params": {"interval": 10.0}},
            },
        },
    )
    # 5 responses before 10s anchor -> first wins at t=5.
    for t in [1.0, 2.0, 3.0, 4.0, 5.0]:
        alt.add(now=t, event={"time": t, "operandum": "main"})
    # FT is timed from the reinforcer at 5, not from the step at 6.
    for t in [6.0, 14.5, 15.0, 24.5, 25.0]:
        alt.add(now=t, event=None)
    fixtures.append(
        (CONFORMANCE_DIR / "compound" / "alternative_fr_ft.json", alt)
    )

    # --- Differential: DRO resetting & momentary -----------------------

    dro_reset = FixtureSpec(
        name="dro-resetting-5",
        description=(
            "DRO 5s resetting: response resets timer; 5s without "
            "response -> reinforcer."
        ),
        schedule={
            "type": "DRO",
            "params": {"interval": 5.0, "dro_type": "resetting"},
        },
    )
    # Anchor at t=0; tick at t=3 -> no fire.
    dro_reset.add(now=0.0, event=None)
    dro_reset.add(now=3.0, event=None)
    # Response at t=4 resets timer -> no fire.
    dro_reset.add(now=4.0, event={"time": 4.0, "operandum": "main"})
    # Tick at 9.0 (5s after reset) -> fire.
    dro_reset.add(now=9.0, event=None)
    # Tick at 14.0 (5s after reinforcer) -> fire again.
    dro_reset.add(now=14.0, event=None)
    fixtures.append(
        (CONFORMANCE_DIR / "differential" / "dro_resetting.json", dro_reset)
    )

    dro_mom = FixtureSpec(
        name="dro-momentary-5",
        description=(
            "DRO 5s momentary: boundary check every 5s; reinforce iff "
            "no response in [anchor, now)."
        ),
        schedule={
            "type": "DRO",
            "params": {"interval": 5.0, "dro_type": "momentary"},
        },
    )
    dro_mom.add(now=0.0, event=None)
    # Response at t=2 -> blocks window 1.
    dro_mom.add(now=2.0, event={"time": 2.0, "operandum": "main"})
    dro_mom.add(now=5.0, event=None)   # boundary: response occurred -> no
    # Window 2: no responses before boundary 10.
    dro_mom.add(now=10.0, event=None)  # reinforce
    # Window 3: response at 12 -> blocks.
    dro_mom.add(now=12.0, event={"time": 12.0, "operandum": "main"})
    dro_mom.add(now=15.0, event=None)  # no
    fixtures.append(
        (CONFORMANCE_DIR / "differential" / "dro_momentary.json", dro_mom)
    )

    drl = FixtureSpec(
        name="drl-3",
        description="DRL 3: reinforce if IRT >= 3s.",
        schedule={"type": "DRL", "params": {"interval": 3.0}},
    )
    drl.add(now=0.0, event={"time": 0.0, "operandum": "main"})  # first -> yes
    drl.add(now=1.0, event={"time": 1.0, "operandum": "main"})  # IRT 1 -> no
    drl.add(now=5.0, event={"time": 5.0, "operandum": "main"})  # IRT 4 -> yes
    drl.add(now=6.0, event={"time": 6.0, "operandum": "main"})  # IRT 1 -> no
    drl.add(now=9.0, event={"time": 9.0, "operandum": "main"})  # IRT 3 -> yes
    fixtures.append(
        (CONFORMANCE_DIR / "differential" / "drl_basic.json", drl)
    )

    drh = FixtureSpec(
        name="drh-3-per-2",
        description="DRH 3 responses within 2s sliding window.",
        schedule={
            "type": "DRH",
            "params": {"response_count": 3, "time_window": 2.0},
        },
    )
    drh.add(now=0.0, event={"time": 0.0, "operandum": "main"})
    drh.add(now=0.5, event={"time": 0.5, "operandum": "main"})
    drh.add(now=1.0, event={"time": 1.0, "operandum": "main"})  # reinforce
    drh.add(now=1.5, event={"time": 1.5, "operandum": "main"})  # reinforce
    drh.add(now=5.0, event={"time": 5.0, "operandum": "main"})  # lone -> no
    fixtures.append(
        (CONFORMANCE_DIR / "differential" / "drh_basic.json", drh)
    )

    pctl = FixtureSpec(
        name="percentile-irt-r75-w3-above",
        description=(
            "Percentile(target=irt, rank=75, window=3, direction=above): the "
            "response at t=0 anchors the IRT clock; the next three IRTs "
            "(1, 2, 3) fill the window and never reinforce. Each later "
            "response is compared with the 75th percentile of the window "
            "before its own IRT is added (linear interpolation, h = 0.75 * "
            "2 = 1.5): t=7 IRT 1 < 2.5 no; t=10 IRT 3 >= 2.5 reinforced; "
            "t=12 IRT 2 < 3 (window 3, 1, 3) no; t=14.5 IRT 2.5 >= 2.5 "
            "reinforced at the equality boundary. A tick changes nothing."
        ),
        schedule={
            "type": "Percentile",
            "params": {
                "target": "irt",
                "rank": 75,
                "window": 3,
                "direction": "above",
            },
        },
    )
    for t in [0.0, 1.0, 3.0, 6.0, 7.0]:
        pctl.add(now=t, event={"time": t, "operandum": "main"})
    pctl.add(now=8.0, event=None)
    for t in [10.0, 12.0, 14.5]:
        pctl.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "differential" / "percentile_irt_r75_w3.json", pctl)
    )

    pctl0 = FixtureSpec(
        name="percentile-irt-r0-w2-above",
        description=(
            "Percentile(target=irt, rank=0, window=2, direction=above): rank 0 "
            "is a valid rank (the 0th percentile is the smallest IRT in the "
            "window). The response at t=0 anchors the IRT clock; IRTs 1 and 2 "
            "fill the window and never reinforce. t=3.5 IRT 0.5 < 1 (minimum "
            "of 1, 2) no; a tick changes nothing; t=5.5 IRT 2 >= 0.5 (minimum "
            "of 2, 0.5) reinforced; t=5.9 IRT 0.4 < 0.5 (minimum of 0.5, 2) no."
        ),
        schedule={
            "type": "Percentile",
            "params": {
                "target": "irt",
                "rank": 0,
                "window": 2,
                "direction": "above",
            },
        },
    )
    for t in [0.0, 1.0, 3.0, 3.5]:
        pctl0.add(now=t, event={"time": t, "operandum": "main"})
    pctl0.add(now=4.0, event=None)
    for t in [5.5, 5.9]:
        pctl0.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "differential" / "percentile_irt_r0_w2.json", pctl0)
    )

    # Integer index boundaries: rank * (window - 1) is a multiple of 100, so
    # the percentile is one sample exactly, while rank / 100 * (window - 1)
    # in floats lands just above (rank 28, window 26) or just below (rank 29,
    # window 101) that index. Times are in milliseconds with a short IRT of
    # 1000 and a long one of 3_600_000, wide enough that interpolating from
    # the float index moves the threshold by more than the time tolerance.
    short_ms, long_ms = 1000.0, 3_600_000.0
    for rank, window, direction, n_short, probe in (
        (28, 26, "above", 8, short_ms),
        (29, 101, "below", 29, long_ms),
    ):
        index = rank * (window - 1) // 100
        tie = "short" if probe == short_ms else "long"
        boundary = FixtureSpec(
            name=f"percentile-irt-r{rank}-w{window}-{direction}-integer-index",
            description=(
                f"Percentile(target=irt, rank={rank}, window={window}, "
                f"direction={direction}) in milliseconds: {rank} * "
                f"{window - 1} / 100 = {index} exactly, so the threshold is "
                f"sample {index} of the sorted window. The response at t=0 "
                f"anchors the IRT clock; {n_short} IRTs of {short_ms:g} and "
                f"{window - n_short} of {long_ms:g} fill the window and never "
                f"reinforce. Sample {index} is the {tie} IRT, and the last "
                f"response has an IRT of {probe:g}, equal to the threshold, "
                "so it is reinforced at the equality boundary."
            ),
            schedule={
                "type": "Percentile",
                "params": {
                    "target": "irt",
                    "rank": rank,
                    "window": window,
                    "direction": direction,
                },
            },
        )
        t = 0.0
        boundary.add(now=t, event={"time": t, "operandum": "main"})
        irts = [short_ms] * n_short + [long_ms] * (window - n_short)
        for irt in [*irts, probe]:
            t += irt
            boundary.add(now=t, event={"time": t, "operandum": "main"})
        fixtures.append(
            (
                CONFORMANCE_DIR
                / "differential"
                / f"percentile_irt_r{rank}_w{window}_integer_index.json",
                boundary,
            )
        )

    lag = FixtureSpec(
        name="lag-2-length-2",
        description=(
            "Lag(n=2, length=2): a unit is two consecutive responses read as "
            "their operanda; units do not overlap. A unit is reinforced at "
            "its second response iff it differs from each of the previous "
            "two units (fewer while fewer exist). Units LL (first, "
            "reinforced), LR (reinforced), LL (equals the unit two back, "
            "no), RR (reinforced), LL (equals the unreinforced LL two "
            "units back, no). The "
            "unreinforced LL still enters the comparison list. A tick "
            "changes nothing; the first response of a unit never "
            "reinforces."
        ),
        schedule={"type": "Lag", "params": {"n": 2, "length": 2}},
    )
    for i, op in enumerate(["left", "left", "left", "right", "left"]):
        t = float(i + 1)
        lag.add(now=t, event={"time": t, "operandum": op})
    lag.add(now=5.5, event=None)
    for i, op in enumerate(["left", "right", "right", "left", "left"]):
        t = float(i + 6)
        lag.add(now=t, event={"time": t, "operandum": op})
    fixtures.append((CONFORMANCE_DIR / "differential" / "lag_2_length_2.json", lag))

    # --- Progressive Ratio --------------------------------------------

    pr = FixtureSpec(
        name="pr-arithmetic-1-1",
        description=(
            "ProgressiveRatio arithmetic(start=1, step=1): requirements "
            "1, 2, 3, 4, 5, ..."
        ),
        schedule={
            "type": "ProgressiveRatio",
            "params": {"step": "arithmetic", "start": 1, "step_size": 1},
        },
    )
    # 15 responses; reinforces on counts 1, 1+2=3, 3+3=6, 6+4=10, 10+5=15.
    for t in [float(i) for i in range(1, 16)]:
        pr.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "progressive" / "pr_arithmetic.json", pr)
    )

    ilock = FixtureSpec(
        name="interlocking-r4-t8",
        description=(
            "InterlockingSchedule(initial_ratio=4, decay_time=8): the "
            "response that makes n * 8 >= 4 * (8 - t) is reinforced, so the "
            "requirement is max(1, ceil(4 * (1 - t/8))) for t since the "
            "last reinforcer (the first tick anchors t=0). The 3rd response "
            "meets the requirement ceil(2.5) = 3 at t=3; 1 response meets "
            "the requirement 1 at t=9 (6 s later); 11 s later t >= T, the "
            "requirement is 1 and the response at t=20 reinforces. A bare "
            "tick never reinforces."
        ),
        schedule={
            "type": "InterlockingSchedule",
            "params": {"initial_ratio": 4, "decay_time": 8.0},
        },
    )
    ilock.add(now=0.0, event=None)
    for t in [1.0, 2.0, 3.0, 9.0, 20.0]:
        ilock.add(now=t, event={"time": t, "operandum": "main"})
    ilock.add(now=21.0, event=None)
    fixtures.append(
        (CONFORMANCE_DIR / "progressive" / "interlocking_r4_t8.json", ilock)
    )

    ilock_exact = FixtureSpec(
        name="interlocking-r10-t10-exact",
        description=(
            "InterlockingSchedule(initial_ratio=10, decay_time=10): the "
            "response that makes n * 10 >= 10 * (10 - t) is reinforced, "
            "compared exactly on the decimal times, so the requirement is "
            "max(1, ceil(10 * (1 - t/10))). The first tick anchors t=0.1. "
            "At t=4.1 (4 s later; floating point gives 6.000000000000001) "
            "the requirement is 6 and the 6th response reinforces. At "
            "t=12.1 (8 s later; floating point gives 1.9999999999999996) it "
            "is 2. At t=19.6 (7.5 s later) it is ceil(2.5) = 3. At t=28.6 "
            "(9 s later) it is 1, and at t=50 (more than 10 s later) it is "
            "1."
        ),
        schedule={
            "type": "InterlockingSchedule",
            "params": {"initial_ratio": 10, "decay_time": 10.0},
        },
    )
    ilock_exact.add(now=0.1, event=None)
    for t in [4.1] * 6 + [12.1] * 2 + [19.6] * 3 + [28.6, 50.0]:
        ilock_exact.add(now=t, event={"time": t, "operandum": "main"})
    ilock_exact.add(now=51.0, event=None)
    fixtures.append(
        (
            CONFORMANCE_DIR / "progressive" / "interlocking_r10_t10_exact.json",
            ilock_exact,
        )
    )

    adjusting = FixtureSpec(
        name="adjusting-ratio-s2-step1-max3",
        description=(
            "AdjustingSchedule(target=ratio, start=2, step=1, maximum=3): an "
            "FR whose requirement rises by 1 after each reinforcer, clamped "
            "at 3. Requirement 2 is met at t=2 (value -> 3), requirement 3 at "
            "t=5 (value 4 is clamped back to 3), and requirement 3 again at "
            "t=8. A tick does not count as a response."
        ),
        schedule={
            "type": "AdjustingSchedule",
            "params": {
                "target": "ratio",
                "start": 2.0,
                "step": 1.0,
                "maximum": 3.0,
            },
        },
    )
    for t in [1.0, 2.0, 3.0]:
        adjusting.add(now=t, event={"time": t, "operandum": "main"})
    adjusting.add(now=3.5, event=None)
    for t in [4.0, 5.0, 6.0, 7.0, 8.0]:
        adjusting.add(now=t, event={"time": t, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "progressive" / "adjusting_ratio_s2_max3.json", adjusting)
    )

    # --- Aversive control ---------------------------------------------

    sidman = FixtureSpec(
        name="sidman-ssi5-rsi3",
        description=(
            "Sidman(shock_shock_interval=5, response_shock_interval=3): the "
            "first shock is due at t=5 and is delivered as an SR- with "
            "magnitude -1. A response at t=7 postpones the next shock to "
            "t=10 (R-S), so the tick at t=9 delivers nothing and t=10 "
            "shocks. Responses at t=12 and t=14 push the shock to t=17; "
            "the tick at t=16 is quiet and t=17 shocks."
        ),
        schedule={
            "type": "Sidman",
            "params": {"shock_shock_interval": 5.0, "response_shock_interval": 3.0},
        },
    )
    sidman.add(now=0.0, event=None)
    sidman.add(now=5.0, event=None)
    sidman.add(now=7.0, event={"time": 7.0, "operandum": "main"})
    sidman.add(now=9.0, event=None)
    sidman.add(now=10.0, event=None)
    sidman.add(now=12.0, event={"time": 12.0, "operandum": "main"})
    sidman.add(now=14.0, event={"time": 14.0, "operandum": "main"})
    sidman.add(now=16.0, event=None)
    sidman.add(now=17.0, event=None)
    fixtures.append((CONFORMANCE_DIR / "aversive" / "sidman_ssi5_rsi3.json", sidman))

    disc_avoid = FixtureSpec(
        name="discriminated-avoidance-w3-iti4",
        description=(
            "DiscriminatedAvoidance(warning_duration=3, iti=4): the ITI runs "
            "from t=0 and the warning stimulus starts at t=4. A response at "
            "t=5 avoids (no SR-); a response at t=6 falls in the ITI and is "
            "ignored. The warning starts again at t=9 and, with no response, "
            "the tick at t=12 delivers a shock. The next warning starts at "
            "t=16 and a response on that same step avoids immediately."
        ),
        schedule={
            "type": "DiscriminatedAvoidance",
            "params": {"warning_duration": 3.0, "iti": 4.0},
        },
    )
    disc_avoid.add(now=0.0, event=None)
    disc_avoid.add(now=4.0, event=None)
    disc_avoid.add(now=5.0, event={"time": 5.0, "operandum": "main"})
    disc_avoid.add(now=6.0, event={"time": 6.0, "operandum": "main"})
    disc_avoid.add(now=9.0, event=None)
    disc_avoid.add(now=11.0, event=None)
    disc_avoid.add(now=12.0, event=None)
    disc_avoid.add(now=14.0, event=None)
    disc_avoid.add(now=16.0, event={"time": 16.0, "operandum": "main"})
    fixtures.append(
        (CONFORMANCE_DIR / "aversive" / "discriminated_avoidance_w3_iti4.json", disc_avoid)
    )

    escape = FixtureSpec(
        name="escape-trial3-iti2",
        description=(
            "Escape(trial_duration=3, iti=2), ticked every 1 s while the "
            "shock is on; every shock tick emits one SR- (continuous "
            "emission), so the tick interval sets the SR- count. Trial 0: "
            "shock_onset at t=0, shock at t=1, a response at t=1.5 escapes. "
            "The ITI ends at t=3.5 and trial 1 starts with shock_onset; "
            "shock at t=4.5 and t=5.5; with no response the tick at t=6.5 "
            "ends the trial as failed. A response at t=7 falls in the ITI "
            "and is ignored; trial 2 starts at t=8.5."
        ),
        schedule={
            "type": "Escape",
            "params": {"trial_duration": 3.0, "iti": 2.0},
        },
    )
    escape.add(now=0.0, event=None)
    escape.add(now=1.0, event=None)
    escape.add(now=1.5, event={"time": 1.5, "operandum": "main"})
    escape.add(now=2.5, event=None)
    for t in [3.5, 4.5, 5.5, 6.5]:
        escape.add(now=t, event=None)
    escape.add(now=7.0, event={"time": 7.0, "operandum": "main"})
    escape.add(now=8.5, event=None)
    fixtures.append((CONFORMANCE_DIR / "aversive" / "escape_trial3_iti2.json", escape))

    # --- Trial-based (seeded) -----------------------------------------

    mts = FixtureSpec(
        name="mts-n2-seed7",
        description=(
            "MatchingToSample(n_comparisons=2, sample_duration=1, "
            "choice_timeout=3, iti=1, seed=7): Python's Mersenne Twister "
            "with seed 7 picks the correct comparisons choice_1, choice_0, "
            "choice_1 for trials 0-2. Trial 0: a response during the sample "
            "(t=0.5) is ignored; the choice opens at t=1 and choice_1 at "
            "t=1.5 is correct (default CRF). Trial 1 starts at t=2.5, the "
            "choice opens at t=3.5 and choice_1 at t=4 is incorrect (no "
            "consequence). Trial 2 starts at t=5, the choice opens at t=6 "
            "and the tick at t=9.5 times it out as incorrect."
        ),
        schedule={
            "type": "MatchingToSample",
            "params": {
                "n_comparisons": 2,
                "sample_duration": 1.0,
                "choice_timeout": 3.0,
                "iti": 1.0,
                "consequence": None,
                "incorrect": None,
                "seed": 7,
            },
        },
    )
    mts.add(now=0.0, event=None)
    mts.add(now=0.5, event={"time": 0.5, "operandum": "choice_1"})
    mts.add(now=1.0, event=None)
    mts.add(now=1.5, event={"time": 1.5, "operandum": "choice_1"})
    mts.add(now=2.0, event=None)
    for t in [2.5, 3.5]:
        mts.add(now=t, event=None)
    mts.add(now=4.0, event={"time": 4.0, "operandum": "choice_1"})
    for t in [5.0, 6.0, 9.5]:
        mts.add(now=t, event=None)
    fixtures.append((CONFORMANCE_DIR / "trial" / "mts_n2_seed7.json", mts))

    mts_ab = [
        {"sample": f"A{i}", "correct": f"B{i}", "comparisons": ["B1", "B2", "B3"]}
        for i in (1, 2, 3)
    ]
    mts_ba = [
        {"sample": f"B{i}", "correct": f"A{i}", "comparisons": ["A1", "A2", "A3"]}
        for i in (1, 2, 3)
    ]
    mts_tt = FixtureSpec(
        name="mts-trialtypes-seed3",
        description=(
            "MatchingToSample(n_comparisons=3, sample_duration=0, "
            "choice_timeout=2, iti=1, seed=3) with three AB baseline trial "
            "types (A1->B1, A2->B2, A3->B3) and three BA probe trial types "
            "(B1->A1, B2->A2, B3->A3). Python's Mersenne Twister with seed 3 "
            "orders the six-trial block A1, A3, B1, B3, B2, A2 and shuffles "
            "each trial's comparisons. One choice per trial at 2k+0.5: "
            "baseline A1 correct (reinforced), baseline A3 incorrect, probe "
            "B1 correct (not reinforced), probe B3 incorrect, probe B2 "
            "correct (not reinforced), baseline A2 correct (reinforced). "
            "Each ITI ends at 2k+1.5, which starts the next trial."
        ),
        schedule={
            "type": "MatchingToSample",
            "params": {
                "n_comparisons": 3,
                "sample_duration": 0.0,
                "choice_timeout": 2.0,
                "iti": 1.0,
                "consequence": None,
                "incorrect": None,
                "seed": 3,
                "trial_types": mts_ab,
                "probe_trial_types": mts_ba,
            },
        },
    )
    for k, op in enumerate(
        ["choice_1", "choice_0", "choice_0", "choice_0", "choice_1", "choice_1"]
    ):
        t = 2.0 * k
        mts_tt.add(now=t, event=None)
        mts_tt.add(now=t + 0.5, event={"time": t + 0.5, "operandum": op})
    mts_tt.add(now=12.0, event=None)
    fixtures.append(
        (CONFORMANCE_DIR / "trial" / "mts_trialtypes_seed3.json", mts_tt)
    )

    mts_corr = FixtureSpec(
        name="mts-n2-seed7-correction1",
        description=(
            "MatchingToSample(n_comparisons=2, choice_timeout=3, iti=1, seed=7, "
            "correction bounded limit 1): an incorrect baseline trial is "
            "repeated once after the ITI with the same correct operandum and "
            "no draw from the RNG, so the drawn sequence is the one of "
            "mts-n2-seed7 (choice_1, choice_0, choice_1). Trial 0 (choice_1): "
            "choice_0 at t=0.5 is incorrect. Trial 1 repeats it "
            "(correction_trial true); choice_0 at t=2 is incorrect again and "
            "the limit is used up. Trial 2 draws choice_0; choice_1 at t=3.5 "
            "is incorrect. Trial 3 repeats it; choice_0 at t=5 is correct "
            "(default CRF). Trial 4 draws choice_1 at t=6 and the tick at "
            "t=9.5 times it out as incorrect. Trial 5 repeats it from t=10 "
            "(seen at the tick at t=10.5); choice_1 at t=11 is correct."
        ),
        schedule={
            "type": "MatchingToSample",
            "params": {
                "n_comparisons": 2,
                "sample_duration": 0.0,
                "choice_timeout": 3.0,
                "iti": 1.0,
                "consequence": None,
                "incorrect": None,
                "seed": 7,
                "correction": {"mode": "bounded", "limit": 1},
            },
        },
    )
    mts_corr.add(now=0.0, event=None)
    for t, op in [(0.5, "choice_0"), (2.0, "choice_0"), (3.5, "choice_1"), (5.0, "choice_0")]:
        mts_corr.add(now=t, event={"time": t, "operandum": op})
        mts_corr.add(now=t + 1.0, event=None)
    for t in [9.5, 10.5]:
        mts_corr.add(now=t, event=None)
    mts_corr.add(now=11.0, event={"time": 11.0, "operandum": "choice_1"})
    mts_corr.add(now=12.0, event=None)
    fixtures.append(
        (CONFORMANCE_DIR / "trial" / "mts_n2_seed7_correction1.json", mts_corr)
    )

    mts_ret = FixtureSpec(
        name="mts-retention-seed7",
        description=(
            "MatchingToSample(n_comparisons=2, sample_duration=1, "
            "retention_interval=2, choice_timeout=3, iti=1, seed=7, "
            "correction=1): the retention interval runs from the end of the "
            "sample to the onset of the comparisons, and responses during it "
            "have no effect. The draws are those of mts-n2-seed7 (choice_1, "
            "choice_0, choice_1). Trial 0 (choice_1): sample 0-1, retention "
            "1-3; the correct comparison at t=1 (the end of the sample) and "
            "at t=2 is ignored and at t=3, the end of the interval, is "
            "correct (default CRF). Trial 1 (choice_0) starts at t=4: "
            "retention 5-7; the wrong comparison at t=6 is ignored and at "
            "t=7.5 is incorrect. Trial 2 repeats it from t=8.5 with its own "
            "interval 9.5-11.5; choice_0 at t=10 is ignored and at t=12 is "
            "correct. Trial 3 (choice_1) starts at t=13; the comparisons "
            "come on at t=16 and the tick at t=19.5 times the choice out at "
            "t=19 as incorrect. Trial 4 repeats it from t=20."
        ),
        schedule={
            "type": "MatchingToSample",
            "params": {
                "n_comparisons": 2,
                "sample_duration": 1.0,
                "retention_interval": 2.0,
                "choice_timeout": 3.0,
                "consequence": None,
                "incorrect": None,
                "iti": 1.0,
                "seed": 7,
                "correction": {"mode": "bounded", "limit": 1},
            },
        },
    )
    for t, op in (
        (0.0, None),
        (1.0, "choice_1"),
        (2.0, "choice_1"),
        (2.5, "sample"),
        (3.0, "choice_1"),
        (4.0, None),
        (5.0, None),
        (6.0, "choice_1"),
        (7.0, None),
        (7.5, "choice_1"),
        (8.5, None),
        (9.5, None),
        (10.0, "choice_0"),
        (11.5, None),
        (12.0, "choice_0"),
        (13.0, None),
        (14.0, None),
        (16.0, None),
        (19.0, None),
        (19.5, None),
        (20.0, None),
        (21.0, None),
    ):
        mts_ret.add(now=t, event=None if op is None else {"time": t, "operandum": op})
    fixtures.append((CONFORMANCE_DIR / "trial" / "mts_retention_seed7.json", mts_ret))

    gonogo = FixtureSpec(
        name="gonogo-p05-seed1",
        description=(
            "GoNoGo(go_probability=0.5, response_window=2, iti=1, seed=1): "
            "Python's Mersenne Twister with seed 1 draws Go, NoGo, NoGo, Go "
            "for trials 0-3. Trial 0 (Go): a response at t=0.5 is correct "
            "(default CRF). Trial 1 (NoGo) starts at t=1.5; a response at "
            "t=2 is a false alarm (no consequence). Trial 2 (NoGo) starts at "
            "t=3; the tick at t=5 closes the window as correct_withhold "
            "(correct_nogo_schedule null, so no reinforcer). Trial 3 (Go) "
            "starts at t=6; the tick at t=8 closes it as a miss "
            "(incorrect)."
        ),
        schedule={
            "type": "GoNoGo",
            "params": {
                "go_probability": 0.5,
                "response_window": 2.0,
                "iti": 1.0,
                "correct_go_schedule": None,
                "correct_nogo_schedule": None,
                "false_alarm": None,
                "seed": 1,
            },
        },
    )
    gonogo.add(now=0.0, event=None)
    gonogo.add(now=0.5, event={"time": 0.5, "operandum": "main"})
    gonogo.add(now=1.5, event=None)
    gonogo.add(now=2.0, event={"time": 2.0, "operandum": "main"})
    for t in [3.0, 5.0, 6.0, 8.0]:
        gonogo.add(now=t, event=None)
    fixtures.append((CONFORMANCE_DIR / "trial" / "gonogo_p05_seed1.json", gonogo))

    gonogo_miss = FixtureSpec(
        name="gonogo-miss-seed1",
        description=(
            "GoNoGo(go_probability=0.5, response_window=2, iti=1, seed=1, "
            "false_alarm=EXT, miss=FT(4)) without any response: the trial "
            "types are Go, NoGo, NoGo, Go as in gonogo-p05-seed1. The miss "
            "schedule is stepped only on a miss, with a time tick at the end "
            "of the response window: the first one (t=2) starts the clock of "
            "FT, and the second (t=11) finds it elapsed and is reinforced. "
            "The correct withholds (t=5, t=8) have no consequence."
        ),
        schedule={
            "type": "GoNoGo",
            "params": {
                "go_probability": 0.5,
                "response_window": 2.0,
                "iti": 1.0,
                "false_alarm": {"type": "EXT", "params": {}},
                "miss": {"type": "FT", "params": {"interval": 4.0}},
                "seed": 1,
            },
        },
    )
    for t in [0.0, 2.0, 3.0, 5.0, 6.0, 8.0, 9.0, 11.0]:
        gonogo_miss.add(now=t, event=None)
    fixtures.append((CONFORMANCE_DIR / "trial" / "gonogo_miss_seed1.json", gonogo_miss))

    gonogo_timeouts = FixtureSpec(
        name="gonogo-error-timeouts-seed1",
        description=(
            "GoNoGo(go_probability=0.5, response_window=2, iti=1, seed=1, "
            "correct_go_schedule=FI(12), miss_duration=3, "
            "false_alarm_duration=4): the trial types are Go, NoGo, NoGo, Go "
            "as in gonogo-p05-seed1. The miss at t=2 starts a timeout that "
            "ends at t=5, and the ITI runs from there; the response at t=4 "
            "has no effect. The false alarm at t=7 starts a timeout that ends "
            "at t=11; the response at t=9 does not lengthen it. The correct "
            "withhold at t=14 starts the ITI at once. The clock of FI stands "
            "still during the two timeouts (3 + 4), so the hit at t=16 comes "
            "at 9 on that clock and is not reinforced."
        ),
        schedule={
            "type": "GoNoGo",
            "params": {
                "go_probability": 0.5,
                "response_window": 2.0,
                "iti": 1.0,
                "correct_go_schedule": {"type": "FI", "params": {"interval": 12.0}},
                "miss_duration": 3.0,
                "false_alarm_duration": 4.0,
                "seed": 1,
            },
        },
    )
    responses = (4.0, 7.0, 9.0, 16.0)
    for t in [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 9.0, 11.0, 12.0, 14.0, 15.0, 16.0, 17.0]:
        event = {"time": t, "operandum": "main"} if t in responses else None
        gonogo_timeouts.add(now=t, event=event)
    fixtures.append(
        (CONFORMANCE_DIR / "trial" / "gonogo_error_timeouts_seed1.json", gonogo_timeouts)
    )

    mts_timeout = FixtureSpec(
        name="mts-error-timeout-seed7",
        description=(
            "MatchingToSample(n_comparisons=2, consequence=FI(10), "
            "incorrect_duration=5, iti=1, seed=7); the seeded RNG designates "
            "choice_1 for trials 0-2. The incorrect choice at t=0 starts a "
            "timeout that ends at t=5 and the one at t=6 a timeout that ends "
            "at t=11. The clock of FI stands still during both, so the "
            "correct choice at t=12 comes at 2 on that clock and is not "
            "reinforced."
        ),
        schedule={
            "type": "MatchingToSample",
            "params": {
                "n_comparisons": 2,
                "sample_duration": 0.0,
                "choice_timeout": 5.0,
                "consequence": {"type": "FI", "params": {"interval": 10.0}},
                "incorrect_duration": 5.0,
                "iti": 1.0,
                "seed": 7,
            },
        },
    )
    for t, operandum in [
        (0.0, "choice_0"),
        (3.0, "choice_1"),
        (5.0, None),
        (6.0, "choice_0"),
        (11.0, None),
        (12.0, "choice_1"),
        (13.0, None),
    ]:
        event = None if operandum is None else {"time": t, "operandum": operandum}
        mts_timeout.add(now=t, event=event)
    fixtures.append(
        (CONFORMANCE_DIR / "trial" / "mts_error_timeout_seed7.json", mts_timeout)
    )
    fixtures.extend(_reversal_fixtures())

    return fixtures


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _index(rendered: dict[Path, str]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for path in sorted(rendered):
        text = rendered[path]
        data = json.loads(text)
        entries.append(
            {
                "path": path.relative_to(CONFORMANCE_DIR).as_posix(),
                "kind": "stochastic" if is_stochastic(data["schedule"]) else "deterministic",
                "type": data["schedule"]["type"],
                "steps": len(data["steps"]),
                "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
    return {"schema": INDEX_SCHEMA, "fixtures": entries}


# Subdirectories of conformance/ that other generators own.
OTHER_CORPORA = ("respondent", "dsl")


def _stale(expected: dict[Path, str]) -> list[Path]:
    """Files whose bytes differ from ``expected``, are missing, or are not generated."""
    stale = [
        path
        for path, text in expected.items()
        if not path.is_file() or path.read_bytes() != text.encode("utf-8")
    ]
    for path in sorted(CONFORMANCE_DIR.rglob("*.json")):
        rel = path.relative_to(CONFORMANCE_DIR)
        if rel.parts[0] not in OTHER_CORPORA and path not in expected:
            stale.append(path)
    return stale


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "write nothing; exit 1 if a fixture or the index differs from what "
            "would be written, or a fixture is not generated by this script"
        ),
    )
    args = parser.parse_args(argv)
    fixtures = define_fixtures()
    expected = {path: _render(_run_fixture(fx)) for path, fx in fixtures}
    expected[INDEX_PATH] = _render(_index(expected))
    if args.check:
        stale = _stale(expected)
        for path in stale:
            kind = "stale" if path in expected else "not generated"
            print(f"{kind}: {path.relative_to(ROOT).as_posix()}")
        if stale:
            print("Run scripts/generate_conformance.py to regenerate.")
            return 1
        print(f"OK: {len(fixtures)} fixtures and {INDEX_PATH.name} are up to date")
        return 0
    for path, text in expected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Wrote {len(fixtures)} fixtures under {CONFORMANCE_DIR} and {INDEX_PATH.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
