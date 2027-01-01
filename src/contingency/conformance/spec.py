"""Spec-to-schedule builder for the conformance corpus.

``build_schedule_from_spec`` maps a fixture's ``"schedule"`` object to
this package's schedule classes. Both the fixture generator
(``scripts/generate_conformance.py``) and the built-in ``replay-python``
adapter use it, so this package has one mapping. On the engine side,
contingency-rs reads the same object with its ``from_spec``.
"""

from __future__ import annotations

from typing import Any

from contingency.errors import ScheduleConfigError
from contingency.interfaces import Schedule
from contingency.schedules import (
    DRH,
    DRL,
    DRO,
    EXT,
    FI,
    FR,
    FT,
    RI,
    RR,
    RT,
    VI,
    VR,
    VT,
    AdjustingSchedule,
    Alternative,
    Chained,
    Concurrent,
    Conjunctive,
    DeltaP,
    DiscriminatedAvoidance,
    Escape,
    GoNoGo,
    InterlockingSchedule,
    Interpolate,
    Lag,
    LimitedHold,
    MatchingToSample,
    Mixed,
    Multiple,
    Overlay,
    Percentile,
    ProbabilisticReversal,
    ProgressiveRatio,
    ResponseCost,
    SecondOrder,
    Sidman,
    Tandem,
    Timeout,
    TrialType,
    arithmetic,
    geometric,
    richardson_roberts,
)

__all__ = ["build_schedule_from_spec"]


def _correction_from_spec(raw: Any) -> bool | int:
    """``MatchingToSample.correction`` from its spec form (absent = disabled)."""
    if raw is None:
        return False
    if isinstance(raw, dict):
        mode = raw.get("mode")
        keys = set(raw)
        if mode in ("disabled", "unlimited") and keys == {"mode"}:
            return bool(mode == "unlimited")
        limit = raw.get("limit")
        if (
            mode == "bounded"
            and keys == {"mode", "limit"}
            and isinstance(limit, int)
            and not isinstance(limit, bool)
        ):
            return limit
    raise ScheduleConfigError(f"MatchingToSample: unsupported correction {raw!r}")


def _optional_spec(spec: dict[str, Any] | None) -> Schedule | None:
    return build_schedule_from_spec(spec) if spec is not None else None


def _trial_type_from_spec(key: str, index: int, t: Any) -> TrialType:
    where = f"{key}[{index}]"
    if not isinstance(t, dict):
        raise ScheduleConfigError(f"{where} must be an object, got {t!r}")
    missing = [k for k in ("sample", "correct", "comparisons") if k not in t]
    if missing:
        raise ScheduleConfigError(f"{where} is missing {', '.join(missing)}")
    sample, correct, comparisons = t["sample"], t["correct"], t["comparisons"]
    if not isinstance(sample, str) or not isinstance(correct, str):
        raise ScheduleConfigError(f"{where}: sample and correct must be strings")
    if not isinstance(comparisons, list | tuple) or not all(
        isinstance(c, str) for c in comparisons
    ):
        raise ScheduleConfigError(f"{where}.comparisons must be a list of strings")
    return TrialType(sample=sample, correct=correct, comparisons=tuple(comparisons))


def _optional_trial_types(
    specs: Any, key: str = "trial_types"
) -> tuple[TrialType, ...] | None:
    if specs is None:
        return None
    if not isinstance(specs, list | tuple):
        raise ScheduleConfigError(f"{key} must be a list, got {specs!r}")
    return tuple(_trial_type_from_spec(key, i, t) for i, t in enumerate(specs))


def _cod_directional_from_spec(entries: Any) -> dict[tuple[str, str], float] | None:
    """``[{"from", "to", "cod"}, ...]`` -> ``{(from, to): cod}``."""
    if entries is None:
        return None
    if not isinstance(entries, list | tuple):
        raise ScheduleConfigError(f"cod_directional must be a list, got {entries!r}")
    out: dict[tuple[str, str], float] = {}
    for i, entry in enumerate(entries):
        where = f"cod_directional[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"from", "to", "cod"}:
            raise ScheduleConfigError(f"{where} must be an object with from, to and cod")
        from_op, to_op = entry["from"], entry["to"]
        if not isinstance(from_op, str) or not isinstance(to_op, str):
            raise ScheduleConfigError(f"{where}: from and to must be strings")
        if (from_op, to_op) in out:
            raise ScheduleConfigError(f"{where}: duplicate pair ({from_op!r}, {to_op!r})")
        cod = entry["cod"]
        if isinstance(cod, bool) or not isinstance(cod, int | float):
            raise ScheduleConfigError(f"{where}.cod must be a number, got {cod!r}")
        out[(from_op, to_op)] = float(cod)
    return out


def _punish_from_spec(specs: Any) -> dict[str, Schedule] | None:
    """``{operandum: spec}`` -> ``{operandum: Schedule}``."""
    if specs is None:
        return None
    if not isinstance(specs, dict):
        raise ScheduleConfigError(f"punish must be an object, got {specs!r}")
    return {op: build_schedule_from_spec(s) for op, s in specs.items()}


def _punish_directional_from_spec(entries: Any) -> dict[tuple[str, str], Schedule] | None:
    """``[{"from", "to", "schedule"}, ...]`` -> ``{(from, to): Schedule}``."""
    if entries is None:
        return None
    if not isinstance(entries, list | tuple):
        raise ScheduleConfigError(f"punish_directional must be a list, got {entries!r}")
    out: dict[tuple[str, str], Schedule] = {}
    for i, entry in enumerate(entries):
        where = f"punish_directional[{i}]"
        if not isinstance(entry, dict) or set(entry) != {"from", "to", "schedule"}:
            raise ScheduleConfigError(f"{where} must be an object with from, to and schedule")
        from_op, to_op = entry["from"], entry["to"]
        if not isinstance(from_op, str) or not isinstance(to_op, str):
            raise ScheduleConfigError(f"{where}: from and to must be strings")
        if (from_op, to_op) in out:
            raise ScheduleConfigError(f"{where}: duplicate pair ({from_op!r}, {to_op!r})")
        out[(from_op, to_op)] = build_schedule_from_spec(entry["schedule"])
    return out


def _time_origin(params: dict[str, Any]) -> dict[str, Any]:
    """The optional ``timing`` and ``reinforcer_duration`` of the interval and time schedules."""
    return {
        "timing": params.get("timing", "from_reinforcer"),
        "reinforcer_duration": params.get("reinforcer_duration", 0.0),
    }


def build_schedule_from_spec(spec: dict[str, Any]) -> Schedule:
    """Instantiate a Schedule from a JSON-serialisable spec.

    This function is the *authoritative* spec-to-schedule mapping for
    the conformance corpus. Rust ports should reproduce it.
    """
    stype = spec["type"]
    params = spec.get("params", {})

    if stype == "FR":
        return FR(int(params["n"]))
    if stype == "CRF":
        return FR(1)
    if stype == "EXT":
        return EXT()
    if stype == "VR":
        return VR(
            float(params["mean"]),
            n_intervals=int(params.get("n_intervals", 12)),
            seed=params.get("seed"),
        )
    if stype == "RR":
        return RR(float(params["probability"]), seed=params.get("seed"))
    if stype == "FI":
        return FI(float(params["interval"]), **_time_origin(params))
    if stype == "VI":
        return VI(
            float(params["mean_interval"]),
            n_intervals=int(params.get("n_intervals", 12)),
            seed=params.get("seed"),
            **_time_origin(params),
        )
    if stype == "RI":
        if {"timing", "reinforcer_duration"} & set(params):
            raise ScheduleConfigError(
                "RI: \"timing\" and \"reinforcer_duration\" are not supported"
            )
        return RI(float(params["mean_interval"]), seed=params.get("seed"))
    if stype == "FT":
        return FT(float(params["interval"]), **_time_origin(params))
    if stype == "VT":
        return VT(
            float(params["mean_interval"]),
            n_intervals=int(params.get("n_intervals", 12)),
            seed=params.get("seed"),
            **_time_origin(params),
        )
    if stype == "RT":
        return RT(
            float(params["mean_interval"]), seed=params.get("seed"), **_time_origin(params)
        )
    if stype == "DeltaP":
        return DeltaP(
            float(params["interval"]),
            float(params["p_r"]),
            float(params["p_nor"]),
            seed=params.get("seed"),
        )
    if stype == "LimitedHold":
        inner = build_schedule_from_spec(params["inner"])
        return LimitedHold(inner, float(params["hold"]))  # type: ignore[arg-type]
    if stype == "Timeout":
        return Timeout(
            build_schedule_from_spec(params["inner"]),
            float(params["duration"]),
            reset_on_response=bool(params.get("reset_on_response", False)),
        )
    if stype == "ResponseCost":
        initial_balance = params.get("initial_balance")
        return ResponseCost(
            build_schedule_from_spec(params["inner"]),
            float(params["amount"]),
            unit=str(params.get("unit", "token")),
            initial_balance=(
                float(initial_balance) if initial_balance is not None else None
            ),
            payoff=float(params.get("payoff") or 0.0),
            floor_at_zero=params.get("floor_at_zero", False),
        )
    if stype == "DRO":
        return DRO(
            float(params["interval"]),
            dro_type=params.get("dro_type", "resetting"),
        )
    if stype == "DRL":
        return DRL(float(params["interval"]))
    if stype == "DRH":
        return DRH(int(params["response_count"]), float(params["time_window"]))
    if stype == "Concurrent":
        comp_map: dict[str, Schedule] = {
            key: build_schedule_from_spec(cspec)
            for key, cspec in params["components"].items()
        }
        return Concurrent(
            comp_map,
            cod=float(params.get("cod", 0.0)),
            frco=int(params.get("frco", 0)),
            cod_directional=_cod_directional_from_spec(params.get("cod_directional")),
            punish=_punish_from_spec(params.get("punish")),
            punish_changeover=(
                None
                if params.get("punish_changeover") is None
                else build_schedule_from_spec(params["punish_changeover"])
            ),
            punish_directional=_punish_directional_from_spec(params.get("punish_directional")),
        )
    if stype == "Alternative":
        first = build_schedule_from_spec(params["first"])
        second = build_schedule_from_spec(params["second"])
        return Alternative(first, second)
    if stype == "Conjunctive":
        return Conjunctive(
            build_schedule_from_spec(params["first"]),
            build_schedule_from_spec(params["second"]),
        )
    if stype == "Mixed":
        return Mixed(
            [build_schedule_from_spec(c) for c in params["components"]],
            component_duration=params.get("component_duration"),
            order=params.get("order", "cyclic"),
            seed=params.get("seed"),
            reinforcer_duration=params.get("reinforcer_duration"),
            max_in_a_row=params.get("max_in_a_row"),
            per_session=params.get("per_session"),
            at_end=params.get("at_end", "cut"),
            unobtained=params.get("unobtained", "keep"),
            blackout=params.get("blackout"),
        )
    if stype == "Multiple":
        comp_list: list[Schedule] = [
            build_schedule_from_spec(c) for c in params["components"]
        ]
        stimuli = params.get("stimuli")
        return Multiple(
            comp_list,
            stimuli=stimuli,
            component_duration=params.get("component_duration"),
            order=params.get("order", "cyclic"),
            seed=params.get("seed"),
            reinforcer_duration=params.get("reinforcer_duration"),
            max_in_a_row=params.get("max_in_a_row"),
            per_session=params.get("per_session"),
            at_end=params.get("at_end", "cut"),
            unobtained=params.get("unobtained", "keep"),
            blackout=params.get("blackout"),
        )
    if stype == "Chained":
        comp_list = [build_schedule_from_spec(c) for c in params["components"]]
        stimuli = params.get("stimuli")
        return Chained(comp_list, stimuli=stimuli)
    if stype == "Tandem":
        comp_list = [build_schedule_from_spec(c) for c in params["components"]]
        return Tandem(comp_list)
    if stype == "ProgressiveRatio":
        step_name = params["step"]
        if step_name == "arithmetic":
            step_fn = arithmetic(
                start=int(params.get("start", 1)),
                step=int(params.get("step_size", 1)),
            )
        elif step_name == "geometric":
            step_fn = geometric(
                start=int(params.get("start", 1)),
                ratio=float(params.get("ratio", 2.0)),
            )
        elif step_name == "richardson_roberts":
            step_fn = richardson_roberts()
        else:
            raise ValueError(f"unknown PR step: {step_name!r}")
        return ProgressiveRatio(step_fn)
    if stype == "InterlockingSchedule":
        return InterlockingSchedule(
            int(params["initial_ratio"]), float(params["decay_time"])
        )
    if stype == "AdjustingSchedule":
        minimum = params.get("minimum")
        maximum = params.get("maximum")
        return AdjustingSchedule(
            str(params["target"]),
            float(params["start"]),
            float(params["step"]),
            minimum=float(minimum) if minimum is not None else None,
            maximum=float(maximum) if maximum is not None else None,
        )
    if stype == "Interpolate":
        first_probe_at = params.get("first_probe_at")
        return Interpolate(
            build_schedule_from_spec(params["base"]),
            build_schedule_from_spec(params["probe"]),
            float(params["interval"]),
            float(params["probe_duration"]),
            first_probe_at=(
                float(first_probe_at) if first_probe_at is not None else None
            ),
        )
    if stype == "Overlay":
        return Overlay(
            build_schedule_from_spec(params["base"]),
            build_schedule_from_spec(params["punisher"]),
        )
    if stype == "Percentile":
        return Percentile(
            str(params["target"]),
            int(params["rank"]),
            int(params["window"]),
            direction=str(params.get("direction", "above")),
        )
    if stype == "Lag":
        return Lag(int(params["n"]), length=int(params.get("length", 1)))
    if stype == "SecondOrder":
        return SecondOrder(
            build_schedule_from_spec(params["overall"]),
            build_schedule_from_spec(params["unit"]),
        )
    if stype == "Sidman":
        return Sidman(
            float(params["shock_shock_interval"]),
            float(params["response_shock_interval"]),
            shock_magnitude=float(params.get("shock_magnitude", 1.0)),
        )
    if stype == "DiscriminatedAvoidance":
        return DiscriminatedAvoidance(
            float(params["warning_duration"]),
            float(params["iti"]),
            shock_magnitude=float(params.get("shock_magnitude", 1.0)),
        )
    if stype == "Escape":
        return Escape(
            float(params["trial_duration"]),
            float(params["iti"]),
            shock_magnitude=float(params.get("shock_magnitude", 1.0)),
        )
    if stype == "MatchingToSample":
        unlimited_choice = params.get("unlimited_choice", False)
        if unlimited_choice is True and params.get("choice_timeout") is not None:
            raise ScheduleConfigError(
                "MatchingToSample: unlimited_choice excludes choice_timeout"
            )
        return MatchingToSample(
            int(params["n_comparisons"]),
            sample_duration=float(params.get("sample_duration", 0.0)),
            choice_timeout=(
                None
                if unlimited_choice is True
                else float(params.get("choice_timeout", 5.0))
            ),
            consequence=_optional_spec(params.get("consequence")),
            incorrect=_optional_spec(params.get("incorrect")),
            iti=float(params.get("iti", 1.0)),
            seed=params.get("seed"),
            trial_types=_optional_trial_types(params.get("trial_types")),
            probe_trial_types=_optional_trial_types(
                params.get("probe_trial_types"), "probe_trial_types"
            ),
            correction=_correction_from_spec(params.get("correction")),
            observing_response=params.get("observing_response", False),
            retention_interval=params.get("retention_interval", 0.0),
            ignore_noncomparison_responses=params.get(
                "ignore_noncomparison_responses", False
            ),
            consequence_duration=params.get("consequence_duration", 0.0),
            incorrect_duration=params.get("incorrect_duration", 0.0),
            shuffle_positions=params.get("shuffle_positions", True),
            reshuffle_blocks=params.get("reshuffle_blocks", True),
        )
    if stype == "GoNoGo":
        return GoNoGo(
            float(params.get("go_probability", 0.5)),
            response_window=float(params.get("response_window", 5.0)),
            iti=float(params.get("iti", 5.0)),
            correct_go_schedule=_optional_spec(params.get("correct_go_schedule")),
            correct_nogo_schedule=_optional_spec(params.get("correct_nogo_schedule")),
            false_alarm=_optional_spec(params.get("false_alarm")),
            seed=params.get("seed"),
            miss=_optional_spec(params.get("miss")),
            miss_duration=params.get("miss_duration", 0.0),
            false_alarm_duration=params.get("false_alarm_duration", 0.0),
        )
    if stype == "ProbabilisticReversal":
        return ProbabilisticReversal(**params)

    raise ValueError(f"unknown schedule type: {stype!r}")
