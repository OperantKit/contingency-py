"""Trial-based (discrete-trial) schedules.

Free-operant schedules (FR, VI, VR, ...) treat responses as a continuous
stream. Trial-based schedules impose a discrete structure in which
behavior is organised into trials, each with an explicit begin, response
opportunity, consequence, and inter-trial interval.

Two canonical trial-based paradigms are implemented:

* :class:`MatchingToSample` (MTS) — after a sample stimulus is presented,
  the subject chooses among comparison stimuli; the choice that matches
  the sample is correct.
* :class:`GoNoGo` — on each trial a Go or NoGo stimulus is presented;
  responding on Go is correct, withholding on NoGo is correct.

Both conform to the ``Schedule`` Protocol (``step(now, event) -> Outcome``)
so they compose with existing free-operant wrappers. Time is
unit-agnostic; the caller declares the monotonic clock unit.

Design notes
------------
* Both classes run on the Rust engine (``contingency_core``); they keep
  their arguments and read their public state (``phase``,
  ``trial_index`` and the like) from the engine's ``state()``.
* The state machines are driven by two kinds of input: ticks (calls to
  ``step`` with ``event=None``) that advance the internal clock, and
  response events that are evaluated during response-eligible phases.
* During inter-trial intervals (ITI), sample presentation and the
  retention interval, responses are ignored but ticks drive phase
  transitions.
* Consequence delivery is delegated to a nested schedule: a correct
  choice fires a synthetic response event into the consequence
  schedule, returning whatever outcome it yields (typically an immediate
  reinforcer when the consequence is ``FR(1)``/CRF). A nested schedule
  must be a schedule of this package that runs on the Rust engine; the
  engine runs its own copy, built from the nested schedule's spec, so
  the object passed in is not stepped.
* The ``meta`` payload on the returned ``Outcome`` always reports the
  current phase, trial index, and (when applicable) the outcome label of
  the completed trial. The meta of the nested schedule is not copied.

References
----------
Cook, L., & Cloak, N. L. (1956). Reinforcement schedules and some
behavioral effects. *Journal of the Experimental Analysis of Behavior*
(precursor literature; see also Nevin, 1969).

Cumming, W. W., & Berryman, R. (1965). The complex discriminated
operant: Studies of matching-to-sample and related problems. In D. I.
Mostofsky (Ed.), *Stimulus Generalization* (pp. 284-330). Stanford
University Press.

Ferster, C. B., & Appel, J. B. (1961). Punishment of S-delta responding
in matching to sample by time out from positive reinforcement. *Journal
of the Experimental Analysis of Behavior*, 4(1), 45-56.
https://doi.org/10.1901/jeab.1961.4-45

Nevin, J. A. (1969). Signal detection theory and operant behavior: A
review of D. M. Green and J. A. Swets' Signal Detection Theory and
Psychophysics. *Journal of the Experimental Analysis of Behavior*,
12(3), 475-480. https://doi.org/10.1901/jeab.1969.12-475
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.interfaces import Schedule
from contingency.schedules._rust import (
    component_specs,
    compound_schedule,
    core_too_old,
    fresh_seed,
    rust_schedule,
)

__all__ = ["MatchingToSample", "GoNoGo", "TrialType", "trial_types_from_relations"]

def _require_nonnegative(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScheduleConfigError(
            f"{name} must be a non-negative number, got {type(value).__name__}"
        )
    if value < 0:
        raise ScheduleConfigError(f"{name} must be >= 0, got {value!r}")
    return float(value)


def _require_finite_nonnegative(name: str, value: float) -> float:
    checked = _require_nonnegative(name, value)
    if not math.isfinite(checked):
        raise ScheduleConfigError(f"{name} must be finite, got {value!r}")
    return checked


def _require_bool(name: str, value: bool) -> bool:
    if not isinstance(value, bool):
        raise ScheduleConfigError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_positive(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ScheduleConfigError(
            f"{name} must be a positive number, got {type(value).__name__}"
        )
    if not (value > 0):
        raise ScheduleConfigError(f"{name} must be > 0, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class TrialType:
    """One matching-to-sample trial type.

    Parameters
    ----------
    sample:
        Name of the sample stimulus.
    correct:
        Name of the comparison stimulus whose selection is correct.
    comparisons:
        Names of all comparison stimuli presented on the trial; it must
        contain ``correct``. Their positions (``choice_0`` ...) are
        shuffled at the start of each trial.
    """

    sample: str
    correct: str
    comparisons: tuple[str, ...]


def trial_types_from_relations(relations: Mapping[str, str]) -> tuple[TrialType, ...]:
    """Build one :class:`TrialType` per ``sample -> correct`` relation.

    Every trial type presents the same comparisons: the values of
    ``relations`` in insertion order. ``{"A1": "B1", "A2": "B2"}`` gives
    ``TrialType("A1", "B1", ("B1", "B2"))`` and
    ``TrialType("A2", "B2", ("B1", "B2"))``.

    Raises
    ------
    ScheduleConfigError
        If two samples share a correct comparison.
    """
    comparisons = tuple(relations.values())
    if len(set(comparisons)) != len(comparisons):
        raise ScheduleConfigError(
            f"relations must map each sample to a distinct comparison, got {dict(relations)!r}"
        )
    return tuple(
        TrialType(sample=sample, correct=correct, comparisons=comparisons)
        for sample, correct in relations.items()
    )


def _validate_trial_types(
    name: str, trial_types: Sequence[TrialType], n_comparisons: int
) -> tuple[TrialType, ...]:
    result = tuple(trial_types)
    for tt in result:
        if not isinstance(tt, TrialType):
            raise ScheduleConfigError(
                f"{name} must contain TrialType values, got {type(tt).__name__}"
            )
        comparisons = tuple(tt.comparisons)
        if len(comparisons) != n_comparisons:
            raise ScheduleConfigError(
                f"{name}: {tt!r} has {len(comparisons)} comparisons, "
                f"n_comparisons is {n_comparisons}"
            )
        if len(set(comparisons)) != len(comparisons):
            raise ScheduleConfigError(f"{name}: {tt!r} repeats a comparison")
        if tt.correct not in comparisons:
            raise ScheduleConfigError(
                f"{name}: correct {tt.correct!r} is not among the comparisons of {tt!r}"
            )
    return result


def _python_meta(outcome: Outcome) -> Outcome:
    """Give an outcome of the Rust engine the meta shape of these classes.

    The Rust engine leaves ``trial_outcome`` out when there is none,
    leaves ``choice`` out when a trial with trial types ends without a
    named comparison (a timeout or an unknown operandum), and returns
    ``comparisons`` as a list. These classes always set
    ``trial_outcome`` (``None`` when no trial ended), set ``choice`` to
    ``None`` in those cases, and use a tuple.
    """
    meta = dict(outcome.meta)
    meta.setdefault("trial_outcome", None)
    if "sample" in meta and meta["trial_outcome"] in ("correct", "incorrect"):
        meta.setdefault("choice", None)
    comparisons = meta.get("comparisons")
    if isinstance(comparisons, list):
        meta["comparisons"] = tuple(comparisons)
    return Outcome(reinforced=outcome.reinforced, reinforcer=outcome.reinforcer, meta=meta)


_CORRECTION_LIMIT_MAX = 2**32 - 1


def _check_correction(correction: bool | int | None) -> bool | int:
    """Normalise ``MatchingToSample(correction=...)``."""
    if correction is None or isinstance(correction, bool):
        return bool(correction)
    if not isinstance(correction, int):
        raise ScheduleConfigError(
            "correction must be None, a bool or an int >= 1, "
            f"got {type(correction).__name__}"
        )
    if not 1 <= correction <= _CORRECTION_LIMIT_MAX:
        raise ScheduleConfigError(
            f"correction limit must be in [1, {_CORRECTION_LIMIT_MAX}], got {correction}"
        )
    return correction


def _correction_spec(correction: bool | int) -> dict[str, Any] | None:
    """Spec form of a normalised correction; ``None`` when disabled."""
    if correction is False:
        return None
    if correction is True:
        return {"mode": "unlimited"}
    return {"mode": "bounded", "limit": correction}


def _trial_types_spec(types: Sequence[TrialType]) -> list[dict[str, Any]]:
    return [
        {"sample": t.sample, "correct": t.correct, "comparisons": list(t.comparisons)}
        for t in types
    ]


def _optional_specs(kind: str, params: dict[str, Any], named: dict[str, Any]) -> None:
    """Put the specs of the non-``None`` schedules in ``named`` into ``params``.

    Raises :class:`ScheduleConfigError` (see
    :func:`~contingency.schedules._rust.component_specs`) when one of
    them does not run on the Rust engine, has been stepped since its
    last reset, or is the same object as another.
    """
    present = {k: v for k, v in named.items() if v is not None}
    params.update(zip(present, component_specs(kind, present.values()), strict=True))


def _trial_schedule(spec: dict[str, Any]) -> Any:
    """The ``RustSchedule`` of a trial-based spec, checked to report ``phase``."""
    rust = compound_schedule(spec, needs_state=True)
    if "phase" not in rust.state():
        raise core_too_old(f"the state() of {spec['type']} has no 'phase'")
    return rust


def _repeats_the_first_block() -> bool:
    """Whether the engine knows ``reshuffle_blocks`` of ``MatchingToSample``.

    Runs two blocks of eight trial types with a seed that gives them
    different orders when each is shuffled.
    """
    types = [TrialType(str(i), "a", ("a", "b")) for i in range(8)]
    marker = rust_schedule(
        {
            "type": "MatchingToSample",
            "params": {
                "n_comparisons": 2,
                "iti": 0.0,
                "seed": 0,
                "trial_types": _trial_types_spec(types),
                "reshuffle_blocks": False,
            },
        }
    )
    order = []
    for trial in range(2 * len(types)):
        now = float(trial)
        marker.step(now, None)
        state = marker.state()
        order.append(state["current_type_index"])
        marker.step(now, ResponseEvent(time=now, operandum=str(state["correct_operandum"])))
    return order[: len(types)] == order[len(types) :]


class MatchingToSample:
    """Matching-to-sample (MTS) discrete-trial schedule.

    Decided in Rust (MatchingToSample): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/trial_based.rs#L1004

    A trial unfolds as ``sample -> choice -> iti``, with a retention
    interval between the sample and the choice when ``retention_interval``
    is above 0 (delayed matching-to-sample):

    1. **Sample phase** (``sample_duration`` seconds): a sample stimulus
       is presented; response events are ignored.
    2. **Choice phase** (up to ``choice_timeout`` seconds): ``n_comparisons``
       comparison stimuli are available as operanda ``choice_0`` ...
       ``choice_{N-1}``. Exactly one is designated correct (sampled
       uniformly at random at trial start, or set by the trial type when
       ``trial_types`` is given). Choosing the correct
       comparison fires the nested ``consequence`` schedule; any other
       choice fires ``incorrect``. If no response occurs before the
       timeout, the trial is scored as incorrect.
    3. **ITI** (``iti`` seconds): response events are ignored; next trial
       begins when the ITI elapses.

    Parameters
    ----------
    n_comparisons:
        Number of comparison stimuli per trial. Must be ``>= 2``.
    sample_duration:
        Duration of the sample presentation; ``0`` presents choice
        immediately.
    choice_timeout:
        Maximum response latency in the choice phase. Must be ``> 0``.
        ``None`` (or ``math.inf``) keeps the comparisons on until a
        choice; the ``choice_timeout`` attribute is then ``None``.
    consequence:
        Schedule driving reinforcement on correct choice. If ``None``
        the correct choice yields continuous reinforcement (``FR(1)``
        semantics: an immediate reinforcer timestamped at ``now``).
    incorrect:
        Schedule of reinforcement driven on an incorrect choice.
        If ``None`` no consequence is delivered — the trial simply
        ends. For a timeout use ``incorrect_duration``.
    iti:
        Inter-trial interval. Must be ``>= 0``.
    seed:
        Optional RNG seed for reproducible sample/correct-comparison
        selection.
    trial_types:
        Optional trial types (see :func:`trial_types_from_relations`).
        When given, each block presents every trial type in
        ``trial_types + probe_trial_types`` once, in an order shuffled at
        the start of the block, and the comparisons of each trial are
        shuffled over the positions ``choice_0`` ... ``choice_{N-1}``.
        The RNG is used only for these two shuffles. Outcome ``meta``
        then also reports ``sample``, ``comparisons`` (in position
        order), ``correct`` and ``probe``, and the outcome of a settled
        trial reports ``choice`` (the chosen comparison, ``None`` on
        timeout).
    probe_trial_types:
        Optional trial types presented without consequences: neither
        ``consequence`` nor ``incorrect`` is stepped and the outcome is
        never reinforced, while ``trial_outcome`` is still scored as
        ``"correct"`` or ``"incorrect"``. Requires ``trial_types``.
    correction:
        Correction procedure. ``None`` or ``False`` (default): none.
        ``True``: a baseline trial that ends incorrect (a wrong choice or
        a timeout) is presented again, after the ITI, until it is
        answered correctly. An ``int`` ``N >= 1``: at most ``N`` repeats,
        then the next trial is drawn. A repeated trial keeps the correct
        operandum, the sample and the comparison positions, and draws
        nothing from the RNG. Probe trials are not repeated. With
        correction active, outcome ``meta`` also reports
        ``correction_trial`` (whether the current trial is a repeat).
    observing_response:
        ``True``: the sample phase lasts until a response on the operandum
        ``"sample"``, which presents the comparisons (the sample stays
        on) or, with a ``retention_interval``, ends the sample and starts
        the interval. Requires ``sample_duration == 0``. Default
        ``False``.
    ignore_noncomparison_responses:
        ``True``: during the choice, a response to an operandum other than
        ``choice_0`` ... ``choice_{N-1}`` (such as ``"sample"``) has no
        effect. ``False`` (default): it ends the trial as incorrect.
    consequence_duration, incorrect_duration:
        Duration of the consequence of a correct choice and of an
        incorrect one (a wrong choice or a timeout); the ITI starts when
        it ends. Responses during it have no effect and ``phase`` reports
        ``"consequence"``. ``0`` (default) starts the ITI at the choice.
        Probe trials start the ITI at the choice, and so does a correct
        choice the ``consequence`` schedule does not reinforce (the
        duration is the time of a delivered reinforcer).
        The clock of the ``consequence`` schedule stands still during
        ``incorrect_duration``, a timeout (Ferster & Appel, 1961, p. 46):
        with ``FI(20)`` and 10 s, two incorrect choices put the
        reinforcer off by 20 s.
        The DSL writes ``incorrect=FT10s`` for ``incorrect_duration=10``.
    shuffle_positions:
        ``True`` (default): the comparisons of a trial type are shuffled
        over the positions on each trial. ``False``: they are presented
        in the order listed (``comparisons[0]`` on ``choice_0``), so
        listing each arrangement as its own trial type balances the
        positions within a block. ``False`` requires ``trial_types``.
    reshuffle_blocks:
        ``True`` (default): each block of trial types is shuffled anew.
        ``False``: the order of the first block is repeated until
        :meth:`reset`, as Blough (1959, p. 152) did with a program of 20
        trials. Requires ``trial_types``. The block is the whole list of
        ``trial_types + probe_trial_types``, so a program longer than the
        number of different trial types is a list with each of them
        several times, shuffled as a whole. Berryman et al. (1963, p. 102)
        gave 84 trials, each of 12 conditions seven times, in an order
        from a set of random permutations: if that is one order of the 12,
        list them once; if it is one order of the 84, list them seven
        times. Seven different orders of the 12, repeated together, cannot
        be set, nor can an order of your own: the order is always drawn
        from the RNG. The comparison positions are still shuffled on each
        trial unless ``shuffle_positions=False``.
        :meth:`reset` gives the same order again with a ``seed`` and a new
        one without.
    retention_interval:
        Time from the end of the sample to the onset of the comparisons
        (Berryman et al., 1963; White, 1985). ``phase`` reports
        ``"retention"``; responses have no effect and do not change the
        interval, and one at its very end falls in the choice.
        ``choice_timeout`` counts from the onset of the comparisons.
        Correction trials have the interval too. Without a sample time
        (``sample_duration == 0``, no ``observing_response``) it starts
        with the trial. When it is above 0, the ``meta`` of the outcome
        that scores a trial reports ``retention_interval``. ``0``
        (default) presents the comparisons at the end of the sample.
        Blough (1959) repeated the sample after a response during the
        interval; this class does not offer that.

    Notes
    -----
    The procedure of Cumming & Berryman (1961, pp. 281-282) is
    ``observing_response=True``, ``ignore_noncomparison_responses=True``,
    ``consequence_duration=3``, ``incorrect_duration=3``, ``iti=25``,
    ``choice_timeout=None``, ``shuffle_positions=False`` and
    ``reshuffle_blocks=False`` with the 12 conditions of their Table 1
    (sample hue, nonmatching hue, side of the matching key) as trial
    types: a response to the sample presents the comparisons, a further
    response to the sample key has no effect, the comparisons stay on
    until a choice, 3 s of grain or of blackout follow, and the 25 s ITI
    starts at its end. The defaults differ on each of these points.

    ``reshuffle_blocks=False`` is a reading: the sentence on the order
    (p. 282) does not say whether the block is shuffled again before it is
    repeated. One order is the likelier meaning. Blough (1959, p. 152)
    repeated a randomized program after every 20 presentations, and
    Berryman et al. (1963, p. 102) changed the order of their trials only
    several times during the experiment, and took the unchanged accuracy
    after a change as evidence that the birds did not go by the sequence.

    References
    ----------
    Berryman, R., Cumming, W. W., & Nevin, J. A. (1963). Acquisition of
    delayed matching in the pigeon. *Journal of the Experimental Analysis
    of Behavior*, 6(1), 101-107. https://doi.org/10.1901/jeab.1963.6-101

    Blough, D. S. (1959). Delayed matching in the pigeon. *Journal of the
    Experimental Analysis of Behavior*, 2(2), 151-160.
    https://doi.org/10.1901/jeab.1959.2-151

    Cumming, W. W., & Berryman, R. (1961). Some data on matching behavior
    in the pigeon. *Journal of the Experimental Analysis of Behavior*,
    4(3), 281-284. https://doi.org/10.1901/jeab.1961.4-281

    Ferster, C. B., & Appel, J. B. (1961). Punishment of S-delta
    responding in matching to sample by time out from positive
    reinforcement. *Journal of the Experimental Analysis of Behavior*,
    4(1), 45-56. https://doi.org/10.1901/jeab.1961.4-45

    Cumming, W. W., & Berryman, R. (1965). The complex discriminated
    operant: Studies of matching-to-sample and related problems. In
    D. I. Mostofsky (Ed.), *Stimulus Generalization* (pp. 284-330).
    Stanford University Press.

    White, K. G. (1985). Characteristics of forgetting functions in
    delayed matching to sample. *Journal of the Experimental Analysis of
    Behavior*, 44(1), 15-34. https://doi.org/10.1901/jeab.1985.44-15
    """

    __slots__ = (
        "_rust",
        "_n_comparisons",
        "_sample_duration",
        "_choice_timeout",
        "_consequence",
        "_incorrect",
        "_iti",
        "_seed",
        "_trial_types",
        "_n_baseline_types",
        "_correction",
        "_observing_response",
        "_ignore_noncomparison",
        "_consequence_duration",
        "_incorrect_duration",
        "_shuffle_positions",
        "_reshuffle_blocks",
        "_retention_interval",
    )

    def __init__(
        self,
        n_comparisons: int,
        sample_duration: float = 0.0,
        choice_timeout: float | None = 5.0,
        consequence: Schedule | None = None,
        incorrect: Schedule | None = None,
        iti: float = 1.0,
        seed: int | None = None,
        trial_types: Sequence[TrialType] | None = None,
        probe_trial_types: Sequence[TrialType] | None = None,
        correction: bool | int | None = None,
        *,
        observing_response: bool = False,
        ignore_noncomparison_responses: bool = False,
        consequence_duration: float = 0.0,
        incorrect_duration: float = 0.0,
        shuffle_positions: bool = True,
        retention_interval: float = 0.0,
        reshuffle_blocks: bool = True,
    ) -> None:
        if isinstance(n_comparisons, bool) or not isinstance(n_comparisons, int):
            raise ScheduleConfigError(
                f"n_comparisons must be an int, got {type(n_comparisons).__name__}"
            )
        if n_comparisons < 2:
            raise ScheduleConfigError(
                f"n_comparisons must be >= 2, got {n_comparisons}"
            )
        self._n_comparisons: int = n_comparisons
        self._sample_duration: float = _require_nonnegative(
            "sample_duration", sample_duration
        )
        self._choice_timeout: float | None = (
            None
            if choice_timeout is None or choice_timeout == math.inf
            else _require_positive("choice_timeout", choice_timeout)
        )
        self._observing_response: bool = _require_bool("observing_response", observing_response)
        if self._observing_response and self._sample_duration > 0:
            raise ScheduleConfigError(
                f"observing_response requires sample_duration == 0, got {self._sample_duration!r}"
            )
        self._ignore_noncomparison: bool = _require_bool(
            "ignore_noncomparison_responses", ignore_noncomparison_responses
        )
        self._consequence_duration: float = _require_finite_nonnegative(
            "consequence_duration", consequence_duration
        )
        self._incorrect_duration: float = _require_finite_nonnegative(
            "incorrect_duration", incorrect_duration
        )
        self._shuffle_positions: bool = _require_bool("shuffle_positions", shuffle_positions)
        self._reshuffle_blocks: bool = _require_bool("reshuffle_blocks", reshuffle_blocks)
        self._retention_interval: float = _require_finite_nonnegative(
            "retention_interval", retention_interval
        )
        self._iti: float = _require_nonnegative("iti", iti)
        self._consequence: Schedule | None = consequence
        self._incorrect: Schedule | None = incorrect
        if trial_types is None:
            if probe_trial_types is not None:
                raise ScheduleConfigError("probe_trial_types requires trial_types")
            self._trial_types: tuple[TrialType, ...] | None = None
            self._n_baseline_types: int = 0
        else:
            baseline = _validate_trial_types("trial_types", trial_types, n_comparisons)
            if not baseline:
                raise ScheduleConfigError("trial_types must not be empty")
            probes = _validate_trial_types(
                "probe_trial_types", probe_trial_types or (), n_comparisons
            )
            self._trial_types = baseline + probes
            self._n_baseline_types = len(baseline)
        if not self._shuffle_positions and self._trial_types is None:
            raise ScheduleConfigError("shuffle_positions=False requires trial_types")
        if not self._reshuffle_blocks and self._trial_types is None:
            raise ScheduleConfigError("reshuffle_blocks=False requires trial_types")
        self._seed: int | None = seed
        self._correction: bool | int = _check_correction(correction)
        self._rust: Any = self._build_rust()

    def _build_rust(self) -> Any:
        """The Rust engine for this schedule.

        A ``contingency_core`` that predates correction trials reads
        past the unknown ``correction`` key and would run the schedule
        without them; with correction active the engine must report
        ``correction_trial``, or the constructor raises
        :class:`ScheduleConfigError`.

        An engine that predates the settings of Cumming & Berryman (1961)
        reads past their keys too; when any of them is set, an engine
        built with ``observing_response`` must wait in the sample phase.
        Likewise an engine built with ``retention_interval`` must start in
        the retention phase, and one built with ``reshuffle_blocks`` false
        must repeat the order of its first block.
        """
        spec = self._rust_spec()
        rust = _trial_schedule(spec)
        if self._uses_original_settings():
            marker = rust_schedule(
                {
                    "type": "MatchingToSample",
                    "params": {"n_comparisons": 2, "observing_response": True, "seed": 0},
                }
            )
            if marker.step(0.0, None).meta.get("phase") != "sample":
                raise core_too_old(
                    "MatchingToSample runs without the settings of Cumming & Berryman (1961)"
                )
        if self._retention_interval:
            marker = rust_schedule(
                {
                    "type": "MatchingToSample",
                    "params": {"n_comparisons": 2, "retention_interval": 1.0, "seed": 0},
                }
            )
            if marker.step(0.0, None).meta.get("phase") != "retention":
                raise core_too_old("MatchingToSample runs without the retention interval")
        if not self._reshuffle_blocks and not _repeats_the_first_block():
            raise core_too_old("MatchingToSample shuffles every block of trial types")
        if self._incorrect_duration and self._consequence is not None:
            marker = rust_schedule(
                {
                    "type": "MatchingToSample",
                    "params": {
                        "n_comparisons": 2,
                        "iti": 0.0,
                        "consequence": {"type": "FI", "params": {"interval": 1.0}},
                        "incorrect_duration": 1.0,
                        "seed": 0,
                    },
                }
            )
            right = str(marker.state()["correct_operandum"])
            wrong = "choice_1" if right == "choice_0" else "choice_0"
            marker.step(0.0, ResponseEvent(time=0.0, operandum=wrong))
            marker.step(1.0, None)
            right = str(marker.state()["correct_operandum"])
            if marker.step(1.0, ResponseEvent(time=1.0, operandum=right)).reinforced:
                raise core_too_old(
                    "MatchingToSample runs the clock of the consequence during a timeout"
                )
        if self._correction is False:
            return rust
        probe = rust_schedule(spec)
        if "correction_trial" not in probe.step(0.0, None).meta:
            raise core_too_old("MatchingToSample runs without correction trials")
        return rust

    def _uses_original_settings(self) -> bool:
        return bool(
            self._observing_response
            or self._ignore_noncomparison
            or self._consequence_duration
            or self._incorrect_duration
            or not self._shuffle_positions
            or self._choice_timeout is None
        )

    def _rust_spec(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "n_comparisons": self._n_comparisons,
            "sample_duration": self._sample_duration,
            "iti": self._iti,
            "seed": self._seed if self._seed is not None else fresh_seed(),
        }
        if self._choice_timeout is None:
            params["unlimited_choice"] = True
        else:
            params["choice_timeout"] = self._choice_timeout
        # Keys of the procedure of Cumming & Berryman (1961) are sent only
        # when they differ from the defaults, so the spec of a default
        # schedule is unchanged.
        if self._observing_response:
            params["observing_response"] = True
        if self._ignore_noncomparison:
            params["ignore_noncomparison_responses"] = True
        if self._consequence_duration:
            params["consequence_duration"] = self._consequence_duration
        if self._incorrect_duration:
            params["incorrect_duration"] = self._incorrect_duration
        if not self._shuffle_positions:
            params["shuffle_positions"] = False
        if not self._reshuffle_blocks:
            params["reshuffle_blocks"] = False
        if self._retention_interval:
            params["retention_interval"] = self._retention_interval
        _optional_specs(
            "MatchingToSample",
            params,
            {"consequence": self._consequence, "incorrect": self._incorrect},
        )
        if self._trial_types is not None:
            n = self._n_baseline_types
            params["trial_types"] = _trial_types_spec(self._trial_types[:n])
            if len(self._trial_types) > n:
                params["probe_trial_types"] = _trial_types_spec(self._trial_types[n:])
        correction_spec = _correction_spec(self._correction)
        if correction_spec is not None:
            params["correction"] = correction_spec
        return {"type": "MatchingToSample", "params": params}

    def _type_index_now(self) -> int | None:
        index = self._rust.state().get("current_type_index")
        return None if index is None else int(index)

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    # -- introspection ------------------------------------------------------

    @property
    def n_comparisons(self) -> int:
        return self._n_comparisons

    @property
    def trial_index(self) -> int:
        return int(self._rust.state()["trial_index"])

    @property
    def phase(self) -> str:
        return str(self._rust.state()["phase"])

    @property
    def correct_operandum(self) -> str:
        return str(self._rust.state()["correct_operandum"])

    @property
    def iti(self) -> float:
        return self._iti

    @property
    def correction(self) -> bool | int:
        """``False`` (none), ``True`` (until correct) or the repeat limit."""
        return self._correction

    @property
    def choice_timeout(self) -> float | None:
        """The choice limit; ``None`` keeps the comparisons on until a choice."""
        return self._choice_timeout

    @property
    def retention_interval(self) -> float:
        """Time from the end of the sample to the comparisons; ``0`` without one."""
        return self._retention_interval

    @property
    def current_trial_type(self) -> TrialType | None:
        """Trial type of the current trial; ``None`` without ``trial_types``."""
        index = self._type_index_now()
        if self._trial_types is None or index is None:
            return None
        return self._trial_types[index]

    @property
    def current_sample(self) -> str | None:
        tt = self.current_trial_type
        return None if tt is None else tt.sample

    @property
    def current_comparisons(self) -> tuple[str, ...]:
        """Comparisons of the current trial in position order (``choice_0`` first)."""
        return tuple(self._rust.state()["current_positions"])

    @property
    def is_probe_trial(self) -> bool:
        index = self._type_index_now()
        return index is not None and index >= self._n_baseline_types

    # -- core step ----------------------------------------------------------

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return _python_meta(self._rust.step(now, event))

    def reset(self) -> None:
        for component in (self._consequence, self._incorrect):
            if component is not None:
                component.reset()
        self._rust = self._build_rust()


class GoNoGo:
    """Go/NoGo discrimination schedule.

    Decided in Rust (GoNoGo): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/trial_based.rs#L1504

    Each trial is sampled as a Go trial (probability ``go_probability``)
    or a NoGo trial. During the response window:

    * **Go trial + response** → ``correct_go_schedule`` is fired (or
      default CRF if ``None``).
    * **Go trial + no response** → miss; ``miss`` is fired on the window
      boundary (if any). The outcome label is ``"incorrect"``.
    * **NoGo trial + response** → ``false_alarm`` is fired (if any);
      meta outcome label is ``"false_alarm"``.
    * **NoGo trial + no response** (window elapses without a response)
      → ``correct_nogo_schedule`` is fired on the window boundary
      (reinforce withholding). If that schedule is ``None`` no
      reinforcement is produced — the trial is silently scored
      ``"correct_withhold"``.

    Parameters
    ----------
    go_probability:
        Probability a trial is a Go trial. Must satisfy
        ``0 < p < 1``.
    response_window:
        Response-eligibility window in unit-agnostic time. Must be
        ``> 0``.
    iti:
        Inter-trial interval, ``>= 0``.
    correct_go_schedule:
        Schedule fired on correct Go responses. Defaults to CRF (one
        immediate reinforcer) when ``None``.
    correct_nogo_schedule:
        Schedule fired on correct NoGo withholdings. ``None`` means a
        traditional discrimination procedure with no reinforcement for
        withholding.
    false_alarm:
        Schedule fired on NoGo responding (the "false alarm"). ``None``
        leaves the response unconsequated.
    seed:
        Optional RNG seed for deterministic trial-type sampling.
    miss:
        Schedule fired on a miss, a Go trial without a response. It is
        stepped with a time tick at the end of the response window, like
        ``correct_nogo_schedule``. ``None`` leaves the miss unconsequated.
        The ``incorrect`` of the DSL's ``GoNoGo`` is this schedule, unless
        it is a timeout.
    miss_duration, false_alarm_duration:
        Duration of the timeout after a miss and after a false alarm; the
        ITI starts when it ends. The timeout of a miss starts at the end
        of the response window. Responses during a timeout have no effect
        and do not lengthen it, ``phase`` reports ``"consequence"``, and the
        clocks of ``correct_go_schedule`` and ``correct_nogo_schedule``
        stand still. ``0`` (default) starts the ITI at once. Terman and
        Terman (1973, p. 440) had 5 s after a false alarm and no
        consequence of a miss. The DSL writes ``incorrect=FT10s`` and
        ``falseAlarm=FT10s``.

    References
    ----------
    Cook, L., & Cloak, N. L. (1956). Reinforcement schedules and some
    behavioral effects.

    Nevin, J. A. (1969). Signal detection theory and operant behavior.
    *Journal of the Experimental Analysis of Behavior*, 12(3), 475-480.
    https://doi.org/10.1901/jeab.1969.12-475

    Terman, M., & Terman, J. S. (1973). Latency differentiation of hits
    and false alarms in an operant-psychophysical test. *Journal of the
    Experimental Analysis of Behavior*, 20(3), 439-445.
    https://doi.org/10.1901/jeab.1973.20-439
    """

    __slots__ = (
        "_rust",
        "_go_probability",
        "_response_window",
        "_iti",
        "_correct_go_schedule",
        "_correct_nogo_schedule",
        "_false_alarm",
        "_miss",
        "_miss_duration",
        "_false_alarm_duration",
        "_seed",
    )

    def __init__(
        self,
        go_probability: float = 0.5,
        response_window: float = 5.0,
        iti: float = 5.0,
        correct_go_schedule: Schedule | None = None,
        correct_nogo_schedule: Schedule | None = None,
        false_alarm: Schedule | None = None,
        seed: int | None = None,
        *,
        miss: Schedule | None = None,
        miss_duration: float = 0.0,
        false_alarm_duration: float = 0.0,
    ) -> None:
        if isinstance(go_probability, bool) or not isinstance(
            go_probability, (int, float)
        ):
            raise ScheduleConfigError(
                "go_probability must be numeric, "
                f"got {type(go_probability).__name__}"
            )
        if not (0.0 < go_probability < 1.0):
            raise ScheduleConfigError(
                f"go_probability must satisfy 0 < p < 1, got {go_probability}"
            )
        self._go_probability: float = float(go_probability)
        self._response_window: float = _require_positive(
            "response_window", response_window
        )
        self._iti: float = _require_nonnegative("iti", iti)
        self._correct_go_schedule: Schedule | None = correct_go_schedule
        self._correct_nogo_schedule: Schedule | None = correct_nogo_schedule
        self._false_alarm: Schedule | None = false_alarm
        self._miss: Schedule | None = miss
        self._miss_duration: float = _require_finite_nonnegative(
            "miss_duration", miss_duration
        )
        self._false_alarm_duration: float = _require_finite_nonnegative(
            "false_alarm_duration", false_alarm_duration
        )
        self._seed: int | None = seed
        self._rust: Any = self._build_rust()

    def _build_rust(self) -> Any:
        """The Rust engine for this schedule.

        A ``contingency_core`` that predates ``miss`` reads past the key and
        would leave the misses without their schedule. Unless that schedule
        is ``EXT``, an engine built with one that is due on the second of two
        misses must reinforce it, or the constructor raises
        :class:`ScheduleConfigError`. In the same way, one that predates the
        timeouts must report the phase of a timeout.
        """
        spec = self._rust_spec()
        rust = _trial_schedule(spec)
        if spec["params"].get("miss", {}).get("type", "EXT") != "EXT":
            marker = rust_schedule(
                {
                    "type": "GoNoGo",
                    "params": {
                        "go_probability": 1 - 1e-9,
                        "response_window": 1.0,
                        "iti": 1.0,
                        "miss": {"type": "FT", "params": {"interval": 1.0}},
                        "seed": 0,
                    },
                }
            )
            if not [marker.step(t, None).reinforced for t in (0.0, 1.0, 2.0, 3.0)][-1]:
                raise core_too_old("GoNoGo runs without the schedule of a miss")
        if self._miss_duration or self._false_alarm_duration:
            marker = rust_schedule(
                {
                    "type": "GoNoGo",
                    "params": {
                        "go_probability": 1 - 1e-9,
                        "response_window": 1.0,
                        "miss_duration": 1.0,
                        "seed": 0,
                    },
                }
            )
            marker.step(0.0, None)
            if marker.step(1.0, None).meta.get("phase") != "consequence":
                raise core_too_old("GoNoGo runs without the timeouts of its errors")
        return rust

    def _rust_spec(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "go_probability": self._go_probability,
            "response_window": self._response_window,
            "iti": self._iti,
            "seed": self._seed if self._seed is not None else fresh_seed(),
        }
        # Sent only when set, so the spec of a schedule without them is unchanged.
        if self._miss_duration:
            params["miss_duration"] = self._miss_duration
        if self._false_alarm_duration:
            params["false_alarm_duration"] = self._false_alarm_duration
        _optional_specs(
            "GoNoGo",
            params,
            {
                "correct_go_schedule": self._correct_go_schedule,
                "correct_nogo_schedule": self._correct_nogo_schedule,
                "false_alarm": self._false_alarm,
                "miss": self._miss,
            },
        )
        return {"type": "GoNoGo", "params": params}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    # -- introspection ------------------------------------------------------

    @property
    def trial_index(self) -> int:
        return int(self._rust.state()["trial_index"])

    @property
    def phase(self) -> str:
        return str(self._rust.state()["phase"])

    @property
    def current_is_go(self) -> bool:
        return bool(self._rust.state()["current_is_go"])

    @property
    def response_window(self) -> float:
        return self._response_window

    @property
    def iti(self) -> float:
        return self._iti

    @property
    def go_probability(self) -> float:
        return self._go_probability

    # -- core step ----------------------------------------------------------

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return _python_meta(self._rust.step(now, event))

    def reset(self) -> None:
        for component in (
            self._correct_go_schedule,
            self._correct_nogo_schedule,
            self._false_alarm,
            self._miss,
        ):
            if component is not None:
                component.reset()
        self._rust = self._build_rust()
