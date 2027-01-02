"""Probabilistic reversal within a session, a discrete-trial choice.

:class:`ProbabilisticReversal` reinforces the choice of one of two
operanda with a high probability and of the other with a low one, and
exchanges the two probabilities each time the high side has been chosen
a set number of times in a row. The schedule runs on the Rust engine
(``contingency_core``).

References
----------
Bari, A., Theobald, D. E., Caprioli, D., Mar, A. C., Aidoo-Micah, A.,
Dalley, J. W., & Robbins, T. W. (2010). Serotonin modulates sensitivity
to reward and negative feedback in a probabilistic reversal learning
task in rats. *Neuropsychopharmacology*, 35(6), 1290-1301.
https://doi.org/10.1038/npp.2009.233

Dalton, G. L., Wang, N. Y., Phillips, A. G., & Floresco, S. B. (2016).
Multifaceted contributions by different regions of the orbitofrontal and
medial prefrontal cortex to probabilistic reversal learning. *Journal of
Neuroscience*, 36(6), 1996-2006.
https://doi.org/10.1523/JNEUROSCI.3366-15.2016

Verharen, J. P. H., den Ouden, H. E. M., Adan, R. A. H., &
Vanderschuren, L. J. M. J. (2020). Modulation of value-based decision
making behavior by subregions of the rat prefrontal cortex.
*Psychopharmacology*, 237, 1267-1280.
https://doi.org/10.1007/s00213-020-05454-7
"""

from __future__ import annotations

from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.schedules._rust import core_too_old, fresh_seed, rust_state_schedule

__all__ = ["ProbabilisticReversal"]


def _build(spec: dict[str, Any]) -> Any:
    from contingency.engine import rust_engine_available

    if rust_engine_available():
        import contingency_core

        if spec["type"] not in getattr(contingency_core, "SPEC_TYPES", ()):
            raise core_too_old(f"it has no {spec['type']}")
    return rust_state_schedule(spec, "phase", "trial_index", "high_operandum", "reversals")


class ProbabilisticReversal:
    """Two-choice trials whose reinforcement probabilities reverse on a criterion.

    Decided in Rust (ProbabilisticReversal): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/reversal.rs#L456

    The operanda are ``choice_0`` and ``choice_1``. On each trial one of
    them is the *high side*: its choice is reinforced with
    ``high_probability``, the choice of the other with
    ``low_probability``, each by an independent draw (Verharen et al.,
    2020).

    **Rule.** With ``n`` the number of consecutive choices of the high
    side, the choice that makes ``n >= criterion`` reverses the two sides
    from the next trial on, and ``n`` starts again from 0. A choice
    counts whether or not it was reinforced (Dalton et al., 2016); a
    choice of the low side sets ``n`` to 0. The choice that completes the
    criterion is itself reinforced with the high probability.

    The first trial starts at the first ``step``. A choice ends the
    trial, and so does the end of ``choice_timeout`` (an *omission*; a
    response exactly at that time is too late). The next trial starts
    when the intertrial interval (ITI) has passed. Responses during the
    ITI, and responses on any other operandum, have no effect. The
    schedule does not end the session: stop after a number of trials, a
    time, or a number of ``reversals``.

    Parameters
    ----------
    iti:
        Interval from the end of a trial to the start of the next,
        ``>= 0``. The ITI of 15 s of Dalton et al. is probably timed from
        the start of a trial (200 trials are given as 50 min), so the same
        number here makes a longer session.
    high_probability, low_probability:
        Reinforcement probabilities of the two sides in ``[0, 1]``, the
        high one greater. The defaults .8 and .2 are those of the three
        originals. With 1 and 0 the reversal is deterministic.
    criterion:
        Consecutive choices of the high side that reverse the sides,
        ``>= 1`` (8 in the three originals).
    max_reversals:
        Number of reversals after which the sides stay as they are;
        ``None`` (default, as in the originals) for no limit. After the
        last one ``consecutive_high`` goes on past ``criterion``.
    choice_timeout:
        Time to choose from the start of the trial, above ``1e-9``, after
        which the trial is omitted (Bari et al.: 30 s; Dalton et al.: 10 s
        from the insertion of the levers). ``None`` (default) waits for a
        choice (Verharen et al.). Unlike in ``MatchingToSample``, a
        response exactly at the end is too late, and ``math.inf`` is
        rejected.
    nonreinforcement_timeout:
        Time added to the ITI after a choice that was not reinforced,
        ``>= 0`` (Bari et al.: 2.5 s; Verharen et al.: 10 s).
    omission_timeout:
        Time added to the ITI after an omission, ``>= 0`` (Bari et al.:
        5 s).
    omission_resets_count:
        Whether an omission sets ``n`` to 0. No original states it. By
        default (``False``) it does not, because an omission is not a
        choice. Dalton et al. require the correct lever "on eight
        consecutive trials", which taken literally is ``True``; the task
        of Verharen et al. has no omissions.
    initial_high:
        The high side of the first trial, 0 or 1; ``None`` (default)
        draws it, as Dalton et al. and Verharen et al. did.
    seed:
        Seed of the random draws (the first high side and the outcomes).
        ``None`` draws a new sequence for each instance and on each
        ``reset``.

    Notes
    -----
    The ``meta`` of every outcome describes the state after the step:

    * ``phase`` — ``"trial"`` or ``"iti"``;
    * ``trial_index`` — number of the current trial, from 0 (during an
      ITI, the trial that has just ended);
    * ``trial_started`` — time at which that trial started;
    * ``high_operandum`` — the high side of that trial; on the choice
      that completes the criterion it is still the old one;
    * ``consecutive_high`` — the count ``n``;
    * ``reversals``, ``omissions`` — numbers so far, that trial included;
    * only during the ITI: ``trial_ended``; ``trial_outcome``, one of
      ``"high"``, ``"low"`` and ``"omission"``; ``reversed``, whether the
      choice completed the criterion; and ``choice``, the operandum
      chosen, absent after an omission.

    A choice is always reported in the ITI, also when the interval is 0.
    When one late ``step`` passes several omitted trials, only the counts
    report them.

    As a component of a compound schedule the trials keep their sequence
    and counts when the compound starts a new cycle: an ITI in progress
    runs its remaining time, and a trial in progress when another
    component delivered the reinforcer is given up for the next one. The
    outcome of the compound has the ``meta`` of the compound, not the one
    above. The originals have no such arrangement.

    A ``step`` that passes more than a million trials raises
    :class:`~contingency.errors.ScheduleStateError`; call ``reset`` after it.

    Raises
    ------
    ScheduleConfigError
        For an argument out of range, and without a recent enough
        ``contingency_core``.

    References
    ----------
    Bari et al. (2010), https://doi.org/10.1038/npp.2009.233;
    Dalton et al. (2016), https://doi.org/10.1523/JNEUROSCI.3366-15.2016;
    Verharen et al. (2020), https://doi.org/10.1007/s00213-020-05454-7.
    Full entries are in the module documentation.
    """

    __slots__ = ("_params", "_rust", "_seed")

    def __init__(
        self,
        *,
        iti: float,
        high_probability: float = 0.8,
        low_probability: float = 0.2,
        criterion: int = 8,
        max_reversals: int | None = None,
        choice_timeout: float | None = None,
        nonreinforcement_timeout: float = 0.0,
        omission_timeout: float = 0.0,
        omission_resets_count: bool = False,
        initial_high: int | None = None,
        seed: int | None = None,
    ) -> None:
        optional = {
            "max_reversals": max_reversals,
            "choice_timeout": choice_timeout,
            "initial_high": initial_high,
        }
        self._params: dict[str, Any] = {
            "iti": iti,
            "high_probability": high_probability,
            "low_probability": low_probability,
            "criterion": criterion,
            "nonreinforcement_timeout": nonreinforcement_timeout,
            "omission_timeout": omission_timeout,
            "omission_resets_count": omission_resets_count,
            **{key: value for key, value in optional.items() if value is not None},
        }
        self._seed: int | None = seed
        self._rust: Any = _build(self._rust_spec())

    def _rust_spec(self) -> dict[str, Any]:
        seed = self._seed if self._seed is not None else fresh_seed()
        return {"type": "ProbabilisticReversal", "params": {**self._params, "seed": seed}}

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    @property
    def phase(self) -> str:
        """``"trial"`` or ``"iti"``."""
        return str(self._rust.state()["phase"])

    @property
    def trial_index(self) -> int:
        """Number of the current trial, from 0."""
        return int(self._rust.state()["trial_index"])

    @property
    def high_operandum(self) -> str:
        """``"choice_0"`` or ``"choice_1"``: the high side of the current trial."""
        return str(self._rust.state()["high_operandum"])

    @property
    def consecutive_high(self) -> int:
        """Consecutive choices of the high side so far."""
        return int(self._rust.state()["consecutive_high"])

    @property
    def reversals(self) -> int:
        """Number of reversals completed."""
        return int(self._rust.state()["reversals"])

    @property
    def omissions(self) -> int:
        """Number of trials omitted."""
        return int(self._rust.state()["omissions"])

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        """Advance to ``now``, with the response ``event`` if there is one."""
        outcome: Outcome = self._rust.step(now, event)
        return outcome

    def reset(self) -> None:
        """Start again from the first trial, with the same draws if a seed was given."""
        self._rust = _build(self._rust_spec())
