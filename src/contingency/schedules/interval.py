"""Interval-family reinforcement schedules: FI, VI, RI, LimitedHold.

In interval schedules a reinforcer becomes available only after a
specified amount of time has elapsed since the last reinforcement.
The subject must emit at least one response after the interval
elapses to actually obtain the reinforcer — this distinguishes
interval schedules from *time* schedules (FT/VT/RT), where the
reinforcer is delivered automatically on interval expiry regardless
of behaviour.

Implementations here follow the Swift OperantKit condition
``numOfResponses > previousNumOfResponses AND elapsed >= interval``:
the step returns a reinforcer only on a response that is *both*
emitted at ``now`` *and* past the currently armed target time.

``step`` and ``reset`` of FI, VI and RI run on the Rust engine
(``contingency_core``); the classes validate their arguments and keep
their parameters.

Interval origin
---------------
FI and VI take ``timing`` and ``reinforcer_duration``, as the time
schedules do (:mod:`contingency.schedules.time_based`):

* ``"from_reinforcer"`` (the default): the timer stops while the
  reinforcer is presented and the next interval begins at the end of
  the reinforcer (Catania & Reynolds, 1968).
* ``"by_the_clock"``: each interval is timed from the end of the
  preceding one, during reinforcement too (Hearst, 1958, p. 47). An
  opportunity that comes due while the reinforcer is presented can be
  taken as soon as that reinforcer ends (the 0-s interval of Catania &
  Reynolds, 1968, p. 378). Due times that pass while an earlier
  opportunity waits for a response are not queued.

``reinforcer_duration`` is 0 unless it is given, and the intervals are
then timed from the *start* of the reinforcer: a caller that presents a
reinforcer for some time and gives neither the duration nor a ``now``
excluding that time shortens every interval by it (FI 10 with 4 s of
food leaves 6 s from the end of the food to the next reinforcer). A
caller whose ``now`` already excludes the reinforcers leaves the duration
at 0. Responses during the presentation are never reinforced. RI has no
such setting.

In Concurrent, and in Interpolate with a probe duration, only the
reinforcers of the schedule itself stop its timer.
In Alternative, Conjunctive and the sequence compounds it is the
compound's reinforcer, whichever component delivered it; a link or a unit
that ends without a reinforcer adds no reinforcer time. A Multiple or
Mixed with a ``reinforcer_duration`` of its own stops its components, and
a component does not leave out the same reinforcer again.

LimitedHold wrapping
--------------------
Classical FI/VI/RI have no "missed opportunity" notion: any response
after the interval qualifies, no matter how late. The
:class:`LimitedHold` decorator adds a bounded availability window:
if no qualifying response is emitted within ``hold`` time units of
the interval elapsing, the opportunity is withdrawn and the inner
schedule is re-armed from scratch (a new interval is drawn without
any reinforcer being delivered). LimitedHold takes FI, VI or RI and
runs on the Rust engine; any other inner schedule raises
:class:`~contingency.errors.ScheduleConfigError`.

References
----------
- Skinner, B. F. (1957). *Verbal behavior*. Appleton-Century-Crofts.
- Ferster, C. B., & Skinner, B. F. (1957). *Schedules of
  reinforcement*. Appleton-Century-Crofts.
- Fleshler, M., & Hoffman, H. S. (1962). A progression for
  generating variable-interval schedules. *JEAB*, 5(4), 529-530.
  https://doi.org/10.1901/jeab.1962.5-529
- Catania, A. C., & Reynolds, G. S. (1968). A quantitative analysis
  of the responding maintained by interval schedules of
  reinforcement. *JEAB*, 11(3 Pt 2), 327-383.
  https://doi.org/10.1901/jeab.1968.11-s327
- Hearst, E. (1958). The behavioral effects of some temporally defined
  schedules of reinforcement. *JEAB*, 1(1), 45-55.
  https://doi.org/10.1901/jeab.1958.1-45
"""

from __future__ import annotations

import random
from typing import Any

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules._rust import (
    fresh_seed,
    rust_reset,
    rust_schedule,
    seed_of,
)
from contingency.schedules._state import (
    check_keys,
    check_seed,
    replay,
    same_params,
    saved_state,
)
from contingency.schedules.time_based import TIMINGS, _time_origin

__all__ = ["FI", "VI", "RI", "LimitedHold"]


def _timing_params(
    kind: str, timing: str, reinforcer_duration: float
) -> dict[str, object]:
    """The spec params of the two settings; none for the defaults, so that
    a spec without them stays as it is."""
    params = _time_origin(kind, timing, reinforcer_duration)
    if (timing, reinforcer_duration) == (TIMINGS[0], 0):
        return {}
    return params


class FI:
    """Fixed-Interval schedule.

    Decided in Rust (FI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L301

    The first response emitted at or after ``interval`` time units
    since the last reinforcement (or since construction / last
    reset) produces a reinforcer. Responses during the interval do
    not reset the timer and do not produce reinforcement.

    Parameters
    ----------
    interval:
        Length of the fixed interval. Must be strictly positive.
    timing:
        Where each interval is timed from: ``"from_reinforcer"`` (the
        default) or ``"by_the_clock"``. See the module docstring.
    reinforcer_duration:
        How long each reinforcer is presented, ``>= 0``. The default, 0,
        times the intervals from the start of the reinforcer.

    Notes
    -----
    The Swift original's criterion, ``numOfResponses >
    previousNumOfResponses && elapsed >= interval``, is preserved:
    the reinforcer is produced only on the *response* that first
    satisfies ``now >= arm_time``. A plain time tick with
    ``event is None`` never produces reinforcement.
    """

    def __init__(
        self,
        interval: float,
        *,
        timing: str = "from_reinforcer",
        reinforcer_duration: float = 0.0,
    ) -> None:
        if not (interval > 0):
            raise ScheduleConfigError(
                f"interval must be > 0, got {interval!r}"
            )
        origin = _timing_params("FI", timing, reinforcer_duration)
        self._interval: float = float(interval)
        self._timing: str = timing
        self._reinforcer_duration: float = float(reinforcer_duration)
        self._rust_spec: dict[str, Any] = {
            "type": "FI",
            "params": {"interval": self._interval, **origin},
        }
        self._rust = rust_schedule(self._rust_spec)

    @property
    def timing(self) -> str:
        """Where each interval is timed from."""
        return self._timing

    @property
    def reinforcer_duration(self) -> float:
        """The configured reinforcer duration."""
        return self._reinforcer_duration

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(
        self, now: float, event: ResponseEvent | None = None
    ) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust.reset()


class VI:
    """Variable-Interval schedule with a Fleshler-Hoffman sequence.

    Decided in Rust (VI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L565

    Intervals are drawn from a shuffled Fleshler-Hoffman progression
    with arithmetic mean equal to ``mean_interval``. When the
    sequence is exhausted a fresh sequence is generated
    deterministically from the schedule's seed so that a single seed
    pins the whole trajectory of the schedule.

    Parameters
    ----------
    mean_interval:
        Arithmetic mean of the interval distribution. Must be > 0.
    n_intervals:
        Number of intervals per Fleshler-Hoffman cycle. Must be >= 1.
    seed:
        Optional RNG seed for deterministic sequences. Without it every
        :meth:`reset` draws a new sequence.
    timing:
        Where each interval is timed from: ``"from_reinforcer"`` (the
        default) or ``"by_the_clock"``. See the module docstring.
    reinforcer_duration:
        How long each reinforcer is presented, ``>= 0``. The default, 0,
        times the intervals from the start of the reinforcer.
    """

    def __init__(
        self,
        mean_interval: float,
        n_intervals: int = 12,
        seed: int | None = None,
        *,
        timing: str = "from_reinforcer",
        reinforcer_duration: float = 0.0,
    ) -> None:
        if not (mean_interval > 0):
            raise ScheduleConfigError(
                f"mean_interval must be > 0, got {mean_interval!r}"
            )
        if n_intervals < 1:
            raise ScheduleConfigError(
                f"n_intervals must be >= 1, got {n_intervals!r}"
            )
        origin = _timing_params("VI", timing, reinforcer_duration)
        self._mean_interval: float = float(mean_interval)
        self._timing: str = timing
        self._reinforcer_duration: float = float(reinforcer_duration)
        self._n_intervals: int = int(n_intervals)
        self._seed: int | None = seed
        vi_params: dict[str, object] = {
            "mean_interval": self._mean_interval,
            "n_intervals": self._n_intervals,
            **origin,
        }
        vi_params["seed"] = seed if seed is not None else fresh_seed()
        self._rust_spec: dict[str, Any] = {"type": "VI", "params": vi_params}
        self._rust = rust_schedule(self._rust_spec)

    @property
    def timing(self) -> str:
        """Where each interval is timed from."""
        return self._timing

    @property
    def reinforcer_duration(self) -> float:
        """The configured reinforcer duration."""
        return self._reinforcer_duration

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(
        self, now: float, event: ResponseEvent | None = None
    ) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust = rust_reset(self._rust, self._seed)

    def state(self) -> dict[str, Any]:
        """The schedule as JSON values, to give to :meth:`restore`.

        ``spec`` is the schedule spec with the seed the sequence is
        drawn from, ``seed`` the constructor argument (``None`` when it
        was not given), and ``steps`` the steps since construction or
        the last :meth:`reset`, so the dict grows with the session. It
        is not the ``state()`` of
        :class:`contingency.engine.RustSchedule`.
        """
        return {**saved_state(self._rust), "seed": self._seed}

    def restore(self, state: dict[str, Any]) -> None:
        """Continue from a :meth:`state` of a ``VI`` built with the same arguments.

        An unseeded ``VI`` takes the sequence of the saved one. The
        steps in ``state`` are run again, which takes time in proportion
        to them. They replace the steps this schedule has taken; when
        ``state`` is rejected the schedule is unchanged.

        Raises
        ------
        ScheduleConfigError
            When ``state`` is malformed or is of another schedule.
        """
        check_keys("VI", state, {"spec", "seed", "steps"})
        spec = self._rust._spec
        saved = state["spec"]["params"]
        check_seed("VI", saved.get("seed"))
        same_params("VI", {"seed": self._seed}, {"seed": state["seed"]})
        own = dict(spec["params"])
        if self._seed is None:
            own["seed"] = saved["seed"]
        same_params("VI", own, saved)
        restored = {"type": "VI", "params": own}
        self._rust = replay("VI", restored, state["steps"])
        self._rust_spec = restored


class RI:
    """Random-Interval schedule with exponentially distributed intervals.

    Decided in Rust (RI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L776

    Each interval is drawn independently from
    ``Exp(1 / mean_interval)``, giving a memoryless reinforcement
    process with constant hazard rate ``1 / mean_interval``.

    Parameters
    ----------
    mean_interval:
        Mean of the exponential distribution. Must be > 0.
    rng:
        Optional :class:`random.Random`. The constructor draws one
        63-bit seed from it (advancing it once) and the Rust engine
        draws the intervals from that seed; the schedule does not use
        ``rng`` again.
    seed:
        Optional RNG seed, an int in ``[0, 2**64)``. Draws the same
        sequence as ``rng=random.Random(seed)`` did when the schedule
        ran in Python. Give ``rng`` or ``seed``, not both. With either,
        :meth:`reset` restores bit-identical behaviour; with neither,
        the seed is fresh.
    """

    def __init__(
        self,
        mean_interval: float,
        rng: random.Random | None = None,
        *,
        seed: int | None = None,
    ) -> None:
        if not (mean_interval > 0):
            raise ScheduleConfigError(
                f"mean_interval must be > 0, got {mean_interval!r}"
            )
        self._mean_interval: float = float(mean_interval)
        ri_params: dict[str, object] = {
            "mean_interval": self._mean_interval,
            "seed": seed_of("RI", rng, seed),
        }
        self._rust_spec: dict[str, Any] = {"type": "RI", "params": ri_params}
        self._rust = rust_schedule(self._rust_spec)

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(
        self, now: float, event: ResponseEvent | None = None
    ) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust.reset()


class LimitedHold:
    """Limited-Hold wrapper around an interval-family schedule.

    Decided in Rust (LimitedHold): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L913

    Once the inner schedule's interval elapses a reinforcement
    opportunity becomes available. The opportunity remains available for ``hold`` time
    units. If the subject emits a response within that window, the
    inner schedule delivers its reinforcer normally. If the window
    closes before any response, the opportunity is *withdrawn* —
    the inner schedule is re-armed at ``now`` with a freshly
    sampled interval (timed by the clock, at its next due time), and no
    reinforcer is produced.

    Parameters
    ----------
    inner:
        FI, VI or RI from this module. Any other schedule raises
        :class:`ScheduleConfigError`. The LimitedHold runs on the Rust
        engine with its own copy of ``inner`` built from the arguments
        of ``inner``, so stepping the ``inner`` object separately does
        not affect it.
    hold:
        Availability window for each reinforcement opportunity.
        Must be > 0.

    References
    ----------
    - Ferster, C. B., & Skinner, B. F. (1957). *Schedules of
      reinforcement*. Appleton-Century-Crofts. (Ch. 5)
    - Nevin, J. A. (1974). Response strength in multiple schedules.
      *JEAB*, 21(3), 389-408.
      https://doi.org/10.1901/jeab.1974.21-389
    """

    def __init__(self, inner: FI | VI | RI, hold: float) -> None:
        if not (hold > 0):
            raise ScheduleConfigError(
                f"hold must be > 0, got {hold!r}"
            )
        if not isinstance(inner, (FI, VI, RI)):
            raise ScheduleConfigError(
                f"LimitedHold requires FI, VI or RI, got {type(inner).__name__}"
            )
        self._inner: FI | VI | RI = inner
        self._hold: float = float(hold)
        self._rust = rust_schedule(
            {"type": "LimitedHold", "params": {"inner": inner._rust_spec, "hold": self._hold}}
        )

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(
        self, now: float, event: ResponseEvent | None = None
    ) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        if isinstance(self._inner, VI) and self._inner._seed is None:
            # An unseeded VI draws a new sequence on every reset.
            inner_spec = dict(self._inner._rust_spec)
            inner_spec["params"] = {**inner_spec["params"], "seed": fresh_seed()}
            self._rust = rust_schedule(
                {"type": "LimitedHold", "params": {"inner": inner_spec, "hold": self._hold}}
            )
        else:
            self._rust.reset()
