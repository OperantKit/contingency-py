"""Time-based and extinction reinforcement schedules.

This module implements the schedules whose reinforcement rule depends
on elapsed time alone (or on nothing at all, in the case of
extinction):

* :class:`FT` — Fixed Time. A reinforcer is delivered every
  ``interval`` time units, independently of the subject's behavior.
* :class:`VT` — Variable Time. Like :class:`FT`, but the inter-reinforcer
  intervals are drawn from a Fleshler-Hoffman progression with a
  configured mean.
* :class:`RT` — Random Time. Inter-reinforcer intervals are sampled from
  an exponential distribution (memoryless).
* :class:`EXT` — Extinction. No response is ever reinforced.

All three time-based schedules are **response-independent**: they
ignore the ``event`` argument to :meth:`step` for the purposes of the
reinforcement decision. The event, if supplied, is still validated to
have the same timestamp as ``now`` (consistent contract across the
schedule family). ``step`` and ``reset`` run on the Rust engine
(``contingency_core``); the classes validate their arguments and keep
their parameters.

Single-fire per step
--------------------
If :meth:`step` is called with a ``now`` that has advanced by more
than one scheduled interval since the last call (e.g. the caller
stepped late), **only one** reinforcer is emitted. Callers are expected
to step frequently enough that this behavior is consistent with the
experimenter's intent; see the per-class ``Notes`` sections for
discussion.

Interval origin
---------------
``timing`` decides where the next interval is timed from:

* ``"from_reinforcer"`` (the default): the timer stops while the
  reinforcer is presented and the next interval is timed from the end
  of the reinforcer — the step that delivered it plus
  ``reinforcer_duration`` (0 by default). Session time excluding
  reinforcer time (real time minus the reinforcer time already spent)
  advances by exactly one interval per reinforcer. A step that comes
  late delays every later reinforcer. Procedures that stop the timers
  during reinforcement and exclude reinforcement time from the session
  include Catania and Reynolds (1968, p. 329), Igaki and Sakagami
  (2004, p. 142) and Thrailkill et al. (2018). If the caller already
  passes a ``now`` that excludes reinforcer time, leave
  ``reinforcer_duration`` at 0.
* ``"by_the_clock"``: each interval is timed from the end of the
  preceding interval rather than from the reinforcer, as in the
  random-interval schedules of Farmer (1963, p. 607) and the fixed
  intervals timed "by the clock" (Hearst, 1958, p. 47). The clock is
  not stopped during reinforcement (Catania & Reynolds, 1968, p. 378),
  so neither ``reinforcer_duration`` nor late steps accumulate: the
  reinforcer comes on the first step at or after each due time. A due
  time that falls while the previous reinforcer is still presented (an
  interval shorter than the reinforcer) is delivered on the first step
  at or after that reinforcer ends — a 0-s interval from its end. Due
  times that one step passes over are delivered once, not queued; VT
  and RT use up one interval per dropped due time.

Start of the first interval
---------------------------
Used alone, a schedule starts its clock on its first :meth:`step`. As a
component of Multiple, Chained, Tandem or Mixed it starts it at the
transition into it, whether or not a step falls there. With
``"from_reinforcer"`` an interval that begins or goes on at a transition
waits for ``reinforcer_duration`` only as far as the last reinforcer of
the compound is still presented: after the completion of a non-terminal
link, once that reinforcer has ended, it begins at once.

References
----------
Catania, A. C., & Reynolds, G. S. (1968). A quantitative analysis of
the responding maintained by interval schedules of reinforcement.
*Journal of the Experimental Analysis of Behavior*, 11(3, Pt. 2),
327-383. https://doi.org/10.1901/jeab.1968.11-s327

Farmer, J. (1963). Properties of behavior under random interval
reinforcement schedules. *Journal of the Experimental Analysis of
Behavior*, 6(4), 607-616. https://doi.org/10.1901/jeab.1963.6-607

Fleshler, M., & Hoffman, H. S. (1962). A progression for generating
variable-interval schedules. *Journal of the Experimental Analysis of
Behavior*, 5(4), 529-530. https://doi.org/10.1901/jeab.1962.5-529

Hearst, E. (1958). The behavioral effects of some temporally defined
schedules of reinforcement. *Journal of the Experimental Analysis of
Behavior*, 1(1), 45-55. https://doi.org/10.1901/jeab.1958.1-45

Igaki, T., & Sakagami, T. (2004). Resistance to change in goldfish.
*Behavioural Processes*, 66(2), 139-152.
https://doi.org/10.1016/j.beproc.2004.01.009

Skinner, B. F. (1957). *Schedules of reinforcement* (with C. B.
Ferster). Appleton-Century-Crofts.

Thrailkill, E. A., Kimball, R. T., Kelley, M. E., Craig, A. R., &
Podlesnik, C. A. (2018). Greater reinforcement rate during training
increases spontaneous recovery. *Journal of the Experimental Analysis
of Behavior*, 109(1), 238-252. https://doi.org/10.1002/jeab.307

Zeiler, M. D. (1968). Fixed and variable schedules of
response-independent reinforcement. *Journal of the Experimental
Analysis of Behavior*, 11(4), 405-414.
https://doi.org/10.1901/jeab.1968.11-405
"""

from __future__ import annotations

import math
import random

from contingency.entities import Outcome, ResponseEvent
from contingency.errors import ScheduleConfigError
from contingency.schedules._rust import (
    fresh_seed,
    rust_reset,
    rust_schedule,
    seed_of,
)

__all__ = ["FT", "VT", "RT", "EXT", "TIMINGS"]

#: The accepted values of ``timing`` for :class:`FT`, :class:`VT`,
#: :class:`RT` and for FI and VI; the first is the default.
TIMINGS: tuple[str, ...] = ("from_reinforcer", "by_the_clock")

_RUST_TIME_ORIGIN: dict[str, bool] = {}


def _rust_has_time_origin(kind: str) -> bool:
    """Whether the installed ``contingency_core`` reads ``timing`` of ``kind``.

    An older build ignores the ``timing`` and ``reinforcer_duration``
    keys and would time every interval from the delivering step; such a
    build accepts an unknown ``timing``, which a current build rejects.
    """
    if kind not in _RUST_TIME_ORIGIN:
        from contingency.engine import from_spec

        key = "interval" if kind in ("FI", "FT") else "mean_interval"
        probe = {"type": kind, "params": {key: 1.0, "timing": "not-a-timing"}}
        try:
            from_spec(probe)
        except (ScheduleConfigError, ValueError, TypeError):
            _RUST_TIME_ORIGIN[kind] = True
        else:
            _RUST_TIME_ORIGIN[kind] = False
    return _RUST_TIME_ORIGIN[kind]


def _time_origin(kind: str, timing: str, reinforcer_duration: float) -> dict[str, object]:
    """Validate ``timing`` and ``reinforcer_duration`` and return them as spec params."""
    if timing not in TIMINGS:
        raise ScheduleConfigError(
            f"{kind} requires timing in {TIMINGS}, got {timing!r}"
        )
    if isinstance(reinforcer_duration, bool) or not isinstance(
        reinforcer_duration, (int, float)
    ):
        raise ScheduleConfigError(
            f"{kind} requires a numeric reinforcer_duration, "
            f"got {type(reinforcer_duration).__name__}"
        )
    if not math.isfinite(reinforcer_duration) or reinforcer_duration < 0:
        raise ScheduleConfigError(
            f"{kind} requires a finite reinforcer_duration >= 0, "
            f"got {reinforcer_duration}"
        )
    if (timing, reinforcer_duration) != (TIMINGS[0], 0) and not _rust_has_time_origin(
        kind
    ):
        raise ScheduleConfigError(
            f"{kind} with timing={timing!r} and reinforcer_duration={reinforcer_duration} "
            "needs a contingency_core that reads them; the installed one would ignore them"
        )
    return {"timing": timing, "reinforcer_duration": float(reinforcer_duration)}


class FT:
    """Fixed-Time schedule: a reinforcer every ``interval`` time units.

    Decided in Rust (FT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L496

    Parameters
    ----------
    interval:
        The fixed inter-reinforcement interval. Must be ``> 0``. Units
        are unspecified — they must agree with the caller's clock.
    timing:
        Where each interval is timed from: ``"from_reinforcer"`` (the
        default) or ``"by_the_clock"``. See the module docstring.
    reinforcer_duration:
        How long each reinforcer is presented, ``>= 0`` (default 0).
        With ``"from_reinforcer"`` the next interval starts when the
        reinforcer ends; ``"by_the_clock"`` does not stop for it.

    Notes
    -----
    With the defaults, a reinforcer is emitted as soon as
    ``now - last_reinforcement_time`` has reached ``interval``. The
    schedule is response-independent: the ``event`` argument to
    :meth:`step` is ignored for the purpose of the decision, though its
    timestamp is still validated.

    At construction the ``last_reinforcement_time`` is unset. The
    first reinforcer fires on the first :meth:`step` whose ``now`` is
    ``>= interval`` of the first step; equivalently,
    the first step anchors ``t = 0`` on the schedule's internal clock.
    As a component of a sequence compound the transition anchors it
    instead (see the module docstring).

    If the caller steps late — ``now`` has advanced by more than one
    interval since the last reinforcer — **only one** reinforcer is
    emitted. With ``"from_reinforcer"`` the next interval is timed from
    that step, so the next reinforcer requires a full additional
    ``interval``; with ``"by_the_clock"`` it comes at the next multiple
    of ``interval`` after the first step. FT does not queue missed
    reinforcers; the caller is responsible for stepping frequently
    enough to honour the schedule.

    References
    ----------
    Catania, A. C., & Reynolds, G. S. (1968). A quantitative analysis
    of the responding maintained by interval schedules of
    reinforcement. *Journal of the Experimental Analysis of Behavior*,
    11(3, Pt. 2), 327-383. https://doi.org/10.1901/jeab.1968.11-s327

    Zeiler, M. D. (1968). Fixed and variable schedules of
    response-independent reinforcement. *Journal of the Experimental
    Analysis of Behavior*, 11(4), 405-414.
    https://doi.org/10.1901/jeab.1968.11-405
    """

    __slots__ = ("_interval", "_timing", "_reinforcer_duration", "_rust")

    def __init__(
        self,
        interval: float,
        *,
        timing: str = "from_reinforcer",
        reinforcer_duration: float = 0.0,
    ) -> None:
        if isinstance(interval, bool) or not isinstance(interval, (int, float)):
            raise ScheduleConfigError(
                f"FT requires a numeric interval, got {type(interval).__name__}"
            )
        if interval <= 0:
            raise ScheduleConfigError(f"FT requires interval > 0, got {interval}")
        origin = _time_origin("FT", timing, reinforcer_duration)
        self._interval: float = float(interval)
        self._timing: str = timing
        self._reinforcer_duration: float = float(reinforcer_duration)
        self._rust = rust_schedule(
            {"type": "FT", "params": {"interval": self._interval, **origin}}
        )

    @property
    def interval(self) -> float:
        """The configured fixed interval."""
        return self._interval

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

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust.reset()


class VT:
    """Variable-Time schedule driven by a Fleshler-Hoffman progression.

    Decided in Rust (VT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L722

    Parameters
    ----------
    mean_interval:
        Target mean inter-reinforcer interval, ``> 0``.
    n_intervals:
        Number of intervals generated per cycle. Defaults to 12.
    seed:
        Optional RNG seed for deterministic sequences. When supplied,
        :meth:`reset` restores the original sequence bit-identically;
        without it every :meth:`reset` draws a new sequence.
    timing:
        ``"from_reinforcer"`` (the default) or ``"by_the_clock"``. By
        the clock, the reinforcers fall at the cumulative sums of the
        intervals from the first step. See the module docstring.
    reinforcer_duration:
        How long each reinforcer is presented, ``>= 0`` (default 0).

    Notes
    -----
    A pool of ``n_intervals`` intervals with arithmetic mean
    ``mean_interval`` is generated by contingency-rs from the
    Fleshler-Hoffman progression (the same values as
    :func:`contingency.helpers.fleshler_hoffman.generate_intervals`).
    The first interval becomes the current requirement. When
    ``now - anchor`` reaches that requirement a reinforcer is emitted,
    the cursor advances, and the next interval becomes the requirement.
    When the pool is exhausted, a fresh pool is generated from the
    schedule's seed, preserving determinism.

    The first call to :meth:`step` anchors the schedule's clock at
    ``now``; the first reinforcer therefore fires after one interval
    has elapsed from that first step.

    As with :class:`FT`, only one reinforcer is emitted per
    :meth:`step` call.

    References
    ----------
    Fleshler, M., & Hoffman, H. S. (1962). A progression for generating
    variable-interval schedules. *Journal of the Experimental Analysis
    of Behavior*, 5(4), 529-530. https://doi.org/10.1901/jeab.1962.5-529

    Zeiler, M. D. (1968). Fixed and variable schedules of
    response-independent reinforcement. *Journal of the Experimental
    Analysis of Behavior*, 11(4), 405-414.
    https://doi.org/10.1901/jeab.1968.11-405
    """

    __slots__ = ("_mean", "_n_intervals", "_seed", "_timing", "_reinforcer_duration", "_rust")

    def __init__(
        self,
        mean_interval: float,
        n_intervals: int = 12,
        seed: int | None = None,
        *,
        timing: str = "from_reinforcer",
        reinforcer_duration: float = 0.0,
    ) -> None:
        if isinstance(mean_interval, bool) or not isinstance(mean_interval, (int, float)):
            raise ScheduleConfigError(
                f"VT requires a numeric mean_interval, got {type(mean_interval).__name__}"
            )
        if mean_interval <= 0:
            raise ScheduleConfigError(
                f"VT requires mean_interval > 0, got {mean_interval}"
            )
        if not isinstance(n_intervals, int) or isinstance(n_intervals, bool):
            raise ScheduleConfigError(
                f"VT requires an int n_intervals, got {type(n_intervals).__name__}"
            )
        if n_intervals < 1:
            raise ScheduleConfigError(
                f"VT requires n_intervals >= 1, got {n_intervals}"
            )
        origin = _time_origin("VT", timing, reinforcer_duration)
        self._mean: float = float(mean_interval)
        self._n_intervals: int = n_intervals
        self._seed: int | None = seed
        self._timing: str = timing
        self._reinforcer_duration: float = float(reinforcer_duration)
        params: dict[str, object] = {"mean_interval": self._mean, "n_intervals": n_intervals}
        params["seed"] = seed if seed is not None else fresh_seed()
        params.update(origin)
        self._rust = rust_schedule({"type": "VT", "params": params})

    @property
    def mean_interval(self) -> float:
        return self._mean

    @property
    def timing(self) -> str:
        """Where each interval is timed from."""
        return self._timing

    @property
    def reinforcer_duration(self) -> float:
        """The configured reinforcer duration."""
        return self._reinforcer_duration

    @property
    def n_intervals(self) -> int:
        return self._n_intervals

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust = rust_reset(self._rust, self._seed)


class RT:
    """Random-Time schedule with exponentially distributed intervals.

    Decided in Rust (RT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L919

    Parameters
    ----------
    mean_interval:
        The mean of the exponential distribution from which
        inter-reinforcer intervals are drawn. Must be ``> 0``.
    rng:
        Optional :class:`random.Random`. The constructor draws one
        63-bit seed from it (advancing it once) and the Rust engine
        draws the intervals from that seed; the schedule does not use
        ``rng`` again.
    seed:
        Optional RNG seed, an int in ``[0, 2**64)``. Draws the same
        sequence as ``rng=random.Random(seed)`` did when the schedule
        ran in Python. Give ``rng`` or ``seed``, not both. With either,
        :meth:`reset` returns to the original draw sequence; with
        neither, the seed is fresh.
    timing:
        ``"from_reinforcer"`` (the default) or ``"by_the_clock"``. By
        the clock, the reinforcers fall at the cumulative sums of the
        drawn intervals from the first step. See the module docstring.
    reinforcer_duration:
        How long each reinforcer is presented, ``>= 0`` (default 0).

    Notes
    -----
    The exponential distribution is memoryless: at any moment, the
    probability of a reinforcer in the next infinitesimal interval
    ``dt`` is ``dt / mean_interval`` independent of elapsed time. RT is
    the time-based analogue of :class:`RR`.

    Intervals are drawn on demand — one at construction (so the first
    reinforcer has an expected wait of ``mean_interval`` from the
    initial anchor) and one after every reinforcement.

    As with :class:`FT` and :class:`VT`, only one reinforcer is emitted
    per :meth:`step` call.

    References
    ----------
    Catania, A. C., & Reynolds, G. S. (1968). A quantitative analysis
    of the responding maintained by interval schedules of
    reinforcement. *Journal of the Experimental Analysis of Behavior*,
    11(3, Pt. 2), 327-383. https://doi.org/10.1901/jeab.1968.11-s327
    """

    __slots__ = ("_mean", "_timing", "_reinforcer_duration", "_rust")

    def __init__(
        self,
        mean_interval: float,
        rng: random.Random | None = None,
        *,
        seed: int | None = None,
        timing: str = "from_reinforcer",
        reinforcer_duration: float = 0.0,
    ) -> None:
        if isinstance(mean_interval, bool) or not isinstance(mean_interval, (int, float)):
            raise ScheduleConfigError(
                f"RT requires a numeric mean_interval, got {type(mean_interval).__name__}"
            )
        if mean_interval <= 0:
            raise ScheduleConfigError(
                f"RT requires mean_interval > 0, got {mean_interval}"
            )
        origin = _time_origin("RT", timing, reinforcer_duration)
        self._mean: float = float(mean_interval)
        self._timing: str = timing
        self._reinforcer_duration: float = float(reinforcer_duration)
        params: dict[str, object] = {"mean_interval": self._mean, "seed": seed_of("RT", rng, seed)}
        params.update(origin)
        self._rust = rust_schedule({"type": "RT", "params": params})

    @property
    def mean_interval(self) -> float:
        return self._mean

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

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust.reset()


class EXT:
    """Extinction: no response is ever reinforced.

    Decided in Rust (EXT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L1028

    Parameters
    ----------
    (none)

    Notes
    -----
    EXT is stateless — :meth:`step` always returns an un-reinforced
    :class:`Outcome`, regardless of ``now``, ``event``, or how often it
    is called. The only dynamic state is the last ``now``, retained
    solely to enforce the monotonic-time contract shared by all
    schedules.

    :meth:`reset` clears that retained timestamp; apart from that it is
    a no-op.

    References
    ----------
    Skinner, B. F. (1957). *Schedules of reinforcement* (with C. B.
    Ferster). Appleton-Century-Crofts.
    """

    __slots__ = ("_rust",)

    def __init__(self) -> None:
        self._rust = rust_schedule({"type": "EXT", "params": {}})

    @property
    def engine(self) -> str:
        """Always ``"rust"``: the Rust engine runs this schedule."""
        return "rust"

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        return self._rust.step(now, event)  # type: ignore[no-any-return]

    def reset(self) -> None:
        self._rust.reset()
