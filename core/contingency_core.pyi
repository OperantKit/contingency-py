"""The contingency-rs reinforcement schedule engine.

Each entry links to the line of contingency-rs it is built from. The function
that decides the steps of a schedule is listed under :func:`from_spec`.

``contingency`` (contingency-py) wraps this module in schedule classes; a
program normally uses those.
"""

from collections.abc import Sequence
from typing import Any, ClassVar, Self, final

__all__ = [
    "ResponseEvent",
    "Reinforcer",
    "Outcome",
    "Schedule",
    "ArmableSchedule",
    "pr_arithmetic",
    "pr_geometric",
    "pr_richardson_roberts",
    "from_spec",
    "expand_respondent",
    "UnresolvedError",
    "SPEC_TYPES",
]

@final
class ResponseEvent:
    """A response on ``operandum`` (``"main"`` by default) at ``time``.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L74
    """

    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __new__(cls, time: float, operandum: str = ...) -> Self: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    @property
    def time(self) -> float:
        """When the response was made, on the clock of the schedule."""
    @property
    def operandum(self) -> str:
        """The operandum the response was made on."""

@final
class Reinforcer:
    """A reinforcer delivered at ``time``; ``label`` is ``"SR+"`` by default.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L119
    """

    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __new__(cls, time: float, magnitude: float = 1.0, label: str = ...) -> Self: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    @property
    def time(self) -> float:
        """When the reinforcer was delivered, on the clock of the schedule."""
    @property
    def magnitude(self) -> float:
        """The magnitude of the reinforcer."""
    @property
    def label(self) -> str:
        """The kind of the reinforcer."""

@final
class Outcome:
    """What one step of a schedule decided.

    ``reinforced=True`` needs a ``reinforcer``, ``reinforced=False`` takes
    none; anything else raises ``ValueError``.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L193
    """

    __hash__: ClassVar[None]  # type: ignore[assignment]
    def __new__(
        cls,
        reinforced: bool = False,
        reinforcer: Reinforcer | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Self: ...
    def __eq__(self, other: object, /) -> bool: ...
    def __ne__(self, other: object, /) -> bool: ...
    @property
    def reinforced(self) -> bool:
        """Whether the step delivered a reinforcer."""
    @property
    def reinforcer(self) -> Reinforcer | None:
        """The reinforcer, or ``None``."""
    @property
    def meta(self) -> dict[str, Any]:
        """What else the schedule reports about the step, as a new ``dict``.

        The values are ``bool``, ``int``, ``float``, ``str`` or a list of
        ``str`` or ``float``.
        """

@final
class Schedule:
    """Any reinforcement schedule.

    Build one with :func:`from_spec`, which takes every type and parameter, or
    with the class methods here; the class itself cannot be called. A class
    method that takes schedules moves them into the new one: afterwards the
    objects given to it never reinforce.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L316
    """

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        """Advance to ``now``, with a response or without one, and decide.

        The schedule inside decides; :func:`from_spec` lists where each type
        does.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L334
        """
    def reset(self) -> None:
        """Return to the state after construction.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L341
        """
    def new_session(self) -> None:
        """Close the session and start the next one at time 0.

        The same as :meth:`reset`, except that a Lag keeps its completed units.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L348
        """
    def probe_response(self, now: float, event: ResponseEvent) -> bool | None:
        """Whether a response at ``now`` would be reinforced, without a step.

        ``None`` for a schedule that cannot tell: only FR, VR, RR, FI, VI, RI
        and LimitedHold can.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L357
        """
    def state(self) -> dict[str, Any]:
        """The observable state after the last step; empty without one.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L366
        """
    @classmethod
    def from_spec(cls, spec: dict[str, Any] | str) -> Schedule:
        """The same as the function :func:`from_spec`.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L374
        """
    @classmethod
    def fr(cls, n: int) -> Schedule:
        """Fixed ratio: every ``n``-th response is reinforced.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L392
        Decided in Rust (FR): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L94
        """
    @classmethod
    def crf(cls) -> Schedule:
        """Continuous reinforcement: FR 1.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L399
        Decided in Rust (CRF): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L94
        """
    @classmethod
    def vr(cls, mean: float, n_intervals: int = 12, seed: int | None = None) -> Schedule:
        """Variable ratio with the mean requirement ``mean``.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L405
        Decided in Rust (VR): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L271
        """
    @classmethod
    def rr(cls, probability: float, seed: int | None = None) -> Schedule:
        """Random ratio: each response is reinforced with ``probability``.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L418
        Decided in Rust (RR): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L383
        """
    @classmethod
    def fi(cls, interval: float) -> Schedule:
        """Fixed interval: the first response after ``interval`` is reinforced.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L429
        Decided in Rust (FI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L301
        """
    @classmethod
    def vi(cls, mean_interval: float, n_intervals: int = 12, seed: int | None = None) -> Schedule:
        """Variable interval with the mean ``mean_interval``.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L437
        Decided in Rust (VI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L565
        """
    @classmethod
    def ri(cls, mean_interval: float, seed: int | None = None) -> Schedule:
        """Random interval with the mean ``mean_interval``.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L450
        Decided in Rust (RI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L776
        """
    @classmethod
    def limited_hold(cls, inner: ArmableSchedule, hold: float) -> Schedule:
        """``inner`` with each reinforcer available for ``hold`` only.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L460
        Decided in Rust (LimitedHold): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L913
        """
    @classmethod
    def ft(cls, interval: float) -> Schedule:
        """Fixed time: a reinforcer every ``interval``, without a response.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L475
        Decided in Rust (FT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L496
        """
    @classmethod
    def vt(cls, mean_interval: float, n_intervals: int = 12, seed: int | None = None) -> Schedule:
        """Variable time with the mean ``mean_interval``.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L483
        Decided in Rust (VT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L722
        """
    @classmethod
    def rt(cls, mean_interval: float, seed: int | None = None) -> Schedule:
        """Random time with the mean ``mean_interval``.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L496
        Decided in Rust (RT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L919
        """
    @classmethod
    def ext(cls) -> Schedule:
        """Extinction: no response is reinforced.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L503
        Decided in Rust (EXT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L1028
        """
    @classmethod
    def dro_resetting(cls, interval: float) -> Schedule:
        """DRO whose interval starts again at each response.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L512
        Decided in Rust (DRO): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/differential.rs#L188
        """
    @classmethod
    def dro_momentary(cls, interval: float) -> Schedule:
        """DRO that looks for a response at the end of each interval.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L519
        Decided in Rust (DRO): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/differential.rs#L188
        """
    @classmethod
    def drl(cls, interval: float) -> Schedule:
        """DRL: a response at least ``interval`` after the last one is reinforced.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L526
        Decided in Rust (DRL): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/differential.rs#L326
        """
    @classmethod
    def drh(cls, response_count: int, time_window: float) -> Schedule:
        """DRH: ``response_count`` responses within ``time_window`` are reinforced.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L533
        Decided in Rust (DRH): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/differential.rs#L469
        """
    @classmethod
    def multiple(
        cls, components: Sequence[Schedule], stimuli: Sequence[str] | None = None
    ) -> Schedule:
        """Components in turn, each with its own stimulus.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L546
        Decided in Rust (Multiple): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1186
        """
    @classmethod
    def chained(
        cls, components: Sequence[Schedule], stimuli: Sequence[str] | None = None
    ) -> Schedule:
        """Links in a row, each with its own stimulus; the last one reinforces.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L560
        Decided in Rust (Chained): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1481
        """
    @classmethod
    def tandem(cls, components: Sequence[Schedule]) -> Schedule:
        """Links in a row without stimuli of their own; the last one reinforces.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L573
        Decided in Rust (Tandem): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1481
        """
    @classmethod
    def concurrent(
        cls, components: Sequence[tuple[str, Schedule]], cod: float = 0.0, frco: int = 0
    ) -> Schedule:
        """Schedules available at once, each on the operandum paired with it.

        ``cod`` is the changeover delay and ``frco`` the fixed-ratio
        changeover.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L593
        Decided in Rust (Concurrent): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/concurrent.rs#L874
        """
    @classmethod
    def alternative(cls, first: Schedule, second: Schedule) -> Schedule:
        """Whichever of the two is met first reinforces.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L621
        Decided in Rust (Alternative): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/alternative.rs#L115
        """

@final
class ArmableSchedule:
    """An interval schedule to give to :meth:`Schedule.limited_hold`.

    Build one with :meth:`fi`, :meth:`vi` or :meth:`ri`; the class itself
    cannot be called. Once it is given away, its methods raise
    ``RuntimeError``.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L643
    """

    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome:
        """Advance to ``now``, with a response or without one, and decide.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L674
        """
    def reset(self) -> None:
        """Return to the state after construction.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L681
        """
    @classmethod
    def fi(cls, interval: float) -> ArmableSchedule:
        """Fixed interval, as :meth:`Schedule.fi`.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L686
        Decided in Rust (FI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L301
        """
    @classmethod
    def vi(
        cls, mean_interval: float, n_intervals: int = 12, seed: int | None = None
    ) -> ArmableSchedule:
        """Variable interval, as :meth:`Schedule.vi`.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L694
        Decided in Rust (VI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L565
        """
    @classmethod
    def ri(cls, mean_interval: float, seed: int | None = None) -> ArmableSchedule:
        """Random interval, as :meth:`Schedule.ri`.

        Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L707
        Decided in Rust (RI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L776
        """

def pr_arithmetic(start: int = 1, step: int = 1) -> Schedule:
    """Progressive ratio whose requirement grows by ``step``.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L749
    Decided in Rust (ProgressiveRatio): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/progressive.rs#L286
    """

def pr_geometric(start: int = 1, ratio: float = 2.0) -> Schedule:
    """Progressive ratio whose requirement is multiplied by ``ratio``.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L757
    Decided in Rust (ProgressiveRatio): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/progressive.rs#L286
    """

def pr_richardson_roberts() -> Schedule:
    """Progressive ratio with the series of Richardson and Roberts (1996).

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L764
    Decided in Rust (ProgressiveRatio): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/progressive.rs#L286
    """

def from_spec(spec: dict[str, Any] | str) -> Schedule:
    """Build a schedule from ``{"type": ..., "params": ...}``, a dict or JSON text.

    Raises ``ValueError`` when the spec is malformed or its type is not one of
    :data:`SPEC_TYPES`.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L874

    The function that decides the steps of each type:

    Decided in Rust (FR): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L94
    Decided in Rust (CRF): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L94
    Decided in Rust (EXT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L1028
    Decided in Rust (VR): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L271
    Decided in Rust (RR): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/ratio.rs#L383
    Decided in Rust (FI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L301
    Decided in Rust (VI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L565
    Decided in Rust (RI): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L776
    Decided in Rust (FT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L496
    Decided in Rust (VT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L722
    Decided in Rust (RT): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/time_based.rs#L919
    Decided in Rust (DeltaP): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/delta_p.rs#L248
    Decided in Rust (LimitedHold): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interval.rs#L913
    Decided in Rust (Timeout): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/timeout.rs#L184
    Decided in Rust (ResponseCost): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/response_cost.rs#L247
    Decided in Rust (DRO): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/differential.rs#L188
    Decided in Rust (DRL): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/differential.rs#L326
    Decided in Rust (DRH): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/differential.rs#L469
    Decided in Rust (Percentile): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/percentile.rs#L166
    Decided in Rust (Lag): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/lag.rs#L105
    Decided in Rust (Concurrent): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/concurrent.rs#L874
    Decided in Rust (Alternative): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/alternative.rs#L115
    Decided in Rust (Conjunctive): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/conjunctive.rs#L120
    Decided in Rust (Multiple): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1186
    Decided in Rust (Mixed): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1186
    Decided in Rust (Chained): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1481
    Decided in Rust (Tandem): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/sequence.rs#L1481
    Decided in Rust (Interpolate): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interpolate.rs#L213
    Decided in Rust (Overlay): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/overlay.rs#L62
    Decided in Rust (SecondOrder): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/second_order.rs#L90
    Decided in Rust (ProgressiveRatio): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/progressive.rs#L286
    Decided in Rust (InterlockingSchedule): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/interlocking.rs#L120
    Decided in Rust (AdjustingSchedule): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/adjusting.rs#L217
    Decided in Rust (Sidman): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/aversive.rs#L133
    Decided in Rust (DiscriminatedAvoidance): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/aversive.rs#L276
    Decided in Rust (Escape): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/aversive.rs#L441
    Decided in Rust (MatchingToSample): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/trial_based.rs#L1004
    Decided in Rust (GoNoGo): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/trial_based.rs#L1504
    Decided in Rust (ProbabilisticReversal): https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/schedules/reversal.rs#L456
    """

def expand_respondent(
    spec: dict[str, Any] | str, options: dict[str, Any] | str | None = None
) -> list[dict[str, Any]]:
    """Expand a Tier A respondent expression into its list of trials.

    ``spec`` is a node of a contingency-dsl program and ``options`` has the
    values left to the program (``trials``, ``seed``, ``labels``), each as a
    dict or JSON text. A trial has the keys ``stage``, ``cs``, ``us``,
    ``context``, ``order``, ``time`` and ``iti_s``.

    Raises :class:`UnresolvedError` when a value is given in neither, and
    ``ValueError`` when ``spec`` is not a Tier A node.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L929
    """

class UnresolvedError(ValueError):
    """Neither the expression nor the options give a value that is needed.

    Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/python.rs#L908
    """

    missing: str
    """The name of the value."""

SPEC_TYPES: tuple[str, ...]
"""The types :func:`from_spec` takes.

Rust source: https://github.com/OperantKit/contingency-rs/blob/b3abc65f9e7c9e463ac36c0dd28f86824ae9db43/src/spec.rs#L101
"""
