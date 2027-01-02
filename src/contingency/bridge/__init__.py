"""Bridge from contingency-dsl AST nodes to runtime :class:`Schedule` objects.

The DSL ``contingency-dsl`` defines a declarative language for
reinforcement contingencies. Its Python reference parser
(``contingency-dsl-py``) produces an immutable AST. This module
translates that AST into executable schedules from
:mod:`contingency.schedules`.

Translation table
-----------------

Atomic schedules — ``(Distribution, Domain)`` selects the class:

========  =========  ===============================================
Dist      Domain     Runtime class (with value handling)
========  =========  ===============================================
FIXED     RATIO      ``FR(int(value))``
FIXED     INTERVAL   ``FI(value * time_unit_factor)``
FIXED     TIME       ``FT(value * time_unit_factor)``
VARIABLE  RATIO      ``VR(value)``
VARIABLE  INTERVAL   ``VI(value * time_unit_factor)``
VARIABLE  TIME       ``VT(value * time_unit_factor)``
RANDOM    RATIO      ``RR(1.0 / value)``  *(mean-value to probability)*
RANDOM    INTERVAL   ``RI(value * time_unit_factor)``
RANDOM    TIME       ``RT(value * time_unit_factor)``
========  =========  ===============================================

Time units resolve via ``time_unit_factor``:

* ``None`` -> ``1.0`` (pass through; caller provides the base)
* ``"s"``  -> ``1.0``
* ``"ms"`` -> ``0.001``
* ``"min"`` -> ``60.0``
* any other string -> :class:`ScheduleConfigError`

The kwarg ``time_unit_seconds`` multiplies the final seconds value —
it is a remap knob for callers whose runtime clock is not in seconds.

Specials:
  * ``EXT`` -> :class:`EXT`
  * ``CRF`` -> ``FR(1)``

Compound (by ``Combinator``):
  * ``CONC`` -> :class:`Concurrent` with numeric keys ``c0``, ``c1``,
    ...; optional ``cod`` and ``frco`` extracted from ``params``.
  * ``ALT`` -> :class:`Alternative`; >2 components are nested left-
    associative: ``Alt(Alt(a, b), c)``.
  * ``CONJ`` -> :class:`Conjunctive`; >2 components are nested left-
    associative like :class:`Alternative`.
  * ``MULT`` -> :class:`Multiple` with default stimuli ``s0, s1, ...``.
  * ``MIX`` -> :class:`Mixed` (no stimuli; integer ``current_component``
    reported in ``Outcome.meta``).
  * ``CHAIN`` -> :class:`Chained` with default stimuli ``s0, s1, ...``.
  * ``TAND`` -> :class:`Tandem`.
  * Remaining combinators (``OVERLAY``, ``INTERPOLATE``, ``INTERP``)
    raise :class:`ScheduleConfigError`.

Modifier:
  * ``DRL`` -> ``DRL(value * time_unit_factor)``.
  * ``DRH`` -> ``DRH(2, value * time_unit_factor)``. The DSL carries a
    single time value for DRH (an IRT threshold, e.g. ``DRH2s``).
    Because the runtime :class:`DRH` is the more general "N responses
    per window" variant, we supply ``response_count=2`` to match the
    IRT-threshold intent: at least two responses within the window
    (equivalent to the last inter-response time being ``<= window``).
  * ``DRO`` -> ``DRO(value * time_unit_factor, "resetting")``.
  * ``PR`` — step function chosen by ``pr_step``:

    - ``"linear"`` / ``"hodos"``: :func:`arithmetic`.
    - ``"geometric"`` / ``"exponential"``: :func:`geometric`.
    - Missing ``pr_start`` defaults to ``1``; missing ``pr_increment``
      defaults to ``1``; missing ``pr_ratio`` defaults to ``2.0``.
  * ``Repeat`` -> :class:`Chained` over ``int(value)`` copies of
    ``from_dsl(inner)``. (The DSL analyzer expands ``Repeat`` into
    ``Tand``; this bridge only sees ``Repeat`` on the pre-expansion
    path, but still handles it for robustness. If the caller passes
    an analyzed program the ``Tand`` path is taken instead.)
  * ``Pctl(IRT, ...)`` -> :class:`Percentile`; any other target ->
    :class:`ScheduleConfigError` (response events carry only a time and
    an operandum, so there is nothing else to rank).

``LimitedHold`` -> :class:`LimitedHold` wrapping ``from_dsl(inner)``.
A postfix ``LH`` on ``MTS`` / ``GoNoGo`` is read as the keyword
``LH=``: ``MTS(...) LH10s`` is ``MTS(..., LH=10s)``.

``TimeoutWrapped`` -> :class:`Timeout` wrapping ``from_dsl(inner)`` with
``duration`` scaled to runtime seconds via the DSL's ``duration_unit``
and the caller's ``time_unit_seconds``; ``reset_on_response`` is
forwarded unchanged.

``ResponseCostWrapped`` -> :class:`ResponseCost` wrapping
``from_dsl(inner)`` with ``amount`` and ``unit`` forwarded from the
DSL's ``ResponseCost`` parameters.

``AversiveSchedule`` nodes (``kind`` in ``{"Sidman", "DiscrimAv",
"Escape"}``) translate to :class:`Sidman`, :class:`DiscriminatedAvoidance`,
and :class:`Escape` runtime schedules. DSL parameter names (``SSI``,
``RSI``, ``CSUSInterval``, ``ITI``, ``SafeDuration``, ``MaxShock``) are
mapped to runtime constructor kwargs inside :func:`_from_aversive`.

``IdentifierRef`` and the trial-based wrapper raise
:class:`ScheduleConfigError` — they are not yet implemented.

``Program`` nodes translate via ``program.schedule``. Three
annotations affect the runtime schedule: ``@algorithm``, ``@components``
and ``@reinforcer``. ``@algorithm(name, n=N, seed=S)`` applies to the program
(program-level) or to the schedule it is attached to (schedule-level), and
an inner annotation overrides only the fields it sets. ``seed`` seeds every stochastic schedule in
scope (VI / VR / VT, RI / RR / RT, MTS, GoNoGo), assigning ``S``,
``S + 1``, ... in construction order, which is left to right except
that a trial-based schedule takes its seed after its nested
consequence schedules. A single ``VI30s`` thus matches
``VI(30.0, seed=S)``, and compound components draw distinct sequences.
``n`` sets ``n_intervals`` of VI / VR / VT. These are generated only by
Fleshler-Hoffman: ``@algorithm("arithmetic")`` is valid DSL but has no
runtime generator, so it raises :class:`ScheduleConfigError` on a VI / VR
/ VT instead of silently falling back. Malformed values and more than one
``@algorithm`` on the same program or schedule also raise. An inner
``seed`` starts a fresh sequence and is not checked against the outer
one, so an explicit inner seed can repeat a seed the outer sequence also
hands out. Without the annotation seeds stay ``None``.

``@components`` says how ``Mult`` / ``Mix`` presents its components:
``duration`` becomes ``component_duration`` of :class:`Multiple` /
:class:`Mixed`, and ``order`` (``"fixed"`` or ``"random"``),
``max_in_a_row``, ``per_session``, ``at_end`` and ``unobtained`` go to the
parameters of the same names. ``BO`` becomes ``blackout``. The annotation
applies to the ``Mult`` or ``Mix`` it is written on, or to the only one
inside what it is written on. A random order takes its seed after the
components have taken theirs. ``per_session`` needs the ``Mult`` or ``Mix``
to be the whole schedule, and ``at_end="finish"`` raises
:class:`ScheduleConfigError` with a ``@reinforcer(duration=)`` that does
not stop the clock.

``@reinforcer(duration=, clock_resume=)`` says when the clock runs again
after a reinforcer (:mod:`contingency.bridge.reinforcer_time`).
``"post_consumption"`` leaves the duration of the reinforcer out:
``reinforcer_duration`` of ``FI``, ``VI``, ``FT``, ``VT`` and ``RT``, or of
the outermost ``Mult`` / ``Mix``, which stops its whole components.
``"availability"`` times each interval from the end of the preceding one:
``timing="by_the_clock"``. ``"delivery"`` is what the schedules do without a
setting. The nearest ``@reinforcer`` decides. A schedule with a clock that
has no such setting (``RI``, ``DRO``, ``DRL``, a timeout, ...) outside a
``Mult`` or ``Mix`` raises :class:`SpecUnrepresentableError`, as do parts of
one compound, other than ``Conc``, whose reinforcers differ.

Other annotations and param declarations are ignored.

:func:`to_spec` (in :mod:`contingency.bridge.spec`) translates the same
AST to a JSON schedule spec instead, so that
``build_schedule_from_spec(to_spec(ast))`` behaves like ``from_dsl(ast)``.

References
----------
Catania, A. C. (1963). Concurrent performances: Reinforcement
interaction and response independence. *Journal of the Experimental
Analysis of Behavior*, 6(2), 253-263.
https://doi.org/10.1901/jeab.1963.6-253

Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts.

Fleshler, M., & Hoffman, H. S. (1962). A progression for generating
variable-interval schedules. *Journal of the Experimental Analysis of
Behavior*, 5(4), 529-530. https://doi.org/10.1901/jeab.1962.5-529
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from contingency.bridge.components import (
    Presentation,
    annotate,
    components_of,
    in_program,
    take,
)
from contingency.bridge.reinforcer_time import Time, check, clock_of, stopped_by, under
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
    ProgressiveRatio,
    ResponseCost,
    SecondOrder,
    Sidman,
    Tandem,
    Timeout,
    arithmetic,
    geometric,
)
from contingency.schedules._rust import component_specs
from contingency.schedules.trial_based import _check_correction

__all__ = ["draws_without_seed", "from_dsl", "to_spec"]


# --- Time unit resolution --------------------------------------------------


_TIME_UNIT_TABLE: dict[str, float] = {
    "s": 1.0,
    "ms": 0.001,
    "min": 60.0,
}


def _time_unit_factor(time_unit: str | None) -> float:
    """Return the seconds-multiplier for ``time_unit`` or raise."""
    if time_unit is None:
        return 1.0
    if time_unit in _TIME_UNIT_TABLE:
        return _TIME_UNIT_TABLE[time_unit]
    raise ScheduleConfigError(
        f"unsupported time_unit {time_unit!r}; expected one of "
        f"{sorted(_TIME_UNIT_TABLE) + ['None']}"
    )


def _scaled_time(value: float, time_unit: str | None, time_unit_seconds: float) -> float:
    """Translate a DSL time value to runtime seconds.

    ``value`` is the AST's numeric value (e.g. ``30`` from ``FI30s``).
    ``time_unit`` is the AST's unit string.
    ``time_unit_seconds`` is the caller's remap factor: a caller whose
    runtime clock is already in ms can pass ``time_unit_seconds=1000``.
    """
    return value * _time_unit_factor(time_unit) * time_unit_seconds


# --- Schedule-value generation (@algorithm) -------------------------------


_KNOWN_ALGORITHMS = frozenset({"fleshler-hoffman", "arithmetic"})


class _SeedSequence:
    """Hands out ``base``, ``base + 1``, ... to successive schedules."""

    def __init__(self, base: int) -> None:
        self._next = base
        self.taken = False

    def take(self) -> int:
        self.taken = True
        seed = self._next
        self._next += 1
        return seed


@dataclass(frozen=True)
class _AlgorithmScope:
    """The ``@algorithm`` settings in force for a subtree."""

    name: str
    n: int | None
    seeds: _SeedSequence | None


_ALGORITHM: ContextVar[_AlgorithmScope | None] = ContextVar("_ALGORITHM", default=None)


def _whole_number(value: Any, field: str, *, minimum: int | None = None) -> int:
    """Validate an ``@algorithm`` numeric parameter as a whole number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != int(value):
        raise ScheduleConfigError(
            f"@algorithm {field!r} must be a whole number, got {value!r}"
        )
    number = int(value)
    if minimum is not None and number < minimum:
        raise ScheduleConfigError(
            f"@algorithm {field!r} must be >= {minimum}, got {value!r}"
        )
    return number


def _alternation_kwargs(
    presentation: Presentation | None, time_unit_seconds: float
) -> dict[str, Any]:
    """The settings of ``Multiple`` / ``Mixed`` from ``@components``, as the
    constructors and the spec name them. Call it after the components are
    built: a random order takes its seed after theirs."""
    if presentation is None:
        return {}
    kwargs: dict[str, Any] = {}
    if presentation.duration is not None:
        kwargs["component_duration"] = _scaled_time(*presentation.duration, time_unit_seconds)
    if presentation.random:
        kwargs["order"] = "random"
        seed = _next_seed()
        if seed is not None:
            kwargs["seed"] = seed
    if presentation.max_in_a_row is not None:
        kwargs["max_in_a_row"] = presentation.max_in_a_row
    if presentation.per_session is not None:
        kwargs["per_session"] = presentation.per_session
    if presentation.finish:
        kwargs["at_end"] = "finish"
    if presentation.cancel:
        kwargs["unobtained"] = "cancel"
    return kwargs


def _stop_kwargs(reinforcers: tuple[Time, ...] | None, time_unit_seconds: float) -> dict[str, Any]:
    """The ``reinforcer_duration`` of ``Multiple`` / ``Mixed``: one number, or
    one per component when they differ."""
    if reinforcers is None:
        return {}
    times = [_scaled_time(*time, time_unit_seconds) for time in reinforcers]
    return {"reinforcer_duration": times[0] if len(set(times)) == 1 else times}


def _clock_kwargs(time_unit_seconds: float) -> dict[str, Any]:
    """``timing`` and ``reinforcer_duration`` of the interval or time schedule
    being translated, from its ``@reinforcer``; a default is left out."""
    timing, duration = clock_of()
    kwargs: dict[str, Any] = {}
    if timing is not None:
        kwargs["timing"] = timing
    if duration is not None:
        kwargs["reinforcer_duration"] = _scaled_time(*duration, time_unit_seconds)
    return kwargs


def _algorithm_scope(annotations: Any) -> _AlgorithmScope | None:
    """Merge an ``@algorithm`` annotation onto the enclosing scope.

    Fields the annotation omits (``n``, ``seed``) are inherited from the
    enclosing scope, so an inner annotation that only sets ``n`` keeps
    drawing seeds from the outer sequence.
    """
    found = [a for a in annotations if a.keyword == "algorithm"]
    outer = _ALGORITHM.get()
    if not found:
        return outer
    if len(found) > 1:
        raise ScheduleConfigError(
            "@algorithm may appear at most once per program or schedule"
        )
    annotation = found[0]
    name = annotation.positional
    if name not in _KNOWN_ALGORITHMS:
        raise ScheduleConfigError(
            f"@algorithm name must be one of {sorted(_KNOWN_ALGORITHMS)}, got {name!r}"
        )
    params = annotation.params or {}
    n = params.get("n")
    seed = params.get("seed")
    return _AlgorithmScope(
        name=name,
        n=_whole_number(n, "n", minimum=1) if n is not None else (outer.n if outer else None),
        seeds=(
            _SeedSequence(_whole_number(seed, "seed"))
            if seed is not None
            else (outer.seeds if outer else None)
        ),
    )


@contextmanager
def _algorithm(scope: _AlgorithmScope | None) -> Iterator[None]:
    """Make ``scope`` current while translating one subtree."""
    token = _ALGORITHM.set(scope)
    try:
        yield
    finally:
        _ALGORITHM.reset(token)


def _next_seed() -> int | None:
    scope = _ALGORITHM.get()
    if scope is None or scope.seeds is None:
        return None
    return scope.seeds.take()


def _seeds_around(seed: int) -> _AlgorithmScope:
    """The scope of an ``@algorithm(seed=seed)`` around a whole schedule."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ScheduleConfigError(
            f"default_seed must be an int in [0, 2**63), got {seed!r}"
        )
    return _AlgorithmScope(name="fleshler-hoffman", n=None, seeds=_SeedSequence(seed))


def _fleshler_hoffman_kwargs(kind: str) -> dict[str, Any]:
    """``n_intervals`` / ``seed`` for a VI, VR or VT from ``@algorithm``."""
    scope = _ALGORITHM.get()
    if scope is None:
        return {}
    if scope.name != "fleshler-hoffman":
        raise ScheduleConfigError(
            f"{kind} values are generated only by fleshler-hoffman; "
            f"@algorithm({scope.name!r}) is not supported"
        )
    kwargs: dict[str, Any] = {"seed": _next_seed()}
    if scope.n is not None:
        kwargs["n_intervals"] = scope.n
    return kwargs


# --- Dispatch --------------------------------------------------------------


#: Engines :func:`from_dsl` can build for.
Engine = Literal["python", "rust"]
_ENGINES = ("python", "rust")


def draws_without_seed(ast_node: Any) -> bool:
    """Tell whether ``ast_node`` makes a draw that it gives no seed for.

    With ``True``, two sessions of :func:`from_dsl` without
    ``default_seed`` differ in the values of the schedule.
    """
    around = _seeds_around(0)
    with _algorithm(around):
        from_dsl(ast_node)
    return around.seeds is not None and around.seeds.taken


def from_dsl(
    ast_node: Any,
    *,
    time_unit_seconds: float = 1.0,
    engine: Engine = "python",
    default_seed: int | None = None,
) -> Schedule:
    """Translate a contingency-dsl AST node to a :class:`Schedule`.

    Parameters
    ----------
    ast_node:
        A ``contingency_dsl`` AST node: ``Atomic``, ``Special``,
        ``Compound``, ``Modifier``, ``LimitedHold``, or ``Program``.
        When passed a ``Program``, translates ``Program.schedule``.
    time_unit_seconds:
        Conversion factor from DSL seconds to the caller's runtime
        clock unit. Defaults to ``1.0``, i.e. the DSL's seconds pass
        through directly.
    engine:
        ``"python"`` (default) builds the schedule classes of
        :mod:`contingency.schedules`, which need ``contingency_core``
        and run their ``step`` / ``reset`` on contingency-rs, except a
        ``Pctl`` the Rust engine cannot take, which runs on its Python
        implementation (the ``engine`` attribute tells which). The
        return type does not depend on the environment.
        ``"rust"`` writes the AST as a spec with :func:`to_spec` and
        builds it on contingency-rs via
        :func:`contingency.engine.from_spec`; programs without a spec
        form raise :class:`~contingency.errors.SpecUnrepresentableError`.
    default_seed:
        Seed for the draws the schedule gives no seed for. It works as
        ``@algorithm(seed=default_seed)`` around the whole schedule: the
        schedules take ``default_seed``, ``default_seed + 1``, ... in
        turn, and a seed in the schedule goes before it. ``None``
        (default) leaves those draws to chance. Keep it with the record
        of a session to draw the same values again;
        :func:`draws_without_seed` tells whether it has an effect.

    Returns
    -------
    Schedule
        An executable reinforcement schedule.

    Raises
    ------
    ScheduleConfigError
        When the AST contains constructs not yet supported (see
        module docstring for the supported subset).
    """
    if engine not in _ENGINES:
        raise ScheduleConfigError(
            f"unknown engine {engine!r}; expected one of {list(_ENGINES)}"
        )
    if default_seed is not None:
        with _algorithm(_seeds_around(default_seed)):
            return from_dsl(ast_node, time_unit_seconds=time_unit_seconds, engine=engine)
    if engine == "rust":
        from contingency.engine import from_spec
        from contingency.schedules.concurrent import _rust_has_changeover_punish

        spec = to_spec(ast_node, time_unit_seconds=time_unit_seconds)
        if _has_changeover_punish(spec) and not _rust_has_changeover_punish():
            raise ScheduleConfigError(
                "the installed contingency_core does not run changeover "
                "punishment (PUNISH(changeover), PUNISH(a->b), "
                "Overlay(..., target=changeover)) and would run the schedule "
                "without it; use engine='python' or a newer contingency_core"
            )
        return from_spec(spec)

    # Imported lazily so that ``contingency`` remains importable even
    # when ``contingency_dsl`` is not installed; the ImportError is
    # surfaced only at bridge time. Rename DSL node classes that
    # collide with runtime schedule classes of the same name.
    from contingency_dsl.ast import (
        AdjustingSchedule as DSLAdjusting,
    )
    from contingency_dsl.ast import (
        AnnotatedSchedule,
        Atomic,
        AversiveSchedule,
        Compound,
        IdentifierRef,
        Modifier,
        Program,
        ResponseCostWrapped,
        Special,
        TimeoutWrapped,
        TrialBased,
    )
    from contingency_dsl.ast import InterlockingSchedule as DSLInterlocking
    from contingency_dsl.ast import LimitedHold as DSLLimitedHold
    from contingency_dsl.ast import SecondOrder as DSLSecondOrder

    if isinstance(ast_node, Program):
        schedule = apply_program_decls(ast_node)
        with (
            components_of(ast_node.program_annotations, schedule),
            check(ast_node.program_annotations, schedule),
            _algorithm(_algorithm_scope(ast_node.program_annotations)),
        ):
            annotate(ast_node.program_annotations, schedule)
            return from_dsl(schedule, time_unit_seconds=time_unit_seconds)

    if not in_program():
        # An expression on its own is a whole schedule.
        with components_of((), ast_node), check((), ast_node):
            return from_dsl(ast_node, time_unit_seconds=time_unit_seconds)

    if isinstance(ast_node, AnnotatedSchedule):
        # @algorithm, @components and @reinforcer affect the runtime
        # schedule; other annotations are metadata.
        annotate(ast_node.annotations, ast_node.expr)
        with _algorithm(_algorithm_scope(ast_node.annotations)), under(ast_node.annotations):
            return from_dsl(ast_node.expr, time_unit_seconds=time_unit_seconds)

    if isinstance(ast_node, Atomic):
        return _from_atomic(ast_node, time_unit_seconds)

    if isinstance(ast_node, Special):
        return _from_special(ast_node)

    if isinstance(ast_node, Compound):
        return _from_compound(ast_node, time_unit_seconds)

    if isinstance(ast_node, Modifier):
        return _from_modifier(ast_node, time_unit_seconds)

    if isinstance(ast_node, DSLLimitedHold):
        folded = _fold_trial_based_lh(ast_node)
        if folded is not None:
            return from_dsl(folded, time_unit_seconds=time_unit_seconds)
        inner = from_dsl(ast_node.inner, time_unit_seconds=time_unit_seconds)
        hold = _scaled_time(
            ast_node.hold_duration, ast_node.time_unit, time_unit_seconds
        )
        return LimitedHold(inner, hold)  # type: ignore[arg-type]

    if isinstance(ast_node, DSLSecondOrder):
        overall_rt = from_dsl(
            ast_node.overall, time_unit_seconds=time_unit_seconds
        )
        unit_rt = from_dsl(
            ast_node.unit, time_unit_seconds=time_unit_seconds
        )
        return SecondOrder(overall_rt, unit_rt)

    if isinstance(ast_node, DSLAdjusting):
        return _from_adjusting(ast_node, time_unit_seconds)

    if isinstance(ast_node, DSLInterlocking):
        return _from_interlocking(ast_node, time_unit_seconds)

    if isinstance(ast_node, IdentifierRef):
        raise ScheduleConfigError(
            f"unresolved IdentifierRef({ast_node.name!r}); "
            "call contingency_dsl.analyze() on the Program first to "
            "substitute let-bindings before bridging"
        )

    if isinstance(ast_node, TimeoutWrapped):
        inner = from_dsl(ast_node.inner, time_unit_seconds=time_unit_seconds)
        duration = _scaled_time(
            ast_node.timeout.duration,
            ast_node.timeout.duration_unit,
            time_unit_seconds,
        )
        return Timeout(
            inner,
            duration,
            reset_on_response=ast_node.timeout.reset_on_response,
        )

    if isinstance(ast_node, ResponseCostWrapped):
        inner = from_dsl(ast_node.inner, time_unit_seconds=time_unit_seconds)
        return ResponseCost(
            inner,
            ast_node.response_cost.amount,
            unit=ast_node.response_cost.unit,
        )

    if isinstance(ast_node, AversiveSchedule):
        return _from_aversive(ast_node, time_unit_seconds)

    if isinstance(ast_node, TrialBased):
        return _from_trial_based(ast_node, time_unit_seconds)

    raise ScheduleConfigError(
        f"unrecognised AST node: {type(ast_node).__name__}"
    )


# --- Per-node translators --------------------------------------------------


def _from_atomic(node: Any, time_unit_seconds: float) -> Schedule:
    from contingency_dsl.enums import Distribution, Domain

    dist = node.dist
    domain = node.domain
    value = node.value

    if dist is Distribution.FIXED and domain is Domain.RATIO:
        if value != int(value) or value < 1:
            raise ScheduleConfigError(
                f"FR requires a positive integer ratio, got {value!r}"
            )
        return FR(int(value))
    if dist is Distribution.FIXED and domain is Domain.INTERVAL:
        return FI(
            _scaled_time(value, node.time_unit, time_unit_seconds),
            **_clock_kwargs(time_unit_seconds),
        )
    if dist is Distribution.FIXED and domain is Domain.TIME:
        return FT(
            _scaled_time(value, node.time_unit, time_unit_seconds),
            **_clock_kwargs(time_unit_seconds),
        )
    if dist is Distribution.VARIABLE and domain is Domain.RATIO:
        return VR(float(value), **_fleshler_hoffman_kwargs("VR"))
    if dist is Distribution.VARIABLE and domain is Domain.INTERVAL:
        return VI(
            _scaled_time(value, node.time_unit, time_unit_seconds),
            **_fleshler_hoffman_kwargs("VI"),
            **_clock_kwargs(time_unit_seconds),
        )
    if dist is Distribution.VARIABLE and domain is Domain.TIME:
        return VT(
            _scaled_time(value, node.time_unit, time_unit_seconds),
            **_fleshler_hoffman_kwargs("VT"),
            **_clock_kwargs(time_unit_seconds),
        )
    if dist is Distribution.RANDOM and domain is Domain.RATIO:
        if not (value > 0):
            raise ScheduleConfigError(
                f"RR requires a positive mean-value to convert to "
                f"probability, got {value!r}"
            )
        return RR(1.0 / float(value), seed=_next_seed())
    if dist is Distribution.RANDOM and domain is Domain.INTERVAL:
        return RI(
            _scaled_time(value, node.time_unit, time_unit_seconds), seed=_next_seed()
        )
    if dist is Distribution.RANDOM and domain is Domain.TIME:
        return RT(
            _scaled_time(value, node.time_unit, time_unit_seconds),
            seed=_next_seed(),
            **_clock_kwargs(time_unit_seconds),
        )

    raise ScheduleConfigError(
        f"unhandled atomic combination: dist={dist!r} domain={domain!r}"
    )


def _from_special(node: Any) -> Schedule:
    if node.kind == "EXT":
        return EXT()
    if node.kind == "CRF":
        return FR(1)
    raise ScheduleConfigError(f"unknown Special kind: {node.kind!r}")


#: Combinator parameters the runtime reads. Any other parameter is
#: rejected instead of being dropped, so that the schedule that runs is
#: the one that was written.
_READ_COMPOUND_PARAMS: dict[str, frozenset[str]] = {
    "Conc": frozenset({"COD", "FRCO", "PUNISH"}),
    "Overlay": frozenset({"target"}),
    "Interpolate": frozenset({"count", "onset"}),
    "Interp": frozenset({"count", "onset"}),
    "Mult": frozenset({"BO"}),
    "Mix": frozenset({"BO"}),
}


def _compound_params(node: Any) -> dict[str, Any]:
    """Return the combinator parameters of ``node`` that the runtime reads.

    Any parameter the runtime does not read for that combinator raises
    :class:`ScheduleConfigError`.
    """
    name = node.combinator.value
    params = dict(node.params or {})
    unused = sorted(set(params) - _READ_COMPOUND_PARAMS.get(name, frozenset()))
    if unused:
        raise ScheduleConfigError(
            f"{name} parameter(s) {unused!r} are not used by the runtime; "
            "refusing to drop them silently"
        )
    return params


def _blackout_kwargs(name: str, params: dict[str, Any], time_unit_seconds: float) -> dict[str, Any]:
    """The ``blackout`` of ``Multiple`` / ``Mixed`` from ``BO``. ``BO=0`` is
    the same as none."""
    if "BO" not in params:
        return {}
    value = getattr(params["BO"], "value", None)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        raise ScheduleConfigError(f"{name} BO must be a time >= 0, got {params['BO']!r}")
    if value == 0:
        return {}
    return {"blackout": _scaled_time(float(value), params["BO"].time_unit, time_unit_seconds)}


def _from_compound(node: Any, time_unit_seconds: float) -> Schedule:
    from contingency_dsl.enums import Combinator

    combinator = node.combinator
    params = _compound_params(node)
    # Before the components, which may hold a Mult or Mix too.
    presentation = take() if combinator in (Combinator.MULT, Combinator.MIX) else None
    alternates = combinator in (Combinator.MULT, Combinator.MIX)
    with stopped_by(node) if alternates else nullcontext() as reinforcers:
        components = [
            from_dsl(c, time_unit_seconds=time_unit_seconds)
            for c in node.components
        ]

    if combinator is Combinator.CONC:
        return _build_concurrent(components, params, time_unit_seconds)

    if combinator is Combinator.ALT:
        if len(components) < 2:
            raise ScheduleConfigError(
                f"Alt requires >= 2 components, got {len(components)}"
            )
        # Left-associative nesting for >2 components.
        acc = Alternative(components[0], components[1])
        for extra in components[2:]:
            acc = Alternative(acc, extra)
        return acc

    if combinator is Combinator.MULT:
        stimuli = [f"s{i}" for i in range(len(components))]
        return Multiple(
            components,
            stimuli=stimuli,
            **_alternation_kwargs(presentation, time_unit_seconds),
            **_stop_kwargs(reinforcers, time_unit_seconds),
            **_blackout_kwargs("Mult", params, time_unit_seconds),
        )

    if combinator is Combinator.CHAIN:
        stimuli = [f"s{i}" for i in range(len(components))]
        return Chained(components, stimuli=stimuli)

    if combinator is Combinator.TAND:
        return Tandem(components)

    if combinator is Combinator.CONJ:
        if len(components) < 2:
            raise ScheduleConfigError(
                f"Conj requires >= 2 components, got {len(components)}"
            )
        # Left-associative nesting for >2 components, mirroring Alt.
        conj_acc = Conjunctive(components[0], components[1])
        for extra in components[2:]:
            conj_acc = Conjunctive(conj_acc, extra)
        return conj_acc

    if combinator is Combinator.MIX:
        return Mixed(
            components,
            **_alternation_kwargs(presentation, time_unit_seconds),
            **_stop_kwargs(reinforcers, time_unit_seconds),
            **_blackout_kwargs("Mix", params, time_unit_seconds),
        )

    if combinator is Combinator.OVERLAY:
        if len(components) != 2:
            raise ScheduleConfigError(
                f"Overlay requires exactly 2 components (base, punisher), "
                f"got {len(components)}"
            )
        target = _overlay_target(node, params)
        if target == "changeover":
            return _changeover_overlay(components[0], components[1])
        return Overlay(components[0], components[1])

    if combinator in (Combinator.INTERPOLATE, Combinator.INTERP):
        return _build_interpolate(components, params, time_unit_seconds)

    raise ScheduleConfigError(
        f"combinator {combinator.value!r} is not yet supported by the "
        "bridge"
    )


def _has_changeover_punish(spec: Any) -> bool:
    """Whether a spec anywhere sets ``punish_changeover`` / ``punish_directional``."""
    if isinstance(spec, dict):
        if spec.get("type") == "Concurrent" and (
            "punish_changeover" in spec.get("params", {})
            or "punish_directional" in spec.get("params", {})
        ):
            return True
        return any(_has_changeover_punish(v) for v in spec.values())
    if isinstance(spec, list):
        return any(_has_changeover_punish(v) for v in spec)
    return False


def _overlay_target(node: Any, params: dict[str, Any]) -> str:
    """The ``target`` of an Overlay: ``"all"`` (also when omitted) or
    ``"changeover"``. ``target=changeover`` requires a ``Conc`` baseline."""
    from contingency_dsl.ast import Compound
    from contingency_dsl.enums import Combinator

    target = str(params.get("target", "all"))
    if target not in ("all", "changeover"):
        raise ScheduleConfigError(f"Overlay target {target!r} is not 'all' or 'changeover'")
    if target == "changeover":
        base = node.components[0]
        if not (isinstance(base, Compound) and base.combinator is Combinator.CONC):
            raise ScheduleConfigError(
                "Overlay target=changeover requires a Conc baseline"
            )
    return target


def _changeover_overlay(base: Schedule, punisher: Schedule) -> Concurrent:
    """``Overlay(Conc(...), P, target=changeover)``: the same runtime as
    ``Conc(..., PUNISH(changeover)=P)``."""
    if not isinstance(base, Concurrent):
        raise ScheduleConfigError("Overlay target=changeover requires a Conc baseline")
    if base.punish_changeover is not None or base.punish_directional is not None:
        raise ScheduleConfigError(
            "Overlay target=changeover over a Conc that already punishes "
            "changeovers (PUNISH(changeover) or PUNISH(x->y)) is ambiguous"
        )
    return Concurrent(
        base.components,
        cod=base.cod,
        frco=base.frco,
        cod_directional=base.cod_directional,
        punish=base.punish,
        punish_changeover=punisher,
    )


def _build_interpolate(
    components: list[Schedule],
    params: dict[str, Any],
    time_unit_seconds: float,
) -> Interpolate:
    """Construct :class:`Interpolate` from DSL params.

    The DSL exposes two keyword parameters relevant to Interpolate:

    * ``count`` — the number of probe windows planned for the session;
    * ``onset`` — the time from session start at which the first probe
      window opens.

    The runtime :class:`Interpolate` requires ``interval`` (period
    between probe starts) and ``probe_duration`` (length of each probe
    window), which are not first-class DSL concepts. When the DSL does
    not provide them, we fall back on reasonable defaults:

    * ``first_probe_at`` defaults to ``onset`` when present and
      ``interval`` otherwise;
    * ``interval`` defaults to ``onset`` when ``onset`` is provided,
      else the unit second;
    * ``probe_duration`` defaults to ``interval / 2``.

    These defaults let the bridge translate canonical DSL Interpolate
    forms to an executable runtime schedule; applications requiring
    precise window geometry should construct :class:`Interpolate`
    directly.
    """
    from contingency_dsl.ast import CompoundParam

    if len(components) != 2:
        raise ScheduleConfigError(
            f"Interpolate requires exactly 2 components, got "
            f"{len(components)}"
        )
    base, probe = components

    onset_seconds: float | None = None
    if "onset" in params:
        onset_val = params["onset"]
        if not isinstance(onset_val, CompoundParam):
            raise ScheduleConfigError(
                f"unsupported onset parameter value: "
                f"{type(onset_val).__name__}"
            )
        onset_seconds = _scaled_time(
            onset_val.value, onset_val.time_unit, time_unit_seconds
        )

    # "count" is currently informational; the runtime does not cap the
    # number of probe windows per session — it simply repeats at
    # ``interval`` forever.
    interval_seconds = onset_seconds if onset_seconds is not None else 1.0
    if interval_seconds <= 0:
        interval_seconds = 1.0
    probe_duration = interval_seconds / 2.0
    first_probe_at = onset_seconds

    return Interpolate(
        base,
        probe,
        interval=interval_seconds,
        probe_duration=probe_duration,
        first_probe_at=first_probe_at,
    )


def _build_concurrent(
    components: list[Schedule],
    params: dict[str, Any],
    time_unit_seconds: float,
) -> Concurrent:
    # Import lazily to avoid a hard dep at module import time.
    from contingency_dsl.ast import (
        CompoundParam,
        DirectionalCOD,
        DirectionalEntry,
        PunishParam,
    )

    comp_dict: dict[str, Schedule] = {
        f"c{i}": c for i, c in enumerate(components)
    }

    def _resolve_op(ref: int | str) -> str:
        """Resolve a 1-indexed int or identifier to the ``c<k>`` key."""
        if isinstance(ref, int):
            return f"c{ref - 1}"
        return str(ref)

    cod = 0.0
    frco = 0
    cod_directional: dict[tuple[str, str], float] | None = None
    punish: dict[str, Schedule] | None = None
    punish_changeover: Schedule | None = None
    punish_directional: dict[tuple[str, str], Schedule] | None = None

    if "COD" in params:
        cod_value = params["COD"]
        if isinstance(cod_value, DirectionalCOD):
            if cod_value.base is not None:
                cod = _scaled_time(
                    cod_value.base.value,
                    cod_value.base.time_unit,
                    time_unit_seconds,
                )
            cod_directional = {}
            for entry in cod_value.directional:
                assert isinstance(entry, DirectionalEntry)
                from_op = _resolve_op(entry.from_ref)
                to_op = _resolve_op(entry.to_ref)
                cod_directional[(from_op, to_op)] = _scaled_time(
                    entry.value, entry.time_unit, time_unit_seconds
                )
        elif isinstance(cod_value, CompoundParam):
            cod = _scaled_time(
                cod_value.value, cod_value.time_unit, time_unit_seconds
            )
        else:
            raise ScheduleConfigError(
                f"unsupported COD parameter value: {type(cod_value).__name__}"
            )
    if "FRCO" in params:
        frco_value = params["FRCO"]
        if isinstance(frco_value, CompoundParam):
            frco = int(frco_value.value)
        else:
            raise ScheduleConfigError(
                f"unsupported FRCO parameter value: {type(frco_value).__name__}"
            )

    if "PUNISH" in params:
        punish_value = params["PUNISH"]
        # The parser may emit either a PunishParam (with a tuple payload
        # of key-value pairs) or a raw dict. Normalise to a dict.
        if isinstance(punish_value, PunishParam):
            punish_dict = dict(punish_value.payload)
        elif isinstance(punish_value, dict):
            punish_dict = punish_value
        else:
            raise ScheduleConfigError(
                f"unsupported PUNISH parameter value: "
                f"{type(punish_value).__name__}"
            )
        unsupported = [
            k for k in punish_dict if k not in ("component", "changeover", "directional")
        ]
        if unsupported:
            raise ScheduleConfigError(f"unknown PUNISH form(s) {unsupported!r}")
        if "changeover" in punish_dict:
            punish_changeover = from_dsl(
                punish_dict["changeover"], time_unit_seconds=time_unit_seconds
            )
        directional_entries = punish_dict.get("directional", [])
        if directional_entries:
            punish_directional = {}
            for entry in directional_entries:
                pair = (
                    _check_punish_ref(entry["from"], comp_dict, _resolve_op),
                    _check_punish_ref(entry["to"], comp_dict, _resolve_op),
                )
                if pair in punish_directional:
                    raise ScheduleConfigError(f"PUNISH({pair[0]}->{pair[1]}) set more than once")
                punish_directional[pair] = from_dsl(
                    entry["schedule"], time_unit_seconds=time_unit_seconds
                )
        component_entries = punish_dict.get("component", [])
        if component_entries:
            punish = {}
            for entry in component_entries:
                ref = entry["component"]
                op = _resolve_op(ref)
                sched_spec = entry["schedule"]
                punish[op] = from_dsl(
                    sched_spec, time_unit_seconds=time_unit_seconds
                )

    return Concurrent(
        comp_dict,
        cod=cod,
        frco=frco,
        cod_directional=cod_directional,
        punish=punish,
        punish_changeover=punish_changeover,
        punish_directional=punish_directional,
    )


def _check_punish_ref(ref: Any, comp_dict: dict[str, Schedule], resolve: Any) -> str:
    """Resolve a ``PUNISH(x->y)`` reference and check it names a component."""
    op = str(resolve(ref))
    if op not in comp_dict:
        raise ScheduleConfigError(
            f"PUNISH direction references component {ref!r}, which the Conc "
            f"does not have ({len(comp_dict)} components)"
        )
    return op


def _from_modifier(node: Any, time_unit_seconds: float) -> Schedule:
    mod = node.modifier

    if mod == "DRL":
        if node.value is None:
            raise ScheduleConfigError("DRL requires a numeric value")
        return DRL(_scaled_time(node.value, node.time_unit, time_unit_seconds))

    if mod == "DRH":
        if node.value is None:
            raise ScheduleConfigError("DRH requires a numeric value")
        # The DSL's DRH carries a single time value interpreted as an
        # IRT threshold (e.g. "DRH2s" means "at least two responses
        # within 2 seconds"). We materialise it as the runtime's
        # 2-response sliding-window DRH with the DSL value as the
        # window length.
        window = _scaled_time(node.value, node.time_unit, time_unit_seconds)
        return DRH(2, window)

    if mod == "DRO":
        if node.value is None:
            raise ScheduleConfigError("DRO requires a numeric value")
        return DRO(
            _scaled_time(node.value, node.time_unit, time_unit_seconds),
            dro_type="resetting",
        )

    if mod == "PR":
        return _from_pr(node)

    if mod == "Repeat":
        if node.value is None or node.inner is None:
            raise ScheduleConfigError(
                "Repeat requires an integer value and an inner schedule"
            )
        count = int(node.value)
        if count < 2:
            raise ScheduleConfigError(
                f"Repeat requires a count >= 2, got {count}"
            )
        # Each copy is a freshly bridged inner; sharing one instance
        # across links would cause state entanglement.
        components = [
            from_dsl(node.inner, time_unit_seconds=time_unit_seconds)
            for _ in range(count)
        ]
        return Chained(
            components, stimuli=[f"s{i}" for i in range(count)]
        )

    if mod == "Pctl":
        return _from_pctl(node)

    if mod == "Lag":
        n, length = _lag_params(node)
        return Lag(n, length=length)

    raise ScheduleConfigError(f"unknown Modifier kind: {mod!r}")


def _from_pr(node: Any) -> ProgressiveRatio:
    step = node.pr_step
    start = int(node.pr_start) if node.pr_start is not None else 1
    if step in ("linear", "hodos", None):
        # ``hodos`` is a named linear preset; we also accept a bare PR
        # as linear(1, 1) for symmetry.
        increment = (
            int(node.pr_increment) if node.pr_increment is not None else 1
        )
        return ProgressiveRatio(arithmetic(start=start, step=increment))
    if step in ("geometric", "exponential"):
        ratio = (
            float(node.pr_ratio) if node.pr_ratio is not None else 2.0
        )
        return ProgressiveRatio(geometric(start=start, ratio=ratio))
    raise ScheduleConfigError(
        f"unknown PR pr_step: {step!r}"
    )


def _from_pctl(node: Any) -> Percentile:
    """Translate a ``Pctl`` :class:`Modifier` to a :class:`Percentile`.

    The DSL parser enforces rank ∈ ``[0, 100]`` and a closed set of
    target dimensions. The bridge mirrors these checks defensively —
    callers may construct :class:`Modifier` nodes directly, bypassing
    the parser.
    """
    if node.pctl_target is None:
        raise ScheduleConfigError("Pctl requires a target dimension")
    if node.pctl_rank is None:
        raise ScheduleConfigError("Pctl requires a rank")
    if str(node.pctl_target).lower() != "irt":
        # Response events carry only a time and an operandum, so the
        # runtime has nothing but the IRT to rank.
        raise ScheduleConfigError(
            f"Pctl target {node.pctl_target!r} is not runnable; "
            "only IRT is supported"
        )
    # The DSL parser defaults window to 20 and dir to "below" when either
    # is omitted; be tolerant if a hand-built Modifier leaves them as None.
    window = 20 if node.pctl_window is None else int(node.pctl_window)
    direction = "below" if node.pctl_dir is None else str(node.pctl_dir)
    return Percentile(
        target=str(node.pctl_target),
        rank=int(node.pctl_rank),
        window=window,
        direction=direction,
    )


def _lag_params(node: Any) -> tuple[int, int]:
    """Return ``(n, length)`` of a ``Lag`` :class:`Modifier`.

    The parser gives ``n`` as a float with no time unit and ``length``
    as an int defaulting to 1; a hand-built node is checked here.
    """
    from contingency.schedules.lag import LAG_MAX

    value = node.value
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or node.time_unit is not None
        or not float(value).is_integer()
        or not 0 <= value <= LAG_MAX
    ):
        raise ScheduleConfigError(
            f"Lag requires a unitless integer n in [0, {LAG_MAX}], got {value!r}"
        )
    length = getattr(node, "length", None)
    length = 1 if length is None else length
    if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= LAG_MAX:
        raise ScheduleConfigError(
            f"Lag length must be an integer in [1, {LAG_MAX}], got {length!r}"
        )
    return int(value), length


def _adj_numeric(
    payload: dict[str, Any] | None,
    time_unit_seconds: float,
    *,
    temporal: bool,
) -> float | None:
    """Resolve an ``{"value", "time_unit"}`` DSL payload to a runtime scalar.

    ``temporal=True`` applies the time-unit and runtime-clock factors;
    otherwise the raw numeric value is returned verbatim.
    """
    if payload is None:
        return None
    value = payload["value"]
    time_unit = payload.get("time_unit")
    if temporal:
        return _scaled_time(float(value), time_unit, time_unit_seconds)
    # Dimensionless targets ("ratio", "amount") — the AST layer rejects
    # a non-None time_unit, but we assert here for defence in depth.
    if time_unit is not None:
        raise ScheduleConfigError(
            f"AdjustingSchedule dimensionless payload carries time_unit="
            f"{time_unit!r}; expected None"
        )
    return float(value)


def _from_adjusting(node: Any, time_unit_seconds: float) -> AdjustingSchedule:
    target = node.adj_target
    temporal = target in ("interval", "delay")
    start = _adj_numeric(node.adj_start, time_unit_seconds, temporal=temporal)
    step = _adj_numeric(node.adj_step, time_unit_seconds, temporal=temporal)
    minimum = _adj_numeric(node.adj_min, time_unit_seconds, temporal=temporal)
    maximum = _adj_numeric(node.adj_max, time_unit_seconds, temporal=temporal)
    # The DSL grammar enforces start and step; guard defensively against
    # hand-built AST nodes that omit them.
    if start is None:
        raise ScheduleConfigError("AdjustingSchedule requires adj_start")
    if step is None:
        raise ScheduleConfigError("AdjustingSchedule requires adj_step")
    return AdjustingSchedule(
        target=target,
        start=start,
        step=step,
        minimum=minimum,
        maximum=maximum,
    )


def _from_interlocking(
    node: Any, time_unit_seconds: float
) -> InterlockingSchedule:
    t_payload = node.interlock_T
    decay = _scaled_time(
        float(t_payload["value"]),
        t_payload.get("time_unit"),
        time_unit_seconds,
    )
    return InterlockingSchedule(
        initial_ratio=int(node.interlock_R0),
        decay_time=decay,
    )


def _aversive_time_param(
    params: dict[str, Any], key: str, time_unit_seconds: float
) -> float:
    """Extract and scale a ``{"value", "time_unit"}`` aversive param."""
    if key not in params:
        raise ScheduleConfigError(
            f"AversiveSchedule requires parameter {key!r}"
        )
    payload = params[key]
    if not isinstance(payload, dict):
        raise ScheduleConfigError(
            f"AversiveSchedule parameter {key!r} must be a dict, got "
            f"{type(payload).__name__}"
        )
    return _scaled_time(
        float(payload["value"]),
        payload.get("time_unit"),
        time_unit_seconds,
    )


def _aversive_magnitude(params: dict[str, Any]) -> float:
    """Extract ``magnitude`` from aversive params, defaulting to 1.0."""
    payload = params.get("magnitude")
    if payload is None:
        return 1.0
    if isinstance(payload, dict):
        return float(payload["value"])
    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        return float(payload)
    raise ScheduleConfigError(
        f"AversiveSchedule 'magnitude' has unsupported form: "
        f"{type(payload).__name__}"
    )


def _from_aversive(node: Any, time_unit_seconds: float) -> Schedule:
    """Translate an ``AversiveSchedule`` AST node to a runtime schedule.

    Parameter-name mapping from DSL to runtime:

    * Sidman:    ``SSI`` -> ``shock_shock_interval``,
                 ``RSI`` -> ``response_shock_interval``.
    * DiscrimAv: ``CSUSInterval`` -> ``warning_duration``,
                 ``ITI`` -> ``iti``. ``mode`` and ``ShockDuration`` /
                 ``MaxShock`` are accepted but not currently modelled
                 by the runtime (the runtime always terminates the
                 warning on response and delivers a punctate shock on
                 timeout).
    * Escape:    ``SafeDuration`` -> ``iti``. ``MaxShock`` (if given)
                 maps to ``trial_duration``; otherwise defaults to a
                 large value (effectively no ceiling).
    """
    params = node.params or {}
    kind = node.kind

    if kind == "Sidman":
        return Sidman(
            shock_shock_interval=_aversive_time_param(
                params, "SSI", time_unit_seconds
            ),
            response_shock_interval=_aversive_time_param(
                params, "RSI", time_unit_seconds
            ),
            shock_magnitude=_aversive_magnitude(params),
        )

    if kind == "DiscrimAv":
        return DiscriminatedAvoidance(
            warning_duration=_aversive_time_param(
                params, "CSUSInterval", time_unit_seconds
            ),
            iti=_aversive_time_param(params, "ITI", time_unit_seconds),
            shock_magnitude=_aversive_magnitude(params),
        )

    if kind == "Escape":
        iti_seconds = _aversive_time_param(
            params, "SafeDuration", time_unit_seconds
        )
        # ``MaxShock`` optionally bounds the failed-trial duration; if
        # absent, fall back to a very large value (treated as "no
        # ceiling" for practical purposes).
        if "MaxShock" in params:
            trial_duration = _aversive_time_param(
                params, "MaxShock", time_unit_seconds
            )
        else:
            trial_duration = 1e9
        return Escape(
            trial_duration=trial_duration,
            iti=iti_seconds,
            shock_magnitude=_aversive_magnitude(params),
        )

    raise ScheduleConfigError(f"unknown aversive kind: {kind!r}")


# --- Trial-based schedules -------------------------------------------------


def _trial_based_time(
    params: dict[str, Any],
    value_key: str,
    unit_key: str,
    time_unit_seconds: float,
    *,
    default: float | None = None,
) -> float | None:
    """Resolve ``(value, unit)`` pair from a ``TrialBased.params`` dict."""
    if value_key not in params:
        return default
    value = params[value_key]
    unit = params.get(unit_key)
    return _scaled_time(float(value), unit, time_unit_seconds)


def _from_trial_based(node: Any, time_unit_seconds: float) -> Schedule:
    """Translate a ``TrialBased`` AST node to a runtime schedule."""
    trial_type = node.trial_type
    params = dict(node.params)

    if trial_type == "MTS":
        return _build_mts(params, time_unit_seconds)
    if trial_type == "GoNoGo":
        return _build_go_nogo(params, time_unit_seconds)
    raise ScheduleConfigError(f"unknown TrialBased trial_type: {trial_type!r}")


def _bridge_nested_schedule(
    raw: Any, time_unit_seconds: float
) -> Schedule | None:
    """Bridge a nested consequence/incorrect slot, preserving ``None``."""
    if raw is None:
        return None
    return from_dsl(raw, time_unit_seconds=time_unit_seconds)


def _has_time_schedule(spec: dict[str, Any]) -> bool:
    """Whether ``spec``, or a schedule inside it, is a time schedule."""
    if spec["type"] in ("FT", "VT", "RT"):
        return True
    params = spec["params"]
    return any(
        _has_time_schedule(params[key])
        for key in ("inner", "overall", "unit")
        if key in params
    )


def _error_timeout(key: str, spec: dict[str, Any]) -> float | None:
    """The timeout that the schedule ``spec`` after an error stands for.

    ``FT t`` as ``incorrect`` or ``falseAlarm`` is a timeout of ``t``, not a
    schedule of reinforcement. Returns ``None`` for the schedules that stay
    schedules. The other time schedules, which would reinforce errors by the
    clock, and an ``FT`` inside another schedule raise
    :class:`ScheduleConfigError`.
    """
    if spec["type"] == "FT":
        interval = float(spec["params"]["interval"])
        if interval <= 0:
            raise ScheduleConfigError(f"{key}: FT requires interval > 0, got {interval}")
        return interval
    if _has_time_schedule(spec):
        raise ScheduleConfigError(
            f"{key}: a time schedule after an error is a timeout, and only a "
            f"plain FT gives its duration, as in {key}=FT10s"
        )
    return None


def _bridge_error(
    params: dict[str, Any], key: str, time_unit_seconds: float
) -> tuple[Schedule | None, float]:
    """The schedule of an error and the duration of its timeout."""
    schedule = _bridge_nested_schedule(params.get(key), time_unit_seconds)
    if schedule is None:
        return None, 0.0
    timeout = _error_timeout(key, component_specs(key, [schedule])[0])
    return (schedule, 0.0) if timeout is None else (None, timeout)


def _fold_trial_based_lh(node: Any) -> Any | None:
    """Fold a postfix ``LH`` on ``MTS`` / ``GoNoGo`` into the keyword form.

    ``MTS(...) LH10s`` parses as ``LimitedHold(inner=TrialBased)``; it
    means the same as ``MTS(..., LH=10s)``. Return the ``TrialBased``
    node with ``limitedHold`` / ``limitedHoldUnit`` set, or ``None``
    when the inner node is not trial-based. A trial-based node that
    already has an ``LH`` (keyword or another postfix) is rejected.
    """
    import dataclasses

    from contingency_dsl.ast import LimitedHold as DSLLimitedHold
    from contingency_dsl.ast import TrialBased

    inner = node.inner
    if isinstance(inner, DSLLimitedHold):
        inner = _fold_trial_based_lh(inner)
    if not isinstance(inner, TrialBased):
        return None
    if "limitedHold" in inner.params:
        raise ScheduleConfigError(
            f"{inner.trial_type} has more than one LH "
            "(keyword LH= and postfix LH, or two postfix LH); write one"
        )
    params = {
        **inner.params,
        "limitedHold": float(node.hold_duration),
        "limitedHoldUnit": node.time_unit,
    }
    return dataclasses.replace(inner, params=params)


def _mts_correction(params: dict[str, Any]) -> bool | int:
    """``MatchingToSample(correction=...)`` from the AST ``correction`` param.

    The AST holds ``{"mode": "disabled" | "unlimited"}`` or
    ``{"mode": "bounded", "limit": N}``; absent means disabled.
    """
    correction = params.get("correction")
    if correction is None:
        return False
    mode = correction.get("mode") if isinstance(correction, dict) else None
    if mode == "disabled":
        return False
    if mode == "unlimited":
        return True
    if mode == "bounded":
        limit = correction.get("limit")
        if isinstance(limit, int) and not isinstance(limit, bool):
            return _check_correction(limit)
    raise ScheduleConfigError(f"MTS correction: unsupported value {correction!r}")


def _check_go_nogo_params(params: dict[str, Any]) -> None:
    """Reject GoNoGo parameters the runtime does not run."""
    if "limitedHold" in params:
        raise ScheduleConfigError(
            "GoNoGo LH: the runtime bounds the response by responseWindow only; "
            "running it would silently drop the LH"
        )


def _build_mts(
    params: dict[str, Any], time_unit_seconds: float
) -> MatchingToSample:
    correction = _mts_correction(params)
    comparisons = params.get("comparisons")
    if comparisons is None:
        raise ScheduleConfigError(
            "MTS requires a 'comparisons' parameter"
        )
    iti_seconds = _trial_based_time(
        params, "ITI", "ITI_unit", time_unit_seconds, default=0.0
    )
    # DMTS delay: sample_duration is treated as the pre-choice interval.
    sample_duration = _trial_based_time(
        params, "delay", "delay_unit", time_unit_seconds, default=0.0
    )
    # Optional LH on MTS scopes the choice window.
    choice_timeout = _trial_based_time(
        params, "limitedHold", "limitedHoldUnit", time_unit_seconds
    )
    if choice_timeout is None:
        choice_timeout = 5.0
    consequence = _bridge_nested_schedule(
        params.get("consequence"), time_unit_seconds
    )
    incorrect, incorrect_duration = _bridge_error(
        params, "incorrect", time_unit_seconds
    )
    assert iti_seconds is not None
    return MatchingToSample(
        n_comparisons=int(comparisons),
        sample_duration=sample_duration or 0.0,
        choice_timeout=choice_timeout,
        consequence=consequence,
        incorrect=incorrect,
        incorrect_duration=incorrect_duration,
        iti=iti_seconds,
        seed=_next_seed(),
        correction=correction,
    )


def _build_go_nogo(
    params: dict[str, Any], time_unit_seconds: float
) -> GoNoGo:
    _check_go_nogo_params(params)
    response_window = _trial_based_time(
        params,
        "responseWindow",
        "responseWindowUnit",
        time_unit_seconds,
    )
    if response_window is None:
        raise ScheduleConfigError(
            "GoNoGo requires a 'responseWindow' parameter"
        )
    iti_seconds = _trial_based_time(
        params, "ITI", "ITI_unit", time_unit_seconds, default=0.0
    )
    assert iti_seconds is not None
    consequence = _bridge_nested_schedule(
        params.get("consequence"), time_unit_seconds
    )
    miss, miss_duration = _bridge_error(params, "incorrect", time_unit_seconds)
    false_alarm, false_alarm_duration = _bridge_error(
        params, "falseAlarm", time_unit_seconds
    )
    # A miss follows ``incorrect`` and a false alarm ``falseAlarm``, which the
    # parser fills with ``incorrect`` when it is left out. A correct withhold
    # has no programmed consequence.
    return GoNoGo(
        response_window=response_window,
        iti=iti_seconds,
        correct_go_schedule=consequence,
        false_alarm=false_alarm,
        false_alarm_duration=false_alarm_duration,
        miss=miss,
        miss_duration=miss_duration,
        seed=_next_seed(),
    )


# Imported last: ``contingency.bridge.spec`` reuses the helpers above.
from contingency.bridge.program_decls import apply_program_decls  # noqa: E402
from contingency.bridge.spec import to_spec  # noqa: E402
