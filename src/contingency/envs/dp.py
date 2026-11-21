"""Exact optimal policies of deterministic :class:`~contingency.envs.ScheduleEnv` sessions.

The environment runs on a virtual clock, so a deterministic schedule
(FI, FR, CRF, EXT) is a known Markov decision process once the state is
chosen well: copying the environment and stepping every action from
every reachable state reads the whole transition table; the work is done
on a copy, so the environment passed in is left as it was. Value
iteration on that table gives the optimal action values, against which
a learner such as :func:`contingency.envs.tabular.train_q` can be
compared.

    from functools import partial

    import gymnasium as gym
    import contingency.envs
    from contingency.envs.dp import step_state, value_iteration
    from contingency.envs.tabular import run_greedy

    env = gym.make("contingency/FI-v0", interval=30.0, max_time=100_000.0, response_cost=0.1)
    state = partial(step_state, cap=60)
    result = value_iteration(env, state=state, n_states=(60,), gamma=0.95)
    session = gym.make("contingency/FI-v0", interval=30.0, max_time=600.0, response_cost=0.1)
    times, actions, last_sr = run_greedy(session, result.q, seed=0, state=state)

The state must be Markov: the same state and action must give the same
reward and next state whatever the environment's hidden schedule state.
:func:`step_state` (steps since the last reinforcer) is Markov for a
fixed-interval schedule; :func:`contingency.envs.tabular.fi_state` is not
(it puts steps 25 and 29 of FI 30 into one time bin, and only a response
at step 29 is reinforced), and :func:`enumerate_transitions` rejects it.
Schedules that draw random values (VI, VR, RI, RR, concurrent VI VI)
are rejected too: a copy of the environment knows the drawn sequence,
which the subject does not.

Reference: Sutton, R. S., & Barto, A. G. (2018). *Reinforcement
learning: An introduction* (2nd ed., Chapter 4). MIT Press.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from contingency.envs.tabular import StateFn

__all__ = [
    "TIE_TOL",
    "TransitionTable",
    "ValueIterationResult",
    "enumerate_transitions",
    "step_state",
    "value_iteration",
    "value_iteration_from_table",
]

TIE_TOL = 1e-9
"""Actions whose optimal value is within this of the best are all optimal."""


@dataclass(frozen=True)
class TransitionTable:
    """Deterministic transitions of every (state, action).

    ``rewards``, ``next_state`` and ``terminal`` have shape
    ``(*n_states, n_actions)``; ``next_state`` holds flat (C-order) state
    indices. ``reached`` has shape ``n_states``; the entries of states
    that were not reached are reward ``0``, staying in the same state.
    """

    rewards: np.ndarray
    next_state: np.ndarray
    terminal: np.ndarray
    reached: np.ndarray


@dataclass(frozen=True)
class ValueIterationResult:
    """Optimal action values of a table.

    ``q`` has shape ``(*n_states, n_actions)`` and is ``0`` in states that
    were not reached. ``optimal`` marks every action within
    :data:`TIE_TOL` of the best value of its state (``False`` everywhere in
    states that were not reached). ``sweeps`` is the number of Bellman
    sweeps run.
    """

    q: np.ndarray
    optimal: np.ndarray
    reached: np.ndarray
    sweeps: int


def step_state(obs: dict[str, Any], *, dt: float = 1.0, cap: int) -> tuple[int]:
    """``(steps since the last reinforcer,)``, capped at ``cap - 1``.

    Uses the first operandum's ``time_since_sr`` divided by ``dt``.
    """
    if cap < 1:
        raise ValueError(f"cap must be >= 1, got {cap!r}")
    steps = int(round(float(obs["time_since_sr"][0]) / dt))
    return (min(steps, cap - 1),)


def _readonly(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def _flat_index(s: tuple[int, ...], n_states: tuple[int, ...]) -> int:
    if len(s) != len(n_states) or any(not 0 <= i < n for i, n in zip(s, n_states, strict=True)):
        raise ValueError(f"state {s!r} is outside n_states {n_states!r}")
    return int(np.ravel_multi_index(s, n_states))


def _not_markov(
    n_states: tuple[int, ...],
    s: int,
    action: int,
    expected: tuple[float, int, bool],
    actual: tuple[float, int, bool],
) -> ValueError:
    def where(flat: int) -> tuple[int, ...]:
        return tuple(int(i) for i in np.unravel_index(flat, n_states))

    return ValueError(
        f"the state is not Markov: at state {where(s)} action {action} the table says "
        f"(reward, next state, terminal) = ({expected[0]!r}, {where(expected[1])}, "
        f"{expected[2]}) but the environment gave ({actual[0]!r}, {where(actual[1])}, "
        f"{actual[2]})"
    )


_Table = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _explore(env: Any, state: StateFn, n_states: tuple[int, ...], seed: int) -> _Table:
    """Expand every reached state once, then re-step every other arrival."""
    n_actions = int(env.action_space.n)
    size = math.prod(n_states)
    rewards = np.zeros((size, n_actions))
    next_state = np.repeat(np.arange(size)[:, None], n_actions, axis=1)
    terminal = np.zeros((size, n_actions), dtype=bool)
    reached = np.zeros(size, dtype=bool)

    def step(here: Any, action: int) -> tuple[Any, tuple[float, int, bool]]:
        there = copy.deepcopy(here)
        obs, reward, terminated, truncated, _ = there.step(action)
        if truncated:
            raise ValueError(
                "the session was truncated while enumerating; "
                "pass an environment with a longer max_time"
            )
        return there, (float(reward), _flat_index(state(obs), n_states), bool(terminated))

    obs, _ = env.reset(seed=seed)
    start = _flat_index(state(obs), n_states)
    reached[start] = True
    frontier = [(start, env)]
    # Environments that reached an already-reached state by another path:
    # stepping them must give the same transitions (a one-step Markov check).
    arrivals = []
    while frontier:
        s, here = frontier.pop()
        for action in range(n_actions):
            there, (reward, s2, done) = step(here, action)
            rewards[s, action] = reward
            next_state[s, action] = s2
            terminal[s, action] = done
            if done:
                continue
            if reached[s2]:
                arrivals.append((s2, there))
            else:
                reached[s2] = True
                frontier.append((s2, there))
    for s, here in arrivals:
        for action in range(n_actions):
            _, actual = step(here, action)
            expected = (
                float(rewards[s, action]),
                int(next_state[s, action]),
                bool(terminal[s, action]),
            )
            if actual != expected:
                raise _not_markov(n_states, s, action, expected, actual)
    return rewards, next_state, terminal, reached


def _check_markov(
    env: Any,
    state: StateFn,
    n_states: tuple[int, ...],
    table: _Table,
    seed: int,
    steps: int,
) -> None:
    rewards, next_state, terminal, reached = table
    n_actions = rewards.shape[1]
    rng = np.random.default_rng(seed)
    episode = seed
    obs, _ = env.reset(seed=episode)
    s = _flat_index(state(obs), n_states)
    for _ in range(steps):
        action = int(rng.integers(n_actions))
        obs, reward, terminated, truncated, _ = env.step(action)
        s2 = _flat_index(state(obs), n_states)
        expected = (
            float(rewards[s, action]),
            int(next_state[s, action]),
            bool(terminal[s, action]),
        )
        actual = (float(reward), s2, bool(terminated))
        if not reached[s] or expected != actual:
            raise _not_markov(n_states, s, action, expected, actual)
        if terminated or truncated:
            episode += 1
            obs, _ = env.reset(seed=episode)
            s2 = _flat_index(state(obs), n_states)
        s = s2


def enumerate_transitions(
    env: Any,
    *,
    state: StateFn,
    n_states: tuple[int, ...],
    seed: int = 0,
    check_steps: int = 5000,
) -> TransitionTable:
    """Read the transition table of ``env`` by copying it and stepping every action.

    Starting from ``env.reset(seed=seed)``, every state reached is
    expanded once from a :func:`copy.deepcopy` of the environment that
    reached it. Truncation at the session end is not a transition of the
    process, so hitting it raises :class:`ValueError`: pass an environment
    whose ``max_time`` is long enough to reach every state.

    The work is done on a copy, so ``env`` itself is not reset or
    stepped. :class:`ValueError` is raised if any of three checks fails:
    every other path into an already-reached state must step the same way
    as the copy that was expanded; the table enumerated again from
    ``reset(seed=seed + 1)`` must not change (a schedule that draws random
    values changes it); and ``check_steps`` steps of uniformly random
    actions from ``reset(seed=seed)`` must follow the table. These are
    checks, not a proof: a state that is not Markov only along paths they
    do not visit (for instance, only after a long run of withholding that
    random actions rarely produce) passes them.
    """
    n_states = tuple(int(n) for n in n_states)
    if not n_states or any(n < 1 for n in n_states):
        raise ValueError(f"n_states must be a non-empty tuple of positive sizes, got {n_states!r}")
    if check_steps < 0:
        raise ValueError(f"check_steps must be >= 0, got {check_steps!r}")
    work = copy.deepcopy(env)  # the caller's environment is left as it was
    table = _explore(work, state, n_states, seed)
    again = _explore(work, state, n_states, seed + 1)
    if not all(np.array_equal(a, b) for a, b in zip(table, again, strict=True)):
        raise ValueError(
            "the transition table changes with the reset seed; "
            "schedules that draw random values cannot be enumerated"
        )
    _check_markov(work, state, n_states, table, seed, check_steps)
    rewards, next_state, terminal, reached = table
    n_actions = rewards.shape[1]
    shape = (*n_states, n_actions)
    return TransitionTable(
        rewards=_readonly(rewards.reshape(shape)),
        next_state=_readonly(next_state.reshape(shape)),
        terminal=_readonly(terminal.reshape(shape)),
        reached=_readonly(reached.reshape(n_states)),
    )


def value_iteration_from_table(
    rewards: np.ndarray,
    next_state: np.ndarray,
    terminal: np.ndarray,
    *,
    gamma: float,
    tol: float = 1e-10,
    max_sweeps: int = 1_000_000,
    reached: np.ndarray | None = None,
) -> ValueIterationResult:
    """Optimal action values of a deterministic table by value iteration.

    ``Q(s, a) = r(s, a) + gamma * max_b Q(s', b)``, without the second term
    on terminal transitions. Sweeps stop once the largest change ``d``
    satisfies ``d * gamma / (1 - gamma) < tol``, which bounds the distance
    to the optimal values by ``tol``. ``0 <= gamma < 1`` is required;
    :class:`RuntimeError` is raised if ``max_sweeps`` sweeps do not get
    there. ``reached`` (default: every state) zeroes the values of states
    outside it; no non-terminal transition from a reached state may lead
    outside it.
    """
    if not 0.0 <= gamma < 1.0:  # also rejects NaN
        raise ValueError(f"gamma must satisfy 0 <= gamma < 1, got {gamma!r}")
    if not tol > 0.0:
        raise ValueError(f"tol must be > 0, got {tol!r}")
    rewards = np.asarray(rewards, dtype=float)
    next_state = np.asarray(next_state)
    terminal = np.asarray(terminal, dtype=bool)
    if rewards.ndim < 2:
        raise ValueError(f"rewards must have shape (*n_states, n_actions), got {rewards.shape}")
    if next_state.shape != rewards.shape or terminal.shape != rewards.shape:
        raise ValueError(
            f"rewards {rewards.shape}, next_state {next_state.shape} and terminal "
            f"{terminal.shape} must have the same shape"
        )
    if not np.isfinite(rewards).all():
        raise ValueError("rewards must be finite")
    n_states = rewards.shape[:-1]
    size = math.prod(n_states)
    if not np.issubdtype(next_state.dtype, np.integer) or (
        next_state.size and (next_state.min() < 0 or next_state.max() >= size)
    ):
        raise ValueError(f"next_state must hold flat state indices in [0, {size})")
    if reached is None:
        reached = np.ones(n_states, dtype=bool)
    reached = np.asarray(reached, dtype=bool)
    if reached.shape != n_states:
        raise ValueError(f"reached must have shape {n_states}, got {reached.shape}")
    flat_reached = reached.reshape(size)
    leaves = flat_reached[:, None] & ~terminal.reshape(size, -1)
    if not flat_reached[next_state.reshape(size, -1)[leaves]].all():
        raise ValueError("a non-terminal transition from a reached state leads outside reached")

    n_actions = rewards.shape[-1]
    r = rewards.reshape(size, n_actions)
    nxt = next_state.reshape(size, n_actions)
    keep = gamma * ~terminal.reshape(size, n_actions)
    q = np.zeros((size, n_actions))
    sweeps = 0
    while True:
        if sweeps >= max_sweeps:
            raise RuntimeError(f"value iteration did not converge in {max_sweeps} sweeps")
        new = r + keep * q.max(axis=1)[nxt]
        change = float(np.abs(new - q).max())
        q = new
        sweeps += 1
        if change * gamma < tol * (1.0 - gamma):
            break

    q = q.reshape(rewards.shape)
    q[~reached] = 0.0
    optimal = q >= q.max(axis=-1, keepdims=True) - TIE_TOL
    optimal[~reached] = False
    return ValueIterationResult(
        q=_readonly(q), optimal=_readonly(optimal), reached=_readonly(reached.copy()), sweeps=sweeps
    )


def value_iteration(
    env: Any,
    *,
    state: StateFn,
    n_states: tuple[int, ...],
    gamma: float = 0.95,
    tol: float = 1e-10,
    seed: int = 0,
    check_steps: int = 5000,
) -> ValueIterationResult:
    """Optimal action values of ``env`` over ``state``.

    :func:`enumerate_transitions` then :func:`value_iteration_from_table`.
    The default ``gamma`` matches :func:`contingency.envs.tabular.train_q`.
    The table ``q`` can be passed to
    :func:`contingency.envs.tabular.run_greedy` with the same ``state``.
    """
    table = enumerate_transitions(
        env, state=state, n_states=n_states, seed=seed, check_steps=check_steps
    )
    return value_iteration_from_table(
        table.rewards,
        table.next_state,
        table.terminal,
        gamma=gamma,
        tol=tol,
        reached=table.reached,
    )
