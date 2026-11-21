"""Exact optimal policies by value iteration (``contingency.envs.dp``)."""

from __future__ import annotations

from functools import partial

import pytest

gym = pytest.importorskip("gymnasium")
np = pytest.importorskip("numpy")

import contingency.envs  # noqa: E402,F401  (registers the environment IDs)
from contingency.envs.dp import (  # noqa: E402
    enumerate_transitions,
    step_state,
    value_iteration,
    value_iteration_from_table,
)
from contingency.envs.tabular import fi_state, run_greedy, train_q  # noqa: E402

FI_ID = "contingency/FI-v0"


def _obs(time: float, responses: int = 0) -> dict[str, object]:
    return {
        "time_since_sr": np.array([time], dtype=np.float32),
        "responses_since_sr": np.array([responses], dtype=np.int32),
        "last_sr": 0,
        "last_operandum": 0,
    }


def _fi_vi(interval: float, cost: float, cap: int, gamma: float = 0.95):
    env = gym.make(FI_ID, interval=interval, max_time=100_000.0, response_cost=cost)
    return value_iteration(env, state=partial(step_state, cap=cap), n_states=(cap,), gamma=gamma)


# --- step_state ---------------------------------------------------------------


def test_step_state_counts_steps_since_reinforcement_and_caps() -> None:
    assert step_state(_obs(0.0), cap=10) == (0,)
    assert step_state(_obs(3.0), cap=10) == (3,)
    assert step_state(_obs(42.0), cap=10) == (9,)
    assert step_state(_obs(1.0), dt=0.5, cap=10) == (2,)


def test_step_state_rejects_a_cap_below_one() -> None:
    with pytest.raises(ValueError):
        step_state(_obs(0.0), cap=0)


# --- (1) hand-computed toy ----------------------------------------------------


def test_toy_table_matches_the_hand_computed_optimal_q() -> None:
    # Two states, two actions. State 0: action 0 stays (reward 0),
    # action 1 goes to state 1 (reward -0.1). State 1: action 0 goes back
    # to 0 (reward 1), action 1 stays (reward 0).
    # With gamma 0.9, V1 = 1 + 0.9 V0 and V0 = -0.1 + 0.9 V1, so
    # V0 = (-0.1 + 0.9) / (1 - 0.81) = 0.8 / 0.19 and V1 = 1 + 0.9 V0.
    rewards = np.array([[0.0, -0.1], [1.0, 0.0]])
    next_state = np.array([[0, 1], [0, 1]])
    terminal = np.zeros((2, 2), dtype=bool)
    result = value_iteration_from_table(rewards, next_state, terminal, gamma=0.9)
    v0 = 0.8 / 0.19
    v1 = 1.0 + 0.9 * v0
    expected = np.array([[0.9 * v0, -0.1 + 0.9 * v1], [1.0 + 0.9 * v0, 0.9 * v1]])
    np.testing.assert_allclose(result.q, expected, atol=1e-9)
    np.testing.assert_array_equal(result.optimal, [[False, True], [True, False]])
    assert result.reached.all()
    assert result.sweeps > 0


def test_terminal_transitions_drop_the_bootstrap_term() -> None:
    # One state; action 1 ends the episode with reward 1, action 0 stays.
    rewards = np.array([[0.0, 1.0]])
    next_state = np.array([[0, 0]])
    terminal = np.array([[False, True]])
    result = value_iteration_from_table(rewards, next_state, terminal, gamma=0.5)
    np.testing.assert_allclose(result.q, [[0.5, 1.0]], atol=1e-9)


def test_ties_mark_every_optimal_action() -> None:
    rewards = np.array([[1.0, 1.0]])
    next_state = np.array([[0, 0]])
    terminal = np.zeros((1, 2), dtype=bool)
    result = value_iteration_from_table(rewards, next_state, terminal, gamma=0.5)
    np.testing.assert_array_equal(result.optimal, [[True, True]])


@pytest.mark.parametrize("gamma", [-0.1, 1.0, 1.5, float("nan")])
def test_gamma_outside_zero_one_is_rejected(gamma: float) -> None:
    rewards = np.zeros((1, 2))
    with pytest.raises(ValueError):
        value_iteration_from_table(
            rewards, np.zeros((1, 2), dtype=int), np.zeros((1, 2), dtype=bool), gamma=gamma
        )


def test_table_with_mismatched_shapes_or_bad_indices_is_rejected() -> None:
    rewards = np.zeros((2, 2))
    terminal = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ValueError):
        value_iteration_from_table(rewards, np.zeros((2, 3), dtype=int), terminal, gamma=0.9)
    with pytest.raises(ValueError):
        value_iteration_from_table(rewards, np.full((2, 2), 2), terminal, gamma=0.9)


def test_reached_must_be_closed_under_non_terminal_transitions() -> None:
    rewards = np.array([[0.0, 1.0], [5.0, 5.0]])
    next_state = np.array([[0, 1], [1, 1]])
    terminal = np.zeros((2, 2), dtype=bool)
    with pytest.raises(ValueError, match="outside reached"):
        value_iteration_from_table(
            rewards, next_state, terminal, gamma=0.9, reached=np.array([True, False])
        )
    # A terminal transition may leave reached.
    terminal[0, 1] = True
    result = value_iteration_from_table(
        rewards, next_state, terminal, gamma=0.9, reached=np.array([True, False])
    )
    assert result.q[1].tolist() == [0.0, 0.0]
    np.testing.assert_allclose(result.q[0], [0.9, 1.0], atol=1e-9)


def test_too_few_sweeps_raise() -> None:
    rewards = np.array([[1.0, 0.0]])
    next_state = np.zeros((1, 2), dtype=int)
    terminal = np.zeros((1, 2), dtype=bool)
    with pytest.raises(RuntimeError):
        value_iteration_from_table(
            rewards, next_state, terminal, gamma=0.99, tol=1e-12, max_sweeps=5
        )


# --- enumerate_transitions ----------------------------------------------------


def test_enumeration_of_fixed_interval_reaches_every_elapsed_step() -> None:
    env = gym.make(FI_ID, interval=5.0, max_time=100_000.0, response_cost=0.1)
    table = enumerate_transitions(env, state=partial(step_state, cap=10), n_states=(10,))
    assert table.rewards.shape == (10, 2)
    assert table.reached.all()
    # Only a response at elapsed step 4 (session time 5) is reinforced.
    assert table.rewards[4, 1] == pytest.approx(0.9)
    assert table.next_state[4, 1] == 0
    assert table.rewards[3, 1] == pytest.approx(-0.1)
    assert table.next_state[3, 1] == 4
    assert table.rewards[9, 0] == 0.0
    assert table.next_state[9, 0] == 9
    assert not table.terminal.any()


def test_a_non_markov_state_is_rejected() -> None:
    # fi_state lumps elapsed steps 25 and 29 into one time bin, but only a
    # response at 29 is reinforced under FI 30.
    env = gym.make(FI_ID, interval=30.0, max_time=100_000.0, response_cost=0.1)
    with pytest.raises(ValueError, match="Markov"):
        value_iteration(env, state=fi_state, n_states=(5, 12))


def test_a_non_markov_state_is_rejected_without_random_steps() -> None:
    # The arrivals by another path are re-stepped, so the random rollout
    # is not needed to find the lumped time bin.
    env = gym.make(FI_ID, interval=30.0, max_time=100_000.0, response_cost=0.1)
    with pytest.raises(ValueError, match="Markov"):
        enumerate_transitions(env, state=fi_state, n_states=(5, 12), check_steps=0)


def test_enumeration_leaves_the_callers_environment_alone() -> None:
    env = gym.make(FI_ID, interval=5.0, max_time=100_000.0)
    env.reset(seed=7)
    env.step(1)
    before = env.unwrapped._steps
    enumerate_transitions(env, state=partial(step_state, cap=10), n_states=(10,))
    assert env.unwrapped._steps == before


def test_a_random_environment_is_rejected() -> None:
    env = gym.make("contingency/ConcVIVI-v0", max_time=100_000.0)
    with pytest.raises(ValueError):
        value_iteration(env, state=partial(step_state, cap=200), n_states=(200,))


def test_hitting_the_session_end_while_enumerating_is_rejected() -> None:
    env = gym.make(FI_ID, interval=30.0, max_time=10.0)
    with pytest.raises(ValueError, match="truncat"):
        enumerate_transitions(env, state=partial(step_state, cap=60), n_states=(60,))


def test_a_state_outside_n_states_is_rejected() -> None:
    env = gym.make(FI_ID, interval=30.0, max_time=100_000.0)
    with pytest.raises(ValueError):
        enumerate_transitions(env, state=partial(step_state, cap=60), n_states=(10,))


# --- (3) analytic optimum of FI with a response cost ---------------------------


@pytest.mark.parametrize(
    ("cost", "v0"),
    [(0.01, 0.95**29 * 0.99 / (1 - 0.95**30)), (0.1, 0.95**29 * 0.9 / (1 - 0.95**30))],
)
def test_fixed_interval_with_cost_waits_the_whole_interval(cost: float, v0: float) -> None:
    result = _fi_vi(30.0, cost, cap=60)
    withhold_only = [s for s in range(60) if result.optimal[s, 0] and not result.optimal[s, 1]]
    ties = [s for s in range(60) if result.optimal[s].all()]
    # Withhold for elapsed steps 0-28, respond from step 29 on (the
    # optimal path responds once, at step 29: a pause of 30 steps).
    assert withhold_only == list(range(29))
    assert ties == []
    assert result.q[0].max() == pytest.approx(v0, abs=1e-9)
    assert result.q[0].max() == pytest.approx({0.01: 0.28481, 0.1: 0.25892}[cost], abs=1e-5)


def test_fixed_interval_without_cost_ties_before_the_interval_ends() -> None:
    result = _fi_vi(30.0, 0.0, cap=60)
    ties = [s for s in range(60) if result.optimal[s].all()]
    assert ties == list(range(29))
    assert result.optimal[29].tolist() == [False, True]
    assert result.q[0].max() == pytest.approx(0.95**29 / (1 - 0.95**30), abs=1e-9)
    assert result.q[0].max() == pytest.approx(0.28768, abs=1e-5)


# --- (2) agreement with the Q-learner ------------------------------------------

EPISODES = 200  # 50 already agree on states 0-4 (Q within 5e-5 of the optimum)


def test_trained_q_learner_takes_an_optimal_action_on_the_optimal_path() -> None:
    state = partial(step_state, cap=10)
    env = gym.make(FI_ID, interval=5.0, max_time=600.0, response_cost=0.1)
    exact = _fi_vi(5.0, 0.1, cap=10)
    learned = train_q(env, episodes=EPISODES, seed=0, state=state, n_states=(10,))
    # Under the optimal policy the subject passes through elapsed steps 0-4.
    for s in range(5):
        assert exact.optimal[s, int(np.argmax(learned[s]))], (s, learned[s], exact.q[s])


# --- (4) run_greedy -----------------------------------------------------------


def test_run_greedy_runs_the_optimal_q_unchanged() -> None:
    state = partial(step_state, cap=60)
    exact = _fi_vi(30.0, 0.1, cap=60)
    env = gym.make(FI_ID, interval=30.0, max_time=600.0, response_cost=0.1)
    times, actions, last_sr = run_greedy(env, exact.q, seed=1000, state=state)
    assert sum(last_sr) == 20  # reinforced at 30, 60, ..., 600
    assert sum(actions) == sum(last_sr)  # one response per reinforcer
