# Value iteration — exact optimal policies of deterministic environments

`contingency.envs.dp` computes the optimal action values of a
`ScheduleEnv` session whose schedule draws no random values (FI, FR,
CRF, EXT). The result is the reference that a learner such as
`contingency.envs.tabular.train_q` can be compared with. It needs the
`gym` extra (`gymnasium`, `numpy`).

## References

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An
introduction* (2nd ed., Chapter 4). MIT Press.

## Reading the transition table

The environment runs on a virtual clock, so `enumerate_transitions`
reads the whole table from outside: from `reset(seed=seed)`, each state
reached is expanded once from a `copy.deepcopy` of the environment that
reached it, by stepping every action. The work is done on a copy, so the
environment passed in is not reset or stepped. The state is a function from the observation to a tuple of
table indices (`StateFn`, as in `contingency.envs.tabular`).

The table is accepted only if the state is Markov and the environment is
deterministic. `ValueError` is raised when:

- an environment that reached an already-reached state by another path
  steps differently from the one that was expanded;
- enumerating again from `reset(seed=seed + 1)` gives a different table
  (a schedule that draws random values, such as `contingency/ConcVIVI-v0`);
- `check_steps` steps of uniformly random actions do not follow the
  table (a state that is not Markov, such as `fi_state` under FI 30: it
  puts elapsed steps 25 and 29 into one time bin, and only a response at
  step 29 is reinforced);
- the session is truncated while enumerating (pass an environment with a
  long `max_time`; truncation at the session end is not a transition of
  the process);
- a state falls outside `n_states`.

These are checks, not a proof: a state that is not Markov only along
paths they do not visit (for instance, only after a long run of
withholding, which random actions rarely produce) passes them.

`step_state(obs, *, dt=1.0, cap)` is a Markov state for a fixed-interval
schedule: the steps since the last reinforcer, capped at `cap - 1`.

## Value iteration

`value_iteration_from_table(rewards, next_state, terminal, *, gamma, tol)`
repeats the sweep

    Q(s, a) = r(s, a) + gamma * max_b Q(s', b)

dropping the second term on terminal transitions. It stops once the
largest change `d` of a sweep satisfies `d * gamma / (1 - gamma) < tol`,
which bounds the distance to the optimal values by `tol` (default
`1e-10`). `0 <= gamma < 1` is required; `RuntimeError` is raised if
`max_sweeps` sweeps do not get there. The response cost is already in
the rewards (the environment subtracts it), so the sweep adds nothing.

`value_iteration(env, *, state, n_states, gamma=0.95, tol=1e-10)` is the
enumeration followed by the sweep. Both return a frozen
`ValueIterationResult`:

| Field | Meaning |
|---|---|
| `q` | Optimal action values, shape `(*n_states, n_actions)`; `0` in states not reached. |
| `optimal` | `True` for every action within `TIE_TOL` (`1e-9`) of the best value of its state; `False` in states not reached. |
| `reached` | States reached from the reset state. |
| `sweeps` | Number of sweeps run. |

`q` can be passed to `run_greedy` with the same state function. Ties
are broken at random there, so with several optimal actions in a state
the response rate follows from how ties are broken, not from optimality.

```python
from functools import partial

import gymnasium as gym
import contingency.envs
from contingency.envs.dp import step_state, value_iteration
from contingency.envs.tabular import run_greedy

state = partial(step_state, cap=60)
env = gym.make("contingency/FI-v0", interval=30.0, max_time=100_000.0, response_cost=0.1)
result = value_iteration(env, state=state, n_states=(60,), gamma=0.95)
session = gym.make("contingency/FI-v0", interval=30.0, max_time=600.0, response_cost=0.1)
times, actions, last_sr = run_greedy(session, result.q, seed=0, state=state)
assert sum(last_sr) == 20 and sum(actions) == 20
```

## Fixed interval with a response cost

Derived from the environment's definition (not taken from a published
source): under FI with `N` steps to the reinforcer, magnitude 1 and a
response cost `0 < c < 1`, the optimal policy on `step_state` withholds
for elapsed steps `0` to `N - 2` and responds from step `N - 1` on. On
the optimal path that is a pause of `N` steps and one response per
reinforcer, with no ties, and

    V(0) = gamma^(N - 1) * (1 - c) / (1 - gamma^N)

With `c = 0` the formula still gives `V(0)`, but every elapsed step
before `N - 1` is a tie between responding and withholding.

`tests/test_envs_dp.py` checks these values for FI 30 and `gamma` 0.95
(`V(0)` = 0.28768, 0.28481 and 0.25892 for `c` = 0, 0.01 and 0.1; the
29 ties at steps 0–28 for `c` = 0), and that `train_q` with
`step_state` (FI 5, `c` = 0.1, 200 sessions) takes an optimal action in
every state of the optimal path.
