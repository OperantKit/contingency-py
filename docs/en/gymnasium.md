# Gymnasium environments

:jp: [日本語版](../ja/gymnasium.md)

Install the optional dependencies first: `pip install gymnasium numpy`.

`contingency.envs.ScheduleEnv` runs any `Schedule` as a free-operant session for reinforcement-learning agents. Each step advances the clock by `dt` (default 1); action `0` withholds responding and action `i` emits one response on the `i`-th operandum. The `reward` value returned by `step` is the reinforcer's magnitude, minus `response_cost` (default 0) on every step with a response. The observation holds only what a subject could know: time and responses since the last reinforcer, whether the last step was reinforced, and the last operandum responded on. Six IDs are registered on import: `contingency/FR-v0` (`n`), `contingency/FI-v0` (`interval`), `contingency/ConcVIVI-v0` (`mean_left`, `mean_right`, `cod`; operanda `left` and `right`), `contingency/ConcPhases-v0` (`phases`, `cod`), `contingency/SidmanAvoidance-v0` (`rs`, `ss`, `shock_magnitude`) and `contingency/PunishedVI-v0` (`mean`, `punishment`, `ratio`).

`ConcPhases-v0` runs phases one after another in one session, for procedures such as resurgence. Each phase is `(left, right, steps)`: the VI mean in seconds on each operandum (`None` = extinction) and the number of steps it lasts. The default is VI 15 s on `left` for 18000 steps, then `left` in extinction with VI 15 s on `right` for 12000 steps, then both in extinction for 3000 steps. The phase is not in the observation; `info["phase"]` and `info["phase_step"]` report it, and the episode terminates when the last phase ends.

`SidmanAvoidance-v0` and `PunishedVI-v0` are for aversive control. In `SidmanAvoidance-v0` (free-operant avoidance), a shock comes every `ss` seconds while the subject does not respond, and each response postpones the next shock to `rs` seconds after it; a shock step has reward `-shock_magnitude`. In `PunishedVI-v0`, VI `mean` delivers reinforcers of magnitude 1 and every `ratio`-th response is punished with reward `-punishment` (`punishment=0` leaves VI alone). With `ratio=1` the reward signal is the same as VI with `response_cost=punishment`; the difference is that punishers are counted. In both, shocks and punishers are counted in `info["n_shock"]`, not in `info["n_sr"]`, and do not reset the time and responses since the last reinforcer. The observation adds `time_since_response`, `time_since_shock` and `responses_since_shock`.

```python
import gymnasium as gym
import contingency.envs  # registers contingency/FR-v0, FI-v0, ConcVIVI-v0, ConcPhases-v0

env = gym.make("contingency/ConcVIVI-v0", mean_left=30.0, mean_right=60.0, cod=2.0)
obs, info = env.reset(seed=0)
env.action_space.seed(0)
n_sr = 0
while True:  # 0 = no response, 1 = left, 2 = right; one step = 1 time unit
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    n_sr += reward > 0
    if terminated or truncated:  # truncated at max_time=600
        break
print(n_sr)  # 21
```

`contingency.envs.tabular` provides an epsilon-greedy tabular Q-learner (`train_q`, `run_greedy`). In `tests/test_envs_concurrent.py`, a table trained for 100 sessions on the default Conc VI 30 VI 60 (COD 2) earns 23.2 reinforcers per 600-unit session on 10 sessions not used for training, against 20.7 for a uniform random policy, 21.1 for random choice between the two operanda (always responding), and 21.5 for the same table before training.
