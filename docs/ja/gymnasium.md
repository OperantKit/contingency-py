# Gymnasium 環境

:gb: [English](../en/gymnasium.md)

先に任意の依存を入れます: `pip install gymnasium numpy`。

`contingency.envs.ScheduleEnv` は、任意の `Schedule` を強化学習エージェント向けのフリーオペラントのセッションとして動かします。1 ステップで時計が `dt` (既定 1) 進み、行動 `0` は反応しないこと、行動 `i` は `i` 番目のオペランダムへの 1 反応です。`step` が返す `reward` の値は強化子の大きさで、反応したステップでは `response_cost` (既定 0) を引きます。観測は被験体が知りうるものだけです (直前の強化からの経過時間と反応数、直前のステップが強化されたか、直前に反応したオペランダム)。import すると 6 つの ID が登録されます: `contingency/FR-v0` (`n`)、`contingency/FI-v0` (`interval`)、`contingency/ConcVIVI-v0` (`mean_left`・`mean_right`・`cod`。オペランダムは `left` と `right`)、`contingency/ConcPhases-v0` (`phases`・`cod`)、`contingency/SidmanAvoidance-v0` (`rs`・`ss`・`shock_magnitude`)、`contingency/PunishedVI-v0` (`mean`・`punishment`・`ratio`)。

`ConcPhases-v0` は、リサージェンス (resurgence) などの手続きのために、1 つのセッションで相を順に切り替えます。各相は `(left, right, steps)` で、各オペランダムの VI の平均 (秒。`None` は消去) と、その相が続くステップ数を表します。既定は、`left` に VI 15 s を 18000 ステップ、次に `left` を消去して `right` に VI 15 s を 12000 ステップ、最後に両方を消去して 3000 ステップです。相は観測に入らず、`info["phase"]` と `info["phase_step"]` に出ます。最後の相が終わるとエピソードは終了 (terminated) します。

`SidmanAvoidance-v0` と `PunishedVI-v0` は嫌悪制御のための環境です。`SidmanAvoidance-v0` (フリーオペラント回避) では、反応しない間は `ss` 秒ごとに shock が来て、反応するたびに次の shock がその反応の `rs` 秒後に延びます。shock のステップの報酬は `-shock_magnitude` です。`PunishedVI-v0` では、VI `mean` が大きさ 1 の強化子を提示し、`ratio` 回目ごとの反応が報酬 `-punishment` で罰されます (`punishment=0` なら VI だけ)。`ratio=1` のとき報酬の信号は `response_cost=punishment` の VI と同じで、違いは罰の回数を数えることです。どちらでも shock と罰は `info["n_sr"]` ではなく `info["n_shock"]` に数え、直前の強化からの経過時間と反応数は戻しません。観測には `time_since_response`・`time_since_shock`・`responses_since_shock` が加わります。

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

`contingency.envs.tabular` は ε-greedy の表形式 Q 学習 (`train_q`、`run_greedy`) を持ちます。`tests/test_envs_concurrent.py` では、既定の Conc VI 30 VI 60 (COD 2) で 100 セッション学習した表が、学習に使っていない 10 セッションで 600 時間単位あたり平均 23.2 回の強化を得ました。一様な無作為方策は 20.7 回、2 つのオペランダムから無作為に選ぶ方策 (必ず反応する) は 21.1 回、学習前の同じ表は 21.5 回でした。
