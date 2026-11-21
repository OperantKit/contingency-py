# 価値反復 — 確定的な環境の最適方策を厳密に出す

`contingency.envs.dp` は、スケジュールが乱数を引かない（FI・FR・CRF・EXT）
`ScheduleEnv` のセッションについて、最適な行動価値を計算する。結果は、
`contingency.envs.tabular.train_q` のような学習器と比べる基準になる。
`gym` の追加依存（`gymnasium`・`numpy`）が要る。

## 参考文献

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An
introduction* (2nd ed., Chapter 4). MIT Press.

## 遷移表の読み取り

環境は仮想時計で動くので、`enumerate_transitions` は外から表を全部読む。
`reset(seed=seed)` から始め、届いた状態ごとに、その状態に届いた環境の
`copy.deepcopy` から全行動を 1 回ずつ `step` する。作業は写しの上で行うので、
渡した環境そのものは `reset` も `step` もされない。状態は、
観測から表の番号の組を返す関数（`contingency.envs.tabular` と同じ `StateFn`）。

表を受け入れるのは、状態がマルコフで環境が確定的なときだけ。次のときは
`ValueError` を出す:

- 既に届いた状態に別の道筋で届いた環境が、展開に使った環境と違う遷移をする。
- `reset(seed=seed + 1)` から列挙し直すと表が変わる（乱数を引くスケジュール。
  例: `contingency/ConcVIVI-v0`）。
- 一様無作為な行動で `check_steps` ステップ走らせると表どおりに進まない
  （マルコフでない状態。例: FI 30 での `fi_state`。経過 25 ステップと
  29 ステップを同じ時間帯に入れるが、強化されるのは 29 ステップ目の反応だけ）。
- 列挙の途中でセッションが打ち切られる（`max_time` を長くした環境を渡す。
  セッションの終わりの打ち切りは過程の遷移ではない）。
- 状態が `n_states` の外に出る。

これらは検査であって証明ではない。検査が通らない道筋でだけマルコフでなく
なる状態（例: 無作為な行動ではめったに起きない、長く反応しない続きの後でだけ
食い違う状態）は、検査を通ってしまう。

`step_state(obs, *, dt=1.0, cap)` は固定時隔スケジュールでマルコフになる
状態で、強化子からの経過ステップ数（`cap - 1` で頭打ち）を返す。

## 価値反復

`value_iteration_from_table(rewards, next_state, terminal, *, gamma, tol)`
は次の掃引を繰り返す:

    Q(s, a) = r(s, a) + gamma * max_b Q(s', b)

終端の遷移では第 2 項を落とす。1 回の掃引での最大の変化 `d` が
`d * gamma / (1 - gamma) < tol` を満たしたら止める。これで最適な値との差が
`tol`（既定 `1e-10`）以下になる。`0 <= gamma < 1` でなければならず、
`max_sweeps` 回で届かなければ `RuntimeError` を出す。反応の費用は報酬に
入っている（環境が引く）ので、掃引の側では足さない。

`value_iteration(env, *, state, n_states, gamma=0.95, tol=1e-10)` は、列挙の
あとに掃引する。どちらも凍結した `ValueIterationResult` を返す:

| 欄 | 意味 |
|---|---|
| `q` | 最適な行動価値。形は `(*n_states, n_actions)`。届かなかった状態では `0`。 |
| `optimal` | その状態の最良の値から `TIE_TOL`（`1e-9`）以内の行動すべてで `True`。届かなかった状態では `False`。 |
| `reached` | リセットの状態から届いた状態。 |
| `sweeps` | 掃引の回数。 |

`q` は同じ状態の関数とともに `run_greedy` に渡せる。`run_greedy` は同点を
乱数で選ぶので、1 つの状態に最適な行動が複数あると、反応率は同点の選び方で
決まり、最適性からは決まらない。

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

## 反応に費用のある固定時隔

環境の定義から導いた結果（公刊された文献から取った式ではない）: 強化子まで
`N` ステップの FI で、強化子の大きさ 1、反応の費用 `0 < c < 1` のとき、
`step_state` の上の最適方策は経過 `0` から `N - 2` ステップまで反応せず、
`N - 1` ステップ目から反応する。最適方策の通る道筋では、休止は `N` ステップ、
強化子 1 回あたり反応 1 回で、同点は無く、

    V(0) = gamma^(N - 1) * (1 - c) / (1 - gamma^N)

`c = 0` でも式は `V(0)` を与えるが、`N - 1` より前の経過ステップはすべて
「反応する」と「反応しない」の同点になる。

`tests/test_envs_dp.py` は、FI 30・`gamma` 0.95 でこれらの値（`c` = 0・0.01・0.1
で `V(0)` = 0.28768・0.28481・0.25892、`c` = 0 で経過 0〜28 の 29 状態が同点）を
確かめ、`step_state` の上の `train_q`（FI 5・`c` = 0.1・200 セッション）が
最適方策の通る道筋のすべての状態で最適な行動を取ることを確かめる。
