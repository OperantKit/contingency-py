# contingency-py

:gb: [English README](README.md)

**強化随伴性の実行可能な仕様と、その Python インタフェース。**

強化スケジュールとは、反応の列から強化の判定への写像である。本パッケージは、この写像を適合テストとして定め、Python の値として提供する。判定は [contingency-rs](https://github.com/OperantKit/contingency-rs) が実行する。

<p align="center"><img src="https://raw.githubusercontent.com/OperantKit/contingency-py/main/docs/assets/schedules.png" width="820" alt="同一の反応列に FR 15、VR 15、FI 30-s、VI 30-s、DRL 3-s、Alt(FR 20, FI 15-s) を適用した判定列。強化子の時刻がスケジュールごとに異なる"></p>

<p align="center"><i>同一の反応列に対する、6 つのスケジュールの判定列。青点は強化子、右端はその数を示す。</i></p>

## 構成

| 要素 | 役割 |
|---|---|
| [適合テスト](conformance/README.md) | スケジュールの意味を、入力列と判定列の組として固定する。言語に依存しない。 |
| `Schedule` | `step` と `reset` からなる契約。すべてのスケジュールがこれを満たす。 |
| `from_dsl` | [contingency-dsl](https://github.com/OperantKit/contingency-dsl) の構文木を `Schedule` に写す。 |
| `contingency.envs` | `Schedule` を [Gymnasium の環境](docs/ja/gymnasium.md)として提供する。 |
| `contingency.respondent` | レスポンデント条件づけの手続きを[試行の列](docs/ja/respondent.md)に展開する。 |

## 保証

- **決定性。** 乱数の種を定めたスケジュールは、同一の入力列に対し、同一の判定列を返す。
- **時刻の外在性。** 時計を持たない。時刻は入力であり、実験とシミュレーションは同一の意味論に従う。
- **入力の整合性。** 逆行する時刻と、`now` に一致しない反応時刻は `ScheduleStateError` とする。
- **明示的な拒否。** 実行できない引数を、黙って捨てない。`from_dsl` は `ScheduleConfigError` とする。
- **値の由来。** VI と VR の値は、Fleshler and Hoffman (1962) の数列に従う。

契約の全文は [Schedule Protocol](docs/ja/protocol.md) に定める。

## インタフェース

```python
from contingency import ResponseEvent, from_dsl
from contingency_dsl import parse

schedule = from_dsl(parse("Alt(FR 20, FI 60-s)"))

outcomes = [schedule.step(t, ResponseEvent(t)) for t in range(1, 3601)]
print(sum(outcome.reinforced for outcome in outcomes))  # 180
print(outcomes[19].reinforcer)  # Reinforcer(time=20.0, magnitude=1.0, label='SR+')
```

反応を伴わない時間の経過は `step(now)` で与える。スケジュールの合成はふたたびスケジュールであり、式を入れ子にしても契約は変わらない。

| 族 | 式の例 |
|---|---|
| 単一 | `FR 5`、`VI 60-s`、`EXT` |
| 分化強化・累進 | `DRL 10-s`、`DRO 10-s`、`PR 5` |
| 合成 | `Conc(VI 30-s, VI 60-s, COD=2-s)`、`Chain(VI 30-s, FR 10)`、`Mult(FR 5, EXT)` |
| 嫌悪制御 | `Sidman(SSI=20-s, RSI=5-s)` |
| 離散試行 | `MTS(comparisons=3, consequence=CRF, ITI=5-s)` |

[スケジュールの全体](docs/ja/schedules.md) · [用語](docs/ja/schedule-terms.md)

## 導入

Python 3.11 以上を要する。

```bash
pip install operantkit-contingency-py
```

import 名は `contingency` である。Linux (x86_64、aarch64)・macOS・Windows (x86_64) には構築済みの wheel があり、それ以外では Rust を要する。[エンジンの詳細](docs/ja/rust-engine.md)

スケジュールのクラスの docstring は、判定を下す Rust の関数へのリンクを持つ。エディタの「定義へ移動」から、そこへ辿れる。[Python から Rust のソースへ](docs/ja/rust-engine.md#python-から-rust-のソースへ)

## 適合性の検査

仕様は実装から独立している。どの言語で書かれたスケジュールの実装も、同じ適合テストに照らして検査できる。

```bash
contingency-conformance run --only 'atomic/fr_*' -- python my_adapter.py
```

[検査の手順](docs/ja/conformance-checker.md)

## 境界

- 時間の精度を保証しない。精度は、時刻を与える側の時計と装置が定める。
- セッションの進行、装置の入出力、記録を扱わない。
- API は安定していない (alpha)。

## 位置

| 層 | パッケージ |
|---|---|
| 式の解析 | [contingency-dsl-py](https://github.com/OperantKit/contingency-dsl-py) |
| **強化の判定** | **contingency-py**、[contingency-rs](https://github.com/OperantKit/contingency-rs) |
| セッションの進行 | [session-runner](https://github.com/OperantKit/session-runner) |
| 装置の入出力 | [experiment-io](https://github.com/OperantKit/experiment-io) |
| 記録 | [session-recorder](https://github.com/OperantKit/session-recorder) |

これらを束ねた実験の実行には [operantkit-cli](https://github.com/OperantKit/operantkit-cli) を用いる。

## 文書

- [Schedule Protocol](docs/ja/protocol.md)
- [Swift 版との違い](docs/ja/swift-legacy-map.md#振る舞いの違い)
- [AI のコーディングエージェント向けの案内](AGENTS.md)
- [変更の手引き](CONTRIBUTING.md) · [issue tracker](https://github.com/OperantKit/contingency-py/issues)

## 参考文献

- Fleshler, M., & Hoffman, H. S. (1962). A progression for generating variable-interval schedules. *Journal of the Experimental Analysis of Behavior*, *5*(4), 529–530. https://doi.org/10.1901/jeab.1962.5-529

MIT ライセンス。[LICENSE](LICENSE)
