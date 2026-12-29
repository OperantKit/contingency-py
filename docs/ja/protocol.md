# Schedule Protocol — 言語非依存の契約

このドキュメントは、エンジン本体の `contingency-rs` と、それを Python の
クラスで包むこのパッケージが共有するスケジュールのインタフェースを
書く。ファミリ内のすべてのスケジュールがこれに準拠し、複合スケジュールは
この上に構成される。スケジュールが何をするかは
[`conformance/`](../../conformance/README.md) の適合テストの fixture が
仕様として定め、`contingency-rs` がそれを実行する。このパッケージの
クラスは `step` / `reset` を `contingency-rs` に渡す。

## Python 側の表面

- [src/contingency/interfaces.py](../../src/contingency/interfaces.py) — 
  `Schedule` Protocol。
- [src/contingency/entities.py](../../src/contingency/entities.py) — 
  Protocol 越しに受け渡される値オブジェクト。
- [src/contingency/errors.py](../../src/contingency/errors.py) — エラー
  分類体系。

## Schedule インターフェース

### Python

```python
@runtime_checkable
class Schedule(Protocol):
    def step(self, now: float, event: ResponseEvent | None = None) -> Outcome: ...
    def reset(self) -> None: ...
```

### Rust スケッチ

```rust
pub trait Schedule {
    fn step(&mut self, now: f64, event: Option<&ResponseEvent>) -> Outcome;
    fn reset(&mut self);
}
```

スケジュールは状態を持つため、可変借用が必要。内部可変性を必要とする
実装者 (例: `Box<dyn Schedule>` を保持するラッパ) は trait レベルで
`&mut self` を使用し、RNG / カウンタを private フィールドに保持する
こと。内部値へ再ディスパッチする専用の `Box<dyn Schedule>` 実装を
提供してもよい。

## 意味論的契約

### `step(now, event)`

1. **単調時間**。`now` は `>= last_now` でなければならない (ここで
   `last_now` は前回の呼び出しで渡された `now`。初回呼び出し前は
   未設定)。`now < last_now - 1e-9` の場合、スケジュールは
   `ScheduleStateError` を送出する。
2. **イベントタイムスタンプ整合性**。`event` が `None` でない場合、
   `|event.time - now| <= 1e-9`。そうでなければ `ScheduleStateError`
   を送出する。
3. **呼び出しごとに単一 Outcome**。ちょうど 1 つの `Outcome` が返る。
   前回のステップから経過した時間が複数のスケジュール間隔より大き
   くても、本ステップで発火する強化子は最大 1 つ (時間ベース・
   スケジュールは発火後に `now` で再アンカーする)。
4. **`event=None` で冪等**。純粋な tick が強化子を生成するかどうかは
   スケジュール・ファミリに依存する:
   - 比率スケジュール (FR, VR, RR): tick では決して強化しない。
   - 間隔スケジュール (FI, VI, RI): tick では決して強化しない。
   - 時間ベース・スケジュール (FT, VT, RT): スケジュールされた時間が
     経過した後の tick で強化する可能性がある。
   - 分化強化スケジュール (DRO): resetting バリアントは、間隔が
     反応の介入なしに経過した tick で強化する。momentary バリアント
     は間隔境界で強化する。
   - 複合 (Concurrent, Multiple, Chained, Tandem, Alternative): 
     いずれかの活性コンポーネントが強化する場合に限り tick で強化
     する可能性がある。
5. **強化子タイムスタンプ**。発生した `Reinforcer` はすべて
   `Reinforcer.time == now` を持つ。
6. **最初のステップでアンカー**。「アンカーからの経過時間」を追跡
   するスケジュール (FT, VT, RT, DRO) は、受信した最初の `now` で
   内部クロックをアンカーする。したがって最初のステップでは決して
   強化しない。例外は `Multiple`・`Chained`・`Tandem`・`Mixed` が入った
   コンポーネントで、時計は遷移の時刻から始まるため、
   時間が経っていれば最初のステップで強化する。

### `reset()`

スケジュールを構築直後の状態に戻す。

- RNG 状態が復元される:
  - シードを所有するスケジュール (VR, VI, VT) は元のシードから再度
    シードする。
  - `rng: random.Random` を渡されたスケジュール (RR, RI, RT) は構築
    時にそこから 63 bit の種を 1 つ引き (`rng.getrandbits(63)`)、その
    種から始め直す。
- カウンタはゼロに、シーケンス・カーソルは巻き戻り、シーケンス・
  プールはシード付きならビット同一に再生成される。
- `last_now` と時間アンカーは `None` (未設定) になる。
- 複合スケジュールは全コンポーネントに `reset()` を伝播し、続いて
  自身の記録をクリアする。

`reset()` は構成済みパラメータ (比率、平均、ステップ関数、コンポ
ーネントリスト、COD 値など) を **変更しない**。

### 状態の保存と復元 (`FR` と `VI`)

`FR` と `VI` には、`Schedule` プロトコルに無いメソッドが 2 つある。
`state()` は JSON の値だけの dict を返し (ステップの時刻が有限のとき)、`restore(state)` は、同じ引数で
構築した新しいインスタンスをその続きから動かす。残りのステップの結果は、
止めなかったスケジュールと同じになる。

```python
import json

from contingency import ResponseEvent
from contingency.schedules import VI

schedule = VI(30.0)
schedule.step(12.0, ResponseEvent(12.0))
saved = json.dumps(schedule.state())

resumed = VI(30.0)
resumed.restore(json.loads(saved))
event = ResponseEvent(95.0)
assert resumed.step(95.0, event) == schedule.step(95.0, event)
```

| キー | 値 |
|---|---|
| `spec` | スケジュールの spec。`VI` では、コンストラクタにシードを渡さなかった場合も、系列を引いているシードが入る。 |
| `steps` | 構築または最後の `reset()` 以降のステップ。tick は `[now, null]`、反応は `[now, [time, operandum]]`。 |
| `seed` | `VI` のみ。コンストラクタの `seed` 引数。渡していなければ `null`。 |

- `FR` のカウンタ、`VI` の系列・位置・RNG はエンジンの中にあり、dict には
  入らない。`restore` は `spec` から構築し直して `steps` をもう一度流すので、
  dict の大きさと `restore` にかかる時間は、最後の `reset()` 以降のステップ数に
  比例して増える。
- `restore` は、そのインスタンスがそれまでに進めたステップを置き換える。次の
  `now` は `steps` の最後の `now` 以上でなければならない。止まっていた間の時間は、
  呼び出し側の時計に含まれる分だけ数えられる。
- 別の種類のスケジュール、別のパラメータ (`VI` では別の `seed` 引数も)、形の
  合わない dict は `ScheduleConfigError` になり、インスタンスは変わらない。
- `contingency.engine` の `RustSchedule.state()` は別の物で、複合スケジュールの
  観測できる位置を返す。

## 値オブジェクト

4 つすべて不変。Rust 移植版は `#[derive(Clone, Debug, PartialEq)]`
を使用すべき。

### `ResponseEvent`

```python
@dataclass(frozen=True)
class ResponseEvent:
    time: float
    operandum: str = "main"
```

```rust
#[derive(Clone, Debug, PartialEq)]
pub struct ResponseEvent {
    pub time: f64,
    pub operandum: String,  // default "main"
}
```

- `operandum` は押された operandum (レバー、キー、ボタン) を識別
  する。`Concurrent` がイベントをルーティングするために使用する。
- デフォルト `"main"` は非複合スケジュールで使用される。複合
  スケジュールがルーティングに使用しない限り、値は検査されない。

### `Observation`

```python
@dataclass(frozen=True)
class Observation:
    time: float
    response_count: int = 0
```

```rust
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    pub time: f64,
    pub response_count: u64,  // default 0
}
```

Observation は現在ランタイム自身では使用されていないスナップ
ショット (将来の analyser フック用に保持)。

### `Reinforcer`

```python
@dataclass(frozen=True)
class Reinforcer:
    time: float
    magnitude: float = 1.0
    label: str = "SR+"
```

```rust
#[derive(Clone, Debug, PartialEq)]
pub struct Reinforcer {
    pub time: f64,
    pub magnitude: f64,   // default 1.0
    pub label: String,    // default "SR+"
}
```

- `magnitude` は量 (ペレット数、ml、ポイント) をエンコードする。
- 負の magnitude + `label="SR-"` で嫌悪制御をモデル化する。
- 本ライブラリのすべてのスケジュールは、実験用ラッパが上書きしない
  限り magnitude `1.0`、`label="SR+"` で強化子を発生させる。Rust
  もデフォルトを一致させること。

### `Outcome`

```python
@dataclass(frozen=True)
class Outcome:
    reinforced: bool = False
    reinforcer: Reinforcer | None = None
    meta: dict[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if self.reinforced and self.reinforcer is None:
            raise ValueError(...)
        if not self.reinforced and self.reinforcer is not None:
            raise ValueError(...)
```

```rust
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome {
    pub reinforced: bool,
    pub reinforcer: Option<Reinforcer>,
    pub meta: BTreeMap<String, MetaValue>,
}
```

**構築時に強制される不変条件**:
- `reinforced == true` ⟺ `reinforcer.is_some()`。

Rust 移植版はこれを強制する安全なコンストラクタのみを公開すべき
である。例:

```rust
impl Outcome {
    pub fn unreinforced() -> Self { ... }
    pub fn unreinforced_with_meta(meta: BTreeMap<String, MetaValue>) -> Self { ... }
    pub fn reinforced(r: Reinforcer) -> Self { ... }
    pub fn reinforced_with_meta(r: Reinforcer, meta: BTreeMap<String, MetaValue>) -> Self { ... }
}
```

`meta` は複合スケジュールがどのコンポーネントが発火したかを表面
に出すために使用される:

- `Concurrent`: 強化されるはずの反応が COD の内側に入ったときに
  `cod_suppressed: bool` と `operandum: str` を設定する。強化子は
  その operandum に保持され、COD 明けの最初の反応で渡される
  (`LimitedHold` では、ウィンドウが開いている間だけ)。その
  step で時間経過による強化子を返すときは、返す強化子が保持中のもの
  ではないので `cod_suppressed` だけを設定する。
- `Multiple` / `Chained`: 現在活性なコンポーネントの刺激ラベルを
  `current_component: str` に設定し、`Chained` の非終端リンク遷移時
  には `chain_transition: bool` を設定する。
- `Tandem`: `current_component: int` (活性リンクインデックス) を
  設定する。
- `Alternative`: `alternative_winner: "first" | "second"` を設定する。

言語横断 fixture のため、`meta` の値は JSON プリミティブ (bool, int,
string) に制限される。Rust もこれを反映すべき。

## エラー分類体系

### Python 階層

```
ContingencyError (base)
├── ScheduleConfigError (also ValueError)
├── ScheduleStateError (also RuntimeError)
└── HardwareError
    └── NotConnectedError (also RuntimeError)
```

### Rust スケッチ

```rust
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("schedule configuration error: {0}")]
    Config(String),

    #[error("schedule state error: {0}")]
    State(String),

    #[error("hardware error: {0}")]
    Hardware(String),

    #[error("not connected: {0}")]
    NotConnected(String),
}

pub type Result<T> = std::result::Result<T, Error>;
```

| Python クラス | Rust variant | 発生条件 |
|---|---|---|
| `ScheduleConfigError` | `Error::Config` | 不正なコンストラクタ引数 (負の比率、未知のコンビネータ、未サポート DSL ノード) |
| `ScheduleStateError` | `Error::State` | `step()` 契約違反 (非単調時間、event/now の不一致) |
| `HardwareError` | `Error::Hardware` | HAL I/O、トランスポート、設定、依存の欠如 |
| `NotConnectedError` | `Error::NotConnected` | `connect()` 前または `disconnect()` 後の HAL read/write |

`Schedule` trait の `step()` は `Result<Outcome>` (またはそれに相当
するもの) を返すべき。Rust コードはすべての状態違反で panic より
`Err` を優先すべき。

## 時間許容誤差

浮動小数点比較を統治する単一の定数:

```python
_TIME_TOL = 1e-9
```

適用箇所:

- 単調時間チェック: `now < last_now - 1e-9` で失敗。
- イベント/now マッチング: `|event.time - now| > 1e-9` で失敗。
- 経過時間チェック: `now - anchor + 1e-9 >= interval` で発火。
- スライディング・ウィンドウ eviction (DRH): `w[0] < cutoff - 1e-9`
  で eviction。
- LimitedHold 失効: `now > arm_time + hold + 1e-9` で失効。

Rust は単一の `const TIME_TOL: f64 = 1e-9;` を公開し、同一に適用
すべき。これは conformance コーパスにとって load-bearing (負荷を
支える) である。

## スレッディング・モデル

Python のクラスはスレッドセーフでは **ない**。呼び出し側はスケジュール
ごとにアクセスを直列化することが期待される。Rust のエンジンは自明に
`Send` にできるが、明示的な同期なしでは `Sync` にすべきでない — 
trait の `&mut self` 規約に従い、借用チェッカに単一スレッドアクセス
を強制させること。
