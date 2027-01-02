# スケジュール

:gb: [English](../en/schedules.md)

| 分野 | 内容 |
|---|---|
| 単一スケジュール | FR、VR、RR、FI、VI、RI、FT、VT、RT、CRF、EXT、リミテッドホールド |
| 複合スケジュール | 並立 (COD、固定比率の切替要件、方向別の COD つき)、並立連鎖、多元、混合、連鎖、連接、選択、連言、挿入、重畳、二次スケジュール |
| 分化強化と累進 | DRO (リセット型・瞬時型)、DRL、DRH、パーセンタイル、Lag (変動性の分化強化)、累進比率 (等差・等比・Richardson–Roberts)、調整、連動 |
| その他の手続き | タイムアウト、反応コスト、Sidman 型回避、弁別回避、逃避、見本合わせ (修正試行つき)、Go/No-Go |
| 値の生成 | Fleshler–Hoffman (Fleshler & Hoffman, 1962) と Hantula (1991) の変法 |

レスポンデント条件づけの手続きは `contingency.respondent` で扱います。[レスポンデントの試行の列 →](respondent.md)

## 種を固定した並立スケジュール

```python
from contingency_dsl import parse
from contingency_dsl.annotations import TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry
from contingency import ResponseEvent, from_dsl

registry = ExtensionRegistry.build(TemporalExtension())
source = '@algorithm("fleshler-hoffman", n=12, seed=42)\nConc(VI 30-s, VI 60-s, COD=2-s)'
schedule = from_dsl(parse(source, extensions=registry))

# 仮想被験体: 0.5 秒ごとに 1 反応、10 秒ごとにオペランダムを切り替え、10 分間。
reinforcers = {"c0": 0, "c1": 0}
for i in range(1, 1201):
    now = i * 0.5
    operandum = "c0" if (i // 20) % 2 == 0 else "c1"
    outcome = schedule.step(now, ResponseEvent(time=now, operandum=operandum))
    if outcome.reinforced:
        reinforcers[operandum] += 1
print(reinforcers)  # {'c0': 16, 'c1': 9} — 種を固定しているので毎回同じ
```

式に種が無いと、値はセッションごとに変わります。`from_dsl(ast, default_seed=S)` は、全体の外側に `@algorithm(seed=S)` を書いたときと同じ値を作ります。種を残しておけば、同じセッションの値を後から作り直せます。種が要る式かどうかは `contingency.bridge.draws_without_seed(ast)` で分かります。

並立スケジュールの成分は、書いた順に `c0`、`c1`、… と名付けられます。

**並立スケジュールは切り替え遅延 (COD) を扱います。** COD は、オペランダム (レバーやキー) を切り替えた直後に反応を強化しない時間のことです。設定済みの強化子は、そのオペランダムへの次の反応まで保持します。複数の成分の強化子が同じ step に重なったときは、失わずに 1 step に 1 つずつ渡します。

## 強化子の時間を間隔から除く

間隔は、直前の強化から計ります。餌を 4 秒提示するとき、その 4 秒は次の間隔に含まれます。除くには `clock_resume` を書きます。

```python
from contingency_dsl import parse
from contingency_dsl.annotations import StimulusExtension
from contingency_dsl.extensions import ExtensionRegistry
from contingency import ResponseEvent, from_dsl

registry = ExtensionRegistry.build(StimulusExtension())
source = """
@reinforcer("food", duration=4-s, clock_resume="post_consumption")
FI 5-s
"""
schedule = from_dsl(parse(source, extensions=registry))
print([t for t in range(30) if schedule.step(t, ResponseEvent(t)).reinforced])  # [5, 14, 23]
```

次の間隔は餌の提示が終わってから始まるので、強化の間は 5 秒ではなく 9 秒になります。

| `clock_resume` | 次の間隔を計り始める時点 |
|---|---|
| `"delivery"`、または書かない | 強化子を提示した時点 |
| `"post_consumption"` | 強化子が終わった時点 (提示から `duration` の後) |
| `"availability"` | 強化子が得られるようになった時点、つまり前の間隔の終わり (Cumming & Schoenfeld, 1958) |

- `FI`・`VI`・`FT`・`VT`・`RT` の `timing` と `reinforcer_duration` になります。`Mult`・`Mix` の中では、代わりに `Mult`・`Mix` が成分全部の時計を止めます。
- `Conc` では、強化子はその成分の時計だけを止めます。`@reinforcer` は、成分ごとに書くか、全体に 1 つ書きます。
- 時計を止められないスケジュール (`RI`・`DRO`・`DRL`・タイムアウト・`MTS` など) に書くとエラーになります。`Mult`・`Mix` が止めるときは使えます。
- ほかの複合スケジュールでは、各部分が 1 つの強化子を共有します。`@reinforcer` は複合スケジュールの全体に書きます。部分ごとに違うとエラーになります。

Cumming, W. W., & Schoenfeld, W. N. (1958). Behavior under extended exposure to a high-value fixed interval reinforcement schedule. *Journal of the Experimental Analysis of Behavior*, 1(3), 245-263. https://doi.org/10.1901/jeab.1958.1-245

## 多元スケジュールの成分が替わる時機

`Mult` と `Mix` の成分は、既定では強化のたびに替わります。そのため `Mult(FI 5-s, EXT)` は、消去に入ると戻りません。`@components` を付けると、時間で替わります。順は書いた順か、無作為 (`order="random"`) です。`clock_resume="post_consumption"` を付けると、強化子の時間を数えません。

```python
from contingency_dsl import parse
from contingency_dsl.annotations import StimulusExtension, TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry
from contingency import ResponseEvent, from_dsl

registry = ExtensionRegistry.build(StimulusExtension(), TemporalExtension())
source = """
@reinforcer("food", duration=4-s, clock_resume="post_consumption")
Mult(FI 5-s, EXT) @components(duration=10-s)
"""
schedule = from_dsl(parse(source, extensions=registry))

components = [schedule.step(t, ResponseEvent(t)).meta["current_component"] for t in range(45)]
print([t for t in range(1, 45) if components[t] != components[t - 1]])  # [14, 24, 42]
```

最初の成分は、10 秒と強化子の 4 秒で 14 秒続きます。消去には強化子が無いので 10 秒です。 2 回目の最初の成分には強化子が 2 回あり、18 秒続きます。

- `Mult(FI 5-s @reinforcer("food", duration=2-s, clock_resume="post_consumption"), ...)` と書くと、成分ごとに強化子の時間を決められます。一番近い `@reinforcer` に従います。
- 成分の時間が来たときに間隔が満ちていれば、次にその成分へ戻った最初の反応を強化します。
- `@components` が無くても、強化子の時間は除かれます。

`@components` のほかの設定と、暗期:

| 書き方 | 働き |
|---|---|
| `max_in_a_row=2` (`order="random"` のとき) | 同じ成分は続けて 2 回までしか出ません。 |
| `per_session=12` | 成分ごとに 12 回出します。無作為の順なら、戻さずに引きます。最後の回が終わると、どの成分も働かず、`meta` に `finished` が入ります。セッションを終えるのは呼び出し側です。`Mult`・`Mix` がスケジュールの全体であるときだけ使えます。 |
| `at_end="finish"` | 強化の遅延 (`Tand(VI 57-s, FT 3-s)` の `FT`) の途中で成分の時間が来たら、強化子が終わるまで成分を続けます。既定の `"cut"` ではその場で替わり、遅延の残りは次に戻ったときに進みます。 |
| `unobtained="cancel"` | 用意されたまま得られていない強化子を、成分の終わりに取り消します。既定の `"keep"` では、次に戻るまで取っておきます。 |
| `Mult(..., BO=20-s)` | 成分のあいだに 20 秒の暗期を入れます。その間は時計がすべて止まり、反応は効かず、`meta` に `blackout` が入ります。 |

強化子が用意されているかを答えられない成分 (二次スケジュールなど) があると、`at_end="finish"` と `unobtained="cancel"` は `ScheduleConfigError` になります。`at_end="finish"` は、時計を止めない `@reinforcer(duration=)` と一緒に書いたときも同じです。

次は Podlesnik ら (2006) の多元スケジュールです。餌の 2 秒は例です。

```python
from contingency_dsl import parse
from contingency_dsl.annotations import StimulusExtension, TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry
from contingency import from_dsl

registry = ExtensionRegistry.build(StimulusExtension(), TemporalExtension())
source = """
@reinforcer("food", duration=2-s, clock_resume="post_consumption")
Mult(VI 60-s, Tand(VI 59.5-s, FT 0.5-s), Tand(VI 57-s, FT 3-s), BO=20-s)
  @components(duration=60-s, order="random", max_in_a_row=2, per_session=12,
              at_end="finish", unobtained="keep")
"""
schedule = from_dsl(parse(source, extensions=registry))
print(schedule.blackout, schedule.per_session)  # 20.0 12
```

`Multiple` と `Mixed` のクラスでは、同じ設定を `component_duration`・`order`・`seed`・`reinforcer_duration`・`max_in_a_row`・`per_session`・`at_end`・`unobtained`・`blackout` で渡します。

Podlesnik, C. A., Jimenez-Gomez, C., Ward, R. D., & Shahan, T. A. (2006). Resistance to change of responding maintained by unsignaled delays to reinforcement: A response-bout analysis. *Journal of the Experimental Analysis of Behavior*, 85(3), 329-347. https://doi.org/10.1901/jeab.2006.47-05

## スケジュールの組み立て方

contingency-dsl の式からは `from_dsl` で、Python の呼び出しからは `ScheduleBuilder` かクラスで組み立てます。

```python
from contingency import Schedule, Observation, Reinforcer
from contingency.schedules import FR, VR, FI, VI, FT, VT, CRF, EXT, DRO
from contingency.schedules import Concurrent, Multiple, Chained, Tandem, Alternative
from contingency.builder import ScheduleBuilder
from contingency.bridge import from_dsl
```

`from_dsl` での式の扱い:

- **エンジンが読まない引数。** `Chain` に書いた `BO` などは、捨てずに `ScheduleConfigError` にします。`IRT` 以外を対象にした `Pctl` も同じです。
- **`MTS(..., correction=true)`** は、誤答した試行を ITI の後に正答するまで繰り返します。`correction=N` なら最大 `N` 回です。見本・比較刺激の並び・正解は変わりません。
- **`MTS(...) LH 10-s`** は、選択の制限時間を決めます。`MTS(..., LH=10-s)` と同じです。
- **`Lag n` と `Lag(n, length=k)`** は、`k` 個の反応の単位を、反応したオペランダムの並びで比べます。そのため、オペランダムが 1 つだけなら `n >= 1` の `Lag n` は 2 つ目の単位から強化しません。`reset()` は比べる相手の無い状態からセッションを始めるので、最初の単位は必ず強化されます。`new_session()` は直前の `n` 単位を残すので、セッションの最初の単位は前のセッションの最後の単位と比べられます (Page & Neuringer, 1985)。複合と包むスケジュールのクラスに `new_session()` はありません。それらの `RustSchedule` (`contingency.engine.from_spec`) で呼ぶと、中の Lag は reset されます。

## 並立連鎖

*初環*では、キーごとのスケジュールが、そのキーの*終環*への進入を用意します。片方の終環に入ると、もう片方のキーは消灯して働かなくなり、その計時も止まります。終環で餌が出ると、両方の初環に戻ります。選択は、初環での反応の割合で測ります。`ConcurrentChains` はこの手続きを動かします。次は Fantino (1969) の条件の 1 つで、初環は両方とも VI 120 秒、終環は VI 90 秒と VI 30 秒です。

```python
from contingency import ResponseEvent
from contingency.schedules import VI, Concurrent
from contingency.schedules.concurrent_chains import ConcurrentChains

schedule = ConcurrentChains(
    Concurrent({"left": VI(120, seed=1), "right": VI(120, seed=2)}),  # 初環
    {"left": VI(90, seed=3), "right": VI(30, seed=4)},  # 終環
    reinforcer_duration=4,
)

# 仮想被験体: 1 秒に 1 反応、点灯しているキーに交互に反応する。
initial = {"left": 0, "right": 0}
food = now = 0
while food < 40:
    now += 1
    key = schedule.operandum or ("left" if now % 2 else "right")
    outcome = schedule.step(now, ResponseEvent(now, key))
    initial[key] += outcome.meta["link"] == "initial"
    food += outcome.reinforced
print(initial)  # {'left': 1298, 'right': 1296}
```

この被験体は終環が何であっても交互に反応するので、選択の割合は .50 です。

- `meta["link"]` は、その step がどの環の中だったかです。`"initial"` (初環)、`"terminal"` (終環)、餌の間の `"reinforcer"` のどれかです。終環への進入を生んだ反応には `meta["entry"]` が付き、強化にはなりません。
- `schedule.link` と `schedule.operandum` は、step の後に働いている環とキーです。提示する刺激はこれで決めます。
- `Chained` を 2 本入れた `Concurrent` は別の手続きです。両方の連鎖が同時に終環に入れます。
- `Concurrent` の `cod` と `frco` は、終環への進入に効きます。罰子を出すスケジュールを環に入れると `ScheduleConfigError` になります。
- Fantino の装置は、決まった間隔の列をテープで使いました。`VI` は平均を受け取って自分で列を作るので、平均は原典と同じですが、間隔の列は違います。
- DSL の書き方・スケジュールの spec・適合 fixture はありません。

Fantino, E. (1969). Choice and rate of reinforcement. *Journal of the Experimental Analysis of Behavior*, 12(5), 723-730. https://doi.org/10.1901/jeab.1969.12-723

## 逆転学習

`ProbabilisticReversal` は、2 つの選択肢を離散試行で選ばせ、強化の確率 (既定は .8 と .2) をセッションの中で入れ替えるスケジュールです。確率の高い側が `criterion` 回 (既定 8) 続けて選ばれるたびに入れ替わります (Bari et al., 2010; Dalton et al., 2016; Verharen et al., 2020)。試行間間隔、選択の制限時間と無反応、タイムアウト、入れ替えの回数の上限 (任意)、`seed` を指定できます。contingency-rs だけで動き、`Outcome.meta` から選択、その試行で確率の高い側、基準までの連続数、入れ替えと無反応の回数が分かります。DSL にはこの手続きの書き方がありません。

## 装置

`contingency.hw` は `Apparatus` インタフェースと、仮想の装置、シリアル接続 (`pyserial` が必要)、別のプログラムとして動く装置 (ハードウェア・イン・ザ・ループ (HIL) 試験装置など) 向けの TCP 接続を持ちます。TCP 接続の `HilBridgeApparatus` は、contingency-rs の[装置との通信形式](https://github.com/OperantKit/contingency-rs/blob/main/docs/ja/apparatus-wire.md)で話します。スケジュールは Python が動かし、装置は反応を知らせて強化子を提示します。contingency-rs の `contingency-hil --port 7788 --operandum left --responses script.jsonl` は、機材を使わないそのような装置です。反応は台本のファイルから出し、台本が無ければ反応は出ません。反応の `time` は装置の時計の値なので、スケジュールには自分の時刻を渡します: `schedule.step(now, ResponseEvent(now, response.operandum))`。

## 乱数

- 種付きの fixture (VR・VI・VT・RR・RI・RT・見本合わせ・Go/No-Go) は Python の `random.Random(seed)` に合わせて固定されています。別の乱数生成器を使う実装は、これらと近似的にしか一致しません。
- 同じ種を与えると、エンジンが引く値は CPython 3.11・3.12・3.13・3.14 で、実行中の Python の `random.Random` と一致します (macOS arm64。`tests/test_running_python_rng.py`)。Python の公式文書が版をまたいで同じ列になると[約束している](https://docs.python.org/3/library/random.html#notes-on-reproducibility)のは、互換の種の与え方をした `random()` だけです。エンジンが同じく移植している `randrange`・`shuffle`・`expovariate`・`getrandbits` の一致は、このテストで確かめた範囲に限ります。

## 参考文献

- Fleshler, M., & Hoffman, H. S. (1962). A progression for generating variable-interval schedules. *Journal of the Experimental Analysis of Behavior*, 5(4), 529-530. https://doi.org/10.1901/jeab.1962.5-529
- Hantula, D. A. (1991). A simple BASIC program to generate values for variable-interval schedules of reinforcement. *Journal of Applied Behavior Analysis*, 24(4), 799-801. https://doi.org/10.1901/jaba.1991.24-799
