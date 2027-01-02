# Rust のエンジンの wheel (`contingency_core`)

:gb: [English](../en/rust-engine.md)

スケジュールのクラスは、拡張モジュール `contingency_core` (contingency-rs のエンジン) で動きます。pip が依存 [`operantkit-contingency-core`](https://pypi.org/project/operantkit-contingency-core/) として一緒に入れます。Linux x86_64 と aarch64 (manylinux2014)・macOS x86_64 と arm64・Windows x86_64 には wheel があり、Rust は要りません。それ以外の環境では pip がソースから作るので、Rust が要ります。モジュールが無いと、スケジュールのクラスを作るときに、入れ方を示す `ScheduleConfigError` になります。`import contingency`・DSL のプログラムの解析・`to_spec` はモジュールが無くても動きます。

## 作り方と動き方

`core/` は、contingency-rs のエンジンを PyO3 で包んだ拡張モジュール `contingency_core` を、[maturin](https://www.maturin.rs/) で別の wheel として作ります。crate は contingency-rs を GitHub から `core/Cargo.toml` に書いた commit で取り込み、path 依存は使いません。このモジュールを入れると、`from_dsl(ast, engine="rust")` と `contingency.engine.from_spec(spec)` がスケジュールを contingency-rs で動かし、このパッケージの `Outcome` と例外で返します。`from_dsl` の既定は `engine="python"` のままで、`contingency.schedules` のクラス (`FR`・`Concurrent` など) を返します。モジュールを入れると、Rust のエンジンで動かせるクラスは `step` / `reset` を contingency-rs に渡します (クラスと例外は下を参照。どちらで動いているかはインスタンスの `engine` で分かります)。戻り値の型はモジュールの有無で変わりません。`engine="rust"` は spec から作った素の `contingency.engine.RustSchedule` を返します。wheel は、このパッケージの依存 `operantkit-contingency-core` として公開しています。contingency-rs の別の commit を試すときは、下のとおり `core/` で作ってください。Rust のエンジンの `Outcome.meta` には、値が `None` になるキーが入りません。spec に書けない DSL のプログラムは `SpecUnrepresentableError` になります。`tests/test_engine_rust.py` は、適合テストの fixture を Rust のエンジンで再生し、DSL のプログラムで 2 つのエンジンを比べます (モジュールが無ければ skip)。

このモジュールを入れると、単一スケジュールのクラス `FR`・`CRF`・`VR`・`RR`・`FI`・`VI`・`RI`・`LimitedHold`・`FT`・`VT`・`RT`・`DeltaP`・`EXT`・`DRO`・`DRL`・`DRH`・`ProgressiveRatio`・`Lag` も contingency-rs で動きます。構築子は引数を検査して公開の属性を Python で持ち、`step` / `reset` を Rust のエンジンに渡します。スケジュールのクラスにはモジュールが要ります。無いとき、またはスケジュールが `Schedule.state()` を持たない古い版のときは、構築子が入れ方を示す `ScheduleConfigError` を出します。どちらで動いているかはインスタンスの `engine` (`"rust"` か `"python"`) で分かります。`FR`・`CRF`・`VR`・`RR`・`FI`・`VI`・`RI`・`FT`・`VT`・`RT`・`DeltaP`・`EXT`・`DRO`・`DRL`・`DRH`・`Lag` には Python の実装がありません。`DeltaP(interval, p_r, p_nor, seed=None)` は Hammond (1980) の反応と強化子の随伴性で、長さ `interval` の周期の終わりごとに、周期の中に反応があれば確率 `p_r`、無ければ確率 `p_nor` で強化します。`Alternative`・`Conjunctive` の成分にすると、複合の強化のたびに reset されるので、`RT`・`VT` の成分と同じく乱数の列が最初から引き直されます。呼び出し側の `rng` を渡した `RR` / `RI` / `RT` は、構築のときに `rng` から 63 bit の seed を 1 つ引き (`rng.getrandbits(63)`)、その seed で Rust のエンジンで動きます。`seed=s` は、Python で動いていたときの `rng=random.Random(s)` と同じ列を引きます。`arithmetic`・`geometric`・`richardson_roberts` で作った `step_fn` の `ProgressiveRatio` は Rust のエンジンで動きます (`geometric` は `round` と同じく .5 を偶数側へ丸めます。`geometric(1, 2.5)` の要求は 1・2・6・16)。ほかの `step_fn` の `ProgressiveRatio` は Python で動きます。`LimitedHold` が受け取るのは `FI`・`VI`・`RI` だけで、ほかの内側のスケジュールは `ScheduleConfigError` になります。Rust のエンジンが受け取れない引数 (整数の幅を超える整数・無限大の時間・負の `seed`) は `ScheduleConfigError` になります。`LimitedHold` は内側のスケジュールの引数から Rust の写しを自分で作るので、内側のオブジェクトを別に step しても影響しません。Rust のエンジンで動くスケジュールを `copy.deepcopy` すると、最後の `reset` 以降の step を再生します。

複合スケジュールのクラス `Multiple`・`Chained`・`Tandem`・`Mixed`・`Concurrent`・`Alternative`・`Conjunctive`・`Overlay`・`Interpolate`・`SecondOrder`・`Timeout`・`ResponseCost` には Python の実装がありません。contingency-rs でだけ動き、`engine` は常に `"rust"` です。複合は成分 (`Concurrent` では罰の schedule も) の spec から自分の spec を組むので、contingency-rs で動く成分だけを受け取ります。Python で動く成分 (`Schedule` を満たす自作のオブジェクトや、自作の step 関数の `ProgressiveRatio` など) は `ScheduleConfigError` になります。最後の reset 以降に step した成分 (包む前に reset してください) と、1 つの複合に 2 回渡した同じオブジェクト (使う場所ごとに別のオブジェクトを作ってください) も同じです。`active_index`・`current_stimulus`・`is_terminal`・`unit_completions`・`in_timeout`・`balance` は Rust のエンジン (`Schedule.state()`) から読みます。`state()` の無い `contingency_core` では、これらの属性を持つ複合を作るときに `ScheduleConfigError` になります。複合は成分の Rust の写しを自分で持つので、成分のオブジェクトを別に step しても影響せず、複合の `step` で成分のオブジェクトは進みません。`reset` は成分のオブジェクトを reset してから写しを作り直すので、seed の無い VR・VI・VT の成分は新しい列を引きます。1 つの成分のオブジェクトを 2 つの複合で共有した場合は検出しません。複合はそれぞれ自分の写しを進めます。成分のオブジェクトを返す属性 (`components`・`first`・`base`・`unit` など) は、複合が進めた状態ではなく作ったときの状態を示します。`Concurrent` の 2 つの成分が同じ tick で強化子を出したときは、`components` に書いた順で先の成分が勝ちます (Rust のエンジンはその順を保ちます)。`PhasedConcurrent` は、段階ごとの `Concurrent` の切り替えを Python で行い、各段階は contingency-rs で動きます。

残りのクラス `Sidman`・`DiscriminatedAvoidance`・`Escape`・`AdjustingSchedule`・`InterlockingSchedule`・`Percentile`・`MatchingToSample`・`GoNoGo` も同じ形で contingency-rs で動きます。変わっていく属性 (`next_shock_time`・`phase`・`current_value`・`response_count`・`current_requirement()`・`samples`・`trial_index`・`correct_operandum`・`current_trial_type`・`current_comparisons`・`is_probe_trial`・`current_is_go`) は `Schedule.state()` から読むので、これらの `state()` を持たない `contingency_core` では `ScheduleConfigError` になります。`MatchingToSample` の修正試行・`GoNoGo` の誤りのタイムアウト・`Concurrent` の切り替え反応の罰を使うときに、それを持たない版でも同じです。IRT 以外を対象にした `Percentile` は Python で動きます。`MatchingToSample` と `GoNoGo` には Python の実装がなく、`engine` は常に `"rust"` です。複合と同じく、contingency-rs で動く結果の schedule だけを受け取ります。Python で動く結果の schedule、最後の reset 以降に step したもの、同じオブジェクトを 2 回渡したものは `ScheduleConfigError` になります。Rust のエンジンは結果の schedule の写しを自分で持つので、結果の schedule のオブジェクトは step されず、結果の schedule の `Outcome.meta` は試行の meta に写されません。`seed` が無ければ構築時に引いた seed を Rust のエンジンに渡し、`reset` のたびに新しい seed を引きます。`Outcome.meta` は Python の形のままです: `trial_outcome` の鍵は常にあり、試行の種類を持つ試行が名前のある比較刺激なしに終わったときの `choice` は `None`、`comparisons` は tuple です。

```bash
cd core
maturin build --release            # rustc の host が Python と違うときは --target aarch64-apple-darwin を付ける
python -m pip install --force-reinstall target/wheels/operantkit_contingency_core-*.whl
python -c "import contingency_core; print(len(contingency_core.SPEC_TYPES))"
python -m pytest tests/test_engine_rust.py
```

## Python から Rust のソースへ

スケジュールのクラスは引数を検査し、step のたびの判定を Rust のエンジンに任せます。判定の中身を読むときは、エディタの「定義へ移動」で辿れます。

- `FI` などのスケジュールのクラスで使うと、クラスの定義が開きます。docstring の `Decided in Rust (FI):` の行が、`FI` の判定をする GitHub 上の関数へのリンクです。
- `contingency_core` の名前で使うと、wheel に入っている型の定義 `contingency_core.pyi` が開きます。`Rust source:` はその名前の定義へのリンクです。`from_spec` の docstring には、spec の型ごとに、判定をする関数の一覧があります。mypy や Pyright などの型の検査器も、同じファイルを読みます。

リンクの先は、contingency-rs の最新版ではなく、`core/Cargo.toml` が指す commit です。

リンクは `scripts/core_links.py` が書きます。`core/Cargo.toml` の `rev` を変えたら、その commit を持つ contingency-rs の clone を渡して実行してください。

```bash
python scripts/core_links.py ../contingency-rs           # リンクを書き直す
python scripts/core_links.py --check ../contingency-rs   # 比べるだけ (CI と同じ)
```

名前が Rust のソースに見つからなければ止まります。型の定義が Rust の関数の型と違えば、違う所を表示します。リンクの commit が `rev` と違う間は `pytest` が失敗します。名前や spec の型を足したときは、`core/contingency_core.pyi` に書き足し、`Rust source:` か `Decided in Rust (型の名前):` の行をリンクなしで置いてから実行します。CI では、mypy の `stubtest` で、型の定義と組み上がったモジュールの照合もします。

## 試験用に版を固定する

テストと Gymnasium の依存を固定版で入れるときは、clone した中で `pip install -c requirements.lock -e ".[test,gym]"` を実行します。`requirements.lock` は OperantKit のパッケージの版を固定しません。

## 参考文献

- Hammond, L. J. (1980). The effect of contingency upon the appetitive conditioning of free-operant behavior. *Journal of the Experimental Analysis of Behavior*, 34(3), 297-304. https://doi.org/10.1901/jeab.1980.34-297
