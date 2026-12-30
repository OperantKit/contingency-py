# レスポンデントの試行の列

:gb: [English](../en/respondent.md)

`contingency.respondent.expand` は、Tier A のレスポンデントの式を 1 つ contingency-dsl の AST のノードとして受け取り、その試行の列を返します。各試行は `stage`・`cs`・`us`・`context`・`order`・`time` (試行の始めからの秒)・`iti_s` を持つ dict です。式が持たない値 (試行の数、乱数の種、CS と US のラベル) は設定から取ります。足りない値は既定値で埋めず、その名前を示す `RespondentUnresolvedError` になります。

```python
from contingency.respondent import expand

spec = {
    "type": "PairForwardDelay", "cs": "tone", "us": "shock",
    "isi": {"value": 10, "unit": "s"}, "cs_duration": {"value": 15, "unit": "s"},
}
trials = expand(spec, {"trials": 3})
print(len(trials), trials[0]["time"])
# 3 {'cs_on': 0.0, 'cs_off': 15.0, 'us_on': 10.0, 'us_off': None, 'gap': None}
```

Tier A を試行や段階をまたいで組み合わせた手続き (Tier B: 阻止、復元など) は、ここでは展開しません。拡張が `name`・`types`・`expand(spec, options, expand_nested)` を持つオブジェクトを用意し、プログラムが `RespondentRegistry.build(extension, ...)` を作ります。`registry.expand` は Tier A の型を contingency-rs に、Tier B の型をそれぞれの持ち主に渡し、持ち主は入れ子の式を `expand_nested` で展開します。拡張は Tier A の型を受け持てず、2 つの拡張が同じ型を受け持つこともできません。登録表が知らない型は `UnknownRespondentElementError` になります。各要素が何に展開されるかと、それを固定する `conformance/respondent/` の fixture は、[レスポンデントの実行の契約](respondent-contract.md) にあります。
