# Respondent trial lists

:jp: [日本語版](../ja/respondent.md)

`contingency.respondent.expand` takes one Tier A respondent expression as a contingency-dsl AST node and returns its trials, each a dict of `stage`, `cs`, `us`, `context`, `order`, `time` (seconds from the trial start) and `iti_s`. Values the expression does not carry — the number of trials, the seed, the CS and US labels — come from the options; a missing one raises `RespondentUnresolvedError` naming it instead of being filled with a default.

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

Procedures built from Tier A across trials or phases (Tier B: blocking, renewal and the rest) are not expanded here. An extension supplies an object with `name`, `types` and `expand(spec, options, expand_nested)`, and the program builds `RespondentRegistry.build(extension, ...)`; `registry.expand` sends Tier A types to contingency-rs and each Tier B type to its owner, which expands its nested expressions through `expand_nested`. An expansion cannot claim a Tier A type, two expansions cannot claim the same type, and a type the registry does not know raises `UnknownRespondentElementError`. What each element expands to, and the corpus in `conformance/respondent/` that pins it, are in the [respondent execution contract](respondent-contract.md).
