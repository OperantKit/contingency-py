# Conformance corpus

This directory contains cross-language fixtures that pin the exact
output of each schedule for a known event sequence. The fixtures are
the specification of the schedules. The engine, `contingency-rs`, loads
them, replays them on its own runtime and asserts the same observed
outcomes; this package's classes, which run on `contingency-rs`, are
checked against them too.

## Layout

```
conformance/
├── README.md
├── atomic/
│   ├── fr_basic.json
│   ├── crf_basic.json
│   ├── ext_basic.json
│   ├── fi_basic.json
│   ├── ft_basic.json
│   ├── limited_hold_fi.json
│   ├── vr_seeded_42.json
│   ├── vi_seeded_7.json
│   ├── vt_seeded_3.json
│   ├── rr_seeded_99.json
│   ├── ri_seeded_5.json
│   └── rt_seeded_11.json
├── compound/
│   ├── concurrent_cod.json
│   ├── concurrent_cod_tick.json
│   ├── concurrent_cod_directional.json
│   ├── concurrent_punish.json
│   ├── concurrent_cod_limited_hold.json
│   ├── concurrent_same_step.json
│   ├── concurrent_punish_same_step.json
│   ├── chained_fr2_fr3.json
│   ├── chained_fr2_fi5.json
│   ├── multiple_fr_fr.json
│   ├── multiple_component_duration.json
│   ├── multiple_reinforcer_duration.json
│   ├── multiple_limits_seeded_3.json
│   ├── mixed_random_order_seeded_7.json
│   ├── mixed_unobtained_cancel.json
│   ├── mixed_fr2_fr3.json
│   ├── tandem_fr_fr.json
│   ├── alternative_fr_ft.json
│   ├── conjunctive_fr3_fi5.json
│   ├── interpolate_fr2_ext.json
│   ├── overlay_fr2_fr3.json
│   └── second_order_fr2_fr3.json
├── wrapper/
│   ├── timeout_fi10_to5.json
│   ├── timeout_fr2_to3.json
│   └── response_cost_fr2.json
├── differential/
│   ├── dro_resetting.json
│   ├── dro_momentary.json
│   ├── drl_basic.json
│   ├── drh_basic.json
│   ├── percentile_irt_r75_w3.json
│   ├── percentile_irt_r28_w26_integer_index.json
│   └── percentile_irt_r29_w101_integer_index.json
├── progressive/
│   ├── pr_arithmetic.json
│   ├── interlocking_r4_t8.json
│   ├── interlocking_r10_t10_exact.json
│   └── adjusting_ratio_s2_max3.json
├── aversive/
│   ├── sidman_ssi5_rsi3.json
│   ├── discriminated_avoidance_w3_iti4.json
│   └── escape_trial3_iti2.json
└── trial/
    ├── mts_n2_seed7.json
    ├── gonogo_p05_seed1.json
    └── gonogo_miss_seed1.json
```

`respondent/` holds a separate corpus: the trial lists that Tier A respondent
(Pavlovian) expressions expand to. Its files have a different shape and the
schedule runner skips them; see
[docs/en/respondent-contract.md](../docs/en/respondent-contract.md).

`dsl/` holds another corpus, also skipped by the schedule runner: DSL programs
with the schedule spec that each one means. See
[DSL-to-spec cases](#dsl-to-spec-cases).

## Fixture schema

Each JSON file follows this shape:

```json
{
  "name": "string identifier",
  "description": "optional human-readable description",
  "schedule": {
    "type": "FR" | "VR" | "FI" | ... | "Concurrent" | ...,
    "params": { ... }
  },
  "steps": [
    {
      "now": <float>,
      "event": null | { "time": <float>, "operandum": "<string>" },
      "expect": {
        "reinforced": <bool>,
        "reinforcer": { "time": <float>, "magnitude": <float>, "label": "<string>" } | absent,
        "meta": { "<string>": <bool|int|str> } | absent
      }
    },
    ...
  ]
}
```

Rules:

- `"reinforcer"` is present iff `"reinforced": true`.
- `"meta"` is only serialised when non-empty. Its values are
  restricted to JSON primitives so Rust can consume them without a
  custom decoder.
- All floats are rounded to 9 decimal digits when written, to keep
  the corpus stable across platforms.

## Schedule spec vocabulary

Every `"schedule"` object's `"type"` maps to a constructor in
`contingency.schedules`. See the full mapping in
[`../src/contingency/conformance/spec.py`](../src/contingency/conformance/spec.py)
(function `build_schedule_from_spec`), used by both the generator and
the `replay-python` adapter. On the engine side, `contingency-rs` reads
the same objects with `spec::from_spec`.

Supported types:

- Atomic: `FR`, `VR`, `RR`, `FI`, `VI`, `RI`, `FT`, `VT`, `RT`,
  `CRF`, `EXT`.
- Wrappers: `LimitedHold`, `Timeout`, `ResponseCost`.
- Differential: `DRO`, `DRL`, `DRH`, `Percentile`.
- Compound: `Concurrent`, `Alternative`, `Conjunctive`, `Multiple`,
  `Mixed`, `Chained`, `Tandem`, `Interpolate`, `Overlay`, `SecondOrder`.
- Progressive: `ProgressiveRatio`, `InterlockingSchedule`,
  `AdjustingSchedule`.
- Aversive control: `Sidman`, `DiscriminatedAvoidance`, `Escape`.
  A shock is an output of the schedule (`"reinforced": true` with a
  negative `magnitude` and `"label": "SR-"`); the only inputs are
  responses and ticks.
- Trial-based: `MatchingToSample`, `GoNoGo`,
  `ProbabilisticReversal` (seeded). Comparison stimuli are operanda
  `choice_0` … `choice_{N-1}`; the two sides of `ProbabilisticReversal`
  are `choice_0` and `choice_1`.

`Concurrent` takes `components` (an object of operandum name to spec),
`cod` and `frco`, and two optional keys: `cod_directional`, an array of
`{"from": <operandum>, "to": <operandum>, "cod": <time>}` objects that
override `cod` for a changeover in that direction (a repeated pair is
rejected), and `punish`, an object of operandum name to the spec of a
punishment schedule run on that operandum's responses.

`meta.phase` means different things in the two groups. The aversive
schedules report the phase in which the step's event happened (an
avoidance step reports `warning`, an Escape `trial_end` reports
`shock`). The trial-based schedules report the phase after the step
(a step that resolves a trial reports `iti`).

## DSL-to-spec cases

Each file in `dsl/` holds cases of one of two shapes:

```json
{ "id": "conc_cod", "input": "Conc(VI30s, VI60s, COD=1s)", "spec": { "type": "Concurrent", "params": { ... } } }
{ "id": "pctl_latency", "input": "Pctl(latency, 50)", "error": "SpecUnrepresentable" }
```

`input` is a whole contingency-dsl program that passes the DSL's semantic
checks. An implementation parses it (the
`@algorithm` annotation included), substitutes its `let` bindings, and
translates the program, with its declarations (`LH`, `COD`, ...) and
`@algorithm` applied, to a spec. Times are written in seconds. The result
matches `spec` when:

- objects have the same keys, and the `components` object of a `Concurrent`
  keeps the order of its keys (`c10` comes after `c9`);
- a number written without a decimal point or exponent matches only an
  integer, any other number (`5.0`) only a float, within `1e-9`;
- an optional value that is absent is left out, not written as `null`.

`"error": "SpecUnrepresentable"` means the program parses but its schedule has
no spec form; in Python, `to_spec` raises `SpecUnrepresentableError`.

The cases cover every `type` of the spec vocabulary. The expected specs are
written by hand, not generated from `to_spec`, and
[`../tests/test_dsl_conformance.py`](../tests/test_dsl_conformance.py) checks
`to_spec` against them.

## Regenerate

The corpus is generated by:

```bash
cd apps/core/contingency-py
.venv/bin/python scripts/generate_conformance.py
```

The script uses `json.dump(..., indent=2, sort_keys=True)` so
re-running it with the same `contingency_core` yields byte-identical
output. The generator runs this package's classes, so the values come
from `contingency-rs`; a change in the regenerated corpus is a change
of the specification and needs a stated reason.
Cross-platform stability is enforced by rounding all observed floats
to 9 decimal digits.

## Python-side verification

[`../tests/test_conformance.py`](../tests/test_conformance.py) loads
every fixture under this directory and replays it through this
package's classes (on `contingency-rs`) to confirm that the wrapper
maps arguments, outcomes and meta as the fixtures say.
Run with:

```bash
.venv/bin/pytest -q tests/test_conformance.py
```

If a semantic change is intentionally introduced, regenerate the
corpus and commit the diff in the same change set.

## Index

[`../conformance-index.json`](../conformance-index.json) lists every
fixture with its `kind` (`deterministic` / `stochastic`), schedule
`type`, number of `steps`, and `sha256`. It is written by the generator
and shipped in the wheel as `contingency/conformance/index.json`. It is
kept outside this directory so harnesses that read every `*.json` here
as a fixture are not affected.

## Checking another implementation

The `contingency-conformance` command (installed with the package)
applies the rules below to any implementation: `check` compares
observed JSON files, `run -- CMD` pipes each fixture to an adapter
command. See the package README, section "Check your own
implementation against the fixtures".

## Rust-side consumption

`contingency-rs` builds each fixture's schedule with `spec::from_spec`
(`tests/conformance.rs`), loads each fixture, and asserts:

1. `outcome.reinforced == expect.reinforced`.
2. If reinforced, `outcome.reinforcer` matches `expect.reinforcer`
   field-by-field within a small float tolerance (`1e-9` is the
   value both packages use).
3. If `expect.meta` is present, every key/value pair matches the
   corresponding entries in `outcome.meta` (extra meta keys in the
   Rust outcome are tolerated; missing keys are a failure).

Stochastic fixtures (seeded VR, VI, VT, RR, RI, RT, MatchingToSample,
GoNoGo, ProbabilisticReversal) are pinned by a `random.Random(seed)` sequence (Mersenne
Twister, as in CPython). `contingency-rs` carries a port of that
generator, so it reproduces them bit for bit. An implementation in
another language that uses a different PRNG cannot, and should load
them as **trajectory templates**: the observed `reinforced` booleans
and reinforcer timestamps are the oracle, regardless of how its
internal sampling arrived at them.

To avoid PRNG mismatch altogether, a follow-up fixture schema
extension can serialise the observed per-step `requirement` values
(VI, VT, RT) and `sequence` pool (VR, VI, VT) directly into the
fixture. The current corpus does not do this; track that work as a
separate task if the Rust port needs it.
