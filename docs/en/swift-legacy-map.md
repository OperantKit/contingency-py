# Swift legacy source map

Reference table mapping each `contingency-py` schedule to the original
Swift source in the archived upstream `OperantKit` Swift package.
Paths below are relative to that Swift package's repository root.

| Schedule | Swift file | Lines | Notes |
|---|---|---|---|
| FR | `Sources/Common/Schedules/FR.swift` | 21-24 | Predicate `numOfResponses >= value`. |
| CRF | `Sources/Common/Schedules/CRF.swift` | 18-20 | Delegates to `fixedRatio(1)`. |
| VR | `Sources/Common/Schedules/VR.swift` | 16-26 | Delegates to `FR` with a runtime-sampled value. |
| RR | `Sources/Common/Schedules/RR.swift` | 16-26 | Delegates to `FR` (legacy treated RR structurally as FR). |
| FI | `Sources/Common/Schedules/FI.swift` | 14-17 | Predicate `numOfResponses > previous && fixedTime(value)`. |
| VI | `Sources/Common/Schedules/VI.swift` | 18-30 | Delegates to `FI`. |
| RI | `Sources/Common/Schedules/RI.swift` | 18-30 | Delegates to `FI`; exponential sampling was external. |
| FT | `Sources/Common/Schedules/FT.swift` | 15-17 | Predicate `milliseconds >= value`. |
| VT | `Sources/Common/Schedules/VT.swift` | 18-30 | Delegates to `FT`. |
| RT | `Sources/Common/Schedules/RT.swift` | 18-30 | Delegates to `FT`. |
| EXT | `Sources/Common/Schedules/EXT.swift` | 16-18 | Always returns `false`. |
| Fleshler-Hoffman | `Sources/Common/Helpers/FleshlerHoffman.swift` | 11-95 | `generatedInterval` (15-52) and `generatedRatio` (55-95); Hantula variant 100-129. |
| Concurrent | — | — | No legacy source; new in `contingency-py`. |
| Alternative | — | — | No legacy source. |
| Multiple / Chained / Tandem | — | — | No legacy source. |
| LimitedHold | — | — | No legacy source. |
| DRO / DRL / DRH | — | — | No legacy source. |
| ProgressiveRatio | — | — | No legacy source. |

## Semantic-equivalence notes

- The Swift package used a reactive (RxSwift) pipeline with a
  `ResponseEntity` carrying `(numOfResponses, milliseconds)`. Each
  schedule was a pure predicate over that entity; state was owned by
  the surrounding stream combinators.
- `contingency-py` inverts the state ownership: each schedule is a
  stateful object driven by explicit `step(now, event)` calls. The
  predicates are preserved (see `FR >= value`, `FI > previous &&
  elapsed >= interval`, `FT elapsed >= value`) but the surrounding
  anchor / counter / sequence state is now internal.
- Random-family schedules (RR, RI, RT) in the Swift source delegated
  to their Fixed counterparts with externally supplied variable values.
  The Python port makes the random sampling explicit and internal
  (`Random.random()` for RR, `Random.expovariate` for RI and RT).
- The Fleshler-Hoffman Swift implementation worked in integer
  milliseconds. The Python port is unit-agnostic (floats on a
  caller-declared clock) and uses `math.fsum` for numerical stability.

## Differences in behavior

This package ports the Swift library [OperantKit](https://github.com/YutoMizutani/OperantKit). `tests/test_legacy_swift_parity.py` builds the Swift original from a local checkout and runs it through the conformance fixtures with a small driver (`tools/legacy-swift/`). It needs a Swift toolchain and is skipped unless the checkout is given:

```bash
OPERANTKIT_LEGACY_DIR=/path/to/OperantKit .venv/bin/pytest -q tests/test_legacy_swift_parity.py
```

The Swift original has FR, CRF, EXT, FI, FT, VI, VR, VT, Alternative and Concurrent (without a changeover delay); its random number generator cannot be seeded, so for VI, VR and VT the test injects the value list this package draws. FR, CRF, EXT, FI and FT match the fixtures step for step. Known differences:

- **VI, VR, VT**: the Swift original repeats the first value of its list. `Parameter.nextOrder()` is not `mutating`, so the position in the list never advances. With that one function made `mutating` (`tools/legacy-swift/nextorder-control.patch`, applied only to a scratch copy), all three fixtures match exactly.
- **Alternative(FR 5, FT 10 s)**: after FR reinforces at 5 s, Swift times the next FT interval from the reinforcement (5 s) and reinforces at 15 s; this package restarts FT at the next step (6 s).
- **Hantula (1991) generator**: when the smallest value rounds to 0 (for example `v = 10, n = 12`, the case tested), Swift's `hantula1991` keeps the 0; `generate_intervals_hantula1991` replaces it with 1, so its sum is 1 higher.
- **Fleshler-Hoffman generators** (checked for VR 5 with `n = 12` and VI `(10, 12)`, `(60, 20)`, `(30000, 12)`): the ratio lists agree as multisets. Swift places rounding surplus at a random position, so other parameters can give different multisets. Swift's interval generator returns integers: the rounded Fleshler-Hoffman progression with the rounding remnant added to one element at a random position, whereas `generate_intervals` keeps floats.

These are recorded, not fixed: neither implementation is changed to match the other.
