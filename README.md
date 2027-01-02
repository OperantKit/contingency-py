# contingency-py

:jp: [日本語版 README](README.ja.md)

**An executable specification of contingencies of reinforcement, and its Python interface.**

A schedule of reinforcement is a mapping from a sequence of responses to decisions to reinforce. This package defines that mapping as a conformance suite and provides it as Python values. The decisions are executed by [contingency-rs](https://github.com/OperantKit/contingency-rs).

<p align="center"><img src="https://raw.githubusercontent.com/OperantKit/contingency-py/main/docs/assets/schedules.png" width="820" alt="Decisions of FR 15, VR 15, FI 30-s, VI 30-s, DRL 3-s, and Alt(FR 20, FI 15-s) for one sequence of responses. The times of the reinforcers differ by schedule"></p>

<p align="center"><i>The decisions of six schedules for one sequence of responses. Blue dots are reinforcers, with their number at the right.</i></p>

## Components

| Element | Role |
|---|---|
| [Conformance suite](conformance/README.md) | Fixes the meaning of each schedule as pairs of an input sequence and its decisions, independent of any language. |
| `Schedule` | The contract, `step` and `reset`, that every schedule satisfies. |
| `from_dsl` | Maps a [contingency-dsl](https://github.com/OperantKit/contingency-dsl) syntax tree to a `Schedule`. |
| `contingency.envs` | Provides a `Schedule` as a [Gymnasium environment](docs/en/gymnasium.md). |
| `contingency.respondent` | Expands respondent conditioning procedures into [sequences of trials](docs/en/respondent.md). |

## Guarantees

- **Determinism.** A schedule with a fixed seed returns the same outcomes for the same sequence of inputs.
- **External time.** The package holds no clock. Time is an input, and experiments and simulations obey the same semantics.
- **Consistent input.** A time that runs backward, or a response time that differs from `now`, raises `ScheduleStateError`.
- **Explicit refusal.** A parameter that cannot be executed is never dropped in silence. `from_dsl` raises `ScheduleConfigError`.
- **Provenance of values.** VI and VR values follow the progression of Fleshler and Hoffman (1962).

The full contract is set out in the [Schedule Protocol](docs/en/protocol.md).

## Interface

```python
from contingency import ResponseEvent, from_dsl
from contingency_dsl import parse

schedule = from_dsl(parse("Alt(FR 20, FI 60-s)"))

outcomes = [schedule.step(t, ResponseEvent(t)) for t in range(1, 3601)]
print(sum(outcome.reinforced for outcome in outcomes))  # 180
print(outcomes[19].reinforcer)  # Reinforcer(time=20.0, magnitude=1.0, label='SR+')
```

Time that passes without a response is given as `step(now)`. A composition of schedules is itself a schedule, and nesting expressions leaves the contract unchanged.

| Family | Examples of expressions |
|---|---|
| Simple | `FR 5`, `VI 60-s`, `EXT` |
| Differential and progressive | `DRL 10-s`, `DRO 10-s`, `PR 5` |
| Compositions | `Conc(VI 30-s, VI 60-s, COD=2-s)`, `Chain(VI 30-s, FR 10)`, `Mult(FR 5, EXT)` |
| Aversive control | `Sidman(SSI=20-s, RSI=5-s)` |
| Discrete trials | `MTS(comparisons=3, consequence=CRF, ITI=5-s)` |

[All schedules](docs/en/schedules.md) · [Terms](docs/en/schedule-terms.md)

## Installation

Python 3.11 or newer is required.

```bash
pip install operantkit-contingency-py
```

The import name is `contingency`. Prebuilt wheels cover Linux (x86_64, aarch64), macOS, and Windows (x86_64). Other platforms need Rust. [The engine in detail](docs/en/rust-engine.md)

The docstring of a schedule class has a link to the Rust function that decides its steps, so "Go to Definition" in an editor leads to it. [From Python to the Rust source](docs/en/rust-engine.md#from-python-to-the-rust-source)

## Checking conformance

The specification stands apart from any implementation. An implementation in any language can be checked against the same suite.

```bash
contingency-conformance run --only 'atomic/fr_*' -- python my_adapter.py
```

[Procedure](docs/en/conformance-checker.md)

## Scope

- Timing accuracy is not guaranteed. It is set by the clock and the apparatus that supply the time.
- Running a session, device input and output, and recording lie outside this package.
- The API is not stable (alpha).

## Position

| Layer | Package |
|---|---|
| Parsing expressions | [contingency-dsl-py](https://github.com/OperantKit/contingency-dsl-py) |
| **Deciding reinforcement** | **contingency-py**, [contingency-rs](https://github.com/OperantKit/contingency-rs) |
| Running sessions | [session-runner](https://github.com/OperantKit/session-runner) |
| Device input and output | [experiment-io](https://github.com/OperantKit/experiment-io) |
| Recording | [session-recorder](https://github.com/OperantKit/session-recorder) |

To run an experiment with all of them, use [operantkit-cli](https://github.com/OperantKit/operantkit-cli).

## Documents

- [Schedule Protocol](docs/en/protocol.md)
- [Differences from the Swift original](docs/en/swift-legacy-map.md#differences-in-behavior)
- [Notes for AI coding agents](AGENTS.md)
- [Contributing](CONTRIBUTING.md) · [Issue tracker](https://github.com/OperantKit/contingency-py/issues)

## References

- Fleshler, M., & Hoffman, H. S. (1962). A progression for generating variable-interval schedules. *Journal of the Experimental Analysis of Behavior*, *5*(4), 529–530. https://doi.org/10.1901/jeab.1962.5-529

MIT License. [LICENSE](LICENSE)
