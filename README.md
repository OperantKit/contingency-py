# contingency-py

:jp: [日本語版 README](README.ja.md)

contingency-py is a Python library for the contingencies of a behavior experiment: for an operant schedule, such as `FR 5`, `VI 60-s`, or `Conc(VI 30-s, VI 60-s, COD=2-s)`, it decides when a reinforcer is delivered as responses happen; for a respondent (Pavlovian) procedure in the DSL's Tier A, such as `Pair.ForwardDelay(tone, shock, isi=10-s, cs_duration=15-s)`, it lists the trials — which CS, which US, and when. Use it in a chamber program, a simulation, a teaching demo, or as a reference to test another implementation against. It is the Python package of the [OperantKit](https://github.com/OperantKit) schedule engine: the schedules run on [contingency-rs](https://github.com/OperantKit/contingency-rs), the engine, and this package wraps them in Python classes and builds them from contingency-dsl; running a whole session (start and stop criteria, logging) is done by [session-runner](https://github.com/OperantKit/session-runner) on top of it.

- **Variable schedules use the Fleshler–Hoffman (1962) progression,** with the number of values and the seed under your control, so a session can be replayed exactly.
- **Concurrent schedules handle the changeover delay (COD)** — the time after a switch between operanda (levers, keys) during which no response is reinforced — and hold an arranged reinforcer until the next response on its operandum. When reinforcers of several components fall on the same step, they are delivered one per step instead of being lost.
- **Conformance fixtures in `conformance/` pin the outcome of each schedule** for a known response sequence. They are the specification: contingency-rs and this package's classes are both checked against them, and you can check your own implementation against them.

[Schedule terms](docs/en/schedule-terms.md) explains these points (COD, the Fleshler–Hoffman progression, DRL and interresponse time, resetting DRO, when a VI interval starts) in a few sentences each. Notes for AI coding agents, including a comparison with schedule code written by AI assistants, are in [AGENTS.md](AGENTS.md).

## Installation


Python 3.11 or newer. Install from PyPI. The distribution is named `operantkit-contingency-py`; the import name is `contingency`. Its parser, [contingency-dsl-py](https://github.com/OperantKit/contingency-dsl-py), is installed with it:

```bash
pip install operantkit-contingency-py
pip install gymnasium numpy     # optional: only for the Gymnasium environments
```

To install the test and Gymnasium dependencies at fixed versions, run `pip install -c requirements.lock -e ".[test,gym]"` in a clone; `requirements.lock` does not pin the OperantKit packages.

The schedule classes run on the `contingency_core` extension module (the contingency-rs engine), which pip installs as the dependency [`operantkit-contingency-core`](https://pypi.org/project/operantkit-contingency-core/). It has wheels for Linux x86_64 and aarch64 (manylinux2014), macOS x86_64 and arm64, and Windows x86_64, so no Rust toolchain is needed there; on another platform pip builds it from source, which needs Rust. Without the module, building a schedule class raises `ScheduleConfigError` that says how to install it; `import contingency`, parsing a DSL program and `to_spec` work without it.

## Example

Write the schedule as a [contingency-dsl](https://github.com/OperantKit/contingency-dsl) expression, compile it with `from_dsl`, and feed it responses:

```python
from contingency_dsl import parse
from contingency_dsl.annotations import TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry
from contingency import ResponseEvent, from_dsl

registry = ExtensionRegistry.build(TemporalExtension())
source = '@algorithm("fleshler-hoffman", n=12, seed=42)\nConc(VI30s, VI60s, COD=2s)'
schedule = from_dsl(parse(source, extensions=registry))

# Simulated subject: one response every 0.5 s, switching operanda every 10 s, for 10 min.
reinforcers = {"c0": 0, "c1": 0}
for i in range(1, 1201):
    now = i * 0.5
    operandum = "c0" if (i // 20) % 2 == 0 else "c1"
    outcome = schedule.step(now, ResponseEvent(time=now, operandum=operandum))
    if outcome.reinforced:
        reinforcers[operandum] += 1
print(reinforcers)  # {'c0': 16, 'c1': 9} — the same on every run (seeded)
```

The components of a concurrent schedule are named `c0`, `c1`, … in the order they are written.

## What is included

| Area | Contents |
|---|---|
| Simple schedules | FR, VR, RR, FI, VI, RI, FT, VT, RT, CRF, EXT, limited hold |
| Compound schedules | Concurrent (with COD, fixed-ratio changeover, direction-specific COD), Multiple, Mixed, Chained, Tandem, Alternative, Conjunctive, Interpolate, Overlay, second-order |
| Differential and progressive | DRO (resetting, momentary), DRL, DRH, percentile, Lag (variability), progressive ratio (arithmetic, geometric, Richardson–Roberts), adjusting, interlocking |
| Other procedures | Timeout, response cost, Sidman avoidance, discriminated avoidance, escape, matching-to-sample (with correction trials), go/no-go |
| Value generators | Fleshler–Hoffman (Fleshler & Hoffman, 1962) and the Hantula (1991) variant |
| Building schedules | `contingency.bridge.from_dsl` (from a contingency-dsl expression; combinator parameters the runtime does not read, such as `BO` greater than zero, raise `ScheduleConfigError` instead of being dropped, as does `Pctl` with a target other than `IRT`; `MTS(..., correction=true)` repeats an incorrect trial after the ITI until it is answered correctly and `correction=N` at most `N` times, with the same sample, comparison positions and correct operandum; `Lag n` and `Lag(n, length=k)` compare units of `k` responses by the operanda they were emitted on, so on a single operandum a `Lag n` with `n >= 1` stops reinforcing from the second unit on; a postfix `LH` on `MTS`, as in `MTS(...) LH10s`, is the choice window, the same as `MTS(..., LH=10s)`), `contingency.builder.ScheduleBuilder` (from Python calls) |
| Respondent procedures (`contingency.respondent`) | `expand` lists the trials of a Tier A expression of the DSL's respondent layer (pairings, extinction, CS-alone and US-alone, contingency and truly random control, explicitly unpaired, compound and serial CSs, ITI, differential conditioning) on contingency-rs; `RespondentRegistry` adds the Tier B procedures of an extension, per program |
| Hardware abstraction layer (`contingency.hw`) | An `Apparatus` interface with a virtual backend, a serial backend (needs `pyserial`), and a TCP backend for a hardware-in-the-loop (HIL) test rig |
| Conformance | JSON fixtures in `conformance/` and the `contingency-conformance` command |
| Gymnasium | `contingency.envs.ScheduleEnv` and six registered environments (optional) |

```python
from contingency import Schedule, Observation, Reinforcer
from contingency.schedules import FR, VR, FI, VI, FT, VT, CRF, EXT, DRO
from contingency.schedules import Concurrent, Multiple, Chained, Tandem, Alternative
from contingency.builder import ScheduleBuilder
from contingency.bridge import from_dsl
```

### Check your own implementation against the fixtures

The `contingency-conformance` command checks any schedule implementation, in any language, against the fixtures. Your program reads a fixture as JSON and writes back which steps were reinforced:

```bash
contingency-conformance list                    # fixtures, kind, schedule type, steps
contingency-conformance run --only 'atomic/fr_*' -- python my_adapter.py
```

The JSON format, a complete adapter, and how seeded fixtures are judged are in [Checking your own implementation against the fixtures](docs/en/conformance-checker.md).

### Respondent trial lists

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

Procedures built from Tier A across trials or phases (Tier B: blocking, renewal and the rest) are not expanded here. An extension supplies an object with `name`, `types` and `expand(spec, options, expand_nested)`, and the program builds `RespondentRegistry.build(extension, ...)`; `registry.expand` sends Tier A types to contingency-rs and each Tier B type to its owner, which expands its nested expressions through `expand_nested`. An expansion cannot claim a Tier A type, two expansions cannot claim the same type, and a type the registry does not know raises `UnknownRespondentElementError`. What each element expands to, and the corpus in `conformance/respondent/` that pins it, are in the [respondent execution contract](docs/en/respondent-contract.md).

### Gymnasium environments

`contingency.envs.ScheduleEnv` runs any `Schedule` as a free-operant session for reinforcement-learning agents. Each step advances the clock by `dt` (default 1); action `0` withholds responding and action `i` emits one response on the `i`-th operandum. The `reward` value returned by `step` is the reinforcer's magnitude, minus `response_cost` (default 0) on every step with a response. The observation holds only what a subject could know: time and responses since the last reinforcer, whether the last step was reinforced, and the last operandum responded on. Six IDs are registered on import: `contingency/FR-v0` (`n`), `contingency/FI-v0` (`interval`), `contingency/ConcVIVI-v0` (`mean_left`, `mean_right`, `cod`; operanda `left` and `right`), `contingency/ConcPhases-v0` (`phases`, `cod`), `contingency/SidmanAvoidance-v0` (`rs`, `ss`, `shock_magnitude`) and `contingency/PunishedVI-v0` (`mean`, `punishment`, `ratio`).

`ConcPhases-v0` runs phases one after another in one session, for procedures such as resurgence. Each phase is `(left, right, steps)`: the VI mean in seconds on each operandum (`None` = extinction) and the number of steps it lasts. The default is VI 15 s on `left` for 18000 steps, then `left` in extinction with VI 15 s on `right` for 12000 steps, then both in extinction for 3000 steps. The phase is not in the observation; `info["phase"]` and `info["phase_step"]` report it, and the episode terminates when the last phase ends.

`SidmanAvoidance-v0` and `PunishedVI-v0` are for aversive control. In `SidmanAvoidance-v0` (free-operant avoidance), a shock comes every `ss` seconds while the subject does not respond, and each response postpones the next shock to `rs` seconds after it; a shock step has reward `-shock_magnitude`. In `PunishedVI-v0`, VI `mean` delivers reinforcers of magnitude 1 and every `ratio`-th response is punished with reward `-punishment` (`punishment=0` leaves VI alone). With `ratio=1` the reward signal is the same as VI with `response_cost=punishment`; the difference is that punishers are counted. In both, shocks and punishers are counted in `info["n_shock"]`, not in `info["n_sr"]`, and do not reset the time and responses since the last reinforcer. The observation adds `time_since_response`, `time_since_shock` and `responses_since_shock`.

```python
import gymnasium as gym
import contingency.envs  # registers contingency/FR-v0, FI-v0, ConcVIVI-v0, ConcPhases-v0

env = gym.make("contingency/ConcVIVI-v0", mean_left=30.0, mean_right=60.0, cod=2.0)
obs, info = env.reset(seed=0)
env.action_space.seed(0)
n_sr = 0
while True:  # 0 = no response, 1 = left, 2 = right; one step = 1 time unit
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    n_sr += reward > 0
    if terminated or truncated:  # truncated at max_time=600
        break
print(n_sr)  # 21
```

`contingency.envs.tabular` provides an epsilon-greedy tabular Q-learner (`train_q`, `run_greedy`). In `tests/test_envs_concurrent.py`, a table trained for 100 sessions on the default Conc VI 30 VI 60 (COD 2) earns 23.2 reinforcers per 600-unit session on 10 sessions not used for training, against 20.7 for a uniform random policy, 21.1 for random choice between the two operanda (always responding), and 21.5 for the same table before training.

## Limitations

- The API can still change (development status: alpha).
- This is a library, not a session program: it has no clock of its own. Your program calls `step` with the current time; timing accuracy depends on that program and on the hardware.
- The seeded fixtures (VR, VI, VT, RR, RI, RT, matching-to-sample, go/no-go) are pinned to Python's `random.Random(seed)`. An implementation with another random number generator can match them only approximately.
- Given the same seed, the engine draws the same values as the running interpreter's `random.Random` on CPython 3.11, 3.12, 3.13 and 3.14 (macOS arm64; `tests/test_running_python_rng.py`). Python's documentation [promises](https://docs.python.org/3/library/random.html#notes-on-reproducibility) a stable sequence across versions only for `random()` with the compatible seeder; for `randrange`, `shuffle`, `expovariate` and `getrandbits`, which the engine also ports, the match is only what those tests check.
- The virtual and Gymnasium subjects are models. They show that the program delivers the schedule you wrote, not what an animal will do.

## Replayed against MED-PC session records

`tests/test_apparatus_replay.py` feeds the responses recorded by a MED-PC apparatus in published sessions to `DRL` and `ProgressiveRatio` and checks which responses are reinforced. Over the whole datasets — DRL 10 s, 928 sessions and 30,578 reinforcers (Sosa et al., 2026); progressive ratio 1, 4, 7, …, 273 sessions and 3,979 reinforcers (McCutcheon, 2022) — the engine reinforced the same response for 99.30% (DRL) and 99.75% (PR) of the recorded reinforcers, once the IRT clock is started at the onset of the DRL phase and responses in the 4 s after each reinforcer (5.1 s for PR) are left out, as the apparatus programs do. Every disagreement is a timing-resolution case: for DRL, 192 responses within ±70 ms of the 10 s boundary and 93 responses that follow them; for PR, 20 responses at the boundary of the 5.1 s timeout and the responses that follow them. The test keeps four of these sessions as fixtures.

## Differences from the Swift original

This package ports the Swift library [OperantKit](https://github.com/YutoMizutani/OperantKit). `tests/test_legacy_swift_parity.py` builds the Swift original from a local checkout and runs it through the fixtures above with a small driver (`tools/legacy-swift/`). It needs a Swift toolchain and is skipped unless the checkout is given:

```bash
OPERANTKIT_LEGACY_DIR=/path/to/OperantKit .venv/bin/pytest -q tests/test_legacy_swift_parity.py
```

The Swift original has FR, CRF, EXT, FI, FT, VI, VR, VT, Alternative and Concurrent (without a changeover delay); its random number generator cannot be seeded, so for VI, VR and VT the test injects the value list this package draws. FR, CRF, EXT, FI and FT match the fixtures step for step. Known differences:

- **VI, VR, VT**: the Swift original repeats the first value of its list. `Parameter.nextOrder()` is not `mutating`, so the position in the list never advances. With that one function made `mutating` (`tools/legacy-swift/nextorder-control.patch`, applied only to a scratch copy), all three fixtures match exactly.
- **Alternative(FR 5, FT 10 s)**: after FR reinforces at 5 s, Swift times the next FT interval from the reinforcement (5 s) and reinforces at 15 s; this package restarts FT at the next step (6 s).
- **Hantula (1991) generator**: when the smallest value rounds to 0 (for example `v = 10, n = 12`, the case tested), Swift's `hantula1991` keeps the 0; `generate_intervals_hantula1991` replaces it with 1, so its sum is 1 higher.
- **Fleshler-Hoffman generators** (checked for VR 5 with `n = 12` and VI `(10, 12)`, `(60, 20)`, `(30000, 12)`): the ratio lists agree as multisets. Swift places rounding surplus at a random position, so other parameters can give different multisets. Swift's interval generator returns integers: the rounded Fleshler-Hoffman progression with the rounding remnant added to one element at a random position, whereas `generate_intervals` keeps floats.

These are recorded, not fixed: neither implementation is changed to match the other.

## Development

```bash
git clone https://github.com/OperantKit/contingency-py && cd contingency-py
python -m venv .venv
.venv/bin/python -m pip install -e ".[test,gym]"
.venv/bin/pytest
```

### Rust engine wheel (`core/`)

`core/` builds the `contingency_core` extension module — the contingency-rs engine through PyO3 — as a separate wheel with [maturin](https://www.maturin.rs/). The crate takes contingency-rs from GitHub at the commit named in `core/Cargo.toml`; it does not use a path dependency. With the module installed, `from_dsl(ast, engine="rust")` and `contingency.engine.from_spec(spec)` run the schedule on contingency-rs and return this package's `Outcome` and errors; `from_dsl` keeps `engine="python"` as its default, and it returns the schedule classes of `contingency.schedules` (`FR`, `Concurrent` and the others); with the module installed, the classes the Rust engine can run move their `step` / `reset` to contingency-rs (the classes and the exceptions are below; `engine` on the instance tells which engine runs), while the return type stays the same with or without the module. `engine="rust"` returns the bare `contingency.engine.RustSchedule` built from the spec. The wheel is published as `operantkit-contingency-core`, a dependency of this package; build it from `core/` as below to try another commit of contingency-rs. `Outcome.meta` from the Rust engine leaves out keys whose value would be `None`, and DSL programs without a spec form raise `SpecUnrepresentableError`. `tests/test_engine_rust.py` replays the conformance fixtures through the Rust engine and compares both engines on DSL programs; it is skipped when the module is not installed.

With the module installed, the single-schedule classes `FR`, `CRF`, `VR`, `RR`, `FI`, `VI`, `RI`, `LimitedHold`, `FT`, `VT`, `RT`, `DeltaP`, `EXT`, `DRO`, `DRL`, `DRH`, `ProgressiveRatio` and `Lag` also run on contingency-rs: the constructor checks its arguments and keeps the public attributes in Python, and `step` / `reset` go to the Rust engine. The schedule classes need the module: without it, or with a build whose schedules lack `Schedule.state()`, the constructor raises `ScheduleConfigError` that says how to install it. `engine` on an instance says which one runs (`"rust"` or `"python"`). `FR`, `CRF`, `VR`, `RR`, `FI`, `VI`, `RI`, `FT`, `VT`, `RT`, `DeltaP`, `EXT`, `DRO`, `DRL`, `DRH` and `Lag` have no Python implementation. `DeltaP(interval, p_r, p_nor, seed=None)` is the response-reinforcer contingency of Hammond (1980): at the end of each cycle of `interval` it reinforces with probability `p_r` if the cycle had a response and `p_nor` if it had none; as a component of `Alternative` or `Conjunctive`, a reinforcer of the compound resets it, so its draws start again from the beginning of its sequence, as those of an `RT` or `VT` component do. `RR` / `RI` / `RT` given a caller's `rng` take one 63-bit seed from it at construction (`rng.getrandbits(63)`) and run on the Rust engine with that seed; `seed=s` draws the same sequence as `rng=random.Random(s)` did in Python. A `ProgressiveRatio` over `arithmetic`, `geometric` or `richardson_roberts` runs on the Rust engine (`geometric` rounds halves to even, as `round`: `geometric(1, 2.5)` requires 1, 2, 6, 16); one over any other `step_fn` runs in Python. `LimitedHold` takes only `FI`, `VI` or `RI`; any other inner schedule raises `ScheduleConfigError`. Arguments the Rust engine cannot take (integers beyond its integer width, infinite times, a negative `seed`) raise `ScheduleConfigError`. `LimitedHold` builds its own Rust copy of the inner schedule from the inner schedule's parameters, so stepping the inner object separately does not affect it. `copy.deepcopy` of a schedule on the Rust engine replays its steps since the last `reset`.

The compound classes `Multiple`, `Chained`, `Tandem`, `Mixed`, `Concurrent`, `Alternative`, `Conjunctive`, `Overlay`, `Interpolate`, `SecondOrder`, `Timeout` and `ResponseCost` have no Python implementation: they run only on contingency-rs, and `engine` is always `"rust"`. A compound builds its spec from the specs of its components (and of the `Concurrent` punishers), so it takes only components that run on contingency-rs: a component that runs in Python, such as an object of your own that implements `Schedule` or a `ProgressiveRatio` over a custom step function, raises `ScheduleConfigError`. So does a component already stepped since its last reset (reset it before wrapping it) and the same object given twice to one compound (build a separate object for each place). `active_index`, `current_stimulus`, `is_terminal`, `unit_completions`, `in_timeout` and `balance` are read from the Rust engine (`Schedule.state()`); a `contingency_core` without `state()` raises `ScheduleConfigError` when such a compound is built. A Rust-run compound holds its own Rust copies of the components, so stepping a component object separately does not affect it, and the component objects are not advanced by the compound's `step`; `reset` resets the component objects and rebuilds the copies from them, so an unseeded VR, VI or VT component draws a new sequence. Sharing one component object between two compounds is not detected: each compound steps its own copy. Attributes that return the component objects (`components`, `first`, `base`, `unit` and the like) show them as built, not as the compound has advanced them. When two `Concurrent` components deliver a reinforcer on the same tick, the first one in the order `components` gives them wins (the Rust engine keeps that order). `PhasedConcurrent` switches between its `Concurrent` phases in Python; each phase runs on contingency-rs.

The remaining classes `Sidman`, `DiscriminatedAvoidance`, `Escape`, `AdjustingSchedule`, `InterlockingSchedule`, `Percentile`, `MatchingToSample` and `GoNoGo` run on contingency-rs in the same way. Their changing attributes (`next_shock_time`, `phase`, `current_value`, `response_count`, `current_requirement()`, `samples`, `trial_index`, `correct_operandum`, `current_trial_type`, `current_comparisons`, `is_probe_trial`, `current_is_go`) are read from `Schedule.state()`, so a `contingency_core` without `state()` for them raises `ScheduleConfigError`, as does one without the correction trials of `MatchingToSample` or the changeover punishment of `Concurrent` when those are used. `Percentile` with a target other than IRT stays in Python. `MatchingToSample` and `GoNoGo` have no Python implementation and `engine` is always `"rust"`. Like a compound, they take only consequence schedules that run on contingency-rs: a consequence that runs in Python, one already stepped since its last reset, and the same object given twice raise `ScheduleConfigError`. The Rust engine runs its own copy of each consequence schedule, so the consequence objects are not stepped, and the consequence's `Outcome.meta` is not copied into the trial's meta. Without a `seed` they give the Rust engine one drawn at construction and draw a new one on each `reset`. Their `Outcome.meta` keeps the Python shape: `trial_outcome` is always present, `choice` is `None` when a trial with trial types ends without a named comparison, and `comparisons` is a tuple.

`ProbabilisticReversal` is a two-choice, discrete-trial schedule whose reinforcement probabilities (.8 and .2 by default) reverse within the session each time the high side has been chosen `criterion` (8) times in a row (Bari et al., 2010; Dalton et al., 2016; Verharen et al., 2020). It has an intertrial interval, a time to choose with omissions, time-outs, an optional limit on the reversals and a `seed`. It runs only on contingency-rs, and each `Outcome.meta` gives the choice, the high side of that trial, the count towards the criterion and the numbers of reversals and omissions. The DSL has no notation for it.

```bash
cd core
maturin build --release            # add --target aarch64-apple-darwin if rustc's host differs from your Python
python -m pip install --force-reinstall target/wheels/operantkit_contingency_core-*.whl
python -c "import contingency_core; print(len(contingency_core.SPEC_TYPES))"
python -m pytest tests/test_engine_rust.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for the code of conduct.

## Support

Report bugs, request features, and ask usage questions in the [issue tracker](https://github.com/OperantKit/contingency-py/issues). For a bug, include the schedule expression (or the code that builds the schedule), the response sequence that reproduces it, the expected and observed outcomes, and the versions of Python, contingency-py, and contingency-dsl-py. The project is maintained by a single developer on a best-effort basis; there is no guaranteed response time, but every issue is read.

## References

- Fleshler, M., & Hoffman, H. S. (1962). A progression for generating variable-interval schedules. *Journal of the Experimental Analysis of Behavior*, 5(4), 529-530. https://doi.org/10.1901/jeab.1962.5-529
- Hammond, L. J. (1980). The effect of contingency upon the appetitive conditioning of free-operant behavior. *Journal of the Experimental Analysis of Behavior*, 34(3), 297-304. https://doi.org/10.1901/jeab.1980.34-297
- Hantula, D. A. (1991). A simple BASIC program to generate values for variable-interval schedules of reinforcement. *Journal of Applied Behavior Analysis*, 24(4), 799-801. https://doi.org/10.1901/jaba.1991.24-799
- McCutcheon, J. (2022). *Progressive ratio in protein-restricted vs. non-restricted rats* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.5409201
- Sosa, R., Mata-Luévanos, J., Tapia-de-Jesús, A., Saavedra, P., & Buenrostro-Jáuregui, M. (2026). *Longitudinal association between different indices of behavioral inhibition* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.19164959

## License

MIT. See [LICENSE](LICENSE).
