# Schedules

:jp: [日本語版](../ja/schedules.md)

| Area | Contents |
|---|---|
| Simple schedules | FR, VR, RR, FI, VI, RI, FT, VT, RT, CRF, EXT, limited hold |
| Compound schedules | Concurrent (with COD, fixed-ratio changeover, direction-specific COD), concurrent chains, Multiple, Mixed, Chained, Tandem, Alternative, Conjunctive, Interpolate, Overlay, second-order |
| Differential and progressive | DRO (resetting, momentary), DRL, DRH, percentile, Lag (variability), progressive ratio (arithmetic, geometric, Richardson–Roberts), adjusting, interlocking |
| Other procedures | Timeout, response cost, Sidman avoidance, discriminated avoidance, escape, matching-to-sample (with correction trials), go/no-go |
| Value generators | Fleshler–Hoffman (Fleshler & Hoffman, 1962) and the Hantula (1991) variant |

`contingency.respondent` covers respondent conditioning. [Respondent trial lists →](respondent.md)

## A concurrent schedule, with the seed fixed

```python
from contingency_dsl import parse
from contingency_dsl.annotations import TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry
from contingency import ResponseEvent, from_dsl

registry = ExtensionRegistry.build(TemporalExtension())
source = '@algorithm("fleshler-hoffman", n=12, seed=42)\nConc(VI 30-s, VI 60-s, COD=2-s)'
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

When the text gives no seed, the values differ in each session. `from_dsl(ast, default_seed=S)` then draws as if `@algorithm(seed=S)` stood around the whole schedule, so a session whose seed was kept can be drawn again; `contingency.bridge.draws_without_seed(ast)` tells whether it matters.

The components of a concurrent schedule are named `c0`, `c1`, … in the order they are written.

**Concurrent schedules handle the changeover delay (COD)** — the time after a switch between operanda (levers, keys) during which no response is reinforced — and hold an arranged reinforcer until the next response on its operandum. When reinforcers of several components fall on the same step, they are delivered one per step instead of being lost.

## Leaving the time of the reinforcers out

An interval begins at the preceding reinforcer. When food is presented for 4 s, those 4 s are part of the next interval unless `clock_resume` says otherwise:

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

The next interval begins when the food ends, so the reinforcers are 9 s apart instead of 5 s.

| `clock_resume` | The next interval is timed from |
|---|---|
| `"delivery"`, or not written | the delivery of the reinforcer |
| `"post_consumption"` | the end of the reinforcer, `duration` after its delivery |
| `"availability"` | the moment the reinforcer became available: the end of the preceding interval (Cumming & Schoenfeld, 1958) |

- It sets `timing` and `reinforcer_duration` of `FI`, `VI`, `FT`, `VT` and `RT`. `Mult` and `Mix` stop all of their components instead.
- In `Conc`, a reinforcer stops only the clock of its own component. Write `@reinforcer` on each component, or once for all of them.
- A schedule whose clock cannot be stopped (`RI`, `DRO`, `DRL`, a timeout, `MTS` and others) is an error, unless a `Mult` or `Mix` stops it.
- The parts of the other compounds share one reinforcer. Write `@reinforcer` on the whole compound; parts that differ are an error.

Cumming, W. W., & Schoenfeld, W. N. (1958). Behavior under extended exposure to a high-value fixed interval reinforcement schedule. *Journal of the Experimental Analysis of Behavior*, 1(3), 245-263. https://doi.org/10.1901/jeab.1958.1-245

## When the components of a multiple schedule change

By default, `Mult` and `Mix` change components after each reinforcer, so `Mult(FI 5-s, EXT)` stays in extinction once it gets there. `@components` changes them by time, in the order written or at random (`order="random"`). With `clock_resume="post_consumption"`, the time of the reinforcers is not counted.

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

The first component lasts 14 s: 10 s and a reinforcer of 4 s. Extinction has no reinforcer and lasts 10 s. The second time, the first component has two reinforcers and lasts 18 s.

- `Mult(FI 5-s @reinforcer("food", duration=2-s, clock_resume="post_consumption"), ...)` sets the time of the reinforcers for one component. The nearest `@reinforcer` decides.
- A component whose interval has run out when its time is over reinforces the first response at its return.
- Without `@components`, the time of the reinforcers is left out too.

More settings of `@components`, and the blackout:

| Written | Effect |
|---|---|
| `max_in_a_row=2` (with `order="random"`) | The same component comes at most twice in a row. |
| `per_session=12` | Each component is presented 12 times. A random order draws them without replacement. After the last one no component is in force and `meta` has `finished`; ending the session is up to the caller. The `Mult` or `Mix` must be the whole schedule. |
| `at_end="finish"` | A component whose time is over during a delay of reinforcement (the `FT` of `Tand(VI 57-s, FT 3-s)`) goes on until the reinforcer is over. The default, `"cut"`, ends it at once, and the rest of the delay runs when it comes back. |
| `unobtained="cancel"` | A reinforcer that was set up and not obtained is cancelled at the end of the component. The default, `"keep"`, holds it for the return. |
| `Mult(..., BO=20-s)` | A blackout of 20 s separates the components. Every clock stops, a response has no effect, and `meta` has `blackout`. |

`at_end="finish"` and `unobtained="cancel"` raise `ScheduleConfigError` for a component that cannot tell whether a reinforcer is set up, such as a second-order schedule. `at_end="finish"` also does with a `@reinforcer(duration=)` that does not stop the clock.

This is the multiple schedule of Podlesnik et al. (2006), with food of 2 s as an example:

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

`Multiple` and `Mixed` take the same settings as `component_duration`, `order`, `seed`, `reinforcer_duration`, `max_in_a_row`, `per_session`, `at_end`, `unobtained`, and `blackout`.

Podlesnik, C. A., Jimenez-Gomez, C., Ward, R. D., & Shahan, T. A. (2006). Resistance to change of responding maintained by unsignaled delays to reinforcement: A response-bout analysis. *Journal of the Experimental Analysis of Behavior*, 85(3), 329-347. https://doi.org/10.1901/jeab.2006.47-05

## Building a schedule

From a contingency-dsl expression, use `from_dsl`. From Python calls, use `ScheduleBuilder` or the classes.

```python
from contingency import Schedule, Observation, Reinforcer
from contingency.schedules import FR, VR, FI, VI, FT, VT, CRF, EXT, DRO
from contingency.schedules import Concurrent, Multiple, Chained, Tandem, Alternative
from contingency.builder import ScheduleBuilder
from contingency.bridge import from_dsl
```

What `from_dsl` does with some expressions:

- **Parameters the engine does not read.** `BO` on a `Chain`, for example, raises `ScheduleConfigError` instead of being dropped. So does `Pctl` with a target other than `IRT`.
- **`MTS(..., correction=true)`** repeats an incorrect trial after the ITI until it is answered correctly, and `correction=N` at most `N` times. The sample, the comparison positions, and the correct operandum stay the same.
- **`MTS(...) LH 10-s`** limits the time to choose. It is the same as `MTS(..., LH=10-s)`.
- **`Lag n` and `Lag(n, length=k)`** compare units of `k` responses by the operanda they were emitted on. On a single operandum, a `Lag n` with `n >= 1` therefore stops reinforcing from the second unit on. `reset()` starts a session with nothing to compare with, so its first unit is always reinforced; `new_session()` keeps the last `n` units, so the first units of a session are compared with the last ones of the previous session (Page & Neuringer, 1985). The compound and wrapper classes do not have `new_session()`; on a `RustSchedule` of one (`contingency.engine.from_spec`) it resets a Lag inside.

## Concurrent chains

In the *initial links*, a schedule on each key arranges entries to that key's *terminal link*. An entry darkens the other key: it becomes inoperative and its timer stops. After the food of the terminal link, the initial links return. Choice is the proportion of the responses in the initial links. `ConcurrentChains` runs this procedure; this is one condition of Fantino (1969), with VI 120 s in both initial links and VI 90 s and VI 30 s in the terminal links:

```python
from contingency import ResponseEvent
from contingency.schedules import VI, Concurrent
from contingency.schedules.concurrent_chains import ConcurrentChains

schedule = ConcurrentChains(
    Concurrent({"left": VI(120, seed=1), "right": VI(120, seed=2)}),  # initial links
    {"left": VI(90, seed=3), "right": VI(30, seed=4)},  # terminal links
    reinforcer_duration=4,
)

# Simulated subject: one response per second, alternating between the lit keys.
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

This subject alternates whatever the terminal links are, so its choice proportion is .50.

- `meta["link"]` is the link in which the step was taken: `"initial"`, `"terminal"`, or `"reinforcer"` during the food. The response that produces an entry has `meta["entry"]` and is not reinforced.
- `schedule.link` and `schedule.operandum` tell what is in force after the step, and so which stimuli to present.
- A `Concurrent` of `Chained` schedules is a different procedure: both chains can be in their terminal links at once.
- The `cod` and `frco` of the `Concurrent` apply to the entries. Schedules that deliver punishers raise `ScheduleConfigError` in the links.
- Fantino's tapes had fixed lists of intervals. `VI` takes a mean and generates its own list, so the means are those of the original and the intervals are not.
- It has no DSL notation, no schedule spec and no conformance fixture.

Fantino, E. (1969). Choice and rate of reinforcement. *Journal of the Experimental Analysis of Behavior*, 12(5), 723-730. https://doi.org/10.1901/jeab.1969.12-723

## Reversal learning

`ProbabilisticReversal` is a two-choice, discrete-trial schedule whose reinforcement probabilities (.8 and .2 by default) reverse within the session each time the high side has been chosen `criterion` (8) times in a row (Bari et al., 2010; Dalton et al., 2016; Verharen et al., 2020). It has an intertrial interval, a time to choose with omissions, time-outs, an optional limit on the reversals and a `seed`. It runs only on contingency-rs, and each `Outcome.meta` gives the choice, the high side of that trial, the count towards the criterion and the numbers of reversals and omissions. The DSL has no notation for it.

## Devices

`contingency.hw` has an `Apparatus` interface with a virtual backend, a serial backend (needs `pyserial`), and a TCP backend for an apparatus in another program, such as a hardware-in-the-loop (HIL) test rig. The TCP backend, `HilBridgeApparatus`, speaks the [apparatus wire format](https://github.com/OperantKit/contingency-rs/blob/main/docs/en/apparatus-wire.md) of contingency-rs: Python runs the schedule, and the apparatus reports responses and presents reinforcers. `contingency-hil --port 7788 --operandum left --responses script.jsonl` of contingency-rs is such an apparatus without hardware; the responses come from the script, without which there are none. The `time` of a response is on the clock of the apparatus; step the schedule with your own time, `schedule.step(now, ResponseEvent(now, response.operandum))`.

## Random numbers

- The seeded fixtures (VR, VI, VT, RR, RI, RT, matching-to-sample, go/no-go) are pinned to Python's `random.Random(seed)`. An implementation with another random number generator can match them only approximately.
- Given the same seed, the engine draws the same values as the running interpreter's `random.Random` on CPython 3.11, 3.12, 3.13 and 3.14 (macOS arm64; `tests/test_running_python_rng.py`). Python's documentation [promises](https://docs.python.org/3/library/random.html#notes-on-reproducibility) a stable sequence across versions only for `random()` with the compatible seeder; for `randrange`, `shuffle`, `expovariate` and `getrandbits`, which the engine also ports, the match is only what those tests check.

## References

- Fleshler, M., & Hoffman, H. S. (1962). A progression for generating variable-interval schedules. *Journal of the Experimental Analysis of Behavior*, 5(4), 529-530. https://doi.org/10.1901/jeab.1962.5-529
- Hantula, D. A. (1991). A simple BASIC program to generate values for variable-interval schedules of reinforcement. *Journal of Applied Behavior Analysis*, 24(4), 799-801. https://doi.org/10.1901/jaba.1991.24-799
