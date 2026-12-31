# VI — Variable Interval

## References

Ferster, C. B., & Skinner, B. F. (1957). *Schedules of reinforcement*.
Appleton-Century-Crofts.

Fleshler, M., & Hoffman, H. S. (1962). A progression for generating
variable-interval schedules. *Journal of the Experimental Analysis of
Behavior*, 5(4), 529-530. https://doi.org/10.1901/jeab.1962.5-529

## Mathematical definition

Intervals between successive reinforcers are drawn from a shuffled
Fleshler-Hoffman progression with arithmetic mean `mean_interval`.
Like FI, a response is required to collect the reinforcer — a tick
alone does not suffice. When the pool is exhausted, a fresh pool is
generated using a sub-seed drawn from the master RNG.

## State variables

| Name | Type | Purpose |
|---|---|---|
| `mean_interval` | float (const) | Target arithmetic mean. |
| `n_intervals` | int (const) | Pool size per cycle (default 12). |
| `seed` | int? (const) | Master seed. |
| `rng` | Random | Draws sub-seeds (`rng.getrandbits(64)`). |
| `sequence` | list[float] | Current pool of interval lengths. |
| `cursor` | int | Next-index into `sequence` (starts at 1; index 0 is consumed by `arm_time`). |
| `arm_time` | float | Next reinforcement target (initialised to `sequence[0]`). |
| `last_now` | float? | Monotonic-time check. |

## Step pseudocode

```
fn step(now, event):
    check_monotonic(now, last_now)
    check_event_time(now, event)
    last_now = now
    if event is None:
        return Outcome::unreinforced()
    if now + TIME_TOL >= arm_time:
        arm_time = now + next_interval()
        return Outcome::reinforced(Reinforcer { time: now })
    return Outcome::unreinforced()

fn next_interval() -> float:
    if cursor >= len(sequence):
        sequence = generate_sequence()   // fresh pool using rng.getrandbits(64)
        cursor = 0
    value = sequence[cursor]
    cursor += 1
    return value
```

## Reset semantics

- `rng = Random(seed)`
- Regenerate sequence deterministically
- `cursor = 1`
- `arm_time = sequence[0]`
- `last_now = None`

## Edge cases

- `mean_interval <= 0` raises `Config`.
- `n_intervals < 1` raises `Config`. So do `n_intervals` above 10,000 and
  a `mean_interval` so large that the intervals do not add up to a finite number.
- Sub-seed domain: `rng.getrandbits(64)` — 64 random bits, passed as
  the seed to the Fleshler-Hoffman generator.

## Interval origin and the duration of the reinforcer

`timing` and `reinforcer_duration` work as in
[fi.md](fi.md#interval-origin-and-the-duration-of-the-reinforcer). Without
`reinforcer_duration` the next interval is timed from the start of the
reinforcer. By the clock, intervals of the series that end while an
earlier opportunity waits for a response are used up. The clock starts at
0, so `now` has to be session time: with a `now` of 1e9, every interval up
to it would be drawn on the first response.
A step that more than 100,000 intervals of the mean length would pass
over, such as one at infinity, is `ScheduleStateError`.

## Inside LimitedHold

`LimitedHold` takes VI as its inner schedule. On window expiry the
engine sets `arm_time = now + next_interval()` (see
[limited-hold.md](limited-hold.md)).

## Determinism

Same as VR: deterministic when `seed` is supplied. contingency-rs
carries a port of CPython's `random.Random`, so a seeded VI gives the
sequence the conformance fixture pins.

## Divergence from Swift original

Swift's VI delegated to FI with the next value supplied by the
`FleshlerHoffman` generator. This port binds the generator to the VI
schedule and makes sequence regeneration deterministic by deriving
sub-seeds from the master RNG.
