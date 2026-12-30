"""Draw schedules.png: one sequence of responses under six schedules.

    pip install operantkit-contingency-py matplotlib
    python docs/assets/make_schedules_figure.py
"""

from __future__ import annotations

import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from contingency import ResponseEvent, from_dsl
from contingency_dsl import parse
from contingency_dsl.annotations import TemporalExtension
from contingency_dsl.extensions import ExtensionRegistry

SECONDS = 180.0
RATE_HZ = 1.0
SEED = 3
REGISTRY = ExtensionRegistry.build(TemporalExtension())
SCHEDULES = ("FR 15", "VR 15", "FI 30-s", "VI 30-s", "DRL 3-s", "Alt(FR 20, FI 15-s)")


def presses() -> list[float]:
    rng = random.Random(SEED)
    times, now = [], 0.0
    while (now := now + rng.expovariate(RATE_HZ)) < SECONDS:
        times.append(now)
    return times


def reinforced(expression: str, times: list[float]) -> list[float]:
    source = f'@algorithm("fleshler-hoffman", n=12, seed={SEED})\n{expression}'
    schedule = from_dsl(parse(source, extensions=REGISTRY))
    return [t for t in times if schedule.step(t, ResponseEvent(t)).reinforced]


def main() -> None:
    times = presses()
    figure, axes = plt.subplots(figsize=(9, 3.6), dpi=200)
    plt.rcParams["font.family"] = "monospace"
    axes.vlines(times, 0.7, 1.3, color="#8b949e", linewidth=0.8)
    axes.text(-4, 1, f"{len(times)} responses", ha="right", va="center", fontsize=10, color="#57606a")
    for row, expression in enumerate(SCHEDULES, start=2):
        y = row + 0.3
        hits = reinforced(expression, times)
        axes.hlines(y, 0, SECONDS, color="#d0d7de", linewidth=1)
        axes.plot(hits, [y] * len(hits), "o", color="#0969da", markersize=6)
        axes.text(-4, y, expression, ha="right", va="center", fontsize=11, family="monospace", weight="bold")
        axes.text(SECONDS + 4, y, str(len(hits)), ha="left", va="center", fontsize=10, color="#0969da")
        print(expression, len(hits))
    axes.set_xlim(0, SECONDS)
    axes.set_ylim(len(SCHEDULES) + 2, 0.4)
    axes.set_yticks([])
    axes.set_xticks(range(0, int(SECONDS) + 1, 30))
    axes.set_xlabel("seconds", color="#57606a")
    axes.tick_params(colors="#57606a")
    for side in ("left", "right", "top"):
        axes.spines[side].set_visible(False)
    figure.savefig(Path(__file__).with_name("schedules.png"), bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
