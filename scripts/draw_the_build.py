"""python scripts/draw_the_build.py : the drawing in the README of how everything is built."""

from __future__ import annotations

from itertools import pairwise

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from marketing_mix import plots
from marketing_mix import settings as s
from marketing_mix.plots import BLUE, GOLD, GREEN, INK, RED, SOFT

GREY = "#b4b4c6"
LIGHT = {BLUE: "#e6e9fc", GOLD: "#fdf0cf", GREEN: "#dcf0eb", RED: "#fbe5df", GREY: "#f3f3f7"}


def box(ax, x, y, w, h, name, does, color, size=13.5) -> None:
    ax.add_patch(FancyBboxPatch((x - w / 2 + 0.08, y - h / 2 + 0.08), w - 0.16, h - 0.16, "round,pad=0.08,rounding_size=0.1", fc=LIGHT[color], ec=color, lw=1.5))
    ax.text(x, y + 0.13 * does.count("\n") + 0.19, name, ha="center", va="center", weight="semibold", size=size, color=INK)
    ax.text(x, y - 0.2, does, ha="center", va="center", size=10.8, color=INK, linespacing=1.3)


def how_it_is_built() -> None:
    wide, high, step = 2.7, 1.15, 3.2
    rules, evals = (len(pd.read_csv(s.REPORTS / f"{name}.csv")) for name in ("cleaning_log", "evals"))
    boxes = [
        (0, 1, "The tills", "177 million rows,\n28 categories", GREY),
        (1, 1, "SQL (DuckDB)", f"cleans and counts,\n{rules} rules in a log", GREY),
        (2, 1, "The experiment", "23 categories, four\ngroups of stores", GOLD),
        (3, 1, "PyMC, nutpie", "the marketing mix model\nthat has read the test", BLUE),
        (3, 0, "The rivals", "usual regressions,\ncurves, boosted trees", GOLD),
        (2, 0, "The households", "attribution, survival,\nlifetime value", GREEN),
        (1, 0, "Evals", f"{evals} before anybody\nmay use a number", RED),
        (0, 0, "Web service", "prices and promotions,\nand an alarm", BLUE),
    ]  # fmt: skip
    fig, ax = plt.subplots(figsize=(10.4, 3.75))
    ax.set(xlim=(-0.05, 3 * step + wide + 0.05), ylim=(-0.08, 3.03))
    ax.axis("off")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    middle = [(c * step + wide / 2, r * 1.8 + high / 2) for c, r, *_ in boxes]
    for (x, y), (_, _, name, does, color) in zip(middle, boxes, strict=True):
        box(ax, x, y, wide, high, name, does, color)
    for (x0, y0), (x1, y1) in pairwise(middle):
        side = (x1 > x0) - (x1 < x0)
        ax.annotate("", (x1 - side * wide / 2, y1 + (not side) * high / 2), (x0 + side * wide / 2, y0 - (not side) * high / 2), arrowprops={"arrowstyle": "-|>", "color": SOFT, "lw": 1.5, "mutation_scale": 15})
    fig.savefig(plots.FIGURES / "0_how_it_is_built.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plots.use()
    how_it_is_built()
