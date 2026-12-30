"""Writes the small copy of the model that plays on my website: python scripts/export_for_website.py <folder for the scripts> [<file for the comparison>]

The browser gets some draws of the model, four facts about each category, and what the experiment did in every group of stores. No row of the original data goes with it.
With a second path it also writes what this program says in many cases, so that the copy can be compared with the original."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from marketing_mix import attribution, decide
from marketing_mix import settings as s
from marketing_mix.service import Desk

DRAWS = 400  # of the 1,000 that the web service has
MESSAGES = ("letter", "display", "coupon")
SMALLEST_STEP = 0.045  # the visitor is only asked about groups whose price moved by more than this


def short(x: np.ndarray) -> list:
    """(draws, categories) as 16 bit integers, with a scale of its own for every category."""
    top = np.maximum(np.abs(x).max(0), 1e-9)
    return [[float(f"{v:.6g}") for v in top], base64.b64encode(np.round(x / top * 32000).astype("<i2").tobytes()).decode()]


def thin(desk: Desk) -> dict[str, np.ndarray]:
    pick = np.linspace(0, len(desk.m["price"]) - 1, DRAWS).astype(int)
    return {k: desk.m[k][pick].astype(float) for k in ("price", "lift", "soon", "dip")}


def packed(desk: Desk) -> dict:
    read = lambda name: pd.read_csv(s.REPORTS / f"{name}.csv")
    history = read("ordinary").query("version == 'one series for the chain'").set_index("category").elasticity
    model = read("mix_left_out").set_index("category").model
    facts, cells = read("promotions").set_index("category"), read("race_margin_cells")
    cells = cells[(cells.price.abs() >= SMALLEST_STEP) & (cells.stores >= 9)]
    told = lambda e, p: 100 * np.expm1(e * p)
    d = thin(desk)
    return {
        "draws": DRAWS,
        "kinds": [{"id": c, "name": s.CATEGORIES[c], "history": round(float(history[c]), 3), "sales": round(float(facts.weekly_sales[c])), "margin": round(float(facts.margin_share[c]), 4), "cut": round(float(facts.strong_cut[c]), 4)} for c in desk.categories],
        "price": short(d["price"]), "lift": short(d["lift"]), "early": short(1 / d["soon"]), "dip": short(d["dip"]), "past": decide.PAST,
        "test": [[s.CATEGORIES[r.category], r.stores, *(round(float(v), 2) for v in (100 * np.expm1(r.price), 100 * r.volume, told(history[r.category], r.price), told(model[r.category], r.price)))] for r in cells.itertuples()],
    }  # fmt: skip


def shop(aimed: float, letter: float, display: float, coupon: float = 0.06, grid: int = 201) -> tuple[list, np.ndarray, np.ndarray]:
    """The invented shop of notebook 3 without any luck in it: every path, how many households in 1,000 walked it, and how many of them bought."""
    love = (np.arange(grid) + 0.5) / grid
    paths, many, buy = [], [], []
    for code in range(8):
        met = [bool(code >> k & 1) for k in range(3)]
        there = np.ones(grid)
        for on, p in zip(met, (0.5 * (1 - aimed) + aimed * love, 0.4, 0.2)):
            there = there * (p if on else 1 - p)
        chance = 0.02 + 0.15 * love + letter * met[0] + display * met[1] + coupon * met[2]
        paths.append(tuple(m for m, on in zip(MESSAGES, met) if on))
        many.append(1000 * there.mean())
        buy.append(1000 * (there * chance).mean())
    return paths, np.array(many), np.array(buy)


def credit(aimed: float, letter: float, display: float, size: int = 2000) -> dict:
    """The rules want whole households, so there are two million of them here."""
    paths, many, buy = shop(aimed, letter, display)
    people, sold = [], []
    for p, n, b in zip(paths, many, buy):
        yes, all_ = round(b * size), round(n * size)
        people += [p] * all_
        sold += [1] * yes + [0] * (all_ - yes)
    sold = np.array(sold)
    table = attribution.by_rule(people, sold)
    table["markov"], table["shapley"] = attribution.markov(people, sold), attribution.shapley(people, sold)
    return {k: (table[k] / size).reindex(MESSAGES).round(4).tolist() for k in table}


def cases(desk: Desk) -> dict:
    rng, d, out = np.random.default_rng(s.SEED), thin(desk), {"price": [], "promotion": [], "credit": []}
    small = Desk()
    small.m = {**small.m, **{k: v.astype("float32") for k, v in d.items()}}
    good = [c for i, c in enumerate(desk.categories) if desk.m["margin_share"][i] > 0.05]
    for _ in range(60):
        c, change, strength, maker = str(rng.choice(good)), round(rng.uniform(-0.1, 0.1), 3), round(rng.uniform(0.05, 1.5), 2), round(rng.uniform(0, 1), 2)
        out["price"].append({"category": c, "change": change, "same": small.price(c, change), "full": desk.price(c, change)})
        out["promotion"].append({"category": c, "strength": strength, "maker": maker, "same": small.promotion(c, strength, maker), "full": desk.promotion(c, strength, maker)})
    for aimed, letter, display in ((1, 0, 0.04), (0, 0, 0.04), (0.5, 0.05, 0.0), (0.8, 0.02, 0.1)):
        out["credit"].append({"aimed": aimed, "letter": letter, "display": display, "same": credit(aimed, letter, display)})
    return out


if __name__ == "__main__":
    folder, desk = Path(sys.argv[1]), Desk()
    text = (
        "/* mix-data.js: a small copy of the trained marketing mix model, written by scripts/export_for_website.py of the project */\nwindow.PNP_MIXDATA = "
        + json.dumps(packed(desk), separators=(",", ":"))
        + ";\n"
    )
    (folder / "mix-data.js").write_text(text, encoding="utf8", newline="\n")
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(cases(desk)), encoding="utf8")
    print(f"{len(text) / 1024:.0f} KB")
