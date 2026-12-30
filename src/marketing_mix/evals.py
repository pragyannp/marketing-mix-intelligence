"""Evals: what has to be true before anybody follows this model. GitHub reads this list after every change.

All limits were written down after the first results were known, so they guard against a later change that breaks something.
They are no proof that the first version was good. That is what the exams are for."""

from __future__ import annotations

import pandas as pd

from . import settings as s
from .jobs import CENTRE
from .ordinary import VERSIONS


def check() -> pd.DataFrame:
    read = lambda name, key=None: pd.read_csv(s.REPORTS / f"{name}.csv", index_col=key)
    race, health, held = read("race_margin", "model").miss_points, read("mix_health").iloc[0], read("mix_coverage", "promised")
    left, fake, trials = read("mix_left_out"), read("placebos", "test"), read("customers_race", "model")
    exam, spread = read("forms_exam"), read("messages_placebo", "message")
    mix_form = exam[exam.settings == "searched"].set_index("model").rmse
    fold = read("customers_model").iloc[0]
    alarms = read("alarms")
    rows = [
        ("The price effect", "Miss of the margin in the experiment, against the best ordinary regression", race[CENTRE] / race[list(VERSIONS)].min(), "<=", 0.85),
        ("The price effect", "How often the 90% range holds for a category whose own test was hidden", left.inside.mean(), ">=", 0.85),
        ("The price effect", "Placebo: categories that weren't in the experiment, in standard errors", (fake.effect / fake.se).abs()["Categories that weren't in it"], "<=", 2),
        ("The price effect", "Placebo: the same prices, pretended for other weeks, in standard errors", (fake.effect / fake.se).abs()[[k for k in fake.index if "pretended" in k]].max(), "<=", 2),
        ("The weekly forecast", "Error in the unseen year, against the same week a year ago", mix_form["flattening, with a dip"] / exam.set_index("model").rmse["same week a year ago"], "<=", 0.8),
        ("The weekly forecast", "How often the calibrated 90% range holds in the unseen year", held.calibrated[0.9], ">=", 0.85),
        ("The sampler", "Largest R-hat", health.worst_rhat, "<=", 1.02),
        ("The sampler", "Draws that diverged", health.divergences, "<=", 0),
        ("The households", "Later purchases, promised against real", abs(trials.promised["BG/NBD"] / trials.real["BG/NBD"] - 1), "<=", 0.1),
        ("The households", "Later dollars, promised against real", abs(fold.promised_dollars / fold.real_dollars - 1), "<=", 0.1),
        ("The households", "A display still shows an effect after its placebo is taken off (in points)", 100 * (spread.added["display"] - spread.added["display a week later"]), ">=", 0),
        ("The alarm", "Weeks until it notices that half the beer has gone (week 318)", alarms[(alarms.category == "ber") & (alarms.week >= 318)].week.min() - 318, "<=", 4),
        ("The alarm", "Alarms in a year, over all 28 categories", len(alarms) / (196 / 52), "<=", 5),
    ]  # fmt: skip
    table = pd.DataFrame(rows, columns=["topic", "what", "value", "sign", "limit"])
    table["passed"] = [bool(v <= m if w == "<=" else v >= m) for v, w, m in zip(table.value, table.sign, table.limit)]
    return table
