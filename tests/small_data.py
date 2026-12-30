"""An invented chain of shops whose truth is known: shoppers hardly react to everyday prices, but the history makes it look as if they did."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_PRICE, BEND, LIFT, DIP = -0.2, -0.8, 0.5, -0.08
STEP = {"much lower": -0.09, "lower": -0.05, "left alone": 0.0, "higher": 0.05}
TESTED, UNTESTED = ["aaa", "bbb", "ccc", "ddd", "eee", "fff"], ["ggg", "hhh"]


def chain(stores: int = 84, weeks: range = range(90, 396), seed: int = 3) -> tuple[pd.DataFrame, pd.Series]:
    rng, w = np.random.default_rng(seed), np.array(weeks)
    group = pd.Series(rng.permutation(np.resize(["much lower", "lower", "lower", "lower", "left alone", "left alone", "left alone", "higher", "higher"], stores)), index=range(1, stores + 1))
    on = np.clip(np.minimum((w - 191) / 6, (234 - w) / 12), 0, 1)
    rows = []
    for category in TESTED + UNTESTED:
        # demand moves by itself, and the chain sets its everyday prices the other way round: that is the bend, and it differs between categories
        mood = np.convolve(rng.normal(size=len(w) + 12), np.ones(13) / 13, "valid") * 0.15
        price = mood / (BEND + rng.uniform(-0.3, 0.3)) + rng.normal(0, 0.01, len(w))
        lift, strange = LIFT * rng.uniform(0.6, 1.4), 0.08 * rng.standard_t(4, len(w))  # some weeks are simply strange, in all stores at once
        depth = np.where(rng.random(len(w)) < 0.4, rng.gamma(2, 0.03, len(w)), 0.0)
        past = pd.Series(depth).shift().rolling(4, min_periods=1).mean().fillna(0).to_numpy()
        for store in group.index:
            given = STEP[group[store]] * on * (category in TESTED)
            y = 8 + rng.normal(0, 0.3) + mood + TRUE_PRICE * given + lift * depth / 0.08 * 0.5 + strange + DIP * past / 0.08 + 0.1 * np.sin(2 * np.pi * w / 52.18) + rng.normal(0, 0.04, len(w))
            volume = np.exp(y)
            rows.append(pd.DataFrame({"category": category, "store": store, "week": w, "volume": volume, "sales": volume * np.exp(given), "margin": volume * (0.25 + given), "items": 50 + rng.integers(0, 3, len(w)),
                                      "everyday": price + given, "depth": depth, "on_deal": (depth > 0) * 0.3, "against_others": given + rng.normal(0, 0.004, len(w))}))  # fmt: skip
    return pd.concat(rows, ignore_index=True), group
