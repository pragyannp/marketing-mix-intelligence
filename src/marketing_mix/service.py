"""What the web service and the website need from the trained model, without any of the original data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import decide
from . import settings as s

MODEL = s.HOME / "model" / "mix.npz"
KEEP = ("price", "lift", "soon", "dip")


def pack(draws: dict, categories: list[str], facts: pd.DataFrame, n: int = 1000) -> None:
    """A thin copy of the model: some draws of each number, and four facts about each category."""
    size = len(draws["price"])
    pick = np.linspace(0, size - 1, min(n, size)).astype(int)
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    f = facts.set_index("category").loc[categories]
    np.savez_compressed(MODEL, categories=np.array(categories), **{k: np.asarray(draws[k])[pick].astype("float32") for k in KEEP}, **{k: f[k].to_numpy("float32") for k in ("weekly_sales", "margin_share", "strong_cut", "today")})


class Desk:
    """Answers the two questions of a category manager: what if I move the price, and what if I run a promotion?"""

    def __init__(self) -> None:
        with np.load(MODEL) as f:
            self.m = {k: f[k] for k in f.files}
        self.categories = self.m["categories"].tolist()

    def price(self, category: str, change: float) -> dict:
        """change: 0.05 is five percent dearer. The ranges hold for the category as a whole, some weeks after the change."""
        i, step = self.categories.index(category), np.log1p(change)
        share = float(self.m["margin_share"][i])
        e = self.m["price"][:, i]
        volume = np.expm1(e * step)
        margin = decide.margin_change(e, step, share)
        ask = lambda v: [round(float(q), 4) for q in np.quantile(v, [0.05, 0.5, 0.95])]
        return {"volume": ask(volume), "margin": ask(margin), "chance_that_margin_rises": round(float((margin > 0).mean()), 3), "cut": round(float(decide.break_even(share)), 2)}

    def promotion(self, category: str, strength: float, maker: float = 0.0) -> dict:
        """strength: 1 is a strong promotion week of this category, 0 is none."""
        i = self.categories.index(category)
        share, strong, sales = float(self.m["margin_share"][i]), float(-np.log1p(-self.m["strong_cut"][i])), float(self.m["weekly_sales"][i])
        lift, soon, dip = (self.m[k][:, i] for k in ("lift", "soon", "dip"))
        earns = decide.promotion_profit(strength, lift, soon, dip, share, strong, sales, maker)
        ask = lambda v: [round(float(q), 4) for q in np.quantile(v, [0.05, 0.5, 0.95])]
        return {"volume": ask(np.expm1(lift * decide.curve(strength, soon))), "margin_dollars_a_week": [round(v) for v in ask(earns)], "chance_that_it_earns": round(float((earns > 0).mean()), 3)}
