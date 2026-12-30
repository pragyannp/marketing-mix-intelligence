"""How fast the forecast ages, and an alarm that rings when the world, or the record of it, has changed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import forms
from .mix import EXAM, LEARN

AGES = [(1, 4), (5, 13), (14, 26), (27, 52)]


def ageing(arrays: dict[str, dict], shape: str, chosen: dict, every: int = 13) -> pd.DataFrame:
    """The model learns at many different moments. How far off is it when it is a month old, and when it is a year old?"""
    own, rows = {k: v for k, v in chosen.items() if k in ("waves", "soon", "keep", "past")}, []
    for category, d in arrays.items():
        z = forms.columns(d, shape, **own)
        for end in range(LEARN[0] + 104, EXAM[1] - 25, every):
            if (d["seen"] & (d["week"] <= end)).sum() < 60:
                continue
            guess, judge = forms.forecast(d, z, (LEARN[0], end, end + 52), chosen["penalty"], chosen["half_life"])
            miss = d["y"] - guess
            for first, last in AGES:
                now = judge & (d["week"] >= end + first) & (d["week"] <= end + last)
                if now.sum() >= 3:
                    rows.append((category, end, f"{first} to {last}", float((miss[now] ** 2).mean())))
    r = pd.DataFrame(rows, columns=["category", "learnt_until", "weeks_old", "square"])
    g = r.groupby(["weeks_old", "category"]).square.mean().pow(0.5).groupby("weeks_old").mean()
    return g.reindex([f"{a} to {b}" for a, b in AGES]).rename("error").reset_index()


def alarm(ratio: np.ndarray, off: float = 0.25, weeks: int = 3) -> int | None:
    """Rings when a number is a quarter above or below its usual value for three weeks in a row. Returns the place."""
    row = 0
    for i, v in enumerate(ratio):
        row = row + 1 if np.isfinite(v) and abs(v - 1) > off else 0
        if row == weeks:
            return i
    return None


def watch(products: pd.DataFrame, begin: int = 200, last: int = EXAM[1]) -> pd.DataFrame:
    """The simplest thing worth watching: how many different products a category sells in a store, against the half year before.

    A finer alarm (running sums of small surprises, CUSUM) rang 70 times here, for ranges that grew a little, and nobody listens to that.
    After an alarm somebody looks, and the watch starts again half a year later.
    """
    rows = []
    for category, d in products.groupby("category"):
        n = d.set_index("week")["items"].reindex(range(begin - 30, last + 1))
        usual = n.shift(4).rolling(26, min_periods=13).median()
        ratio, at = (n / usual).loc[begin:].dropna(), 0
        while (rang := alarm(ratio.to_numpy()[at:])) is not None:
            week = int(ratio.index[at + rang])
            rows.append({"category": category, "week": week, "products": n.loc[week], "usual": usual.loc[week], "ratio": ratio.loc[week]})
            at += rang + 26
    return pd.DataFrame(rows, columns=["category", "week", "products", "usual", "ratio"])
