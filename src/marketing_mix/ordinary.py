"""The ordinary marketing mix regression, in the versions that are used every day. It never sees the weeks of the experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .experiment import WINDOW

LEFT_OUT = (190, 236)  # the experiment, with the weeks in which its prices came and went


def features(part: pd.DataFrame) -> pd.DataFrame:
    d = part[["store", "week", "everyday", "depth", "on_deal"]].copy()
    d["volume"] = np.log(part.volume)
    d["price"] = part.everyday * (1 - part.on_deal) - part.depth  # everything in one number, as a simple model has it
    d["trend"] = part.week / 52
    for k in (1, 2):
        d[f"sin{k}"], d[f"cos{k}"] = np.sin(2 * np.pi * k * part.week / 52.18), np.cos(2 * np.pi * k * part.week / 52.18)
    return d.dropna()


CLOCK = ["trend", "sin1", "cos1", "sin2", "cos2"]
VERSIONS = {  # name: (price that is measured, other terms, by store, every week for itself)
    "one series for the chain": ("price", CLOCK, False, False),
    "store by store": ("price", CLOCK, True, False),
    "everyday prices, sales apart": ("everyday", ["depth", "on_deal", *CLOCK], True, False),
    "everyday prices, every week for itself": ("everyday", ["depth", "on_deal"], True, True),
}


def regress(d: pd.DataFrame, version: str) -> tuple[float, float]:
    """The price elasticity and its error, clustered by store (or by quarter of a year when there is only one series)."""
    price, others, by_store, by_week = VERSIONS[version]
    use = ["volume", price, *others]
    if by_store:
        x = d[use] - d.groupby("store")[use].transform("mean")
        if by_week:
            x = x - x.groupby(d.week).transform("mean")
        cluster = d.store.to_numpy()
    else:
        x = d.groupby("week")[use].mean()
        cluster = np.asarray(x.index) // 13
        x = x - x.mean()
    y, z = x.volume.to_numpy(), x[[price, *others]].to_numpy()
    inside = np.linalg.pinv(z.T @ z)
    b = inside @ z.T @ y
    scores = pd.DataFrame(z * (y - z @ b)[:, None]).groupby(cluster).sum().to_numpy()
    n = len(scores)
    return b[0], float(np.sqrt((inside @ (scores.T @ scores) @ inside)[0, 0] * n / (n - 1)))


def all_versions(table: pd.DataFrame, arms: pd.DataFrame, weeks: tuple[int, int] = (WINDOW[0] - 50, 395)) -> pd.DataFrame:
    rows = []
    for category, part in table[table.store.isin(arms.index) & table.week.between(*weeks) & ~table.week.between(*LEFT_OUT) & table.use].groupby("category"):
        d = features(part)
        rows += [(category, v, *regress(d, v)) for v in VERSIONS]
    return pd.DataFrame(rows, columns=["category", "version", "elasticity", "se"])
