"""The plan of the next price test. It is a plan: nobody has run it. Its size comes from what these stores really do when nothing is changed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings as s
from .experiment import log

QUIET = (238, 343)  # after the experiment, before the exam year
SURE = 1.96 + 0.84  # finds a true effect four times out of five, and is wrong one time in twenty


def panel(table: pd.DataFrame, categories: list[str]) -> np.ndarray:
    """Log volume of each store and week over all categories, each week against the other stores."""
    layers = []
    for c in categories:
        part = table[(table.category == c) & table.week.between(*QUIET) & table.use]
        y = log(part.pivot(index="store", columns="week", values="volume")).reindex(columns=range(QUIET[0], QUIET[1] + 1))
        layers.append(y.sub(y.median(axis=0), axis=1))
    stores = sorted(set.intersection(*[set(y.index) for y in layers]))
    cube = np.array([y.loc[stores].to_numpy() for y in layers])
    there = np.isfinite(cube)
    return np.where(there, cube, 0).sum(0) / np.where(there.sum(0) > len(layers) / 2, there.sum(0), np.nan)


def noise(y: np.ndarray, stores: int, before: int, during: int, times: int, rng: np.random.Generator) -> np.ndarray:
    """An A/A test, many times: stores are dealt into two groups, nothing is done, and the difference is measured as if something had been."""
    mean = lambda a: np.where((n := np.isfinite(a).sum(1)) >= a.shape[1] / 2, np.nansum(a, axis=1) / np.maximum(n, 1), np.nan)
    changes = [mean(y[:, b : b + during]) - mean(y[:, b - before : b]) for b in range(before, y.shape[1] - during + 1)]
    changes = [c for c in changes if np.isfinite(c).sum() >= stores * 0.9]  # some weeks are missing in the records of all stores
    out = []
    for _ in range(times):
        change = changes[rng.integers(len(changes))]
        dealt = rng.permutation(np.flatnonzero(np.isfinite(change)))[:stores]
        half = len(dealt) // 2
        out.append(change[dealt[:half]].mean() - change[dealt[half:]].mean())
    return np.array(out)


def plan(table: pd.DataFrame, categories: list[str], steps: tuple = (0.05, 0.10), times: int = 2000) -> pd.DataFrame:
    """For each size: the smallest change in volume, and the smallest elasticity, that the test would find."""
    y, rng, rows = panel(table, categories), np.random.default_rng(s.SEED), []
    for stores in (20, 40, len(y)):
        for during in (4, 8, 16, 26):
            sd = noise(y, stores, 26, during, times, rng).std()
            rows.append({"stores": stores, "weeks": during, "noise": sd, "smallest_volume_change": SURE * sd} | {f"smallest_elasticity_at_{step:.0%}": SURE * sd / step for step in steps})
    return pd.DataFrame(rows)
