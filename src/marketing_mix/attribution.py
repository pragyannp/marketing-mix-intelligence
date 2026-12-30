"""Who gets the credit for a sale? Six ways of sharing it between the messages a household met before.

A path is the list of messages in the order of time, together with whether a purchase followed. All six ways only share out what
happened. None of them asks what would have happened without the message, and `lift` shows how much that matters.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, pairwise
from math import factorial

import numpy as np
import pandas as pd

START, BOUGHT, NOTHING = "(start)", "(bought)", "(nothing)"


def by_rule(paths: list[tuple[str, ...]], bought: np.ndarray, half_life: float = 2.0) -> pd.DataFrame:
    """Attribution weights: all credit to the first message, to the last, the same for each, or more for the recent ones."""
    credit = {k: defaultdict(float) for k in ("first", "last", "equal", "fading")}
    for path, yes in zip(paths, bought):
        if not yes or not path:
            continue
        fade = 0.5 ** (np.arange(len(path))[::-1] / half_life)
        credit["first"][path[0]] += yes
        credit["last"][path[-1]] += yes
        for touch, w in zip(path, fade / fade.sum()):
            credit["equal"][touch] += yes / len(path)
            credit["fading"][touch] += yes * w
    return pd.DataFrame(credit).fillna(0.0)


def chance(steps: dict[str, dict[str, float]], without: str | None = None) -> float:
    """The chance of ending at a purchase in a Markov chain. A channel that is taken away leads to nothing."""
    states = [k for k in steps if k != without]
    place = {k: i for i, k in enumerate(states)}
    move, end = np.zeros((len(states), len(states))), np.zeros(len(states))
    for k in states:
        total = sum(steps[k].values())
        for to, n in steps[k].items():
            if to == BOUGHT:
                end[place[k]] += n / total
            elif to in place:
                move[place[k], place[to]] += n / total
    return float(np.linalg.solve(np.eye(len(states)) - move, end)[place[START]])


def markov(paths: list[tuple[str, ...]], bought: np.ndarray) -> pd.Series:
    """Removal effect: which share of the purchases disappears from the chain when a channel is taken out."""
    steps: dict = defaultdict(lambda: defaultdict(float))
    for path, yes in zip(paths, bought):
        chain = (START, *path, BOUGHT if yes else NOTHING)
        for a, b in pairwise(chain):
            steps[a][b] += 1
    whole = chance(steps)
    loss = pd.Series({k: 1 - chance(steps, without=k) / whole for k in steps if k != START})
    return loss / loss.sum() * sum(bool(p) and bool(y) for p, y in zip(paths, bought))


def shapley(paths: list[tuple[str, ...]], bought: np.ndarray) -> pd.Series:
    """Every channel gets its mean contribution over all orders in which the channels could have joined."""
    sets = pd.DataFrame({"set": [frozenset(p) for p in paths], "yes": np.asarray(bought, float)}).groupby("set").yes.agg(["sum", "size"])
    channels = sorted(set().union(*sets.index))
    n = len(channels)
    worth = {}
    for size in range(n + 1):
        for c in combinations(channels, size):
            inside = [k for k in sets.index if k and k <= frozenset(c)]
            worth[frozenset(c)] = float(sets.loc[inside, "sum"].sum()) if inside else 0.0
    out = {}
    for k in channels:
        others = [c for c in channels if c != k]
        out[k] = sum(
            factorial(size) * factorial(n - size - 1) / factorial(n) * (worth[frozenset((*c, k))] - worth[frozenset(c)]) for size in range(n) for c in combinations(others, size)
        )
    return pd.Series(out)


def lift(met: pd.DataFrame, bought: np.ndarray, before: np.ndarray) -> pd.Series:
    """Purchases that would be missing without each channel, from a logit that also knows how the household bought before."""
    from sklearn.linear_model import LogisticRegression

    x = met.to_numpy(float)
    known = np.column_stack([x, before])
    model = LogisticRegression(C=1e4, max_iter=2000).fit(known, bought)
    now = model.predict_proba(known)[:, 1]
    out = {}
    for i, name in enumerate(met.columns):
        gone = known.copy()
        gone[:, i] = 0
        out[name] = float((now - model.predict_proba(gone)[:, 1]).sum())
    return pd.Series(out)


def everything(paths: list[tuple[str, ...]], bought: np.ndarray, before: np.ndarray) -> pd.DataFrame:
    table = by_rule(paths, bought)
    table["markov"], table["shapley"] = markov(paths, bought), shapley(paths, bought)
    met = pd.DataFrame({k: [k in p for p in paths] for k in table.index})
    table["lift"] = lift(met, bought, before)
    return table.fillna(0.0)
