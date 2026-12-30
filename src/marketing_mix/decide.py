"""From an elasticity to money: what a price or a promotion earns, and which decision follows."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import experiment
from .experiment import GROUPS
from .mix import LEARN, PAST, QUARTER, season

BEFORE, DURING = (150, 188), (200, 222)  # quiet weeks, and the weeks in which the prices stood fully apart


def margin_change(elasticity, step, share, paid=None):
    """Margin in dollars after the everyday price moved by `step` (in logs), as a change from today. share: margin in one dollar of sales.

    The goods cost the same as before, so the whole price change goes into the margin, and the lost or won pieces are multiplied on top.
    Goods on promotion keep their price when the everyday price moves. `paid` is therefore how far the price that people really paid moved.
    """
    paid = step if paid is None else paid
    return np.exp(np.asarray(elasticity) * step) * (np.exp(paid) - (1 - share)) / share - 1


def break_even(share):
    """The elasticity at which a small price change earns nothing. Closer to zero: raise. Further away: cut."""
    return -1 / np.asarray(share)


def shares(table: pd.DataFrame) -> pd.Series:
    """Margin in one dollar of sales, in the quiet weeks before the experiment."""
    q = table[table.use & table.week.between(*BEFORE) & table.margin.notna()]
    total = q.groupby("category")[["margin", "sales"]].sum()
    return total.margin / total.sales


def what_happened(table: pd.DataFrame, arms: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """For each category and group of stores: how far the price moved, and what the margin did, against the stores that were left alone."""
    rows = []
    for c in categories:
        moves = {}
        for column in ("against_others", "margin", "volume", "paid"):
            y = experiment.panel(table, c, arms, "sales" if column == "paid" else column)
            if column == "paid":  # money per piece, with the pieces counted at prices that never change
                y = y - experiment.panel(table, c, arms, "volume")
            y = pd.DataFrame(y, index=arms.index, columns=range(experiment.WINDOW[0], experiment.WINDOW[1] + 1))
            y = y - y[arms.group == "left alone"].mean()
            moves[column] = y.loc[:, DURING[0] : DURING[1]].mean(axis=1) - y.loc[:, BEFORE[0] : BEFORE[1]].mean(axis=1)
        for g in GROUPS:
            if g != "left alone":
                m = pd.DataFrame(moves)[arms.group == g].dropna()
                rows.append({"category": c, "group": g, "price": m.against_others.mean(), "paid": m.paid.mean(), "margin": np.exp(m.margin.mean()) - 1, "volume": np.exp(m.volume.mean()) - 1, "stores": len(m)})
    return pd.DataFrame(rows)


def promised(happened: pd.DataFrame, elasticity: dict[str, pd.Series], share: pd.Series) -> pd.DataFrame:
    """What every model would have promised for exactly these price changes, next to what the tills showed."""
    out = happened.copy()
    for name, e in elasticity.items():
        out[name] = margin_change(out.category.map(e), out.price, out.category.map(share), out.paid)
    return out


def curve(promo, soon):
    """The response curve: 0 without a promotion, 1 in a strong week, and flatter the sooner a category has had enough."""
    return (1 - np.exp(-np.asarray(promo) / soon)) / (1 - np.exp(-1 / soon))


def promotion_profit(promo, lift, soon, dip, share, strong, base=1.0, maker=0.0):
    """What a promotion week earns more than a week without one, in the money of `base` (sales of an ordinary week).

    promo is measured in strong weeks, strong is how far the price that people really pay falls in such a week (in logs). It is more than the
    mean price cut on the shelf, because everybody reaches for exactly the things that are cheaper. maker: the part of the discount that the maker of the goods pays back to the shop. The weeks afterwards sell a little less, at the full margin.
    """
    promo = np.asarray(promo, float)
    pieces = np.exp(lift * curve(promo, soon))
    now = pieces * (1 - (1 - maker) * -np.expm1(-strong * promo) - (1 - share))
    later = share * np.expm1(dip * promo / PAST) * PAST
    return base * (now - share + later)


def discount(promo, lift, soon, strong, base=1.0):
    """The dollars that are given away on the shelf in such a week."""
    promo = np.asarray(promo, float)
    return -base * np.exp(lift * curve(promo, soon)) * np.expm1(-strong * promo)


def share_out(budget: float, profit, cost, n: int, most=1.5, step: float = 0.01) -> np.ndarray:
    """Give a discount budget away in small steps, each time to the category in which the next dollar earns the most.

    most: no category gets a stronger push than it has often seen. profit and cost take the category and the size of its promotion. Exact as long as every next dollar in a category earns less than the one before.
    """
    promo, spent, most = np.zeros(n), 0.0, np.broadcast_to(most, n)
    while True:
        best, where, price = -np.inf, None, 0.0
        for i in range(n):
            if promo[i] + step > most[i]:
                continue
            c = cost(i, promo[i] + step) - cost(i, promo[i])
            worth = (profit(i, promo[i] + step) - profit(i, promo[i])) / c
            if spent + c <= budget + 1e-9 and worth > best:
                best, where, price = worth, i, c
        if where is None:
            return promo
        promo[where] += step
        spent += price


def measured(d: pd.DataFrame, soon: float, column: str = "earned", afterwards: bool = True) -> dict:
    """What the till says about a strong promotion week of one category: the margin really earned, as a share of a usual week.

    Each week is compared with its own quarter. The four weeks afterwards are added in. Errors allow for neighbouring weeks that resemble
    each other (Newey and West, 1987). It is an association: the shop chose these weeks itself.
    """
    d = d[d.week.between(*LEARN)].sort_values("week").reset_index(drop=True)
    quarter = pd.get_dummies((d.week - LEARN[0]) // QUARTER).to_numpy(float)
    x = np.column_stack([curve(d.promo, soon), d.after, d.price, season(d.week.to_numpy()), quarter])
    use = (d.seen & d[column].notna()).to_numpy()
    x, y = np.where(use[:, None], x, 0), np.where(use, d[column], 0)
    inside = np.linalg.pinv(x.T @ x)
    b = inside @ x.T @ y
    score = x * (y - x @ b)[:, None]
    middle = score.T @ score
    for lag in range(1, PAST + 1):
        cross = score[lag:].T @ score[:-lag]
        middle += (1 - lag / (PAST + 1)) * (cross + cross.T)
    pick = np.zeros(len(b))
    pick[: 1 + afterwards] = 1  # the week itself, and a quarter of the push in each of the four weeks afterwards
    return {"change": float(pick @ b), "se": float(np.sqrt(pick @ inside @ middle @ inside @ pick)), "weeks": int(use.sum())}


def advice(elasticity: pd.Series, cut: pd.Series | float) -> pd.Series:
    """Raise when customers react less than the cut, and lower when they react more."""
    return pd.Series(np.where(elasticity > cut, "raise", "lower"), index=elasticity.index)
