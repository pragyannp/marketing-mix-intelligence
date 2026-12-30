"""The experiment inside the data: which stores got other prices, when, and what shoppers did about it.

The groups are found from the prices alone. What was sold is never looked at before the groups are fixed.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from . import settings as s

BEFORE, DURING = (100, 143), (205, 221)  # weeks in which the usual place of a store's price, and its place in the experiment, are read
WINDOW = (150, 290)  # the weeks of the estimate: before the prices moved, while they were apart, and after they came back
GROUPS = ["much lower", "lower", "left alone", "higher"]


def wide(table: pd.DataFrame, category: str, column: str, weeks: tuple[int, int] = WINDOW) -> pd.DataFrame:
    """Stores down, weeks across, without the thin store-weeks."""
    part = table[(table.category == category) & table.week.between(*weeks) & table.use]
    return part.pivot(index="store", columns="week", values=column)


def shifts(table: pd.DataFrame) -> pd.DataFrame:
    """How far each store moved away from its own usual price position, in every category."""
    out = {}
    for category, part in table[table.use].groupby("category"):
        before, during = (part[part.week.between(*w)].groupby("store").against_others.agg(["mean", "size"]) for w in (BEFORE, DURING))
        out[category] = (during["mean"] - before["mean"]).where((before["size"] > 20) & (during["size"] > 10))
    return pd.DataFrame(out)


def in_experiment(moves: pd.DataFrame, least: float = 0.6) -> list[str]:
    """The categories in which the same stores moved the same way as in the others."""
    return [c for c in moves if moves[c].corr(moves.drop(columns=c).median(axis=1)) > least]


def split(values: np.ndarray, parts: int) -> list[float]:
    """The cuts that leave the least spread inside the parts (tried out completely, which is quick for some 80 stores)."""
    v = np.sort(values)
    n, one, two = len(v), np.r_[0, np.cumsum(v)], np.r_[0, np.cumsum(v**2)]
    spread = lambda a, b: two[b] - two[a] - (one[b] - one[a]) ** 2 / (b - a)
    best = min(combinations(range(3, n - 2), parts - 1), key=lambda c: sum(spread(a, b) for a, b in zip((0, *c), (*c, n))))
    return [(v[i - 1] + v[i]) / 2 for i in best]


def groups(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    moves = shifts(table)
    core = in_experiment(moves)
    shift = moves[core].median(axis=1).dropna()
    cuts = split(shift.to_numpy(), len(GROUPS))
    return pd.DataFrame({"shift": shift, "group": pd.cut(shift, [-np.inf, *cuts, np.inf], labels=GROUPS).astype(str)}), core


def mean_of(a, axis: int = 0) -> np.ndarray:
    """The mean of what is there. A week without a single record stays empty, without a warning."""
    a = np.asarray(a, float)
    there = np.isfinite(a)
    n = there.sum(axis)
    return np.where(n > 0, np.where(there, a, 0.0).sum(axis) / np.maximum(n, 1), np.nan)


def clean_out(y: np.ndarray, trend: bool = True, rounds: int = 25) -> np.ndarray:
    """Take out what belongs to the store, to the week, and to each store's own slow drift. Missing cells stay out of every average."""
    there = np.isfinite(y)
    y, t = np.where(there, y, 0.0), (np.linspace(-1, 1, y.shape[1]) * there)
    for _ in range(rounds):
        y = y - y.sum(0) / np.maximum(there.sum(0), 1) * there
        y = y - (y.sum(1) / np.maximum(there.sum(1), 1))[:, None] * there
        if trend:
            y = y - ((y * t).sum(1) / np.maximum((t**2).sum(1), 1e-12))[:, None] * t
    return y


def estimate(price: np.ndarray, outcome: np.ndarray, group: np.ndarray, trend: bool = True) -> tuple[float, float]:
    """The elasticity, with the group as the instrument: only price moves that the experiment made are used. Errors are by store."""
    there = np.isfinite(price) & np.isfinite(outcome)
    price, outcome = np.where(there, price, np.nan), np.where(there, outcome, np.nan)
    given = np.full(price.shape, np.nan)
    for g in np.unique(group):
        given[group == g] = mean_of(price[group == g])
    p, y, z = (clean_out(a, trend) for a in (price, outcome, np.where(there, given, np.nan)))
    effect = (z * y).sum() / (z * p).sum()
    return effect, np.sqrt(((z * (y - effect * p)).sum(1) ** 2).sum()) / abs((z * p).sum())


def log(frame: pd.DataFrame) -> pd.DataFrame:
    return np.log(frame.where(frame > 0))


def panel(table: pd.DataFrame, category: str, arms: pd.DataFrame, column: str, weeks: tuple[int, int] = WINDOW) -> np.ndarray:
    y = wide(table, category, column, weeks).reindex(index=arms.index, columns=range(weeks[0], weeks[1] + 1))
    return (y if column == "against_others" else log(y)).to_numpy()


def by_category(table: pd.DataFrame, arms: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    rows, g = [], arms.group.to_numpy()
    for c in categories:
        price, volume, margin = (panel(table, c, arms, k) for k in ("against_others", "volume", "margin"))
        (e, se), (e0, se0), (m, mse) = estimate(price, volume, g), estimate(price, volume, g, trend=False), estimate(price, margin, g)
        rows.append({"category": c, "elasticity": e, "se": se, "without_trends": e0, "se_without_trends": se0, "margin_elasticity": m, "margin_se": mse})
    return pd.DataFrame(rows)


def together(table: pd.DataFrame, arms: pd.DataFrame, categories: list[str], column: str = "volume", weeks: tuple[int, int] = WINDOW) -> tuple[np.ndarray, np.ndarray]:
    """All categories as one: the mean of what each did against its own week. The same stores are in all of them, so they are no separate proofs."""
    out = []
    for k in ("against_others", column):
        layers = [panel(table, c, arms, k, weeks) for c in categories]
        layers = [a - mean_of(a) for a in layers]
        # every category against its own usual level in the store. Otherwise the mean would jump whenever a category is missing for a week
        layers = np.array([a - mean_of(a, axis=1)[:, None] for a in layers])
        layers[:, :, np.isfinite(layers).any(axis=1).mean(axis=0) < 0.5] = np.nan  # weeks in which fewer than half of the categories can be used
        out.append(mean_of(layers))
    return out[0], out[1]


def by_group(layers: dict[str, np.ndarray], group: np.ndarray, quiet: tuple[int, int] = (150, 188)) -> pd.DataFrame:
    """Week by week, how far each group of stores stood from the stores that were left alone, since the quiet weeks before the experiment."""
    out = []
    for g in GROUPS:
        d = pd.DataFrame({k: mean_of(a[group == g]) - mean_of(a[group == "left alone"]) for k, a in layers.items()})
        d.index = np.arange(WINDOW[0], WINDOW[1] + 1)
        out.append((d - d.loc[quiet[0] : quiet[1]].mean()).rename_axis("week").reset_index().assign(group=g))
    return pd.concat(out)[["group", "week", *layers]]


PERIODS = {"during the experiment": (200, 222), "the year after it": (240, 290), "the last ten weeks of that year": (281, 290)}


def during_and_after(layers: dict[str, np.ndarray], group: np.ndarray, quiet: tuple[int, int] = (150, 188), times: int = 4000) -> pd.DataFrame:
    """Each group against the stores that were left alone, while the prices differed and in the year when they were equal again.

    `share_of_shuffles_as_strong` deals the stores of the two groups anew, by chance.
    """
    rng, rows = np.random.default_rng(s.SEED), []
    weeks = lambda a, span: mean_of(a[:, span[0] - WINDOW[0] : span[1] - WINDOW[0] + 1], axis=1)
    for what, a in layers.items():
        for period, span in PERIODS.items():
            moved = weeks(a, span) - weeks(a, quiet)
            for g in GROUPS:
                if g == "left alone":
                    continue
                own, other = (moved[(group == k) & np.isfinite(moved)] for k in (g, "left alone"))
                both, gap = np.concatenate([own, other]), own.mean() - other.mean()
                dealt = [(lambda d: d[: len(own)].mean() - d[len(own) :].mean())(rng.permutation(both)) for _ in range(times)]
                rows.append({"what": what, "period": period, "group": g, "change": np.expm1(gap), "se": np.hypot(own.std(ddof=1) / len(own) ** 0.5, other.std(ddof=1) / len(other) ** 0.5), "share_of_shuffles_as_strong": np.mean(np.abs(dealt) >= abs(gap))})
    return pd.DataFrame(rows)


def shuffle(price: np.ndarray, outcome: np.ndarray, group: np.ndarray, times: int = 999) -> tuple[float, np.ndarray]:
    """What the same calculation says when the stores are dealt into groups by chance."""
    rng, there = np.random.default_rng(s.SEED), np.isfinite(price) & np.isfinite(outcome)
    names = np.unique(group)
    paths = {g: mean_of(price[group == g]) for g in names}
    y = clean_out(np.where(there, outcome, np.nan))

    def slope(dealt: np.ndarray) -> float:
        z = clean_out(np.where(there, np.vstack([paths[g] for g in dealt]), np.nan), rounds=8)
        return (z * y).sum() / (z**2).sum()

    return slope(group), np.array([slope(rng.permutation(group)) for _ in range(times)])


def slope(dose: np.ndarray, change: np.ndarray) -> tuple[float, float]:
    """A straight line through the stores, with errors that allow a different spread in each of them."""
    there = np.isfinite(dose) & np.isfinite(change)
    if there.sum() < 20:  # a week that the university marked as a whole
        return np.nan, np.nan
    d, y = dose[there] - dose[there].mean(), change[there] - change[there].mean()
    b = (d * y).sum() / (d**2).sum()
    n = there.sum()
    return b, np.sqrt((d**2 * (y - b * d) ** 2).sum() * n / (n - 2)) / (d**2).sum()


def path(table: pd.DataFrame, arms: pd.DataFrame, categories: list[str], quiet: tuple[int, int] = (150, 188)) -> pd.DataFrame:
    """Local projections: for every week, what happened since the quiet weeks, for each unit of price change that a store was given."""
    dose, rows = arms["shift"].to_numpy(), []
    price, volume = together(table, arms, categories)
    margin = together(table, arms, categories, "margin")[1]
    first = WINDOW[0]
    before = slice(quiet[0] - first, quiet[1] - first + 1)
    for week in range(WINDOW[0], WINDOW[1] + 1):
        row = {"week": week}
        for name, y in (("price", price), ("volume", volume), ("margin", margin)):
            row[name], row[f"{name}_se"] = slope(dose, y[:, week - first] - mean_of(y[:, before], axis=1))
        rows.append(row)
    return pd.DataFrame(rows)


def reduced(price: np.ndarray, outcome: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    """What the given price path says about an outcome directly. For a placebo, where the true answer is nothing."""
    there = np.isfinite(outcome)
    given = np.vstack([mean_of(price[group == g]) for g in group])
    there &= np.isfinite(given)
    z, y = (clean_out(np.where(there, a, np.nan)) for a in (given, outcome))
    b = (z * y).sum() / (z**2).sum()
    return b, np.sqrt(((z * (y - b * z)).sum(1) ** 2).sum()) / (z**2).sum()


def placebos(table: pd.DataFrame, arms: pd.DataFrame, core: list[str]) -> pd.DataFrame:
    g = arms.group.to_numpy()
    price, volume = together(table, arms, core)
    others = [c for c in s.CATEGORIES if c not in core and c in set(table.category)]
    rows = [("The experiment itself", *reduced(price, volume, g))]
    rows.append(("Categories that weren't in it", *reduced(price, together(table, arms, others)[1], g)))
    rows.append(("The experiment, against the other categories of the same store", *reduced(price, volume - together(table, arms, others)[1], g)))
    length = WINDOW[1] - WINDOW[0]
    for start in (5, 300 - length - 1 + 90):
        weeks = (start, start + length)
        rows.append((f"The same prices, pretended for weeks {weeks[0]} to {weeks[1]}", *reduced(price, together(table, arms, core, weeks=weeks)[1], g)))
    return pd.DataFrame(rows, columns=["test", "effect", "se"])


def balance(table: pd.DataFrame, arms: pd.DataFrame, core: list[str], stores: pd.DataFrame) -> pd.DataFrame:
    """Were the groups alike before it began? One line for each trait, with the chance of such differences under pure luck."""
    from scipy.stats import f_oneway

    volume = pd.DataFrame(together(table, arms, core, weeks=(100, 188))[1], index=arms.index)
    traits = {c: stores[c] for c in stores} | {
        "volume before (log)": log(table[table.category.isin(core) & table.week.between(100, 188) & table.use].groupby(["store", "week"]).volume.sum().groupby("store").mean().to_frame()).volume,
        "drift of the volume before": mean_of(volume.loc[:, 60:].to_numpy(), 1) - mean_of(volume.loc[:, :28].to_numpy(), 1),
    }
    rows = []
    for name, v in traits.items():
        d = pd.DataFrame({"v": pd.to_numeric(v if isinstance(v, pd.Series) else pd.Series(v, index=arms.index), errors="coerce"), "g": arms.group}).dropna()
        rows.append({"trait": name, **d.groupby("g").v.mean().reindex(GROUPS).to_dict(), "p": f_oneway(*[x.v for _, x in d.groupby("g")]).pvalue})
    return pd.DataFrame(rows)
