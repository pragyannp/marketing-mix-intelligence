"""Which shape does the answer to a promotion have? Five shapes, two rivals, the same folds for all of them.

Every fold learns from the past and is judged on the half year that follows. The plan of that half year (prices and promotions) is known,
as it is in a shop. The last year of the data stays untouched until the settings are chosen.
"""

from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from . import settings as s
from .mix import EXAM, LEARN, season

FOLDS = [(LEARN[0], end, end + 26) for end in (239, 265, 291, 317)]  # learn from, learn until, judge until
FINAL = (LEARN[0], LEARN[1], EXAM[1])
SHAPES = ["no promotions", "straight line", "flattening", "flattening, carried over", "flattening, with a dip"]
GRID = {"waves": [2, 3], "penalty": [0.3, 1.0, 3.0, 10.0], "half_life": [7, 13, 26, 52, 1000]}
ONLY = {
    "flattening": {"soon": [1.0, 3.0, 6.0, 12.0]},
    "flattening, carried over": {"soon": [1.0, 3.0, 6.0, 12.0], "keep": [0.1, 0.3, 0.6]},
    "flattening, with a dip": {"soon": [1.0, 3.0, 6.0, 12.0], "past": [2, 4, 8]},
}


def carried(promo: np.ndarray, keep: float) -> np.ndarray:
    """Adstock: a part of last week's push is still there this week."""
    out, now = np.empty(len(promo)), 0.0
    for i, v in enumerate(promo):
        now = v + keep * now
        out[i] = now
    return out


def plain(parts: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    """The same tables as bare arrays, because the race goes through them some hundred thousand times."""
    out = {}
    for category, d in parts.items():
        out[category] = {k: d[k].to_numpy(float) for k in ("week", "promo", "price")} | {"y": d.y.fillna(0).to_numpy(float), "seen": (d.seen & d.y.notna()).to_numpy()}
        out[category]["seasons"] = season(out[category]["week"], 3)
        out[category]["past"] = {n: d.promo.shift().rolling(n, min_periods=1).mean().fillna(0).to_numpy(float) for n in (2, 4, 8)}
    return out


def columns(d: dict, shape: str, waves: int, soon: float = 1.0, keep: float = 0.0, past: int = 4) -> np.ndarray:
    bend = lambda v: (1 - np.exp(-v / soon)) / (1 - np.exp(-1 / soon))
    out = [np.ones(len(d["week"])), (d["week"] - 220) / 100, *d["seasons"].T[: 2 * waves], 5 * d["price"]]
    if shape == "straight line":
        out.append(d["promo"])
    elif shape == "flattening, carried over":
        out.append(bend(carried(d["promo"], keep)))
    elif shape != "no promotions":
        out.append(bend(d["promo"]))
    if shape == "flattening, with a dip":
        out.append(d["past"][past])
    return np.column_stack(out)


def forecast(d: dict, z: np.ndarray, fold: tuple[int, int, int], penalty: float, half_life: float) -> tuple[np.ndarray, np.ndarray]:
    """Ridge regression in which old weeks count less. Returns the forecast and which rows it is for."""
    week, seen = d["week"], d["seen"]
    learn, judge = seen & (week >= fold[0]) & (week <= fold[1]), seen & (week > fold[1]) & (week <= fold[2])
    x = z[learn]
    weighted = x.T * 0.5 ** ((fold[1] - week[learn]) / half_life)
    square = weighted @ x
    square[np.arange(1, len(square)), np.arange(1, len(square))] += penalty  # the level itself is not pulled towards zero
    return z @ np.linalg.solve(square, weighted @ d["y"][learn]), judge


def score(arrays: dict[str, dict], shape: str, folds: list, **settings) -> pd.DataFrame:
    rows, own = [], {k: v for k, v in settings.items() if k in ("waves", "soon", "keep", "past")}
    for category, d in arrays.items():
        z = columns(d, shape, **own)
        for i, fold in enumerate(folds):
            if (d["seen"] & (d["week"] >= fold[0]) & (d["week"] <= fold[1])).sum() < 60:
                continue
            guess, judge = forecast(d, z, fold, settings["penalty"], settings["half_life"])
            if judge.sum() >= 8:
                rows.append((category, i, float(np.sqrt(((d["y"] - guess)[judge] ** 2).mean()))))
    return pd.DataFrame(rows, columns=["category", "fold", "rmse"])


def last_year(parts: dict[str, pd.DataFrame], folds: list) -> pd.DataFrame:
    """The rule without a model: the same week one year ago."""
    rows = []
    for category, d in parts.items():
        ago = d.set_index("week").y.shift(52).to_numpy()
        for i, fold in enumerate(folds):
            judge = d.seen.to_numpy() & (d.week > fold[1]).to_numpy() & (d.week <= fold[2]).to_numpy() & np.isfinite(ago) & d.y.notna().to_numpy()
            if judge.sum() >= 8:
                rows.append((category, i, float(np.sqrt(((d.y.to_numpy() - ago)[judge] ** 2).mean()))))
    return pd.DataFrame(rows, columns=["category", "fold", "rmse"])


BOOST_GRID = [{"num_leaves": n, "learning_rate": r, "n_estimators": t, "min_child_samples": m} for n, r, t, m in product((8, 31), (0.03, 0.08), (150, 400), (20, 60))]
BOOST_HAND = {"num_leaves": 31, "learning_rate": 0.08, "n_estimators": 150, "min_child_samples": 20}


def boosting(parts: dict[str, pd.DataFrame], folds: list, options: dict) -> pd.DataFrame:
    """Boosted trees that learn from all categories at once and know everything the other models know, and what was sold a year ago as well."""
    from lightgbm import LGBMRegressor

    rows = []
    for i, fold in enumerate(folds):
        learn, judge = [], []
        for number, (category, d) in enumerate(parts.items()):
            level = d[d.seen & d.week.between(fold[1] - 25, fold[1])].y.mean()  # trees can't follow a level, so they get the latest one
            x = pd.DataFrame({"promo": d.promo, "after": d.after, "price": d.price, "past_year": d.y.shift(52) - level, "sin": np.sin(2 * np.pi * d.week / 52.18), "cos": np.cos(2 * np.pi * d.week / 52.18), "category": number})
            x["y"], x["level"], x["name"], x["week"] = d.y, level, category, d.week
            x = x[d.seen & d.y.notna()]
            learn.append(x[x.week.between(*fold[:2])])
            judge.append(x[(x.week > fold[1]) & (x.week <= fold[2])])
        a, b = pd.concat(learn), pd.concat(judge)
        a, b = a[np.isfinite(a.level)], b[np.isfinite(b.level)]
        use = ["promo", "after", "price", "past_year", "sin", "cos", "category"]
        model = LGBMRegressor(**options, random_state=s.SEED, n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True).fit(a[use], a.y - a.level, categorical_feature=["category"])
        miss = (b.y - b.level - model.predict(b[use])) ** 2
        g = miss.groupby(b.name).agg(["mean", "size"])
        rows += [(c, i, float(np.sqrt(v))) for c, v in g[g["size"] >= 8]["mean"].items()]
    return pd.DataFrame(rows, columns=["category", "fold", "rmse"])


def tries(arrays: dict[str, dict], shape: str) -> list[dict]:
    from threadpoolctl import threadpool_limits

    rows, grid = [], GRID | ONLY.get(shape, {})
    with threadpool_limits(1):  # many small sums: one thread is faster than four that wait for each other
        for values in product(*grid.values()):
            chosen = dict(zip(grid, values))
            r = score(arrays, shape, FOLDS, **chosen).groupby("fold").rmse.mean()
            rows.append({"model": shape, **chosen, "error": r.mean(), "spread": r.std()})
    return rows


def search(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every setting that was tried, with its error over the four folds."""
    from concurrent.futures import ProcessPoolExecutor

    arrays, rows = plain(parts), []
    with ProcessPoolExecutor(s.WORKERS) as pool:
        for found in pool.map(tries, [arrays] * len(SHAPES), SHAPES):
            rows += found
    for options in BOOST_GRID:
        r = boosting(parts, FOLDS, options).groupby("fold").rmse.mean()
        rows.append({"model": "boosted trees", **options, "error": r.mean(), "spread": r.std()})
    return pd.DataFrame(rows)


HAND = {"waves": 2, "penalty": 1.0, "half_life": 1000, "soon": 3.0, "keep": 0.3, "past": 4}  # what I would have taken without a search


def exam(parts: dict[str, pd.DataFrame], found: pd.DataFrame) -> pd.DataFrame:
    """The best setting of every model, and the setting by hand, on the year that nobody has looked at. One row for each category and model."""
    arrays, out = plain(parts), [last_year(parts, [FINAL]).assign(model="same week a year ago", settings="none")]
    for shape in SHAPES:
        names = [*GRID, *ONLY.get(shape, {})]
        best = found[found.model == shape].sort_values("error").iloc[0][names].to_dict() | {}
        for k in ("waves", "past"):
            if k in best:
                best[k] = int(best[k])
        for label, chosen in (("searched", best), ("by hand", {k: HAND[k] for k in names})):
            out.append(score(arrays, shape, [FINAL], **chosen).assign(model=shape, settings=label))
    best = found[found.model == "boosted trees"].sort_values("error").iloc[0]
    options = {k: (float if k == "learning_rate" else int)(best[k]) for k in BOOST_HAND}
    out += [boosting(parts, [FINAL], o).assign(model="boosted trees", settings=label) for label, o in (("searched", options), ("by hand", BOOST_HAND))]
    return pd.concat(out, ignore_index=True).drop(columns="fold")


FEATURES = {  # the columns of the curve with a dip, after the constant, for three waves
    "everyday price": [8], "promotion this week": [9], "promotions of the last four weeks": [10], "seasons": [2, 3, 4, 5, 6, 7], "trend": [1],
}  # fmt: skip


def left_out(parts: dict[str, pd.DataFrame], chosen: dict) -> pd.DataFrame:
    """What every group of features is worth: the error over the four folds when it is taken away."""
    arrays, rows = plain(parts), []
    for name, gone in {"nothing": [], **FEATURES}.items():
        misses = []
        for d in arrays.values():
            z = np.delete(columns(d, "flattening, with a dip", chosen["waves"], chosen["soon"], past=chosen["past"]), gone, axis=1)
            for i, fold in enumerate(FOLDS):
                guess, judge = forecast(d, z, fold, chosen["penalty"], chosen["half_life"])
                if judge.sum() >= 8 and (d["seen"] & (d["week"] <= fold[1])).sum() >= 60:
                    misses.append((i, float(np.sqrt(((d["y"] - guess)[judge] ** 2).mean()))))
        rows.append({"left out": name, "error": pd.DataFrame(misses).groupby(0)[1].mean().mean()})
    out = pd.DataFrame(rows)
    return out.assign(worth=out.error - out.error.iloc[0])
