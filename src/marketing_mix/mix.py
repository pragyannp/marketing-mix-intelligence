"""The centre: one Bayesian marketing mix model for all categories, which has read the experiment.

What the history says about everyday prices is the true effect plus a bend. The experiment shows the true effect where it was run,
so the usual size of the bend can be learnt there and taken out everywhere, also in the categories that nobody has tested.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import settings as s

os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")  # everything is compiled with Numba, so that nobody needs a C++ compiler for it

LEARN, EXAM = (100, 343), (344, 395)  # 1991 to April 1996, and one year that the model hasn't seen
PAST = 4  # weeks after a promotion in which the cupboards are still full
QUARTER = 13  # the level of a category may move from quarter to quarter
KNOTS = (EXAM[1] - LEARN[0]) // QUARTER + 2


def chain(table: pd.DataFrame, least_weeks: int = 180, begins: int = 145) -> tuple[pd.DataFrame, list[str]]:
    """One row for each category and week, as the mean over the stores, each against its own level. Returns also what was left out."""
    t = table[table.use & table.week.between(LEARN[0] - 10, EXAM[1]) & (table.volume > 0)]
    out, short = [], []
    for category, d in t.groupby("category"):
        full = d.groupby("week").size().loc[lambda n: n > s.STORES_TO_COMPARE]
        if (full.index <= LEARN[1]).sum() < least_weeks or full.index.min() > begins or (d.on_deal > 0).mean() < 0.05:
            short.append(category)
            continue
        weeks = d.groupby("store").week.transform("size")
        d = d[weeks > 180].assign(y=lambda x: np.log(x.volume), earned=lambda x: x.margin / x.groupby("store").margin.transform("mean"), paid=lambda x: np.log(x.sales.where(x.sales > 0) / x.volume))
        d[["y", "paid"]] -= d.groupby("store")[["y", "paid"]].transform("mean")
        g = d.groupby("week")[["y", "earned", "paid", "everyday", "depth", "on_deal"]].mean().reindex(range(LEARN[0] - 10, EXAM[1] + 1))
        g["seen"] = g.index.isin(full.index)
        g[["everyday", "depth", "on_deal"]] = g[["everyday", "depth", "on_deal"]].interpolate(limit_direction="both")
        g["past"] = g.depth.shift().rolling(PAST, min_periods=1).mean().fillna(0)
        out.append(g.assign(category=category).reset_index())
    return pd.concat(out, ignore_index=True), short


def design(d: pd.DataFrame, scale: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Promotions are measured in strong weeks of the same category (1 = deeper than three out of four weeks with a promotion)."""
    if scale is None:
        learn = d[d.week.between(*LEARN)]
        scale = pd.DataFrame({"strong": learn[learn.depth > 0].groupby("category").depth.quantile(0.75), "usual": learn.groupby("category").everyday.mean()})
    x = d.join(scale, on="category")
    x["promo"], x["after"], x["price"] = x.depth / x.strong, x.past / x.strong, x.everyday - x.usual
    return x, scale


def season(week: np.ndarray, waves: int = 3) -> np.ndarray:
    return np.column_stack([f(2 * np.pi * k * week / 52.18) for k in range(1, waves + 1) for f in (np.sin, np.cos)])


def between(week: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The quarter a week belongs to, and how far it is on the way to the next one."""
    at = (np.asarray(week) - LEARN[0]) / QUARTER
    return np.floor(at).astype(int), at - np.floor(at)


def rough_guess(x: pd.DataFrame, categories: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """An ordinary regression for each category: about where the answer lies, and how its parts hang together.

    The sampler walks in these coordinates. It changes no result, only the time: the paths become some thirty times shorter.
    """
    size = KNOTS + 6 + 3
    steps = np.diff(np.eye(KNOTS), axis=0)
    prior = np.diag(np.r_[np.full(KNOTS, 0.1), np.full(6, 1 / 0.1**2), np.full(3, 0.5)])
    prior[:KNOTS, :KNOTS] += steps.T @ steps / 0.06**2
    middle, shape = np.zeros((len(categories), size)), np.zeros((len(categories), size, size))
    for k, category in enumerate(categories):
        d = x[x.category == category]
        q, way = between(d.week)
        z = np.zeros((len(d), size))
        z[np.arange(len(d)), q], z[np.arange(len(d)), q + 1] = 1 - way, way
        z[:, KNOTS : KNOTS + 6] = season(d.week.to_numpy())
        z[:, -3], z[:, -2], z[:, -1] = d.price, (1 - np.exp(-d.promo / 2)) / (1 - np.exp(-0.5)), d.after
        noise = 0.15
        for _ in range(4):
            precision = z.T @ z / noise**2 + prior
            middle[k] = np.linalg.solve(precision, z.T @ d.y.to_numpy() / noise**2)
            noise = 1.4826 * np.abs(d.y - z @ middle[k]).median()
        shape[k] = np.linalg.inv(np.linalg.cholesky(precision)).T
    return middle, shape


def model(x: pd.DataFrame, categories: list[str], experiment: pd.DataFrame | None, shared_error: float = 0.1):
    """The equations. x holds the weeks to learn from, experiment the elasticity and its error for the categories where one was run.

    shared_error: the error of the experiment as a whole. The same stores are in every category, so 23 categories aren't 23 proofs.
    """
    import pymc as pm

    c = pd.Categorical(x.category, categories=categories).codes.astype(int)
    waves, n = season(x.week.to_numpy()), len(categories)
    q, way = between(x.week)
    where, shape = rough_guess(x, categories)
    prior = lambda name, value, mu, sigma: pm.Potential(name, pm.logp(pm.Normal.dist(mu, sigma), value).sum())
    with pm.Model() as m:
        # everything that is added up in a category, in the coordinates of the rough guess. The priors follow below
        steps = pm.Flat("steps", shape=(n, where.shape[1]), initval=np.zeros(where.shape))
        parts = where + pm.math.sum(shape * steps[:, None, :], axis=2)
        level, yearly = pm.Deterministic("level", parts[:, :KNOTS]), pm.Deterministic("season", parts[:, KNOTS : KNOTS + 6])
        history, lift, dip = parts[:, -3], pm.Deterministic("lift", parts[:, -2]), pm.Deterministic("dip", parts[:, -1])

        # a level that wanders from quarter to quarter, and the year with its seasons
        rough = pm.LogNormal("rough", pm.Normal("rough_middle", np.log(0.06), 0.5), pm.HalfNormal("rough_apart", 0.5), shape=n)
        prior("level_begins", level[:, 0], 0, 0.5)
        prior("level_moves", level[:, 1:] - level[:, :-1], 0, rough[:, None])
        prior("season_prior", yearly, 0, pm.HalfNormal("season_spread", 0.2, shape=6))

        # everyday prices: the true effect, and the bend that the history puts on top of it
        price = pm.Deterministic("price", pm.Normal("price_middle", -0.5, 1) + pm.HalfNormal("price_apart", 0.5) * pm.Normal("price_z", 0, 1, shape=n))
        prior("history_prior", history, price + pm.Normal("bend_middle", 0, 1), pm.HalfNormal("bend_apart", 1))
        pm.Deterministic("bend", history - price)

        # promotions: the lift of a strong week, how soon more of it stops helping, and the empty weeks afterwards
        prior("lift_prior", lift, pm.Normal("lift_middle", 0.3, 0.3), pm.HalfNormal("lift_apart", 0.3))
        prior("dip_prior", dip, pm.Normal("dip_middle", 0, 0.2), pm.HalfNormal("dip_apart", 0.2))
        soon = pm.Deterministic("soon", pm.math.exp(pm.Normal("soon_middle", 0.7, 0.7) + pm.HalfNormal("soon_apart", 0.5) * pm.Normal("soon_z", 0, 1, shape=n)))
        curve = (1 - pm.math.exp(-x.promo.to_numpy() / soon[c])) / (1 - pm.math.exp(-1 / soon[c]))

        noise = pm.HalfNormal("noise", 0.3, shape=n)
        expected = level[c, q] * (1 - way) + level[c, q + 1] * way + (yearly[c] * waves).sum(axis=1) + history[c] * x.price.to_numpy() + lift[c] * curve + dip[c] * x.after.to_numpy()
        pm.StudentT("sold", nu=4, mu=expected, sigma=noise[c], observed=x.y.to_numpy())  # wide tails, since some weeks are simply strange
        if experiment is not None:
            e = experiment[experiment.category.isin(categories)]
            shared = pm.Normal("shared", 0, shared_error)
            pm.Normal("tested", price[pd.Categorical(e.category, categories=categories).codes.astype(int)] + shared, e.se.to_numpy(), observed=e.elasticity.to_numpy())
    return m


def predict(draws: dict[str, np.ndarray], x: pd.DataFrame, categories: list[str], rng: np.random.Generator | None = None) -> np.ndarray:
    """Draws of the log volume for the rows of x (draws down, rows across), with the noise of single weeks when a generator is given."""
    c, p = pd.Categorical(x.category, categories=categories).codes.astype(int), draws
    soon = p["soon"][:, c]
    curve = (1 - np.exp(-x.promo.to_numpy() / soon)) / (1 - np.exp(-1 / soon))
    q, way = between(x.week)
    y = p["level"][:, c, q] * (1 - way) + p["level"][:, c, q + 1] * way + np.einsum("drk,rk->dr", p["season"][:, c], season(x.week.to_numpy()))
    y = y + (p["price"] + p["bend"])[:, c] * x.price.to_numpy() + p["lift"][:, c] * curve + p["dip"][:, c] * x.after.to_numpy()
    return y if rng is None else y + rng.standard_t(4, y.shape) * p["noise"][:, c]


def fit(x: pd.DataFrame, categories: list[str], experiment: pd.DataFrame | None, draws: int = 500, chains: int = 4, cores: int = 4, shared_error: float = 0.1):
    import arviz as az
    import nutpie

    ready = nutpie.compile_pymc_model(model(x, categories, experiment, shared_error), backend="numba")
    found = nutpie.sample(ready, draws=draws, tune=draws, chains=chains, cores=cores, target_accept=0.9, seed=s.SEED, progress_bar=False)
    keep = ["level", "rough", "season", "price", "bend", "lift", "soon", "dip", "noise", "price_middle", "price_apart", "bend_middle", "bend_apart", "lift_middle", "soon_middle", "dip_middle"] + (["shared"] if experiment is not None else [])
    health = az.summary(found, var_names=keep, kind="diagnostics")
    values = {k: found.posterior[k].to_numpy().reshape(-1, *found.posterior[k].shape[2:]) for k in keep}
    return values, {"worst_rhat": float(health.r_hat.max()), "least_ess": float(health.ess_bulk.min()), "divergences": int(found.sample_stats.diverging.sum())}
