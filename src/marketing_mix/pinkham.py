"""Vidale and Wolfe (1957) on 54 real years of one company: how advertising wins sales, and how sales fade without it.

    dS/dt = response * A * (1 - S / ceiling) - decay * S

Advertising only reaches those who don't buy yet, and a part of the buyers is lost every year. Money in thousands of dollars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

FIRST_YEAR = 1907
BOUNDS = (np.log([0.01, 0.01, 3500]), np.log([20, 0.99, 1e6]))


def step(p: np.ndarray, sales, advertising):
    """One year later: the exact solution of the equation when the advertising is spread evenly over the year.

    A plain yearly step would let the last dollar of a year work as well as the first one, and the best plan would jump
    between everything and nothing.
    """
    response, decay, ceiling = p
    speed = response * advertising / ceiling + decay
    target = response * advertising / speed
    return target + (sales - target) * np.exp(-speed)


def fit(sales: np.ndarray, advertising: np.ndarray, starts=((0.3, 4000), (0.3, 8000), (1, 8000), (2, 30000))) -> tuple[np.ndarray, np.ndarray]:
    miss = lambda q: step(np.exp(q), sales[:-1], advertising[1:]) - sales[1:]
    best = min((least_squares(miss, np.log([r, 0.3, m]), bounds=BOUNDS) for r, m in starts), key=lambda o: o.cost)
    return np.exp(best.x), -best.fun


def again(p: np.ndarray, errors: np.ndarray, sales: np.ndarray, advertising: np.ndarray, times: int, seed: int) -> np.ndarray:
    """How firm the three numbers are: the same company, with its yearly surprises dealt again."""
    rng, out = np.random.default_rng(seed), []
    for _ in range(times):
        s = [sales[0]]
        for a, e in zip(advertising[1:], rng.choice(errors - errors.mean(), len(errors))):
            s.append(max(step(p, s[-1], a) + e, 50.0))
        out.append(fit(np.array(s), advertising, starts=((p[0], p[2]),))[0])
    return np.array(out)


def race(sales: np.ndarray, advertising: np.ndarray, first: int = 34) -> pd.DataFrame:
    """Every year from 1941 on is forecast with the years before it. The advertising of the year itself is known, since it is a plan."""
    rows = []
    for i in range(first, len(sales)):
        line = np.linalg.lstsq(np.c_[np.ones(i - 1), sales[: i - 1], advertising[1:i]], sales[1:i], rcond=None)[0]
        p, _ = fit(sales[:i], advertising[:i])
        rows.append({"year": FIRST_YEAR + i, "sales": sales[i], "the same as last year": sales[i - 1], "straight line with carry-over": line @ [1, sales[i - 1], advertising[i]], "Vidale-Wolfe": step(p, sales[i - 1], advertising[i])})
    return pd.DataFrame(rows)


def best_steady(p: np.ndarray, margin: float) -> tuple[float, float]:
    """Advertising that earns the most when it is kept for good, and the sales that belong to it. margin: profit in one dollar of sales."""
    response, decay, ceiling = p
    spend = max((np.sqrt(margin * response / decay) - 1) * decay * ceiling / response, 0.0)
    return spend, ceiling * response * spend / (response * spend + decay * ceiling)


def best_path(p: np.ndarray, start: float, years: int, margin: float, most: float, interest: float = 0.05, grid: int = 241, plans: int = 61) -> tuple[np.ndarray, np.ndarray]:
    """Optimal control by dynamic programming: from any level of sales, how much to spend this year when the future counts too."""
    levels, spend = np.linspace(0, p[2] * 0.999, grid), np.linspace(0, most, plans)
    after = np.clip(step(p, levels[:, None], spend[None, :]), 0, levels[-1])
    earns, value, plan = margin * after - spend, margin * levels * (1 - p[1]) / (interest + p[1]), []  # at the end the goodwill is left to fade
    for _ in range(years):
        total = earns + np.interp(after, levels, value) / (1 + interest)
        plan.append(spend[total.argmax(1)])
        value = total.max(1)
    sales, money = [start], []
    for rule in plan[::-1]:
        money.append(float(np.interp(sales[-1], levels, rule)))
        sales.append(float(step(p, sales[-1], money[-1])))
    return np.array(money), np.array(sales)
