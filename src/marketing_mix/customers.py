"""How a household comes into a brand, how long it stays, and what it is worth: BG/NBD and Gamma-Gamma.

A customer is here a household together with one brand (one maker in one product category). The households shop in this chain
anyway, so what can be seen is how they come into a brand, and not how they came into the shop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln, hyp2f1


def bg_nbd_loss(p: np.ndarray, x, tx, t, weight) -> float:
    """Minus the mean log-likelihood of Fader, Hardie and Lee (2005). x: repeat purchases, tx: week of the last one, t: weeks watched."""
    r, alpha, a, b = np.exp(p)
    buys = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    alive = betaln(a, b + x) - betaln(a, b) - (r + x) * np.log(alpha + t)
    gone = np.where(x > 0, betaln(a + 1, b + x - 1) - betaln(a, b) - (r + x) * np.log(alpha + tx), -np.inf)
    return -(weight * (buys + np.logaddexp(alive, gone))).sum() / weight.sum()


def fit_bg_nbd(d: pd.DataFrame) -> np.ndarray:
    g = d.assign(tx=d.tx.round(1), t=d.t.round(1)).groupby(["x", "tx", "t"]).size().reset_index(name="n")  # equal histories are counted once
    data = tuple(g[c].to_numpy(float) for c in ("x", "tx", "t", "n"))
    starts = ([0.5, 5, 1, 2], [0.2, 10, 0.5, 1], [1, 20, 2, 5])
    return np.exp(min((minimize(bg_nbd_loss, np.log(q), args=data, method="L-BFGS-B", bounds=[(-6, 6)] * 4) for q in starts), key=lambda o: o.fun).x)


def still_there(p: np.ndarray, d: pd.DataFrame) -> np.ndarray:
    """The chance that the household hasn't left the brand. Somebody who bought once and never again can't be told apart from a slow buyer."""
    r, alpha, a, b = p
    x, tx, t = (d[c].to_numpy(float) for c in ("x", "tx", "t"))
    return np.where(x > 0, 1 / (1 + a / (b + np.maximum(x, 1) - 1) * ((alpha + t) / (alpha + tx)) ** (r + x)), 1.0)


def purchases_ahead(p: np.ndarray, d: pd.DataFrame, weeks: float) -> np.ndarray:
    """Expected purchases in the next weeks, given the history."""
    r, alpha, a, b = p
    a = a if abs(a - 1) > 1e-3 else 1.001  # the formula has a hole at one
    x, t = d.x.to_numpy(float), d.t.to_numpy(float)
    grows = 1 - ((alpha + t) / (alpha + t + weeks)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, weeks / (alpha + t + weeks))
    return (a + b + x - 1) / (a - 1) * grows * still_there(np.array([r, alpha, a, b]), d)


def gamma_gamma_loss(p: np.ndarray, x, m) -> float:
    """x: number of purchases, m: mean money for each of them (Fader and Hardie, 2013)."""
    shape, q, scale = np.exp(p)
    return -(gammaln(shape * x + q) - gammaln(shape * x) - gammaln(q) + q * np.log(scale) + (shape * x - 1) * np.log(m) + shape * x * np.log(x) - (shape * x + q) * np.log(scale + m * x)).mean()


def fit_gamma_gamma(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    starts = ([2, 3, 5], [5, 4, 10], [1, 2, 2])
    return np.exp(min((minimize(gamma_gamma_loss, np.log(q), args=(x, m), method="L-BFGS-B", bounds=[(-6, 8)] * 3) for q in starts), key=lambda o: o.fun).x)


def money_per_purchase(p: np.ndarray, x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """What a purchase is worth in the long run: the household's own mean, pulled towards everybody's when little is known about it."""
    shape, q, scale = p
    return shape * (scale + x * m) / (shape * x + q - 1)


def invent(p: np.ndarray, spend: np.ndarray, n: int, weeks: float, ahead: float, rng: np.random.Generator) -> pd.DataFrame:
    """Households that really follow the model, to see whether the fit finds the truth again."""
    (r, alpha, a, b), (shape, q, scale) = p, spend
    rate, leave, dear = rng.gamma(r, 1 / alpha, n), rng.beta(a, b, n), rng.gamma(q, 1 / scale, n)
    rows = []
    for i in range(n):
        t, end, now, last, x, later, paid = rng.uniform(weeks / 3, weeks), None, 0.0, 0.0, 0, 0, [rng.gamma(shape, 1 / dear[i])]
        end = t + ahead
        while True:
            now += rng.exponential(1 / rate[i])
            if now > end:
                break
            if now <= t:
                x, last = x + 1, now
                paid.append(rng.gamma(shape, 1 / dear[i]))
            else:
                later += 1
            if rng.random() < leave[i]:
                break
        rows.append((x, last, t, later, np.mean(paid)))
    return pd.DataFrame(rows, columns=["x", "tx", "t", "later", "spend"])
