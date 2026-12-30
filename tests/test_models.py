import numpy as np
import pandas as pd
import pytest
from scipy.integrate import solve_ivp

from marketing_mix import attribution, customers, decide, pinkham

COMPANY = np.array([0.57, 0.2, 6500.0])


def test_vidale_wolfe_solves_its_own_equation():
    r, d, m = COMPANY
    slow = solve_ivp(lambda _, s: r * 900 * (1 - s / m) - d * s, (0, 1), [1500], rtol=1e-9, atol=1e-9).y[0, -1]
    assert pinkham.step(COMPANY, 1500.0, 900.0) == pytest.approx(slow, rel=1e-6)


@pytest.mark.parametrize("margin", [0.2, 0.4, 0.6, 0.8])
def test_the_best_steady_budget_is_the_one_found_by_trying_out(margin):
    r, d, m = COMPANY
    spend = np.linspace(0, 6000, 60001)
    profit = margin * m * r * spend / (r * spend + d * m) - spend
    assert pinkham.best_steady(COMPANY, margin)[0] == pytest.approx(spend[profit.argmax()], abs=0.2)


def test_a_small_company_begins_loud_and_then_stays_steady():
    money, _ = pinkham.best_path(COMPANY, 500, 25, 0.6, 3000)
    assert money[0] > 2 * money[8] and np.ptp(money[6:14]) < 0.05 * money[8]


def test_the_customer_models_find_the_truth_again():
    true, spend = np.array([0.5, 8.0, 0.6, 2.2]), np.array([4.0, 4.0, 9.0])
    d = customers.invent(true, spend, 9000, 24, 15, np.random.default_rng(4))
    p = customers.fit_bg_nbd(d)
    assert customers.purchases_ahead(p, d, 15).mean() == pytest.approx(d.later.mean(), rel=0.08)
    x = d.x.to_numpy(float) + 1
    g = customers.fit_gamma_gamma(x, d.spend.to_numpy())
    assert customers.money_per_purchase(g, x, d.spend.to_numpy()).mean() == pytest.approx(12.0, rel=0.05)


def test_a_mail_that_does_nothing_gets_credit_from_every_rule_but_no_lift():
    rng = np.random.default_rng(3)
    loyal = rng.normal(size=12000)
    met = pd.DataFrame({"mail": rng.random(12000) < 1 / (1 + np.exp(0.4 - 1.6 * loyal)), "display": rng.random(12000) < 0.45})
    bought = (rng.random(12000) < 1 / (1 + np.exp(2.2 - 1.1 * loyal - 0.6 * met.display))).astype(int)
    paths = [tuple(k for k in met if row[k]) for row in met.to_dict("records")]
    table = attribution.everything(paths, bought, loyal)
    shares = table.drop(columns="lift")
    assert np.allclose(shares.sum(), sum(bool(p) and b for p, b in zip(paths, bought)))
    assert (shares.loc["mail"] > 0.3 * shares.sum()).all()
    assert abs(table.lift["mail"]) < 0.25 * table.lift["display"]


def test_a_discount_budget_goes_where_the_next_dollar_earns_most():
    lift, soon = np.array([0.9, 0.5, 0.2]), np.array([1.0, 1.0, 1.0])
    profit = lambda i, p: lift[i] * decide.curve(p, soon[i])
    cost = lambda i, p: p
    found = decide.share_out(1.2, profit, cost, 3)
    grid = np.arange(0, 1.21, 0.02)
    best = max(profit(0, a) + profit(1, b) + profit(2, 1.2 - a - b) for a in grid for b in grid if a + b <= 1.2)
    assert found.sum() == pytest.approx(1.2, abs=0.011) and found[0] > found[1] > found[2]
    assert sum(profit(i, found[i]) for i in range(3)) == pytest.approx(best, abs=0.003)


def test_a_promotion_costs_its_discount_and_the_empty_weeks_afterwards():
    nothing = decide.promotion_profit(0.0, 0.4, 2.0, -0.07, 0.25, 0.08)
    assert nothing == pytest.approx(0)
    # nobody buys more: only the discount is left, and it is paid on every piece
    assert decide.promotion_profit(1.0, 0.0, 2.0, 0.0, 0.25, 0.08) == pytest.approx(np.exp(-0.08) - 1)
    assert decide.promotion_profit(1.0, 0.4, 2.0, -0.07, 0.25, 0.08) < decide.promotion_profit(1.0, 0.4, 2.0, 0.0, 0.25, 0.08)
