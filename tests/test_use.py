"""Everything that comes after the model: the race of the curves, the alarm, the next test, the service."""

import numpy as np
import pandas as pd
import pytest

from marketing_mix import ab_test, forms, mix, monitor, service
from marketing_mix import settings as s
from small_data import chain


@pytest.fixture(scope="module")
def parts():
    table, _ = chain(stores=45)
    table["use"] = True
    x, _ = mix.design(mix.chain(table)[0])
    return {c: g.sort_values("week").reset_index(drop=True) for c, g in x.groupby("category")}


def test_a_curve_that_knows_the_promotions_forecasts_better(parts):
    arrays, settings = forms.plain(parts), {"waves": 2, "penalty": 1.0, "half_life": 52}
    error = lambda shape, **more: forms.score(arrays, shape, forms.FOLDS, **settings, **more).rmse.mean()
    without, with_dip = error("no promotions"), error("flattening, with a dip", soon=6.0, past=4)
    assert with_dip < 0.8 * without
    assert set(forms.last_year(parts, forms.FOLDS).category) == set(parts)
    trees = forms.boosting(parts, forms.FOLDS[-1:], forms.BOOST_HAND)
    assert len(trees) == len(parts) and trees.rmse.between(0, 1).all()


def test_no_fold_learns_from_its_own_future():
    for first, last, judged in [*forms.FOLDS, forms.FINAL]:
        assert first < last < judged
    assert max(judged for _, _, judged in forms.FOLDS) < mix.EXAM[0]


def test_the_alarm_rings_for_a_loss_and_not_for_growth():
    weeks = np.arange(150, 396)
    steady = 100 * 1.001 ** (weeks - 150)
    lost = np.where(weeks >= 300, 0.5, 1.0) * steady
    d = pd.concat([pd.DataFrame({"category": c, "week": weeks, "items": v}) for c, v in (("grows", steady), ("loses", lost))])
    rang = monitor.watch(d)
    assert set(rang.category) == {"loses"} and rang.week.iloc[0] == 302


def test_a_larger_test_finds_smaller_effects():
    table, _ = chain()
    table["use"] = True
    plan = ab_test.plan(table, ["aaa", "bbb", "ccc"], times=300).set_index(["stores", "weeks"])
    assert plan.noise[84, 8] < plan.noise[20, 8] and (plan["smallest_elasticity_at_10%"] < plan["smallest_elasticity_at_5%"]).all()


def test_the_service_answers_and_refuses(tmp_path, monkeypatch):
    testclient = pytest.importorskip("fastapi.testclient")
    from marketing_mix import api

    rng = np.random.default_rng(1)
    monkeypatch.setattr(service, "MODEL", tmp_path / "mix.npz")
    names = ["tna", "sdr"]
    draws = {"price": rng.normal(-0.2, 0.1, (300, 2)), "lift": rng.normal(0.3, 0.02, (300, 2)), "soon": np.full((300, 2), 2.0), "dip": rng.normal(-0.05, 0.01, (300, 2))}
    facts = pd.DataFrame({"category": names, "weekly_sales": [1000.0, 5000.0], "margin_share": [0.25, -0.1], "strong_cut": [0.1, 0.1], "today": [0.7, 0.7]})
    service.pack(draws, names, facts, n=200)
    api.desk.cache_clear()
    web = testclient.TestClient(api.app)
    assert web.get("/health").json() == {"status": "ok", "categories": 2, "draws": 200}
    dearer = web.post("/price", json={"category": "tna", "change": 0.05}).json()
    assert dearer["volume"][1] == pytest.approx(-0.01, abs=0.003) and dearer["chance_that_margin_rises"] == 1 and "test" in dearer["advice"]
    alone, helped = (web.post("/promotion", json={"category": "tna", "strength": 1, "maker_pays": m}).json()["margin_dollars_a_week"][1] for m in (0, 1))
    assert alone < 0 < helped
    assert web.post("/price", json={"category": "tna", "change": 0.3}).status_code == 422  # further than the experiment went
    assert web.post("/price", json={"category": "sdr", "change": 0.05}).status_code == 422  # sold at a loss
    assert web.post("/price", json={"category": "xyz", "change": 0.05}).status_code == 404
    assert web.post("/price", json={"category": "tna", "change": 0.05, "customer": 7}).status_code == 422
    api.desk.cache_clear()


def test_the_pictures_know_every_model_of_the_race():
    from marketing_mix import jobs, plots

    assert {*plots.ORDER, jobs.CENTRE, jobs.OTHERS, jobs.NOBODY} == set(plots.SHORT) and len(s.CATEGORIES) == 28
