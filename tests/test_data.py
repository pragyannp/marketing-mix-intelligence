"""The cleaning, on invented raw files in the format of the university, with every kind of mistake put in by hand."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from marketing_mix import data
from marketing_mix import settings as s


@pytest.fixture
def raw(tmp_path, monkeypatch):
    rng, rows = np.random.default_rng(1), []
    for store in range(1, 46):
        for upc, base in ((101, 1.0), (102, 2.0), (103, 3.0)):
            for week in range(1, 53):
                deal = upc == 101 and week % 10 == 0
                rows.append((store, upc, week, int(rng.integers(5, 30)), 1, round(base * (0.8 if deal else 1.0), 2), "B" if deal else "", 25.0, 1))
    d = pd.DataFrame(rows, columns=["STORE", "UPC", "WEEK", "MOVE", "QTY", "PRICE", "SALE", "PROFIT", "OK"])
    d.loc[0, ["QTY", "PRICE"]] = [3, 3.0]  # three for three dollars is still a dollar
    d.loc[1, "PRICE"] = 100.0  # a typing error
    d.loc[2, "OK"] = 0  # the university says no
    d.loc[3, ["MOVE", "PRICE"]] = [0, 0.0]  # not sold
    d.loc[4, "SALE"] = "G"  # a code nobody explains
    d.loc[5, "PROFIT"] = 120.0  # a margin that can't be
    (tmp_path / "dominicks").mkdir()
    with zipfile.ZipFile(tmp_path / "dominicks" / "wana.zip", "w") as z:
        z.writestr("wana.csv", d.to_csv(index=False))
    for name, folder in (("RAW", tmp_path), ("ARTIFACTS", tmp_path / "artifacts"), ("REPORTS", tmp_path / "reports")):
        monkeypatch.setattr(s, name, folder)
    monkeypatch.setattr(s, "MEMORY", "300MB")
    (tmp_path / "reports").mkdir()
    return d


def test_every_rule_counts_what_it_touches_and_the_money_is_right(raw):
    log = data.weeks("ana")
    assert {k: log[k] for k in data.RULES} == {"suspect": 1, "unsold": 1, "typing_error": 1, "bundles": 1, "unknown_code": 1, "impossible_margin": 1}
    w = pd.read_parquet(s.ARTIFACTS / "weeks" / "ana.parquet")
    kept = raw.drop([1, 2, 3])
    assert w.sales.sum() == pytest.approx((kept.MOVE * kept.PRICE / kept.QTY).sum(), rel=1e-6)
    quiet, deal = w[(w.store == 2) & (w.week == 11)].iloc[0], w[(w.store == 2) & (w.week == 10)].iloc[0]
    assert quiet.depth == 0 and quiet.everyday == pytest.approx(0, abs=1e-6)  # no deal means a depth of zero, and no hole
    assert 0 < deal.depth < 0.1 and deal.on_deal > 0


def test_the_log_says_what_was_done_and_what_it_could_bend(raw):
    pd.DataFrame([data.weeks("ana")]).to_csv(s.REPORTS / "cleaning_by_category.csv", index=False)
    table = data.finish(["ana"])
    log = pd.read_csv(s.REPORTS / "cleaning_log.csv")
    assert list(log.rule) == [*data.RULES, *data.MARKS] and log["what it could bend"].notna().all()
    assert table.use.dtype == bool and len(table) == 45 * 52
