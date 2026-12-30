import gzip
import struct

import numpy as np
import pandas as pd
import pytest

from marketing_mix import decide, households, r_files


def test_a_campaign_is_only_compared_with_households_that_are_mailed_later():
    """Good customers are mailed first and spend more anyway. The true effect is 3 dollars a week for eight weeks."""
    rng, n = np.random.default_rng(5), 3000
    week = rng.choice([8, 14, 20, 45], n, p=[0.3, 0.3, 0.2, 0.2])
    y = 40 + (45 - week)[:, None] + rng.normal(0, 6, (n, 52)) + 5 * np.sin(np.arange(52) / 5)
    since = np.arange(52)[None, :] - week[:, None]
    y = y + 3.0 * ((since >= 0) & (since < 8))
    ahead = [h for h in range(-5, 8) if h != -1]
    found = households.first_mail(y, week, np.ones(n), ahead)
    assert np.abs(found[:4]).max() < 0.7  # nothing happens before the letter
    assert found[5:].mean() == pytest.approx(3.0, abs=0.3)


def shopping(effect: float, seed: int = 2) -> pd.DataFrame:
    """Busy shops show the brand more often and sell more of it anyway."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([(h, b, w) for h in range(500) for b in ("tea", "jam") for w in range(20)], columns=["household", "brand", "week"])
    busy = rng.normal(size=500)[d.household]
    d["display"] = rng.random(len(d)) < 1 / (1 + np.exp(-busy + 0.8 * (d.week % 4 == 0)))
    d["bought"] = rng.random(len(d)) < np.clip(0.10 + 0.05 * busy + effect * d.display, 0.001, 0.9)
    return d.assign(visits=1 + rng.poisson(0.5, len(d)))


@pytest.mark.parametrize("effect", [0.0, 0.05])
def test_what_a_display_adds_is_found_although_busy_shops_have_more_of_them(effect):
    d = shopping(effect)
    simple = d[d.display].bought.mean() - d[~d.display].bought.mean()
    r = households.added(d, ["display"]).iloc[0]
    assert abs(r.added - effect) < 3.5 * r.se
    assert simple > effect + 0.02


def test_the_path_keeps_the_order_and_forgets_what_is_long_ago():
    d = pd.DataFrame({"household": 1, "brand": "tea", "week": range(1, 13), "display": [w in (2, 11) for w in range(1, 13)], "mailer": [w == 9 for w in range(1, 13)], "coupon": False, "bought": [w == 12 for w in range(1, 13)]})
    path, bought = households.paths(d, memory=8)
    assert path == [("mailer", "display")] and bought.tolist() == [1]


def test_margin_is_counted_by_hand():
    # 100 pieces at $1 with 25 cents of margin. Two percent dearer, and one piece in a hundred is lost: 99 * (1.02 - 0.75) against 25
    step = np.log(1.02)
    assert decide.margin_change(np.log(0.99) / step, step, 0.25) == pytest.approx(99 * 0.27 / 25 - 1)
    assert decide.margin_change(-1.0, 0.0, 0.25) == pytest.approx(0)
    near = decide.break_even(0.25)
    assert near == pytest.approx(-4) and decide.margin_change(near, 1e-4, 0.25) == pytest.approx(0, abs=1e-6)


def test_the_reader_understands_a_small_r_file(tmp_path):
    """A table with a column of numbers written as text and a column of decimals, put together byte by byte."""
    whole = lambda v: struct.pack(">i", v)
    text = lambda t: whole(9 | 64 << 12) + whole(len(t)) + t.encode()
    names = [str(k) for k in range(1, 1502)]
    ids = whole(16) + whole(len(names)) + b"".join(text(k) for k in names)
    paid = whole(14) + whole(len(names)) + np.arange(len(names), dtype=">f8").tobytes()
    about = whole(2 | 1024) + whole(1) + text("names") + whole(16) + whole(2) + text("id") + text("paid") + whole(254)
    body = b"X\n" + whole(3) + whole(0) + whole(0) + whole(5) + b"UTF-8" + whole(19 | 512) + whole(2) + ids + paid + about
    file = tmp_path / "small.rds"
    file.write_bytes(gzip.compress(body))
    d = r_files.read_table(file)
    assert d.id.tolist() == list(range(1, 1502)) and d.paid.iloc[-1] == 1500 and str(d.id.dtype) == "int32"
