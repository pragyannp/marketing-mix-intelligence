import numpy as np
import pandas as pd
import pytest

from marketing_mix import data, experiment, ordinary
from small_data import TESTED, TRUE_PRICE, UNTESTED, chain


@pytest.fixture(scope="module")
def world():
    table, group = chain()
    table["thin"] = table["copied"] = table["gap"] = False
    table["use"] = True
    arms, core = experiment.groups(table)
    return table, group, arms, core


def test_the_groups_are_found_from_the_prices_alone(world):
    _, group, arms, core = world
    assert sorted(core) == TESTED
    assert (arms.group == group.reindex(arms.index)).mean() > 0.98


def test_the_experiment_finds_the_truth_and_the_history_does_not(world):
    table, _, arms, core = world
    price, volume = experiment.together(table, arms, core)
    effect, se = experiment.estimate(price, volume, arms.group.to_numpy())
    assert abs(effect - TRUE_PRICE) < max(3 * se, 0.05)
    history = ordinary.all_versions(table, arms).groupby("version").elasticity.mean()
    assert history["everyday prices, sales apart"] < -0.6


def test_a_placebo_stays_near_nothing(world):
    table, _, arms, core = world
    price, _ = experiment.together(table, arms, core)
    effect, se = experiment.reduced(price, experiment.together(table, arms, UNTESTED)[1], arms.group.to_numpy())
    assert abs(effect) < 4 * se + 0.03


def test_the_path_is_flat_before_and_moves_with_the_prices(world):
    table, _, arms, core = world
    p = experiment.path(table, arms, core).set_index("week")
    assert p.price.loc[150:188].abs().max() < 0.1
    assert p.price.loc[200:220].mean() == pytest.approx(1, abs=0.1)


def test_copies_gaps_and_empty_weeks_are_marked():
    table, _ = chain(stores=45, weeks=range(100, 260))
    t = table[table.category.isin(["aaa", "ggg"])].reset_index(drop=True)
    twin = (t.week == 151).to_numpy() & (t.category == "aaa").to_numpy()
    t.loc[twin, ["sales", "items"]] = t.loc[(t.week == 150) & (t.category == "aaa"), ["sales", "items"]].to_numpy()
    t.loc[(t.category == "ggg") & t.week.between(200, 205), "items"] = 12
    t.loc[(t.store == 7) & (t.week == 180), "sales"] *= 0.05
    t["thin"] = data.mark_thin_weeks(t)
    assert set(t[t.thin][["store", "week"]].itertuples(index=False, name=None)) == {(7, 180)}
    assert set(t[data.mark_copies(t)].week) == {150, 151}
    gap = t[data.mark_gaps(t)]
    assert set(gap.week) == set(range(200, 206)) and set(gap.category) == {"ggg"}


def test_a_shuffle_of_nothing_is_centred_on_nothing(world):
    table, _, arms, core = world
    price, volume = experiment.together(table, arms, core)
    real, dealt = experiment.shuffle(price, volume, arms.group.to_numpy(), times=60)
    assert abs(dealt.mean()) < 0.1 and real == pytest.approx(TRUE_PRICE, abs=0.1)
    assert np.isfinite(dealt).all() and isinstance(arms, pd.DataFrame)


def test_the_groups_stand_apart_only_during_the_experiment(world):
    table, _, arms, core = world
    price, volume = experiment.together(table, arms, core)
    d = experiment.by_group({"price": price, "volume": volume}, arms.group.to_numpy()).pivot(index="week", columns="group", values="price")
    assert d.loc[200:220, "much lower"].mean() < d.loc[200:220, "lower"].mean() < -0.02 < 0 < d.loc[200:220, "higher"].mean()
    assert d.loc[150:188].abs().max().max() < 0.02 and (d["left alone"] == 0).all()
    gaps = experiment.during_and_after({"price": price}, arms.group.to_numpy(), times=200).set_index(["period", "group"])
    assert gaps.share_of_shuffles_as_strong["during the experiment"].max() < 0.05 < gaps.share_of_shuffles_as_strong["the year after it"].max()
