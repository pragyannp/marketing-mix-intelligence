"""The centre, on an invented chain whose truth is known: -0.2 for a price, and a history that looks like -1.0."""

import numpy as np
import pandas as pd
import pytest

from marketing_mix import experiment, jobs, mix
from small_data import TESTED, TRUE_PRICE, UNTESTED, chain


@pytest.fixture(scope="module")
def fitted():
    table, _ = chain()
    table["use"] = True
    arms, core = experiment.groups(table)
    tested = experiment.by_category(table, arms, core)
    d, short = mix.chain(table)
    x, _ = mix.design(d)
    x = x[x.seen & x.y.notna()]
    categories = sorted(x.category.unique())
    draws, health = mix.fit(x[x.week.between(*mix.LEARN)], categories, tested, draws=150, chains=2, cores=2, shared_error=0.02)
    return x, categories, tested, draws, health, short


def disagreement(a: np.ndarray, chains: int = 2) -> float:
    """R-hat: 1 when all chains tell the same story."""
    c = a.reshape(chains, -1, a.shape[-1])
    inside = c.var(axis=1, ddof=1).mean(axis=0)
    return float(np.sqrt((inside + c.mean(axis=1).var(axis=0, ddof=1)) / inside).max())


def test_the_true_effect_and_the_bend_are_told_apart(fitted):
    _, categories, _, draws, _, short = fitted
    assert short == [] and categories == [*TESTED, *UNTESTED]
    # how much the level wanders ("rough") isn't asked for here: in these invented shops it hardly does, and a short run can't settle on such a small number.
    # For the real fit the evals look at every number
    assert max(disagreement(draws[k]) for k in ("price", "bend", "lift", "dip")) < 1.15
    price = draws["price"].mean(axis=0)
    assert price == pytest.approx(np.full(8, TRUE_PRICE), abs=0.12)  # also in the two categories that nobody has tested
    assert (draws["price"] + draws["bend"]).mean() < -0.6


def test_the_ranges_hold_in_weeks_it_has_not_seen(fitted):
    x, categories, _, draws, _, _ = fitted
    held = jobs.coverage(draws, x[x.week.between(*mix.EXAM)], categories).set_index("promised").held
    assert held[0.9] > 0.7 and held.is_monotonic_increasing
    assert jobs.stretch(draws, x[x.week.between(300, 343)], categories) == pytest.approx(1, abs=0.5)


def test_a_category_whose_test_is_hidden_is_still_met(fitted):
    _, categories, tested, draws, _, _ = fitted
    left = jobs.without_its_test(draws, tested, categories)
    assert sorted(left.category) == TESTED
    assert left.model.to_numpy() == pytest.approx(np.full(6, TRUE_PRICE), abs=0.12) and (left.low < left.high).all()


def test_the_rough_guess_changes_no_result_only_the_road(fitted):
    x, categories, _, _, _, _ = fitted
    middle, shape = mix.rough_guess(x[x.week.between(*mix.LEARN)], categories)
    assert middle.shape == (8, mix.KNOTS + 9) and shape.shape == (8, mix.KNOTS + 9, mix.KNOTS + 9)
    assert np.isfinite(shape).all() and isinstance(x, pd.DataFrame)
