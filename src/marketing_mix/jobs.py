"""The steps of the project after the data is clean. Each one reads files, writes its results to reports/, and can run alone."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import attribution, customers, decide, experiment, households, ordinary, pinkham, service, stores
from . import settings as s
from .r_files import read_table

CENTRE, OTHERS, NOBODY = "the model, without this category's test", "mean of the other tests", "nobody reacts"
MESSAGES = ["display", "mailer", "coupon"]


def weeks() -> pd.DataFrame:
    return pd.read_parquet(s.ARTIFACTS / "weeks.parquet")


def save(table: pd.DataFrame, name: str) -> pd.DataFrame:
    s.REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(s.REPORTS / f"{name}.csv", index=False, float_format="%.6g")
    return table


def run_experiment(times: int = 999) -> None:
    table = weeks()
    arms, core = experiment.groups(table)
    save(arms.rename_axis("store").reset_index(), "store_groups")
    save(experiment.by_category(table, arms, core), "experiment_by_category")
    save(experiment.path(table, arms, core), "experiment_path")
    save(experiment.placebos(table, arms, core), "placebos")
    price, volume = experiment.together(table, arms, core)
    margin = experiment.together(table, arms, core, "margin")[1]
    g = arms.group.to_numpy()
    save(experiment.by_group({"price": price, "volume": volume, "margin": margin}, g), "experiment_groups")
    save(experiment.during_and_after({"price": price, "volume": volume, "margin": margin}, g), "experiment_afterwards")
    real, dealt = experiment.shuffle(price, volume, g, times)
    rows = [("volume", *experiment.estimate(price, volume, g)), ("volume, without store trends", *experiment.estimate(price, volume, g, trend=False)), ("margin", *experiment.estimate(price, margin, g))]
    out = pd.DataFrame(rows, columns=["outcome", "elasticity", "se"])
    out["share_of_shuffles_as_strong"] = [float((np.abs(dealt) >= abs(real)).mean()), np.nan, np.nan]
    save(out, "experiment")
    save(pd.DataFrame({"shuffled": dealt}), "shuffles")
    save(stores.effects(table, arms, core), "experiment_customers")
    save(experiment.balance(table, arms, core, stores.around()), "balance")


def leave_one_out(effect: pd.DataFrame) -> pd.Series:
    """For every category the mean of the experiments in the other ones, weighted by how sure each of them is."""
    e = effect.set_index("category")
    w = 1 / e.se**2
    return pd.Series({c: np.average(e.elasticity.drop(c), weights=w.drop(c)) for c in e.index})


def run_ordinary() -> None:
    """The elasticity that every model gives for a category, against the experiment that it hasn't seen."""
    table = weeks()
    arms, core = experiment.groups(table)
    versions = save(ordinary.all_versions(table, arms), "ordinary")
    tested = pd.read_csv(s.REPORTS / "experiment_by_category.csv")
    wide = versions.pivot(index="category", columns="version", values="elasticity")[list(ordinary.VERSIONS)].loc[core]
    wide[CENTRE] = pd.read_csv(s.REPORTS / "mix_left_out.csv").set_index("category").model.reindex(core)
    wide[OTHERS], wide[NOBODY] = leave_one_out(tested), 0.0
    truth = tested.set_index("category").loc[core]
    w = 1 / truth.se**2
    save(pd.DataFrame({"model": wide.columns, "mean_elasticity": wide.mean().to_numpy(), "typical_miss": [float(np.sqrt(np.average((wide[m] - truth.elasticity) ** 2, weights=w))) for m in wide]}), "race_elasticity")

    share = decide.shares(table)
    keep = [c for c in core if share[c] > 0.05]  # a percentage of a loss means nothing
    result = decide.promised(decide.what_happened(table, arms, keep), {m: wide[m] for m in wide}, share)
    save(result, "race_margin_cells")
    miss = pd.DataFrame({m: (result[m] - result.margin).abs() * 100 for m in wide}).groupby(result.category).mean()
    rng, rows = np.random.default_rng(s.SEED), []
    deal = rng.integers(0, len(miss), (4000, len(miss)))
    for m in miss:
        worse = (miss[m] - miss[CENTRE]).to_numpy()
        lo, hi = np.percentile(worse[deal].mean(axis=1), [2.5, 97.5])
        rows.append({"model": m, "miss_points": miss[m].mean(), "worse_than_the_model": worse.mean(), "low": lo, "high": hi})
    save(pd.DataFrame(rows).assign(categories=len(miss), left_out=" ".join(sorted(set(core) - set(keep)))), "race_margin")
    save(share.rename("share").reset_index(), "margin_share")


def run_pinkham() -> None:
    d = read_table(s.RAW / "pinkham" / "pinkham.rda")
    spend, sales = d.advertising.to_numpy(float), d.sales.to_numpy(float)
    p, errors = pinkham.fit(sales, spend)
    many = pinkham.again(p, errors, sales, spend, 400, s.SEED)
    rows = [{"number": n, "value": v, "low": lo, "high": hi} for n, v, lo, hi in zip(("response", "decay", "ceiling"), p, *np.percentile(many, [2.5, 97.5], axis=0))]
    for margin in (0.4, 0.6, 0.8):
        lo, hi = np.percentile([pinkham.best_steady(b, margin)[0] for b in many], [10, 90])
        rows.append({"number": f"best steady budget at a margin of {margin}", "value": pinkham.best_steady(p, margin)[0], "low": lo, "high": hi})
    save(pd.DataFrame(rows), "pinkham")
    race = pinkham.race(sales, spend)
    save(race, "pinkham_race")
    save(pd.DataFrame([{"model": m, "miss": (race.sales - race[m]).abs().mean()} for m in race.columns[2:]]), "pinkham_miss")
    money, level = pinkham.best_path(p, sales[0], 40, 0.6, 3000)  # forty years, so that the end of the plan doesn't disturb the first twenty
    save(pd.DataFrame({"year": range(1, 21), "advertising": money[:20], "sales": level[1:21]}), "pinkham_plan")


def run_campaign(times: int = 200) -> None:
    """The first campaign that a household got by mail, against households that got theirs later."""
    spend, week = households.weekly_spend()
    ids = spend.index.intersection(week.index)
    y, g, ahead = spend.loc[ids].to_numpy(float), week[ids].to_numpy(), [h for h in range(-6, 13) if h != -1]
    rng, n = np.random.default_rng(s.SEED), len(ids)
    point = households.first_mail(y, g, np.ones(n), ahead)
    many = np.array([households.first_mail(y, g, np.bincount(rng.integers(0, n, n), minlength=n).astype(float), ahead) for _ in range(times)])
    save(pd.DataFrame({"weeks_since": ahead, "dollars": point, "se": many.std(axis=0)}), "campaign_path")
    rows = []
    for name, inside in (("weeks 0 to 7", [0 <= h <= 7 for h in ahead]), ("weeks -6 to -2, where nothing can have happened", [h < -1 for h in ahead])):
        lo, hi = np.percentile(many[:, inside].mean(axis=1), [2.5, 97.5])
        rows.append({"what": name, "dollars": point[inside].mean(), "low": lo, "high": hi})
    begin = spend.loc[:, 1:6].mean(axis=1)
    rows += [{"what": "usual spending of these households", "dollars": y.mean()}, {"what": "weeks 1 to 6, mailed at some time", "dollars": begin[ids].mean()}, {"what": "weeks 1 to 6, never mailed", "dollars": begin.drop(ids).mean()}]
    save(pd.DataFrame(rows), "campaign")


def run_attribution() -> None:
    m = households.messages()
    paths, bought = households.paths(m)
    table = attribution.by_rule(paths, bought)
    table["markov"], table["shapley"] = attribution.markov(paths, bought), attribution.shapley(paths, bought)
    save((table / table.sum()).rename_axis("message").reset_index(), "attribution_shares")
    added = households.added(m, MESSAGES)
    added["simple_difference"] = [m[m[k]].bought.mean() - m[~m[k]].bought.mean() for k in MESSAGES]
    save(added, "messages_added")
    save(households.added(households.with_next_week(pd.read_parquet(households.FOLDER / "messages.parquet"), MESSAGES), [*MESSAGES, *(f"{k} a week later" for k in MESSAGES)]), "messages_placebo")
    save(pd.DataFrame([{"shopping_weeks": len(m), "households": m.household.nunique(), "brands": m.brand.nunique(), "first_purchases": int(m.bought.sum()), "with_a_message_before": sum(bool(p) and bool(b) for p, b in zip(paths, bought))}]), "attribution_size")


def run_customers(ahead: int = 15) -> None:
    """How long a household stays with a brand it tried. A third of the households is kept away from the fit."""
    d = households.first_purchases(ahead=ahead)
    house = np.sort(d.household.unique())
    exam = d.household.isin(np.random.default_rng(s.SEED).choice(house, len(house) // 3, replace=False))
    learn, test = d[~exam], d[exam].copy()
    p = customers.fit_bg_nbd(learn)
    test["BG/NBD"], test["everybody the same"], test["goes on as before"] = customers.purchases_ahead(p, test, ahead), learn.later.mean(), test.x / test.t * ahead
    silent = lambda f: pd.cut(f.t - f.tx, [-1, 1, 3, 6, 10, 15, 40], labels=False)
    cells = learn.groupby([learn.x.clip(upper=8), silent(learn)]).later.mean()
    test["table of similar cases"] = pd.Series(pd.MultiIndex.from_arrays([test.x.clip(upper=8), silent(test)]).map(cells), index=test.index).fillna(learn.later.mean())
    rows = []
    for m in ("everybody the same", "goes on as before", "table of similar cases", "BG/NBD"):
        rows.append({"model": m, "promised": test[m].mean(), "real": test.later.mean(), "typical_miss": float(np.sqrt(((test.later - test[m]) ** 2).mean())), "miss": (test.later - test[m]).abs().mean()})
    save(pd.DataFrame(rows).assign(pairs=len(test), households=test.household.nunique()), "customers_race")
    save(test.groupby(test.x.clip(upper=8).astype(int).rename("repeat_purchases"))[["later", "BG/NBD"]].mean().assign(pairs=test.groupby(test.x.clip(upper=8).astype(int)).size()).reset_index(), "customers_calibration")

    n, spend = learn.x.to_numpy(float) + 1, learn.spend.to_numpy(float)
    q = customers.fit_gamma_gamma(n, spend)
    worth = customers.money_per_purchase(q, test.x.to_numpy(float) + 1, test.spend.to_numpy(float)) * test["BG/NBD"]
    save(pd.DataFrame([{"r": p[0], "alpha": p[1], "a": p[2], "b": p[3], "shape": q[0], "q": q[1], "scale": q[2], "all_pairs": len(d), "came_back": float((d.x > 0).mean()),
                        "promised_dollars": worth.mean(), "real_dollars": test.later_paid.mean(), "spend_and_visits_correlation": learn[learn.x > 0][["x", "spend"]].corr(method="spearman").iloc[0, 1]}]), "customers_model")  # fmt: skip

    first = households.second_purchase()
    save(households.stays_away(first), "survival")
    save(pd.concat([households.stays_away(g).assign(came_in_with=way, met=bool(v)) for way in ("display", "mailer", "cut", "coupon") for v, g in first.groupby(way)]), "survival_by_way")
    save(pd.DataFrame([households.comes_back(first, way) for way in ("display", "mailer", "cut", "coupon")]), "ways_in")

    again, extra = households.returns()
    back = households.added(again, MESSAGES, extra)
    save(back, "returns_added")
    save(households.added(households.with_next_week(again, MESSAGES), [*MESSAGES, *(f"{k} a week later" for k in MESSAGES)], extra), "returns_placebo")

    # what somebody new is worth to a brand: the first purchase, and those that may follow in half a year
    new = pd.DataFrame({"x": [0.0], "tx": [0.0], "t": [0.0]})
    money = q[0] * q[2] / (q[1] - 1)
    rows = [{"weeks": w, "purchases": 1 + float(customers.purchases_ahead(p, new, w)[0]), "dollars_each": money} for w in (4, 13, 26)]
    worth = pd.DataFrame(rows).assign(dollars=lambda r: r.purchases * r.dollars_each)
    save(worth, "customer_worth")
    came = pd.read_csv(s.REPORTS / "messages_added.csv").set_index("message").loc["display"]
    placebo = pd.read_csv(s.REPORTS / "messages_placebo.csv").set_index("message")
    honest = (placebo.added["display"] - max(placebo.added["display a week later"], 0)) / placebo.usual["display"]  # what is left when the placebo is taken off
    stay, half_year = back.set_index("message").loc["display"], worth.dollars.iloc[-1]
    per = 1000  # households that go shopping in a week in which the brand is on display. The two lines are about different households, so they can't be added up
    save(pd.DataFrame([
        {"display": "first purchases it adds, households new to the brand", "usual": came.usual * per, "added": came.added * per, "low": honest * came.usual * per, "dollars": came.added * per * half_year},
        {"display": "repeat purchases it adds, households that know it", "usual": stay.usual * per, "added": stay.added * per, "low": np.nan, "dollars": stay.added * per * money},
    ]), "display_worth")


def run_forms() -> None:
    """Cross-validation and tuning of the promotion curve, and the exam of the last year."""
    from . import forms, mix

    table, short = mix.chain(weeks())
    x, _ = mix.design(table)
    parts = {c: g.sort_values("week").reset_index(drop=True) for c, g in x.groupby("category")}
    found = save(forms.search(parts), "forms_tuning")
    best = found.sort_values("error").groupby("model", as_index=False).first()
    b = best.set_index("model").loc["flattening, with a dip"]
    save(forms.left_out(parts, {"waves": 3, "penalty": b.penalty, "half_life": b.half_life, "soon": b.soon, "past": int(b.past)}), "features")
    before = forms.last_year(parts, forms.FOLDS).groupby("fold").rmse.mean()
    save(pd.concat([best, pd.DataFrame([{"model": "same week a year ago", "error": before.mean(), "spread": before.std()}])]).sort_values("error"), "forms_best")
    result = forms.exam(parts, found)
    draws = dict(np.load(s.ARTIFACTS / "mix.npz"))  # and the central model in the same race
    judged = x[x.seen & x.y.notna() & x.week.between(*mix.EXAM)]
    miss = (judged.y - mix.predict(draws, judged, draws["categories"].tolist()).mean(axis=0)) ** 2
    result = pd.concat([result, miss.groupby(judged.category).mean().pow(0.5).rename("rmse").reset_index().assign(model="the Bayesian model", settings="none")])
    everywhere = result.groupby("category").model.nunique()
    result = save(result[result.category.isin(everywhere[everywhere == everywhere.max()].index)], "forms_exam_cells")
    save(result.groupby(["model", "settings"], as_index=False).rmse.mean().assign(categories=result.category.nunique(), left_out=" ".join(short)), "forms_exam")


def without_its_test(draws: dict[str, np.ndarray], tested: pd.DataFrame, categories: list[str]) -> pd.DataFrame:
    """What the model says about a category when the test of this category is taken away again.

    Nothing has to be fitted anew: draws that lean on the test get less weight (importance sampling). `trusted` is how many draws are left in effect.
    """
    rng, rows = np.random.default_rng(s.SEED), []
    for r in tested[tested.category.isin(categories)].itertuples():
        price = draws["price"][:, categories.index(r.category)]
        expected = price + draws["shared"]
        weight = np.exp(0.5 * ((r.elasticity - expected) / r.se) ** 2)
        weight /= weight.sum()
        order, sample = np.argsort(price), expected + r.se * rng.standard_normal(len(price))
        at = np.argsort(sample)
        lo, hi = (sample[at][np.searchsorted(np.cumsum(weight[at]), v)] for v in (0.05, 0.95))
        low, high = (price[order][np.searchsorted(np.cumsum(weight[order]), v)] for v in (0.05, 0.95))
        rows.append({"category": r.category, "test": r.elasticity, "se": r.se, "model": float(weight @ price), "low": low, "high": high, "inside": lo <= r.elasticity <= hi, "trusted": 1 / (weight**2).sum()})
    return pd.DataFrame(rows)


def coverage(draws: dict, x: pd.DataFrame, categories: list[str], wider: float = 1.0) -> pd.DataFrame:
    """How often the weekly sales fall into the ranges that the model gives. wider: the ranges are stretched by this factor."""
    from . import mix

    sample = mix.predict(draws, x, categories, np.random.default_rng(s.SEED))
    middle, rows = np.median(sample, axis=0), []
    for promised in (0.5, 0.8, 0.9, 0.95):
        lo, hi = np.quantile(sample, [0.5 - promised / 2, 0.5 + promised / 2], axis=0)
        inside = (x.y >= middle + wider * (lo - middle)) & (x.y <= middle + wider * (hi - middle))
        rows.append({"promised": promised, "held": inside.groupby(x.category).mean().mean()})
    return pd.DataFrame(rows)


def stretch(draws: dict, x: pd.DataFrame, categories: list[str], promised: float = 0.9) -> float:
    """The factor by which the ranges have to grow, so that they would have held as often as promised in weeks the model hadn't seen."""
    from . import mix

    sample = mix.predict(draws, x, categories, np.random.default_rng(s.SEED))
    lo, middle, hi = np.quantile(sample, [0.5 - promised / 2, 0.5, 0.5 + promised / 2], axis=0)
    y = x.y.to_numpy()
    return float(np.quantile(np.where(y > middle, (y - middle) / (hi - middle), (middle - y) / (middle - lo)), promised))


def run_mix(draws: int = 1000) -> None:
    """The centre. Fitted twice: once a year earlier, to see how wide the ranges have to be, and once for good."""
    from . import mix

    tested = pd.read_csv(s.REPORTS / "experiment_by_category.csv")
    joint = pd.read_csv(s.REPORTS / "experiment.csv").set_index("outcome").se["volume"]
    x, scale = mix.design(mix.chain(weeks())[0])
    x = x[x.seen & x.y.notna()]
    categories = sorted(x.category.unique())
    part = lambda a, b: x[x.week.between(a, b)]
    save(scale.rename_axis("category").reset_index(), "mix_scale")

    year = mix.EXAM[1] - mix.EXAM[0] + 1
    early = mix.LEARN[1] - year
    first, health_first = mix.fit(part(mix.LEARN[0], early), categories, tested, draws // 2, shared_error=joint)
    wider = stretch(first, part(early + 1, mix.LEARN[1]), categories)

    v, health = mix.fit(part(*mix.LEARN), categories, tested, draws, shared_error=joint)
    s.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(s.ARTIFACTS / "mix.npz", **{k: a.astype("float32") for k, a in v.items()}, categories=np.array(categories))
    exam = part(*mix.EXAM)
    held = coverage(v, exam, categories).rename(columns={"held": "as_fitted"})
    held["calibrated"] = coverage(v, exam, categories, wider).held
    save(held, "mix_coverage")
    miss = (exam.y - mix.predict(v, exam, categories).mean(axis=0)) ** 2
    facts = {"draws": len(v["price_middle"]), "early_rhat": health_first["worst_rhat"], "wider": wider, "categories": len(categories)}
    facts |= {"weeks_to_learn": len(part(*mix.LEARN)), "weeks_to_examine": len(exam), "miss_in_the_exam": miss.groupby(exam.category).mean().pow(0.5).mean()}
    save(pd.DataFrame([health | facts]), "mix_health")

    named = {
        "price_middle": "price, the true effect", "price_apart": "price, how far categories differ", "bend_middle": "bend of the history", "bend_apart": "bend, how far categories differ",
        "lift_middle": "lift of a strong promotion week", "soon_middle": "how soon it flattens", "dip_middle": "the weeks afterwards", "shared": "error of the whole experiment",
    }  # fmt: skip
    ranges = {label: np.quantile(v[k], [0.5, 0.05, 0.95]) for k, label in named.items()}
    save(pd.DataFrame([{"number": label, "middle": m, "low": lo, "high": hi} for label, (m, lo, hi) in ranges.items()]), "mix_numbers")
    rows = []
    for i, c in enumerate(categories):
        row = {"category": c, "name": s.CATEGORIES[c], "tested": c in set(tested.category)}
        for k, a in (("price", v["price"]), ("history", v["price"] + v["bend"]), ("lift", v["lift"]), ("soon", v["soon"]), ("dip", v["dip"]), ("noise", v["noise"])):
            row |= {k: np.median(a[:, i]), f"{k}_low": np.quantile(a[:, i], 0.05), f"{k}_high": np.quantile(a[:, i], 0.95)}
        rows.append(row)
    save(pd.DataFrame(rows), "mix_by_category")
    save(without_its_test(v, tested, categories), "mix_left_out")


def run_strict() -> None:
    """The centre once more, without the weeks of the experiment in its history. They are in there as averages of the whole chain,
    so somebody could suspect that they gave the hidden tests away."""
    from . import mix, ordinary

    tested = pd.read_csv(s.REPORTS / "experiment_by_category.csv")
    joint = pd.read_csv(s.REPORTS / "experiment.csv").set_index("outcome").se["volume"]
    table = weeks()
    x = mix.design(mix.chain(table)[0])[0]
    x = x[x.seen & x.y.notna()]
    categories = sorted(x.category.unique())
    learn, exam = x[x.week.between(*mix.LEARN) & ~x.week.between(*ordinary.LEFT_OUT)], x[x.week.between(*mix.EXAM)]
    v, health = mix.fit(learn, categories, tested, shared_error=joint, draws=1000)
    hidden = without_its_test(v, tested, categories)
    miss = (exam.y - mix.predict(v, exam, categories).mean(axis=0)) ** 2
    arms, core = experiment.groups(table)
    share = decide.shares(table)
    result = decide.promised(decide.what_happened(table, arms, [c for c in core if share[c] > 0.05]), {CENTRE: hidden.set_index("category").model}, share)
    points = ((result[CENTRE] - result.margin).abs() * 100).groupby(result.category).mean().mean()
    facts = {"weeks_to_learn": len(learn), "price": np.median(v["price_middle"]), "bend": np.median(v["bend_middle"]), "miss_points": points, "tests_inside": hidden.inside.sum(), "tests": len(hidden)}
    save(pd.DataFrame([facts | {"miss_in_the_exam": miss.groupby(exam.category).mean().pow(0.5).mean()} | health]), "mix_without_the_weeks")


def run_decide() -> None:
    """What a shop would do with all this: prices with their cut, promotions, and the same discount budget spent in other places."""
    from . import mix

    table = weeks()
    share = pd.read_csv(s.REPORTS / "margin_share.csv").set_index("category").share
    result = pd.read_csv(s.REPORTS / "race_margin_cells.csv")
    versions = pd.read_csv(s.REPORTS / "ordinary.csv").pivot(index="category", columns="version", values="elasticity")
    versions[CENTRE] = pd.read_csv(s.REPORTS / "mix_left_out.csv").set_index("category").model
    # did the margin follow the price in the real experiment? The slope over the three groups that got new prices
    truth = result.groupby("category").apply(lambda g: "raise" if (g.price * g.margin).sum() > 0 else "lower", include_groups=False)
    cuts = {"at -1, as in the textbook": pd.Series(-1.0, share.index), "at the category's own margin": pd.Series(decide.break_even(share), share.index)}
    rows = [{"model": m, "cut": name, "right": int((decide.advice(versions[m].reindex(truth.index), cut.reindex(truth.index)) == truth).sum()), "of": len(truth)} for m in [*ordinary.VERSIONS, CENTRE] for name, cut in cuts.items()]
    save(pd.DataFrame(rows), "threshold")
    save(pd.DataFrame({"category": truth.index, "margin_share": share.reindex(truth.index).to_numpy(), "cut": decide.break_even(share.reindex(truth.index)), "really": truth.to_numpy()}), "threshold_by_category")

    draws = np.load(s.ARTIFACTS / "mix.npz")
    categories = draws["categories"].tolist()
    x, scale = mix.design(mix.chain(table)[0])
    learn = x[x.week.between(*mix.LEARN)]
    base = table[table.use & table.week.between(*mix.LEARN)].groupby(["category", "week"]).sales.sum().groupby("category").mean()
    today, rows = learn.groupby("category").promo.mean(), []
    for i, c in enumerate(categories):
        lift, soon, dip = (np.median(draws[k][:, i]) for k in ("lift", "soon", "dip"))
        own = x[x.category == c]
        seen, paid = decide.measured(own, soon), decide.measured(own, soon, "paid", afterwards=False)["change"]
        shape = (lift, soon, dip, share[c], -paid)
        given = float(decide.discount(1.0, lift, soon, -paid))
        loses = -float(decide.promotion_profit(1.0, *shape))
        rows.append({"category": c, "name": s.CATEGORIES[c], "weekly_sales": base[c], "margin_share": share[c], "today": today[c], "lift": lift, "soon": soon, "dip": dip})
        rows[-1] |= {"cut_on_the_shelf": -np.expm1(-scale.strong[c]), "strong_cut": -np.expm1(paid), "margin_in_the_till": seen["change"], "se": seen["se"]}
        rows[-1] |= {"margin_by_the_model": -loses / share[c], "maker_has_to_pay": np.clip(loses / given, 0, None)}
    p = save(pd.DataFrame(rows), "promotions")
    service.pack(draws, categories, p)

    # the same discount dollars in other places. Who pays for them changes what is earned, but not where the next dollar does most
    good = p[p.margin_share > 0.05].reset_index(drop=True)
    strong = -np.log1p(-good.strong_cut)
    cost = lambda i, v: float(decide.discount(v, good.lift[i], good.soon[i], strong[i], good.weekly_sales[i]))
    profit = lambda i, v, maker=0.0: float(decide.promotion_profit(v, good.lift[i], good.soon[i], good.dip[i], good.margin_share[i], strong[i], good.weekly_sales[i], maker))
    most = good.category.map(learn.groupby("category").promo.quantile(0.95)).to_numpy()
    plan = decide.share_out(sum(cost(i, good.today[i]) for i in good.index), profit, cost, len(good), most)
    save(good[["category", "name", "today"]].assign(plan=plan, most=most), "budget_plan")
    better = np.zeros(len(draws["price"]))
    for i in good.index:
        k = categories.index(good.category[i])
        earns = lambda v, i=i, k=k: decide.promotion_profit(v, draws["lift"][:, k], draws["soon"][:, k], draws["dip"][:, k], good.margin_share[i], strong[i], good.weekly_sales[i])
        better += earns(plan[i]) - earns(good.today[i])
    save(pd.DataFrame([{"dollars_a_week": np.median(better), "low": np.quantile(better, 0.05), "high": np.quantile(better, 0.95), "chance": (better > 0).mean()}]), "budget_gain")
    totals = []
    for maker in (0.0, 0.25, 0.5, 0.75, 1.0):
        for name, v in (("no promotions", 0 * plan), ("today", good.today), ("shared out anew", plan)):
            totals.append({"maker_pays": maker, "plan": name, "discount_dollars": sum(cost(i, v[i]) for i in good.index), "margin_dollars": sum(profit(i, v[i], maker) for i in good.index)})
    save(pd.DataFrame(totals).assign(usual_margin=float((good.weekly_sales * good.margin_share).sum())), "budget")


def run_watch() -> None:
    """How fast the forecast ages, whether the alarm hears what really happened, and how large the next test has to be."""
    from . import ab_test, forms, mix, monitor

    table = weeks()
    best = pd.read_csv(s.REPORTS / "forms_best.csv").set_index("model").loc["flattening, with a dip"]
    chosen = {"waves": int(best.waves), "penalty": best.penalty, "half_life": best.half_life, "soon": best.soon, "past": int(best.past)}
    x, _ = mix.design(mix.chain(table)[0])
    arrays = forms.plain({c: g.sort_values("week").reset_index(drop=True) for c, g in x.groupby("category")})
    save(monitor.ageing(arrays, "flattening, with a dip", chosen), "ageing")
    products = table[~table.thin & ~table.copied].groupby(["category", "week"])["items"].median().reset_index()
    save(monitor.watch(products), "alarms")
    save(products[(products.category == "ber") & (products.week >= 250)][["week", "items"]], "products_of_beer")
    tested = [c for c in experiment.groups(table)[1] if c not in ("ber", "cso")]  # these two lost their products in the quiet weeks
    save(ab_test.plan(table, tested), "ab_test")


def run_evals() -> None:
    from . import evals

    table = save(evals.check(), "evals")
    print(table.to_string(index=False))
    if not table.passed.all():
        raise SystemExit("An eval failed, so nothing of this should be used")
