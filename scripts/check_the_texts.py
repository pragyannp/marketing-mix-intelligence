"""python scripts/check_the_texts.py [projects.json of the website] : works out the numbers of the README, the model card, the memo and the web page
from reports/, and looks whether they really stand there. After a new run it says which sentences have to change."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent
USUAL = ["one series for the chain", "store by store", "everyday prices, sales apart", "everyday prices, every week for itself"]
CENTRE, OTHERS, NOBODY = "the model, without this category's test", "mean of the other tests", "nobody reacts"


def read(name: str, key=None) -> pd.DataFrame:
    return pd.read_csv(HOME / "reports" / f"{name}.csv", index_col=key)


def minus(text: str) -> str:
    return text.replace("-", "−")


def facts() -> list[tuple[str, str]]:
    """Which texts (r README, c model card, m memo, w web page), and what has to stand in them."""
    out = []

    # the centre: the race for the margin
    miss, slope, cut = read("race_margin", "model"), read("race_elasticity", "model").mean_elasticity, read("threshold")
    out += [("r", f"| {minus(f'{slope[m]:.1f}')}% | {miss.miss_points[m]:.1f} points |") for m in USUAL]
    out += [
        ("r", f"**{minus(f'{slope[CENTRE]:.1f}')}%** | **{miss.miss_points[CENTRE]:.1f} points**"),
        ("r", f"{minus(f'{slope[OTHERS]:.1f}')}% | {miss.miss_points[OTHERS]:.1f} points"),
        ("r", f"| 0 | {miss.miss_points[NOBODY]:.1f} points"),
    ]
    best = miss.loc[USUAL[3]]
    out += [("r", f"({best.worse_than_the_model:.1f} points, 95% range {best.low:.1f} to {best.high:.1f})"), ("cw", f"{miss.miss_points[CENTRE]:.1f} points"), ("cw", f"{best.miss_points:.1f}")]
    out += [("c", f"{miss.miss_points[USUAL[1]]:.1f} to {miss.miss_points[USUAL[0]]:.1f}"), ("m", f"{-slope[USUAL[1]]:.1f}% to {-slope[USUAL[0]]:.1f}%"), ("rw", minus(f"{slope[USUAL[0]]:.1f}"))]
    right = cut.set_index(["model", "cut"]).right[USUAL[0]]
    of = cut["of"].iloc[0]
    out += [("rw", f"in {of - right.iloc[0]} of {of} categories"), ("rw", f"with the right one in {of - right.iloc[1]}")]

    # the experiment
    e, by, visit, luck = read("experiment", "outcome"), read("experiment_by_category"), read("experiment_customers", "outcome"), read("placebos", "test")
    out += [
        ("r", f"loses {-e.elasticity['volume']:.2f}% of the volume"),
        ("r", f"(error {e.se['volume']:.2f}), over {len(by)} categories"),
        ("cmw", f"{len(by)} "),
        ("m", f"says {-e.elasticity['volume']:.1f}%"),
    ]
    out += [("r", f"{e.elasticity['margin']:.1f}% for each percent"), ("r", f"(+{visit.effect['customers']:.2f}% for each percent of price, error {visit.se['customers']:.2f})")]
    other = luck.loc["Categories that weren't in it"]
    out += [("r", f"({minus(f'{other.effect:.2f}')}, error {other.se:.2f})")]
    after = read("experiment_afterwards", ["what", "period", "group"]).loc[("volume", "the year after it", "higher")]
    out += [("rcm", f"sold {-after.change:.0%} less"), ("w", f"{-after.change:.0%} less")]
    assert 0.03 < after.share_of_shuffles_as_strong < 0.07, "'one deal in twenty' has to change"
    assert 0.09 < e.share_of_shuffles_as_strong["volume"] < 0.115, "'one deal in ten' has to change"

    # the central model
    h, hold, left, numbers = read("mix_health").iloc[0], read("mix_coverage", "promised"), read("mix_left_out"), read("mix_by_category", "category")
    out += [("rc", f"{hold.as_fitted[0.9]:.0%} of the"), ("c", f"{hold.calibrated[0.9]:.0%} after stretching"), ("rcw", f"{left.inside.sum()} of {len(left)}")]
    out += [("c", f"{h.categories:.0f} categories"), ("c", f"{h.weeks_to_learn:,.0f} weeks"), ("c", f"{h.draws:,.0f} draws, largest R-hat {h.worst_rhat:.2f}"), ("c", f"**{h.miss_in_the_exam:.3f}**")]
    exam, cells = read("forms_exam"), read("forms_exam_cells").query("model == 'the Bayesian model'").set_index("category").rmse
    out += [
        ("c", f"curve {exam[exam.settings == 'searched'].rmse.min():.3f}"),
        ("c", f"a year ago {exam.set_index('model').rmse['same week a year ago']:.3f}"),
        ("c", f"{cells['fre']:.3f} for frozen entrees"),
        ("c", f"tuna ({cells['tna']:.3f})"),
    ]
    age = read("ageing").error
    out += [("c", f"from {age.iloc[0]:.3f}"), ("c", f"to {age.iloc[-1]:.3f}"), ("r", f"{len(read('forms_tuning')):,} settings")]

    # the same without the weeks of the experiment, and the volume alone
    strict, cells = read("mix_without_the_weeks").iloc[0], read("race_margin_cells")
    out += [("r", f"misses by the same {strict.miss_points:.1f} points"), ("c", f"by the same {strict.miss_points:.1f} points and holds {strict.tests_inside:.0f} of {strict.tests:.0f}")]
    says = np.expm1(cells.category.map(left.set_index("category").model) * cells.price)
    out += [("r", f"{100 * (says - cells.volume).abs().mean():.1f} points against {100 * cells.volume.abs().mean():.1f}")]

    # promotions
    p = read("promotions", "category")
    m, lift = p[p.margin_share > 0.05], np.expm1(p.lift)
    usual = m.weekly_sales * m.margin_share
    pays = f"{m.maker_has_to_pay.median():.0%}"
    out += [
        ("r", f"by {lift.median():.0%} in the middle category, from {lift.min():.0%} ({p.name[lift.idxmin()].lower()}) to {lift.max():.0%} ({p.name[lift.idxmax()].lower()})"),
        ("m", f"sells {lift.median():.0%} more"),
    ]
    out += [
        ("r", f"in {(numbers.dip < 0).sum()} of {len(numbers)} categories".capitalize()),
        ("rw", f"{(m.margin_in_the_till < 0).sum()} of {len(m)}"),
        ("m", f"in {(m.margin_in_the_till < 0).sum()} of {len(m)}"),
    ]
    out += [
        ("rw", f"{-(m.margin_in_the_till * usual).sum() / usual.sum():.0%} lower"),
        ("r", f"**{pays}** of the discount before"),
        ("r", f"for {pays} of the discount"),
        ("m", f"for {pays} of the discount"),
        ("m", f"Below {pays}"),
        ("w", pays),
        ("rw", f"{p.cut_on_the_shelf['cso']:.1%}"),
        ("rw", f"{p.strong_cut['cso']:.1%}"),
    ]
    g, plan = read("budget_gain").iloc[0], read("budget").set_index(["maker_pays", "plan"])
    k = lambda v: f"{round(v, -3):,.0f}"
    spent = k(plan.discount_dollars[0.0, "today"])
    out += [
        ("rw", f"{spent} dollars a week"),
        ("m", f"${spent} a week"),
        ("rw", f"{k(g.dollars_a_week)} dollars"),
        ("m", f"${k(g.dollars_a_week)} more margin"),
        ("r", f"(90%: {k(g.low)} to {k(g.high)})"),
        ("m", f"(90%: ${k(g.low)} to ${k(g.high)})"),
    ]
    lost = {name: -plan.margin_dollars[0.0, name] for name in ("today", "shared out anew")}  # against a shop without promotions, if the makers pay nothing
    need = {name: lost[name] / plan.discount_dollars[0.0, name] for name in lost}
    out += [("r", f"by {k(lost['today'])} dollars a week and the new one by {k(lost['shared out anew'])}")]
    out += [("rmw", f"{need['today']:.0%}"), ("rmw", f"{need['shared out anew']:.0%}")]

    # the households
    share, added, later = read("attribution_shares", "message"), read("messages_added", "message"), read("messages_placebo", "message")
    size, camp, worth, new = read("attribution_size").iloc[0], read("campaign", "what"), read("display_worth"), read("customer_worth").iloc[-1]
    out += [("r", f"{share.loc[k].min():.0%} to {share.loc[k].max():.0%}") for k in ("display", "mailer", "coupon")] + [
        ("w", f"{share.loc['display'].min():.0%}"),
        ("w", f"{share.loc['display'].max():.0%}"),
        ("m", f"{share.loc['display'].min():.0%} or {share.loc['display'].max():.0%}"),
    ]
    part, wide = added.added / added.usual, 196 * added.se / added.usual
    out += [("r", f"+{part['display']:.0%} first purchases (±{wide['display']:.1f})"), ("r", f"+{part['mailer']:.0%} (±{wide['mailer']:.0f})"), ("r", f"+{part['coupon']:.0%} (±{wide['coupon']:.0f})")]
    honest, ghost = worth.low.iloc[0] / worth.usual.iloc[0], later.added["display a week later"] / later.usual["display"]
    out += [("rmw", f"{honest:.0%} to {part['display']:.0%}"), ("r", f'"adds" {ghost:.1%}'), ("r", f"{size.first_purchases:,.0f} first purchases"), ("r", f"{size.brands:.0f} brands")]
    c = camp.loc["weeks 0 to 7"]
    out += [
        ("r", f"+{c.dollars:.1f} dollars a week (95%: {minus(f'{c.low:.1f}')} to +{c.high:.1f})"),
        ("m", f"(95%: {minus(f'{c.low:.1f}')} to +{c.high:.1f})"),
        ("rw", f"{camp.dollars['weeks 1 to 6, mailed at some time']:.0f} dollars a week, the others {camp.dollars['weeks 1 to 6, never mailed']:.0f}"),
    ]
    out += [
        ("r", f"{worth.added.iloc[0]:.1f} more first purchases"),
        ("r", f"usual {worth.usual.iloc[0]:.0f} ({worth.low.iloc[0]:.1f} more"),
        ("r", f"{worth.dollars.iloc[0]:.0f} dollars of sales for 1,000 households that are new to the brand, and {worth.dollars.iloc[1]:.0f}"),
        ("m", f"${worth.dollars.iloc[0]:.0f} of sales"),
    ]
    bg = read("customers_race", "model").loc["BG/NBD"]
    out += [("rw", f"{bg.promised:.2f}"), ("rw", f"{bg.real:.2f}"), ("rw", f"{new.dollars:.2f} dollars")]
    ways = read("ways_in", "came in with").same_brand
    out += [("rw", f"({-ways.max():.0%} to {-ways.min():.0%} points)".replace("%", ""))]
    assert 0.32 < 1 - read("survival", "weeks").not_back_yet[26] < 0.345, "'one in three within half a year' has to change"

    # the tonic, the alarm, the next test
    tonic, off = read("pinkham", "number").value, read("pinkham_miss", "model").miss
    out += [("rw", f"lose {1 - np.exp(-tonic['decay']):.0%} a year"), ("r", f"both miss by {off['Vidale-Wolfe']:.0f} thousand"), ("r", f'last year" by {off["the same as last year"]:.0f}')]
    evals, rings = read("evals"), read("alarms")
    line = evals[evals.what.str.contains("beer")].value.iloc[0]
    assert line == 2, "'two weeks after half the beer had vanished' has to change"
    return [*out, ("r", f"{len(evals)} evals"), ("w", f"{evals.passed.sum()} of {len(evals)}"), ("r", f"{len(rings)} times in under four years"), ("r", f"{len(read('cleaning_log'))} rules")]


def main() -> None:
    texts = {k: (HOME / f).read_text(encoding="utf-8") for k, f in (("r", "README.md"), ("c", "MODEL_CARD.md"), ("m", "reports/memo.md"))}
    if len(sys.argv) > 1:
        texts["w"] = json.dumps(next(p for p in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")) if p["slug"] == "marketing-mix"), ensure_ascii=False)
    looked, wrong = 0, []
    for where, what in facts():
        for k in where:
            if k in texts:
                looked += 1
                if what not in texts[k]:
                    wrong.append(f"{ {'r': 'README', 'c': 'model card', 'm': 'memo', 'w': 'web page'}[k] }: {what}")
    print(f"{looked} numbers looked up, {len(wrong)} not found", *wrong, sep="\n   ")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
