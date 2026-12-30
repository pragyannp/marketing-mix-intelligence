"""One plain look for every chart: white ground, one typeface, thin lines, and colour only where it means something."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from . import settings

INK, SOFT, FAINT, GRID = "#24244a", "#56567a", "#a3a3b9", "#e9e9f0"
BLUE, RED, GREEN, GOLD = "#6474e5", "#e06a50", "#2b9b88", "#b98a1f"  # checked for colour-blind readers, in this order
PALE = {BLUE: "#d5ddff", RED: "#ffd9c7", GREEN: "#d8efe4", GOLD: "#fff0c8", FAINT: "#ececf2"}
FIGURES = settings.REPORTS / "figures"


def use() -> None:
    for font in (Path(__file__).parent / "assets").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update(
        {
            "font.family": "Archivo",
            "font.size": 11,
            "mathtext.fontset": "cm",
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "axes.edgecolor": FAINT,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "axes.titlesize": 11.5,
            "axes.titleweight": 600,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "legend.labelcolor": INK,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, RED, GREEN, GOLD]),
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "figure.constrained_layout.use": False,
        }
    )


def figure(
    title: str,
    subtitle: str = "",
    size: tuple[float, float] = (9.5, 5.2),
    rows: int = 1,
    cols: int = 1,
    panel_titles: bool = False,
    **options,
):
    """A figure whose title says what it shows. Returns the figure and its axes."""
    fig, axes = plt.subplots(rows, cols, figsize=size, **options)
    lines = 1 + title.count("\n")
    height = size[1]
    top = height - 0.12
    fig.text(0.0, top / height, title, fontsize=16, fontweight=600, va="top", ha="left", linespacing=1.15)
    used = 0.12 + 0.29 * lines
    if subtitle:
        fig.text(
            0.0,
            (height - used - 0.06) / height,
            subtitle,
            fontsize=11,
            color=SOFT,
            va="top",
            ha="left",
            linespacing=1.35,
        )
        used += 0.06 + 0.23 * (1 + subtitle.count("\n"))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=(height - used - (0.52 if panel_titles else 0.28)) / height,
        bottom=0.62 / height,
        wspace=0.28,
        hspace=0.45,
    )
    return fig, axes


def keep(fig, name: str) -> None:
    """Save the chart for the README and the website."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.18)


def bare(ax, x: bool = False, y: bool = False) -> None:
    """Take away the axis lines and grids that aren't needed."""
    ax.grid(False)
    ax.grid(True, axis="x" if x else "y") if x != y else None
    ax.spines[["left", "bottom"]].set_visible(False)


def bars(ax, names, values, colours=BLUE, labels=None, height: float = 0.56) -> None:
    """Horizontal bars with the number at the tip."""
    place = np.arange(len(names))[::-1]
    ax.barh(place, values, height=height, color=colours)
    ax.set_yticks(place, names)
    for p, v, text in zip(place, values, labels or [f"{v:,.0f}" for v in values], strict=True):
        ax.annotate(text, (v, p), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, fontweight=600)
    bare(ax)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(settings.REPORTS / f"{name}.csv")


NAMES = settings.CATEGORIES
ORDER = ["one series for the chain", "store by store", "everyday prices, sales apart", "everyday prices, every week for itself"]
SHORT = {
    "one series for the chain": "One series for the whole chain", "store by store": "Store by store", "everyday prices, sales apart": "Everyday prices apart from promotions",
    "everyday prices, every week for itself": "The same, every week for itself", "the model, without this category's test": "The model that has read the experiment",
    "mean of the other tests": "Mean of the other tests, no model", "nobody reacts": "Nobody reacts at all",
}  # fmt: skip


def band(ax, x, middle, se, color, label=None, times: float = 1.96) -> None:
    ax.fill_between(x, middle - times * se, middle + times * se, color=PALE[color], lw=0)
    ax.plot(x, middle, color=color, label=label)


def whiskers(ax, y, middle, low, high, color, label=None, size: float = 6.5, marker: str = "o") -> None:
    ax.hlines(y, low, high, color=color, lw=1.6, alpha=0.55)
    ax.plot(middle, y, marker, color=color, ms=size, label=label)


# ---------------------------------------------------------------------------------------------- the centre


def the_centre():
    """What the history says, what the test says, and what the model makes of both."""
    d = (
        read("mix_by_category")
        .merge(read("experiment_by_category"), on="category")
        .merge(read("ordinary").pivot(index="category", columns="version", values="elasticity").reset_index(), on="category")
    )
    d = d.sort_values(ORDER[1]).reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    fig, ax = figure(
        "The history says that shoppers run away from a price. The test says that they stay",
        "Percent of volume lost when a category gets 10% dearer, for the 23 categories in the experiment",
        (9.8, 7.6),
    )
    pct = lambda e: 100 * (np.exp(e * np.log(1.1)) - 1)
    ax.axvline(0, color=FAINT, lw=1)
    ax.plot(pct(d[ORDER[1]]), y, "o", color=RED, ms=7, label="An ordinary marketing mix model")
    ax.hlines(y - 0.13, pct(d.elasticity - 1.96 * d.se), pct(d.elasticity + 1.96 * d.se), color=GOLD, lw=1.4, alpha=0.6)
    ax.plot(pct(d.elasticity), y - 0.13, "o", color=GOLD, ms=5.5, label="The experiment in the stores, with its 95% range")
    ax.plot(pct(d.price), y + 0.16, "D", color=BLUE, ms=5.5, label="The model that has read the experiment")
    ax.set_yticks(y, d.name)
    ax.set_ylim(-0.8, len(d) - 0.2)
    ax.set_xlabel("Change of the volume, in percent")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.01))
    fig.subplots_adjust(left=0.17)
    keep(fig, "00_the_centre")


def the_race():
    d = read("race_margin").set_index("model")
    d = d.loc[[*ORDER, "the model, without this category's test", "mean of the other tests", "nobody reacts"]]
    fig, ax = figure(
        "How far each model misses what the margin really did",
        "Points of margin, mean over 22 categories and three groups of stores. No model has seen the test of the category it speaks about",
        (9.4, 4.1),
    )
    bars(ax, [SHORT[m] for m in d.index], d.miss_points, [RED] * 4 + [BLUE] + [FAINT] * 2, [f"{v:.1f}" for v in d.miss_points])
    fig.subplots_adjust(left=0.36, bottom=0.03)
    keep(fig, "01_the_race")


def promised_and_real():
    d = read("race_margin_cells")
    fig, axes = figure(
        "Promised margin and real margin in the experiment",
        "One dot is one category in one group of stores. On the line, the promise came true",
        (9.8, 4.9),
        cols=2,
        panel_titles=True,
        sharey=True,
    )
    for ax, (m, color, title) in zip(
        axes, ((ORDER[1], RED, "An ordinary marketing mix model"), ("the model, without this category's test", BLUE, "The model that has read the other tests"))
    ):
        ax.plot([-60, 30], [-60, 30], color=FAINT, lw=1)
        ax.axhline(0, color=GRID, lw=1)
        ax.plot(100 * d[m], 100 * d.margin, "o", color=color, ms=5.5, alpha=0.8, mec="white", mew=0.6)
        ax.set(xlim=(-62, 32), ylim=(-62, 32), xlabel="Promised change of the margin, %", title=title)
    axes[0].set_ylabel("Real change of the margin, %")
    keep(fig, "02_promised_and_real")


# ---------------------------------------------------------------------------------------------- data


def lost_products():
    t = pd.read_parquet(settings.ARTIFACTS / "weeks.parquet", columns=["category", "week", "items", "thin", "copied"])
    n = t[~t.thin & ~t.copied & t.category.isin(["ber", "cso", "tna"])].groupby(["category", "week"])["items"].median().unstack(0)
    fig, ax = figure(
        "Three categories lose half of their products overnight",
        "Different products a store sold in a week. The records lost them, since the same products had sold very well the week before",
        (9.4, 4.3),
    )
    for c, color in (("cso", BLUE), ("ber", RED), ("tna", GREEN)):
        ax.plot(n.index, n[c], color=color, lw=1.8)
        ax.annotate(NAMES[c], (398, n[c].dropna().iloc[-1]), xytext=(4, 0), textcoords="offset points", color=color, va="center", fontweight=600)
    ax.set(xlim=(200, 425), ylim=(0, None), xlabel="Week of the study (week 200 is July 1993)")
    keep(fig, "03_lost_products")


def sawtooth(category: str = "cso"):
    """The first look: winter, promotions, and hardly any movement in the everyday price."""
    from . import mix

    d = mix.chain(pd.read_parquet(settings.ARTIFACTS / "weeks.parquet"))[0].query("category == @category and seen and week < 330")
    fig, axes = figure(
        f"{NAMES[category]}: winter and promotions move it, the everyday price hardly does",
        "Mean of all stores in a week. Each is measured against its usual value",
        (9.4, 6.0),
        rows=3,
        panel_titles=True,
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1, 1]},
    )
    for ax, values, color, title in zip(
        axes,
        (100 * np.exp(d.y), 100 * d.depth, 100 * (np.exp(d.everyday - d.everyday.mean()) - 1)),
        (BLUE, RED, GREEN),
        ("Sold, usual week = 100", "Mean price cut on the shelf, %", "Everyday price against its mean, %"),
    ):
        ax.plot(d.week, values, color=color, lw=1.6)
        ax.set_title(title)
    axes[2].set_xlabel("Week of the study")
    keep(fig, "04_first_look")


def ranges_of_the_data():
    d = read("promotions").sort_values("weekly_sales")
    d = d[d.category != "sdr"]
    fig, axes = figure(
        "What the categories sell, and what is left of a dollar",
        "Mean of a week over all stores, 1991 to 1996. Soft drinks (1.2 million dollars a week, sold at a loss) are left out",
        (9.8, 6.6),
        cols=2,
        panel_titles=True,
        sharey=True,
    )
    y = np.arange(len(d))
    axes[0].barh(y, d.weekly_sales / 1000, color=BLUE, height=0.6)
    axes[1].barh(y, 100 * d.margin_share, color=GREEN, height=0.6)
    axes[0].set_yticks(y, d.name)
    axes[0].set(title="Sales, thousand dollars a week")
    axes[1].set(title="Margin, cents in a dollar")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.17)
    keep(fig, "05_categories")


# ---------------------------------------------------------------------------------------------- the experiment


def price_groups():
    from . import experiment

    t = pd.read_parquet(settings.ARTIFACTS / "weeks.parquet")
    arms, core = experiment.groups(t)
    price, _ = experiment.together(t, arms, core)
    fig, ax = figure("For forty weeks the everyday prices of four groups of stores stood apart", "Mean of 23 categories, against the average store in the same week", (9.4, 4.4))
    weeks = np.arange(experiment.WINDOW[0], experiment.WINDOW[1] + 1)
    for g, color in zip(experiment.GROUPS, (RED, GOLD, FAINT, BLUE)):
        path = 100 * experiment.mean_of(price[(arms.group == g).to_numpy()])
        path = path - np.nanmean(path[: 188 - 150 + 1])
        ax.plot(weeks, path, color=color, lw=2)
        ax.annotate(
            f"{g.capitalize()}, {(arms.group == g).sum()} stores", (236, np.nanmean(path[60:68])), color=SOFT if color == FAINT else color, va="center", fontsize=11, fontweight=600
        )
    ax.set(xlabel="Week of the study (week 192 is May 1993)", ylabel="Everyday price, %", xlim=(150, 290))
    keep(fig, "06_price_groups")


def event_study():
    d = read("experiment_path").dropna()
    fig, axes = figure(
        "Prices moved a lot, volume hardly at all, and the margin followed the price",
        "Change since the quiet weeks 150 to 188, for each percent of price that a store was given. The grey field is the experiment, the pale band is 95%",
        (9.6, 6.6),
        rows=3,
        panel_titles=True,
        sharex=True,
    )
    for ax, k, color, title in zip(axes, ("price", "volume", "margin"), (GOLD, BLUE, GREEN), ("Everyday price, %", "Volume, %", "Margin in dollars, %")):
        ax.axvspan(194, 233, color="#f4f4f8", lw=0)
        ax.axhline(0, color=FAINT, lw=1)
        band(ax, d.week, d[k], d[f"{k}_se"], color)
        ax.set_title(title)
    axes[2].set_xlabel("Week of the study")
    keep(fig, "07_event_study")


def shuffled():
    d, real = read("shuffles").shuffled, read("experiment").iloc[0]
    fig, ax = figure(
        "What luck alone would show",
        f"Elasticity when the stores are dealt into groups by chance, {len(d)} times. {real.share_of_shuffles_as_strong:.0%} of the deals look as strong as the real one",
        (9.4, 3.7),
    )
    ax.hist(d, bins=40, color=PALE[BLUE], ec="white")
    ax.axvline(real.elasticity, color=RED)
    ax.annotate(
        f"the real stores, {real.elasticity:.2f}".replace("-", "−"),
        (real.elasticity, ax.get_ylim()[1] * 0.93),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        color=RED,
        fontweight=600,
    )
    ax.set_yticks([])
    ax.set_xlabel("Elasticity")
    keep(fig, "08_shuffled")


def tests_of_the_test():
    a, b = read("placebos"), read("experiment_customers").rename(columns={"outcome": "test"})
    b["test"] = ["Customers in the whole store", "Dollars in all tills", "Dollars for each customer"]
    d = pd.concat([a, b], ignore_index=True)
    y = np.arange(len(d))[::-1] - np.where(d.index >= len(a), 0.5, 0)
    fig, ax = figure(
        "Questions that the experiment has to survive", "Effect of a price that is higher by 1%, in percent, with 95% ranges. The grey ones should be zero", (9.4, 4.6)
    )
    ax.axvline(0, color=FAINT, lw=1)
    for i, r in d.iterrows():
        color = BLUE if i == 0 else (FAINT if i < len(a) else GREEN)
        whiskers(ax, y[i], r.effect, r.effect - 1.96 * r.se, r.effect + 1.96 * r.se, color)
    ax.set_yticks(y, d.test)
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.47)
    keep(fig, "09_placebos")


# ---------------------------------------------------------------------------------------------- fitting


def tuning():
    d = read("forms_tuning")
    fig, axes = figure(
        "What the search tried",
        "Forecast error over four folds, each judged on the half year after it. A pale dot is one try, a line joins the best ones",
        (9.8, 4.6),
        cols=2,
        panel_titles=True,
        sharey=True,
    )
    colors = {"no promotions": FAINT, "straight line": GOLD, "flattening": GREEN, "flattening, carried over": RED, "flattening, with a dip": BLUE}
    lives = sorted(d.half_life.dropna().unique())
    for m, c in colors.items():
        g = d[d.model == m]
        place = g.half_life.map({v: i for i, v in enumerate(lives)})
        axes[0].plot(place + np.linspace(-0.12, 0.12, len(g)), g.error, ".", color=c, alpha=0.12, ms=4)
        axes[0].plot(range(len(lives)), g.groupby("half_life").error.min().loc[lives], "o-", color=c, ms=4.5, label=m.capitalize())
    axes[0].set_xticks(range(len(lives)), [f"{v:.0f}" for v in lives[:-1]] + ["all"])
    axes[0].set(title="How much of the past counts", xlabel="Weeks after which a week counts half", ylabel="Error (log volume)", ylim=(0.165, 0.27))
    axes[0].legend(loc="upper center", fontsize=9.5, ncols=2)
    b = d[d.model == "boosted trees"].sort_values("error").reset_index()
    axes[1].plot(b.index, b.error, "o", color=INK, ms=5)
    axes[1].axhline(d[d.model == "flattening, with a dip"].error.min(), color=BLUE, lw=1.4)
    axes[1].set(title="Boosted trees: 16 settings, from best to worst", xlabel="Setting")
    axes[1].annotate("best curve with a dip", (15, d[d.model == "flattening, with a dip"].error.min()), xytext=(0, 5), textcoords="offset points", ha="right", color=BLUE)
    keep(fig, "10_tuning")


def forms():
    d = read("forms_exam")
    w = d.pivot(index="model", columns="settings", values="rmse")
    order = ["same week a year ago", "no promotions", "boosted trees", "flattening, carried over", "straight line", "flattening", "flattening, with a dip", "the Bayesian model"]
    y = np.arange(len(order))[::-1]
    fig, ax = figure(
        "The year that nobody had looked at",
        f"Forecast error of the weekly volume, mean over {d.categories.iloc[0]} categories. Hollow: settings by hand. Full: settings from the search",
        (9.4, 4.4),
    )
    for i, m in enumerate(order):
        r = w.loc[m]
        if np.isfinite(r.get("by hand", np.nan)):
            ax.plot([r["by hand"], r["searched"]], [y[i]] * 2, color=GRID, lw=2)
            ax.plot(r["by hand"], y[i], "o", mfc="white", mec=BLUE, ms=7)
        v = r["searched"] if np.isfinite(r["searched"]) else r["none"]
        ax.plot(v, y[i], "o", color=FAINT if "year ago" in m else (RED if "Bayes" in m else BLUE), ms=7.5)
        ax.annotate(f"{v:.3f}", (v, y[i]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10)
    ax.set_yticks(y, [m[0].upper() + m[1:] for m in order])
    ax.set(xlim=(0.16, 0.28), ylim=(-0.6, len(order) - 0.3), xlabel="Error (log volume). 0.18 is about 18%")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.25)
    keep(fig, "11_forms")


def calibration():
    d, left = read("mix_coverage"), read("mix_left_out")
    fig, axes = figure("Do the ranges keep their promise?", "", (9.8, 4.7), cols=2, panel_titles=True, gridspec_kw={"width_ratios": [1, 1.35]})
    ax = axes[0]
    ax.plot([40, 100], [40, 100], color=FAINT, lw=1)
    ax.plot(100 * d.promised, 100 * d.as_fitted, "o-", color=BLUE, label="as fitted")
    ax.plot(100 * d.promised, 100 * d.calibrated, "o--", color=GOLD, label="widened")
    ax.set(title="Weekly sales in the unseen year", xlabel="Promised, %", ylabel="Held, %")
    ax.legend(loc="upper left")
    ax, left = axes[1], left.sort_values("test").reset_index(drop=True)
    ax.axhline(0, color=FAINT, lw=1)
    ax.vlines(left.index, left.test - 1.645 * left.se, left.test + 1.645 * left.se, color=GOLD, lw=1.5, alpha=0.6)
    ax.plot(left.index, left.test, "o", color=GOLD, ms=5.5, label="its own test, with 90% range")
    ax.plot(left.index, left.model, "D", color=BLUE, ms=4.5, label="the model, which didn't see that test")
    ax.set(title="Price elasticity of a category whose test was hidden", xticks=[], xlabel="23 categories")
    ax.legend(loc="upper left")
    keep(fig, "12_calibration")


def unseen_year(categories: tuple[str, ...] = ("frj", "che", "tpa")):
    from . import mix

    draws = dict(np.load(settings.ARTIFACTS / "mix.npz"))
    names = draws["categories"].tolist()
    x, _ = mix.design(mix.chain(pd.read_parquet(settings.ARTIFACTS / "weeks.parquet"))[0])
    fig, axes = figure(
        "The unseen year, category by category",
        "Points are what was sold (usual week = 100), the line is the forecast, the band its 90% range. Everything right of the line was unknown to the model",
        (9.6, 6.8),
        rows=len(categories),
        panel_titles=True,
        sharex=True,
    )
    for ax, c in zip(axes, categories):
        d = x[(x.category == c) & x.week.between(292, 395)]
        lo, mid, hi = 100 * np.exp(np.quantile(mix.predict(draws, d, names, np.random.default_rng(1)), [0.05, 0.5, 0.95], axis=0))
        ax.fill_between(d.week, lo, hi, color=PALE[BLUE], lw=0)
        ax.plot(d.week, mid, color=BLUE, lw=1.6)
        ax.plot(d.week[d.seen], 100 * np.exp(d.y[d.seen]), ".", color=INK, ms=5)
        ax.axvline(343.5, color=RED, lw=1.2)
        ax.set_title(NAMES[c])
    axes[-1].set_xlabel("Week of the study")
    keep(fig, "13_unseen_year")


# ---------------------------------------------------------------------------------------------- decisions


def response_curves(categories: tuple[str, ...] = ("fre", "frj", "coo", "che", "tpa", "soa")):
    from . import decide

    draws = dict(np.load(settings.ARTIFACTS / "mix.npz"))
    names, p = draws["categories"].tolist(), np.linspace(0, 1.6, 60)
    fig, axes = figure(
        "Response curves: how a category answers to a promotion",
        "Percent more pieces than without one. 1 is a strong promotion week of the same category, the band is 90%",
        (9.8, 5.8),
        rows=2,
        cols=3,
        panel_titles=True,
        sharex=True,
        sharey=True,
    )
    for ax, c in zip(axes.flat, categories):
        i = names.index(c)
        y = 100 * np.expm1(draws["lift"][:, i, None] * decide.curve(p[None, :], draws["soon"][:, i, None]))
        lo, mid, hi = np.quantile(y, [0.05, 0.5, 0.95], axis=0)
        ax.fill_between(p, lo, hi, color=PALE[BLUE], lw=0)
        ax.plot(p, mid, color=BLUE)
        ax.set_title(NAMES[c])
    fig.supxlabel("Strength of the promotion", fontsize=11, color=SOFT)
    keep(fig, "14_response_curves")


def threshold():
    d = (
        read("threshold_by_category")
        .merge(read("mix_left_out")[["category", "model"]], on="category")
        .merge(read("ordinary").query("version == @ORDER[0]")[["category", "elasticity"]], on="category")
    )
    fig, ax = figure(
        "Where a price should go up, and where the usual cut would mislead",
        "Each category against its own cut (one divided by its margin). Right of the line, a small rise earns money",
        (9.4, 5.0),
    )
    share = np.linspace(0.09, 0.45, 100)
    ax.fill_betweenx(100 * share, -1 / share, 1, color="#eef5f2", lw=0)
    ax.plot(-1 / share, 100 * share, color=GREEN)
    ax.axvline(-1, color=FAINT, ls="--", lw=1.3)
    ax.annotate("the cut of the textbook", (-1, 45.2), xytext=(-5, 0), textcoords="offset points", color=SOFT, fontsize=10.5, ha="right", va="center")
    ax.annotate("cut by its own margin", (-1 / 0.155, 15.5), xytext=(-8, 0), textcoords="offset points", color=GREEN, fontsize=10.5, ha="right")
    ax.plot(d.elasticity, 100 * d.margin_share, "o", color=RED, ms=6.5, label="Ordinary model, one series for the chain")
    ax.plot(d.model, 100 * d.margin_share, "D", color=BLUE, ms=5, label="The model that has read the experiment")
    ax.set(xlim=(-10.5, 0.4), xlabel="Elasticity: percent of volume lost for each percent of price", ylabel="Margin, cents in a dollar")
    ax.legend(loc="upper left")
    keep(fig, "15_threshold")


def who_pays():
    d = read("promotions").query("margin_share > 0.05").sort_values("margin_in_the_till", ascending=False).reset_index(drop=True)
    y = np.arange(len(d))
    fig, axes = figure(
        "A strong promotion week lifts the sales and costs the margin",
        "Change against a week without promotions, the four weeks afterwards included. Thin lines are 95% ranges",
        (9.8, 6.9),
        cols=2,
        panel_titles=True,
        sharey=True,
    )
    axes[0].barh(y, 100 * np.expm1(d.lift), color=BLUE, height=0.6)
    axes[1].barh(y, 100 * d.margin_in_the_till, color=RED, height=0.6)
    axes[1].hlines(y, 100 * (d.margin_in_the_till - 1.96 * d.se), 100 * (d.margin_in_the_till + 1.96 * d.se), color=INK, lw=0.9, alpha=0.6)
    axes[0].set_yticks(y, d.name)
    axes[0].set(title="Pieces sold in that week, %")
    axes[1].set(title="Margin in the till, %", xlim=(-125, 45))
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.17)
    keep(fig, "16_who_pays")


def new_budget():
    d, total, gain = read("budget_plan"), read("budget"), read("budget_gain").iloc[0]
    d = d.assign(move=d.plan - d.today).sort_values("move").reset_index(drop=True)
    y = np.arange(len(d))
    spent = total[total.plan == "today"].discount_dollars.iloc[0]
    fig, ax = figure(
        "The same discount budget in other places",
        f"Strength of the promotions in each category. {spent / 1000:,.0f} thousand dollars a week, before and after. By the model, it would save {gain.dollars_a_week / 1000:.0f} thousand",
        (9.4, 6.9),
    )
    ax.hlines(y, d.today, d.plan, color=np.where(d.move > 0, BLUE, RED), lw=2, alpha=0.4)
    ax.plot(d.today, y, "o", color=FAINT, ms=6, label="As it was")
    ax.plot(d.plan, y, "o", color=BLUE, ms=6.5, label="Shared out anew")
    ax.set_yticks(y, d.name)
    ax.set_xlabel("Mean strength (1 is a strong promotion week)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    fig.subplots_adjust(left=0.17)
    keep(fig, "17_new_budget")


# ---------------------------------------------------------------------------------------------- households


def credit():
    d, add = read("attribution_shares").set_index("message"), read("messages_added").set_index("message")
    fig, axes = figure(
        "Six rules share out the credit, and none of them knows what a message adds", "", (9.8, 4.8), cols=2, panel_titles=True, gridspec_kw={"width_ratios": [1.5, 1]}
    )
    rules, names, left = (
        ["first", "equal", "markov", "shapley", "fading", "last"],
        ["First touch", "All alike", "Markov chain", "Shapley value", "Fading", "Last touch"],
        np.zeros(6),
    )
    y = np.arange(6)[::-1]
    for m, color in (("display", BLUE), ("mailer", GOLD), ("coupon", RED)):
        v = 100 * d.loc[m, rules].to_numpy(float)
        axes[0].barh(y, v, left=left, color=color, height=0.62, label={"display": "Shelf display", "mailer": "Weekly mailer", "coupon": "Coupon by post"}[m], ec="white", lw=1.2)
        for p, a, b in zip(y, v, left):
            if a > 9:
                axes[0].text(b + a / 2, p, f"{a:.0f}", ha="center", va="center", color="white", fontweight=600, fontsize=10.5)
        left += v
    axes[0].set_yticks(y, names)
    bare(axes[0])
    axes[0].set(xticks=[], title="Credit for first purchases, %", ylim=(-1.1, 5.5))
    axes[0].legend(loc="lower left", bbox_to_anchor=(-0.02, -0.06), ncols=3, columnspacing=1.2, handlelength=1)
    y = np.arange(3)[::-1]
    for i, (m, color) in enumerate((("display", BLUE), ("mailer", GOLD), ("coupon", RED))):
        r = 100 * add.loc[m, ["added", "se", "simple_difference"]].to_numpy(float) / add.usual.iloc[0]
        whiskers(axes[1], y[i], r[0], r[0] - 1.96 * r[1], r[0] + 1.96 * r[1], color)
        axes[1].plot(r[2], y[i], "x", color=FAINT, ms=8, mew=2, label="simply compared" if i == 0 else None)
    axes[1].axvline(0, color=FAINT, lw=1)
    axes[1].set_yticks(y, ["Shelf display", "Weekly mailer", "Coupon by post"])
    axes[1].set(title="First purchases really added, %", ylim=(-0.7, 2.6))
    axes[1].grid(axis="y", visible=False)
    axes[1].legend(loc="lower right")
    fig.subplots_adjust(left=0.12, wspace=0.42)
    keep(fig, "18_credit")


def survival():
    d, ways = read("survival_by_way"), read("ways_in").set_index("came in with")
    fig, axes = figure(
        "Whoever comes in by a display comes back sooner, and the reason is the brand", "", (9.8, 4.6), cols=2, panel_titles=True, gridspec_kw={"width_ratios": [1.4, 1]}
    )
    for met, color, label in ((True, BLUE, "came in while the brand was on display"), (False, FAINT, "came in without a display")):
        g = d[(d.came_in_with == "display") & (d.met == met)]
        axes[0].step(g.weeks, 100 * g.not_back_yet, where="post", color=color, label=label)
    axes[0].set(title="Haven't bought the brand a second time, %", xlabel="Weeks after the first purchase", ylim=(55, 101))
    axes[0].legend(loc="upper right")
    y = np.arange(4)[::-1]
    for i, w in enumerate(("display", "mailer", "cut", "coupon")):
        r = 100 * ways.loc[w, ["difference", "same_brand", "se"]].to_numpy(float)
        axes[1].plot(r[0], y[i], "x", color=FAINT, ms=8, mew=2, label="simply compared" if i == 0 else None)
        whiskers(axes[1], y[i], r[1], r[1] - 1.96 * r[2], r[1] + 1.96 * r[2], BLUE, "same brand, same household" if i == 0 else None)
    axes[1].axvline(0, color=FAINT, lw=1)
    axes[1].set_yticks(y, ["Shelf display", "Weekly mailer", "Price cut", "Coupon"])
    axes[1].set(title="Back within 13 weeks, points more or fewer", ylim=(-1.5, 3.5))
    axes[1].grid(axis="y", visible=False)
    axes[1].legend(loc="lower left", fontsize=9.5)
    fig.subplots_adjust(wspace=0.4)
    keep(fig, "19_survival")


def staying():
    d, race = read("customers_calibration"), read("customers_race")
    fig, axes = figure(
        "How often a household comes back to a brand",
        "15 weeks that the model hadn't seen, for households that it hadn't seen either",
        (9.8, 4.5),
        cols=2,
        panel_titles=True,
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    axes[0].bar(d.repeat_purchases, d.later, color=PALE[BLUE], width=0.7, label="really bought")
    axes[0].plot(d.repeat_purchases, d["BG/NBD"], "o-", color=BLUE, label="BG/NBD had promised")
    axes[0].set_xticks(d.repeat_purchases, [*(str(int(v)) for v in d.repeat_purchases[:-1]), "8+"])
    axes[0].set(title="Later purchases", xlabel="Repeat purchases so far")
    axes[0].legend(loc="upper left")
    bars(
        axes[1],
        ["Everybody the same", "Goes on as before", "Table of similar cases", "BG/NBD"],
        race.typical_miss,
        [FAINT, FAINT, FAINT, BLUE],
        [f"{v:.2f}" for v in race.typical_miss],
    )
    axes[1].set_title("Typical miss, purchases")
    fig.subplots_adjust(wspace=0.55)
    keep(fig, "20_staying")


def first_campaign():
    d, total = read("campaign_path"), read("campaign").set_index("what")
    r = total.loc["weeks 0 to 7"]
    fig, ax = figure(
        "The first campaign by post",
        f"Dollars a week more than households whose campaign came later. In the first eight weeks {r.dollars:+.1f} (95%: {r.low:+.1f} to {r.high:+.1f})".replace("-", "−"),
        (9.4, 3.9),
    )
    ax.axhline(0, color=FAINT, lw=1)
    ax.axvline(-0.5, color=RED, lw=1.2)
    ax.errorbar(d.weeks_since, d.dollars, 1.96 * d.se, fmt="o", color=BLUE, ecolor=PALE[BLUE], elinewidth=5, ms=5)
    ax.set_xlabel("Weeks since the campaign began")
    keep(fig, "21_first_campaign")


# ---------------------------------------------------------------------------------------------- Vidale and Wolfe


def tonic():
    race, plan = read("pinkham_race"), read("pinkham_plan")
    fig, axes = figure(
        "Vidale and Wolfe, on 54 years of a vegetable tonic",
        "Lydia Pinkham's company, 1907 to 1960. Thousands of dollars",
        (9.8, 4.6),
        cols=2,
        panel_titles=True,
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    axes[0].plot(race.year, race.sales, "o", color=INK, ms=4.5, label="real sales")
    axes[0].plot(race.year, race["Vidale-Wolfe"], color=BLUE, label="Vidale-Wolfe, one year ahead")
    axes[0].plot(race.year, race["straight line with carry-over"], color=GOLD, lw=1.5, label="straight line with carry-over")
    axes[0].set(title="The years that the models hadn't seen", ylim=(0, None), xticks=range(1942, 1961, 4))
    axes[0].legend(loc="lower left")
    axes[1].step(plan.year, plan.advertising, where="mid", color=RED, label="advertising")
    axes[1].plot(plan.year, plan.sales, color=BLUE, label="sales")
    axes[1].set(title="Best plan, at a margin of 60% and 5% interest", xlabel="Year of the plan", ylim=(0, None))
    axes[1].legend(loc="center right")
    keep(fig, "22_tonic")


# ---------------------------------------------------------------------------------------------- in use


def watching():
    old, alarms = read("ageing"), read("alarms")
    fig, axes = figure("How the forecast ages, and when the alarm rings", "", (9.8, 4.4), cols=2, panel_titles=True, gridspec_kw={"width_ratios": [1, 1.5]})
    axes[0].bar(old.weeks_old, old.error, color=[BLUE, PALE[BLUE], PALE[BLUE], PALE[BLUE]], width=0.62)
    for i, v in enumerate(old.error):
        axes[0].annotate(f"{v:.3f}", (i, v), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=10.5, fontweight=600)
    axes[0].set(title="Error by the age of the model", xlabel="Weeks since it learnt", yticks=[], ylim=(0, 0.215))
    order = sorted(alarms.category.unique(), key=lambda c: NAMES[c], reverse=True)
    y = alarms.category.map({c: i for i, c in enumerate(order)})
    axes[1].hlines(range(len(order)), 200, 395, color=GRID, lw=1)
    axes[1].scatter(alarms.week, y, s=60, color=np.where(alarms.ratio < 1, RED, GOLD), zorder=3)
    for w, p, r in zip(alarms.week, y, alarms.ratio):
        axes[1].annotate(f"{100 * (r - 1):+.0f}%".replace("-", "−"), (w, p), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9.5, color=SOFT)
    axes[1].set_yticks(range(len(order)), [NAMES[c] for c in order])
    axes[1].set(title="Alarms: a category suddenly has far more or fewer products", xlabel="Week of the study", ylim=(-0.5, len(order) - 0.2))
    axes[1].grid(False)
    fig.subplots_adjust(wspace=0.45)
    keep(fig, "23_watching")


def next_test():
    d = read("ab_test")
    fig, axes = figure(
        "What the next test would find",
        "Smallest elasticity that shows up four times out of five, by the size and the length of the test",
        (9.4, 4.2),
        cols=2,
        panel_titles=True,
        sharey=True,
    )
    for ax, column, title in zip(axes, ("smallest_elasticity_at_5%", "smallest_elasticity_at_10%"), ("Prices 5% apart", "Prices 10% apart")):
        for (n, g), color in zip(d.groupby("stores"), (RED, GOLD, BLUE)):
            ax.plot(range(len(g)), g[column], "o-", color=color, label=f"{n} stores")
        ax.set_xticks(range(4), [f"{w} weeks" for w in d.weeks.unique()])
        ax.set(ylim=(0, 2.1), title=title)
    axes[0].set_ylabel("Elasticity (without its minus)")
    axes[1].legend(loc="upper left", ncols=3, columnspacing=1.2)
    keep(fig, "24_next_test")


ALL = [
    the_centre,
    the_race,
    promised_and_real,
    lost_products,
    sawtooth,
    ranges_of_the_data,
    price_groups,
    event_study,
    shuffled,
    tests_of_the_test,
    tuning,
    forms,
    calibration,
    unseen_year,
    response_curves,
    threshold,
    who_pays,
    new_budget,
    credit,
    survival,
    staying,
    first_campaign,
    tonic,
    watching,
    next_test,
]


def draw_all() -> None:
    use()
    for f in ALL:
        f()
        plt.close("all")
