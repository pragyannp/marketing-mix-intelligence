"""python scripts/slides_for_website.py <folder engine/figures> [names] : draws the moving pictures of the project's page from reports/, so that no number is typed by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
B, R, G, K, SOFT, SUN, GREY, OCHRE = "#6474e5", "#e06a50", "#2b9b88", "#24244a", "#56567a", "#ffd57e", "#9b9cb8", "#d99a1e"
REDDISH, GREENISH, BLUISH = "#a8432e", "#1f7a6b", "#4453c9"  # for words on a coloured ground
END, MID, BOLD, RED = 'text-anchor="end"', 'text-anchor="middle"', 'class="strong"', f'font-weight="700" fill="{REDDISH}"'
NAMES = {}
PICTURES = {}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / f"{name}.csv")


def minus(text: str) -> str:
    return text.replace("-", "−")


def t(x, y, s, more="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" {more}>{s}</text>'


def shown(i, body) -> str:
    return f'<g class="light" style="--i:{i:g}">{body}</g>'


def bar(x, y, w, h, fill, i, cls="rise-up", more="") -> str:
    return f'<rect class="{cls}" style="--i:{i:g}" x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.5):.1f}" height="{max(h, 0.5):.1f}" fill="{fill}" {more}/>'


def dot(x, y, r, fill, more="") -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:g}" fill="{fill}" {more}/>'


def line(x0, y0, x1, y1, color=K, w=1.6, more="") -> str:
    return f'<path d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}" stroke="{color}" stroke-width="{w}" fill="none" {more}/>'


def way(points) -> str:
    return "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)


def drawn(points, color, w, i=0.0, more="") -> str:
    """A curve that is drawn from its beginning to its end."""
    return f'<path class="fl-draw" pathLength="1" style="--i:{i:g}" d="{way(points)}" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" fill="none" {more}/>'


def grid(x0, x1, ys, Y, say) -> str:
    return "".join(line(x0, Y(v), x1, Y(v), K, 1, f'stroke-opacity="{0.6 if v == 0 else 0.15}"') + t(x0 - 8, Y(v) + 5, say(v), END) for v in ys)


def picture(function):
    PICTURES[function.__name__] = function
    return function


def save(folder: Path, name: str, title: str, label: str, body: str, height: int = 400) -> None:
    (folder / f"slide-{name}.html").write_text(f'<h3>{title}</h3>\n<svg viewBox="0 0 560 {height}" role="img" aria-label="{label}">{body}</svg>\n', encoding="utf-8", newline="\n")


@picture
def readtest(folder: Path) -> None:
    """Each category: what the history says, and where the experiment put it. Then the model, for a category without a test."""
    test, history = (
        read("experiment_by_category").set_index("category").elasticity,
        read("ordinary").query("version == 'one series for the chain'").set_index("category").elasticity,
    )
    m = read("mix_numbers").set_index("number").loc["price, the true effect"]
    order = history.reindex(test.index).sort_values().index
    X, step = lambda v: 40 + (v + 6.2) * 73, 13.6
    Y = lambda k: 40 + k * step
    low = Y(len(order) - 1) + 14
    s = "".join(line(X(v), 26, X(v), low, K, 1, 'stroke-opacity=".15"') + t(X(v), low + 18, minus(f"{v}%") if v else "0", MID) for v in range(-6, 1))
    s += bar(X(m.low), 26, X(m.high) - X(m.low), low - 26, B, 5.4, "light", 'fill-opacity=".28"')
    for k, c in enumerate(order):
        a, b = X(history[c]), X(test[c])
        s += drawn([(a, Y(k)), (b, Y(k))], K, 1.3, 1.6 + 0.12 * k, 'stroke-opacity=".45"') + shown(0.06 * k, dot(a, Y(k), 5, R)) + shown(3 + 0.1 * k, dot(b, Y(k), 5, B))
    s += t(X(-6), 14, "what the history says", BOLD + f' fill="{REDDISH}"') + shown(4, t(X(0.55), 14, "what the test says", BOLD + " " + END))
    s += shown(6, t(X(m.low) - 8, low - 6, "the model, for a category that nobody tested", END + ' font-weight="700"'))
    save(
        folder, "readtest", "The same 23 categories, asked twice",
        f"For each of {len(order)} categories a red dot shows how much volume 1 percent more on the price loses according to the sales history, {-history.reindex(order).mean():.1f} percent on average, "
        f"and a blue dot what the experiment found, {-test.mean():.1f} percent on average. "
        f"A band shows what the model says for a category without a test: {-m.high:.2f} to {-m.low:.2f} percent.",
        s, int(low + 28),
    )  # fmt: skip


@picture
def fourgroups(folder: Path) -> None:
    d, later = read("experiment_groups"), read("experiment_afterwards").set_index(["what", "period", "group"]).change
    colours = {"much lower": R, "lower": OCHRE, "left alone": GREY, "higher": B}
    sizes = read("store_groups").group.value_counts()
    X = lambda w: 54 + (w - 150) / 140 * 392
    s = bar(X(194), 22, X(233) - X(194), 350, SUN, 0, "light", 'fill-opacity=".34"') + t((X(194) + X(233)) / 2, 15, "the experiment", MID + ' font-weight="700"')
    ends = []
    for top, name, title, first in ((36, "price", "everyday price", 0), (212, "volume", "volume", 2.6)):
        Y = lambda v, top=top: top + 62 - v * 620
        s += grid(54, 446, (-0.05, 0, 0.05), Y, lambda v: minus(f"{100 * v:+.0f}%") if v else "0") + t(58, top + 6, title, BOLD)
        for k, (g, color) in enumerate(colours.items()):
            p = d[d.group == g].set_index("week")[name]
            p = p.rolling(3, center=True, min_periods=1).mean() if name == "price" else p.rolling(9, center=True, min_periods=3).mean()
            p = p.dropna()
            s += drawn([(X(w), Y(v)) for w, v in p.items()], color, 3.4 if g != "left alone" else 2.4, first + 0.35 * k)
            if name == "price":
                ends.append((Y(d[(d.group == g) & d.week.between(205, 221)].price.mean()), g, color))
    for k, (y, g, color) in enumerate(sorted(ends)):
        y += 5 * (k == 3) - 5 * (k == 0)
        s += shown(1.4, dot(460, y, 5, color) + t(470, y + 5, f"{sizes[g]} stores"))
    after = later["volume", "the year after it", "higher"]
    s += shown(5, t(456, 336, f"{-100 * after:.0f}% less,", f'font-weight="700" fill="{BLUISH}"') + t(456, 354, "a year long", f'font-weight="700" fill="{BLUISH}"'))
    s += t(X(150), 392, "week 150") + t(X(290), 392, "week 290", END)
    say = lambda what: ", ".join(f"{100 * later[what, 'during the experiment', g]:+.0f} percent ({g})" for g in ("much lower", "lower", "higher"))
    label = (
        f"Four groups of stores, against the stores that were left alone. During the experiment their everyday prices moved by {say('price')}, and their volume by {say('volume')}. "
        f"In the year after it the prices were equal again, and the dearer stores sold {-100 * after:.0f} percent less."
    )
    save(folder, "fourgroups", "Prices that moved for forty weeks, and shoppers who didn’t", label, s, 402)


@picture
def rightcut(folder: Path) -> None:
    c, o = read("threshold_by_category").set_index("category"), read("ordinary").query("version == 'one series for the chain'").set_index("category").elasticity
    c = c.assign(says=o).sort_values("cut")
    names = read("promotions").set_index("category").name
    X, step = lambda v: 156 + (v + 9.4) * 41, 15.2
    Y = lambda k: 48 + k * step
    low = Y(len(c) - 1) + 12
    wrong_old, wrong_new = (c.says < -1).sum(), (c.says < c.cut).sum()
    s = "".join(line(X(v), 32, X(v), low, K, 1, 'stroke-opacity=".13"') + t(X(v), low + 18, minus(f"{v}") if v else "0", MID) for v in range(-9, 1, 3))
    s += drawn([(X(-1), 32), (X(-1), low)], R, 3, 0) + shown(0.6, t(552, 22, "the textbook’s cut", END + f' font-weight="700" fill="{REDDISH}"'))
    for k, (i, r) in enumerate(c.iterrows()):
        s += (
            t(146, Y(k) + 5, names[i], END + ' font-size="12"')
            + shown(2.4 + 0.07 * k, line(X(r.cut), Y(k) - 6, X(r.cut), Y(k) + 6, K, 4))
            + shown(0.05 * k, dot(X(r.says), Y(k), 5, R if r.says < r.cut else "#fff", f'stroke="{R}" stroke-width="2"'))
        )
    s += (
        dot(60, low + 40, 5, "#fff", f'stroke="{R}" stroke-width="2"')
        + t(72, low + 45, "what the history says")
        + shown(2.4, line(292, low + 34, 292, low + 46, K, 4) + t(302, low + 45, "one divided by the margin"))
    )
    save(
        folder, "rightcut", f"The same history, two cuts: wrong {wrong_old} times, or {wrong_new}",
        f"For {len(c)} categories a dot shows the elasticity from the sales history and a tick the category's own cut, one divided by its margin. "
        f"{wrong_old} dots lie left of the textbook's cut at minus one, and only {wrong_new} lie left of their own.",
        s, int(low + 54),
    )  # fmt: skip


@picture
def whopays(folder: Path) -> None:
    """Above, how much more is sold up to a strong promotion week. Below, what this week leaves in the till."""
    p = read("promotions").set_index("category")
    pick = [("fre", B), ("che", G), ("tpa", OCHRE), ("soa", GREY)]
    X, Y = lambda v: 58 + v * 290, lambda v: 214 - v * 240
    s = grid(58, 348, (0, 0.25, 0.5, 0.75), Y, lambda v: f"{100 * v:+.0f}%" if v else "0") + t(62, 16, "pieces sold", BOLD)
    x, floor = np.linspace(0, 1, 30), 236
    for k, (c, color) in reversed(list(enumerate(pick))):
        r = p.loc[c]
        y = np.expm1(r.lift * (1 - np.exp(-x / r.soon)) / (1 - np.exp(-1 / r.soon)))
        floor = min(Y(y[-1]) + 5, floor - 21)
        s += drawn([(X(a), Y(b)) for a, b in zip(x, y)], color, 4, 0.6 * k) + shown(
            1.2 + 0.6 * k, dot(X(1), Y(y[-1]), 6, color, 'stroke="#fff" stroke-width="2"') + t(362, floor, f"{r['name']} {100 * y[-1]:+.0f}%", 'font-weight="700"')
        )
    s += t(X(0), 234, "no promotion") + t(X(1), 234, "a strong week", END) + shown(4, t(12, 272, "margin in the till, in a strong week", BOLD) + line(480, 284, 480, 392, K, 1.6))
    for k, (c, color) in enumerate(pick):
        v, y = float(p.margin_in_the_till[c]), 288 + 26 * k
        left = 480 + min(v, 0) * 1150
        s += (
            t(140, y + 15, p.name[c], END)
            + bar(left, y, abs(v) * 1150, 20, color, 4.4 + 0.4 * k, "stretch")
            + shown(5 + 0.4 * k, t(left - 8, y + 15, minus(f"{100 * v:+.0f}%") if abs(v) > 0.005 else "0%", END + f' font-weight="700" fill="{REDDISH}"'))
        )
    label = (
        "Response curves of four categories. In a strong promotion week they sell " + ", ".join(f"{100 * np.expm1(p.lift[c]):.0f} percent more ({p.name[c].lower()})" for c, _ in pick)
        + ". Their margin in the till changes by " + ", ".join(f"{100 * p.margin_in_the_till[c]:.0f}" for c, _ in pick) + " percent."
    )  # fmt: skip
    save(folder, "whopays", "Sales go up, and the margin goes down", label, s, 398)


@picture
def sixjudges(folder: Path) -> None:
    d = read("attribution_shares").set_index("message")
    rules = [
        ("first", "first message"),
        ("markov", "Markov chain"),
        ("shapley", "Shapley value"),
        ("equal", "the same for each"),
        ("fading", "recent ones more"),
        ("last", "last message"),
    ]
    worth, came = read("display_worth").iloc[0], read("messages_added").set_index("message").loc["display"]
    X = lambda v: 150 + v * 396
    s = t(150, 14, "who gets the credit for a first purchase", BOLD)
    for k, (key, name) in enumerate(rules):
        y, x = 28 + 38 * k, 0.0
        s += t(140, y + 20, name, END)
        for j, (m, color) in enumerate((("display", B), ("mailer", SUN), ("coupon", G))):
            v, white = d.loc[m, key], ' fill="#fff"' if m == "display" else ""
            s += bar(X(x), y, 396 * v - 1.5, 28, color, 0.35 * k + 0.5 * j, "stretch")
            if v > 0.075:
                s += shown(
                    0.5 + 0.35 * k + 0.5 * j,
                    t(X(x + v / 2), y + 19, f"{100 * v:.0f}%", MID + f' font-weight="700"{white}'),
                )
            x += v
    s += "".join(dot(x, 268, 6, c) + t(x + 11, 273, n) for x, c, n in ((156, B, "display"), (248, SUN, "weekly mailer"), (374, G, "coupon by post")))
    lo, hi = 100 * worth.low / worth.usual, 100 * came.added / came.usual
    Z = lambda v: 150 + v * 3.96
    s += line(12, 294, 548, 294, K, 1, 'stroke-opacity=".3"') + shown(4.6, t(140, 334, "a display adds", END + ' font-weight="700"'))
    s += (
        bar(Z(0), 316, 396, 28, "#fff", 4.6, "light", 'fill-opacity=".6"')
        + bar(Z(0), 316, 3.96 * lo, 28, B, 5, "stretch")
        + bar(Z(lo), 316, 3.96 * (hi - lo), 28, B, 5.8, "light", 'fill-opacity=".4"')
    )
    s += shown(6.4, t(Z(hi) + 10, 336, f"{lo:.0f}% to {hi:.0f}% more first purchases", 'class="big"'))
    save(
        folder, "sixjudges", "Six judges and one display",
        f"Six rules of attribution give a shelf display between {100 * d.loc['display'].min():.0f} and {100 * d.loc['display'].max():.0f} percent of the credit. "
        f"Compared with the same brand in the same week elsewhere, it really adds {lo:.0f} to {hi:.0f} percent.",
        s, 358,
    )  # fmt: skip


@picture
def comesback(folder: Path) -> None:
    v, w = read("survival").set_index("weeks").not_back_yet, read("customer_worth").iloc[-1]
    back = lambda week: 1 - v[week]
    n = 100
    when = [next((k for k in range(0, 27) if back(k) * n >= i + 0.5), None) for i in range(n)]  # the week in which the i-th of a hundred is back
    rng = np.random.default_rng(3)
    seat = rng.permutation(n)
    s = ""
    size = 32.4
    for i in range(n):
        x, y = 26 + (seat[i] % 10) * size, 20 + (seat[i] // 10) * size
        s += f'<path d="M{x - 9:.1f} {y + 13:.1f}a9 9 0 0 1 18 0Z" fill="{K}" fill-opacity=".22"/>' + dot(x, y - 3, 6, K, 'fill-opacity=".22"')
        if when[i] is not None:
            color = B if when[i] <= 4 else "#8f9bf0" if when[i] <= 13 else "#c3cafa"
            s += shown(
                0.25 + 0.2 * when[i],
                f'<path d="M{x - 9:.1f} {y + 13:.1f}a9 9 0 0 1 18 0Z" fill="{color}" stroke="{K}" stroke-width="1.4"/>'
                + dot(x, y - 3, 6, color, f'stroke="{K}" stroke-width="1.4"'),
            )
    s += t(366, 26, "They bought it again", BOLD)
    for k, (week, color) in enumerate(((4, B), (13, "#8f9bf0"), (26, "#c3cafa"))):
        s += shown(
            0.5 + 0.2 * week,
            dot(374, 58 + 40 * k, 8, color, f'stroke="{K}" stroke-width="1.4"')
            + t(390, 56 + 40 * k, f"{100 * back(week):.0f} of 100", 'class="big"')
            + t(390, 72 + 40 * k, f"within {week} weeks"),
        )
    s += shown(
        6.6,
        line(366, 196, 548, 196, K, 1, 'stroke-opacity=".35"')
        + t(366, 222, "A new household", BOLD)
        + t(366, 252, f"{w.purchases:.1f} purchases", 'class="big"')
        + t(366, 280, f"{w.dollars:.2f} dollars", 'class="big"')
        + t(366, 300, "in its first half year"),
    )
    save(
        folder, "comesback", "A hundred households try a new brand",
        f"Of a hundred households that try a brand, {100 * back(4):.0f} have bought it again after 4 weeks, {100 * back(13):.0f} after 13 and {100 * back(26):.0f} after 26. "
        f"A new household makes {w.purchases:.1f} purchases in half a year, worth {w.dollars:.2f} dollars.",
        s, 344,
    )  # fmt: skip


@picture
def tonic(folder: Path) -> None:
    d, n = read("pinkham_race"), read("pinkham").set_index("number").value
    X, Y = lambda y: 62 + (y - 1941) / 19 * 484, lambda v: 316 - v / 2800 * 296
    s = grid(62, 546, (0, 1000, 2000), Y, lambda v: f"{v / 1000:.0f}m" if v else "0")
    s += "".join(shown(0.12 * k, dot(X(y), Y(v), 5, K)) for k, (y, v) in enumerate(zip(d.year, d.sales)))
    s += drawn([(X(y), Y(v)) for y, v in zip(d.year, d["Vidale-Wolfe"])], B, 4, 2)
    start = d.set_index("year").sales[1950]
    s += drawn([(X(y), Y(start * np.exp(-n["decay"] * (y - 1950)))) for y in np.linspace(1950, 1960, 30)], R, 3.4, 4.6, "")
    ten = start * np.exp(-10 * n["decay"])
    left = f"{100 * np.exp(-10 * n['decay']):.0f}% are left after ten years"
    s += shown(5.4, t(X(1941.4), Y(720), "if nobody had advertised", RED) + t(X(1941.4), Y(720) + 19, "any more from 1950 on:", RED))
    s += shown(6.6, dot(X(1960), Y(ten), 6, R, 'stroke="#fff" stroke-width="2"') + t(X(1941.4), Y(720) + 38, left, RED))
    s += t(66, 16, "dollars of sales a year", BOLD) + "".join(t(X(y), 338, str(y), MID if 1941 < y < 1960 else END if y == 1960 else "") for y in (1941, 1945, 1950, 1955, 1960))
    s += dot(68, 362, 5, K) + t(80, 367, "real sales") + line(170, 362, 196, 362, B, 4) + t(204, 367, "the equation, one year ahead")
    save(
        folder, "tonic", "Twenty years that the equation hadn’t seen",
        f"Sales of Lydia Pinkham's vegetable compound from 1941 to 1960, and what the Vidale-Wolfe equation forecast one year ahead. "
        f"Without any advertising from 1950 on, {100 * np.exp(-10 * n['decay']):.0f} percent of the sales would have been left after ten years.",
        s, 378,
    )  # fmt: skip


@picture
def halfthebeer(folder: Path) -> None:
    d, a, evals = read("products_of_beer").set_index("week")["items"], read("alarms"), read("evals")
    d = d.loc[290:345]
    rang = int(a[(a.category == "ber") & (a.week > 310)].week.min())
    X, Y = lambda w: 50 + (w - 290) / 55 * 496, lambda v: 214 - v * 1.36
    s = grid(50, 546, (0, 50, 100), Y, lambda v: f"{v}") + t(54, 14, "different beers sold in a store", BOLD)
    s += drawn([(X(w), Y(v)) for w, v in d.items()], B, 4, 0)
    s += shown(
        3.2,
        f'<circle cx="{X(rang):.1f}" cy="{Y(d[rang]):.1f}" r="12" fill="none" stroke="{R}" stroke-width="4"/>'
        + t(X(rang) + 20, Y(d[rang]) - 14, f"week {rang}: the alarm", f'class="big" fill="{REDDISH}"'),
    )
    s += t(X(290), 236, "week 290") + t(X(345), 236, "week 345", END) + line(12, 254, 548, 254, K, 1, 'stroke-opacity=".3"')
    topics = {
        "The price effect": "price effect",
        "The weekly forecast": "forecast",
        "The sampler": "sampler",
        "The households": "households",
        "The alarm": "alarm",
    }
    s += t(12, 278, f"{evals.passed.sum()} of {len(evals)} evals passed", BOLD)
    for k, (topic, name) in enumerate(topics.items()):
        x, own = 12 + 109 * k, evals[evals.topic == topic]
        s += t(x, 304, name)
        for j, ok in enumerate(own.passed):
            s += shown(
                4 + 0.3 * (k * 2 + j),
                dot(x + 9 + 22 * j, 324, 8.5, G if ok else R) + f'<path d="M{x + 5 + 22 * j:.1f} 324l3 3.6l5.4 -7" stroke="#fff" stroke-width="2.2" fill="none"/>',
            )
    save(
        folder, "halfthebeer", "Half the beer vanishes, and the alarm rings",
        f"How many different beers a store sold in weeks 290 to 345. In week 318 more than half of them vanish from the records, and the alarm rings in week {rang}. Below, {evals.passed.sum()} of {len(evals)} evals have passed.",
        s, 346,
    )  # fmt: skip


@picture
def plate(folder: Path) -> None:
    """The picture on the project's card: 82 stores, week by week, coloured by their everyday price against the other stores."""
    from PIL import Image

    from marketing_mix import experiment, jobs

    table = jobs.weeks()
    arms, core = experiment.groups(table)
    price, _ = experiment.together(table, arms, core)
    order = np.lexsort((arms["shift"].to_numpy(), arms.group.map({g: i for i, g in enumerate(experiment.GROUPS)}).to_numpy()))
    a = pd.DataFrame(price[order]).interpolate(axis=1, limit_direction="both").to_numpy()
    a = a - np.nanmean(a[:, :39], axis=1, keepdims=True)
    stops = np.array([[0x1F, 0x7A, 0x6B], [0x7C, 0xC4, 0xB8], [0xE4, 0xF3, 0xEC], [0xFD, 0xF3, 0xD8], [0xF7, 0xBD, 0x86], [0xE0, 0x6A, 0x50], [0x8A, 0x2C, 0x3B]], float)
    at = np.linspace(-0.085, 0.06, len(stops))
    rgb = np.stack([np.interp(a, at, stops[:, k]) for k in range(3)], axis=-1)
    img = Image.fromarray(rgb.round().astype("uint8")).resize((1200, 900), Image.NEAREST)
    img.save(folder.parent.parent / "assets" / "img" / "plate-mix.webp", quality=82, method=6)


if __name__ == "__main__":
    target, wanted = Path(sys.argv[1]), sys.argv[2:] or list(PICTURES)
    for name in wanted:
        PICTURES[name](target)
        print(name)
