"""The households: one year of purchases, the campaigns that were mailed to them, and what a first purchase leads to."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings as s
from .data import connect, sql
from .r_files import read_table

FOLDER = s.ARTIFACTS / "households"
FILES = {"transactions": "rds", "promotions": "rds", "campaigns": "rda", "campaign_descriptions": "rda", "coupon_redemptions": "rda", "coupons": "rda", "products": "rda"}
NUMBERS = ("household_id", "store_id", "basket_id", "product_id", "manufacturer_id", "campaign_id", "coupon_upc")


def read() -> None:
    """R writes a round number such as 1000000 as "1e+06" when it stands in a text column, so every number is read as a number."""
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name, kind in FILES.items():
        out = FOLDER / f"{name}.parquet"
        if out.exists():
            continue
        table = read_table(s.RAW / "complete_journey" / f"{name}.{kind}")
        for c in table.columns.intersection(NUMBERS):
            table[c] = pd.to_numeric(table[c]).astype("int64")
        table.to_parquet(out, compression="zstd")
    with connect("households") as con:
        sql(con, "04_households.sql", folder=FOLDER)


def weekly_spend() -> tuple[pd.DataFrame, pd.Series]:
    """Dollars for each household and week, and the week of the first campaign that was mailed to it."""
    with connect("households") as con:
        days = con.execute(f"SELECT household_id AS household, floor(transaction_timestamp / 86400)::INT AS day, sum(sales_value) AS paid FROM '{(FOLDER / 'transactions.parquet').as_posix()}' GROUP BY ALL").df()
    begin = days.day.min()
    spend = days.assign(week=(days.day - begin) // 7).pivot_table(index="household", columns="week", values="paid", aggfunc="sum", fill_value=0).reindex(columns=range(52), fill_value=0)
    sent = pd.read_parquet(FOLDER / "campaigns.parquet").merge(pd.read_parquet(FOLDER / "campaign_descriptions.parquet").astype({"campaign_id": "int64"}), on="campaign_id")
    return spend, ((sent.groupby("household_id").start_date.min() - begin) // 7).astype(int)


def first_mail(y: np.ndarray, week: np.ndarray, weight: np.ndarray, ahead: list[int], least: int = 5, others: int = 40) -> np.ndarray:
    """Difference-in-differences by local projections. Compared only with households whose first campaign comes later than the week that is looked at."""
    out = []
    for h in ahead:
        total = size = 0.0
        for g in np.unique(week):
            if not (g - 1 >= 0 and 0 <= g + h < y.shape[1]):
                continue
            mailed, waiting = week == g, week > g + max(h, 0)
            a, b = weight[mailed].sum(), weight[waiting].sum()
            if a < least or b < others:
                continue
            change = y[:, g + h] - y[:, g - 1]
            total += a * ((weight[mailed] * change[mailed]).sum() / a - (weight[waiting] * change[waiting]).sum() / b)
            size += a
        out.append(total / size if size else np.nan)
    return np.array(out)


def first_purchases(quiet: int = 91, watch: int = 37, ahead: int = 15, last_start: int = 33, least: int = 150) -> pd.DataFrame:
    """Households that try a brand after 13 quiet weeks without it: how they came in, what they did until week 37, and in the 15 weeks after."""
    d = pd.read_parquet(FOLDER / "brand_days.parquet")
    begin = pd.read_parquet(FOLDER / "transactions.parquet", columns=["transaction_timestamp"]).transaction_timestamp.min() // 86400
    d["at"] = (d.day - begin) / 7
    first = d.sort_values("at").groupby(["household", "brand"], as_index=False).first().rename(columns={"at": "start"})
    first = first[first.start.between(quiet / 7, last_start)]
    first = first[first.groupby("brand").household.transform("size") >= least]
    m = d.merge(first[["household", "brand", "start"]], on=["household", "brand"])
    seen, later = m[(m["at"] <= watch)], m[(m["at"] > watch) & (m["at"] <= watch + ahead)]
    key = ["household", "brand"]
    g = seen.groupby(key).agg(n=("at", "size"), last=("at", "max"), spend=("paid", "mean"))
    out = first[[*key, "start", "coupon", "cut", "display", "mailer"]].set_index(key).join(g).join(later.groupby(key).agg(later=("at", "size"), later_paid=("paid", "sum"))).fillna({"later": 0, "later_paid": 0.0})
    return out.assign(x=out.n - 1, tx=out["last"] - out.start, t=watch - out.start).drop(columns=["n", "last"]).reset_index()


def messages(brands: int = 40, quiet: int = 13) -> pd.DataFrame:
    """Every shopping week of a household before it tried a brand (or until the end of the year), with the messages it could have met there."""
    with connect("households") as con:
        for step in ("05_shown.sql", "06_messages.sql", "07_returns.sql"):
            sql(con, step, folder=FOLDER, brands=brands, quiet=quiet)
    return before_the_purchase()


def before_the_purchase() -> pd.DataFrame:
    m = pd.read_parquet(FOLDER / "messages.parquet")
    return m[~m.afterwards].drop(columns="afterwards").reset_index(drop=True)


def paths(weeks: pd.DataFrame, memory: int = 8) -> tuple[list[tuple[str, ...]], np.ndarray]:
    """The messages of the last weeks before a first purchase, in their order. Whoever never bought is looked at over the last weeks of the year."""
    end = weeks.groupby(["household", "brand"]).week.transform("max")
    recent = weeks[weeks.week > end - memory]
    long = pd.concat([recent.loc[recent[k], ["household", "brand", "week"]].assign(touch=k) for k in ("mailer", "coupon", "display")]).sort_values("week", kind="stable")
    met = long.groupby(["household", "brand"]).touch.agg(tuple)
    bought = weeks.groupby(["household", "brand"]).bought.max()
    return [met.get(k, ()) for k in bought.index], bought.to_numpy(int)


def absorb(x: np.ndarray, groups: list[np.ndarray], rounds: int = 30) -> np.ndarray:
    """Take the mean of every group out of every column, again and again, until all groupings are satisfied."""
    x = np.array(x, float)
    sizes = [np.bincount(g) for g in groups]
    for _ in range(rounds):
        moved = 0.0
        for g, n in zip(groups, sizes):
            for j in range(x.shape[1]):
                mean = np.bincount(g, x[:, j], len(n)) / np.maximum(n, 1)
                x[:, j] -= mean[g]
                moved = max(moved, float(np.abs(mean).max()))
        if moved < 1e-7:
            break
    return x


def added(weeks: pd.DataFrame, messages: list[str], extra: tuple[str, ...] = ("visits",)) -> pd.DataFrame:
    """First purchases that a message adds in a shopping week. The same brand in the same week is compared between shops that showed it
    and shops that didn't, and every household is compared with itself. Errors are by household."""
    names = [*messages, *extra]
    house = pd.factorize(weeks.household)[0]
    brand_week = pd.factorize(weeks.brand + "@" + weeks.week.astype(str))[0]
    x = absorb(weeks[["bought", *names]].to_numpy(float), [house, brand_week])
    y, z = x[:, 0], x[:, 1:]
    inside = np.linalg.inv(z.T @ z)
    b = inside @ z.T @ y
    score = np.column_stack([np.bincount(house, z[:, j] * (y - z @ b)) for j in range(len(names))])
    se = np.sqrt(np.diag(inside @ (score.T @ score) @ inside) * len(score) / (len(score) - 1))
    return pd.DataFrame({"message": names, "added": b, "se": se, "usual": weeks.bought.mean()}).iloc[: len(messages)]


def with_next_week(weeks: pd.DataFrame, messages: list[str]) -> pd.DataFrame:
    """The same rows with the messages of the household's next shopping week, for the placebo."""
    later = weeks.groupby(["household", "brand"])[messages].shift(-1).add_suffix(" a week later")
    if "afterwards" in weeks:
        weeks = weeks[~weeks.afterwards]
    return weeks.join(later).dropna(subset=list(later.columns)).astype(dict.fromkeys(later.columns, float))


WAITED = ((1, 1), (2, 2), (3, 4), (5, 8), (9, 16))  # weeks since the last purchase. Longer ones are the group to compare with


def returns() -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Every shopping week after a first purchase. The names are the columns that describe where in its rhythm the household is."""
    d = pd.read_parquet(FOLDER / "returns.parquet")
    for a, b in WAITED:
        d[f"waited_{a}"] = d.since.between(a, b)
    d["again"] = np.log(d.times)
    return d, ("visits", "again", *(f"waited_{a}" for a, _ in WAITED))


def stays_away(d: pd.DataFrame, event: str = "second", watched: str = "watched", weeks: int = 36) -> pd.DataFrame:
    """Survival analysis (Kaplan and Meier, 1958): the share that hasn't come back so many weeks after the first purchase.

    event: weeks until the second purchase, empty when there was none. watched: weeks that could be seen. Whoever is only watched for
    ten weeks counts for ten weeks, and isn't mistaken for somebody who left.
    """
    time, came = d[event].fillna(d[watched]).to_numpy(float), d[event].notna().to_numpy()
    share, wobble, rows = 1.0, 0.0, [(0, 1.0, 0.0, len(d))]
    for w in range(1, weeks + 1):
        there, back = (time > w - 1).sum(), (came & (time > w - 1) & (time <= w)).sum()
        if there == 0:
            break
        share *= 1 - back / there
        wobble += back / (there * max(there - back, 1))
        rows.append((w, share, share * np.sqrt(wobble), int(there)))
    return pd.DataFrame(rows, columns=["weeks", "not_back_yet", "se", "watched"])


def second_purchase(quiet: int = 91) -> pd.DataFrame:
    """First purchases with how the household came in, how long it took to the second one, and how long one could watch."""
    d = pd.read_parquet(FOLDER / "brand_days.parquet").sort_values(["household", "brand", "day"])
    begin, end = pd.read_parquet(FOLDER / "transactions.parquet", columns=["transaction_timestamp"]).transaction_timestamp.agg(["min", "max"]) // 86400
    g = d.groupby(["household", "brand"])
    d["next"] = g.day.shift(-1)
    first = g.head(1)
    first = first[first.day - begin >= quiet]
    return first.assign(second=(first.next - first.day) / 7, watched=(end + 1 - first.day) / 7)[["household", "brand", "display", "mailer", "cut", "coupon", "second", "watched"]]


def comes_back(d: pd.DataFrame, way: str, weeks: int = 13) -> dict:
    """Do households that came in through a message return more often within 13 weeks? Simply compared, and then the same brand with the same brand."""
    d = d[d.watched >= weeks]
    back, met = (d.second <= weeks).to_numpy(float), d[way].to_numpy(float)
    x = absorb(np.column_stack([back, met]), [pd.factorize(d.brand)[0], pd.factorize(d.household)[0]])
    b = (x[:, 0] @ x[:, 1]) / (x[:, 1] @ x[:, 1])
    score = np.bincount(pd.factorize(d.household)[0], x[:, 1] * (x[:, 0] - b * x[:, 1]))
    se, plain = np.sqrt((score**2).sum()) / (x[:, 1] @ x[:, 1]), {"came_back": back[met == 1].mean(), "others": back[met == 0].mean()}
    return {"came in with": way, "households": int(met.sum())} | plain | {"difference": plain["came_back"] - plain["others"], "same_brand": b, "se": se}
