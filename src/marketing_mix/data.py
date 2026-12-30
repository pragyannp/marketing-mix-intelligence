"""From the original files to one clean table with a row for each category, store and week."""

from __future__ import annotations

import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import settings as s

RULES = {  # what was wrong, what was done, and which result it could bend
    "suspect": ("The university itself marked the row as not to be trusted", "Left out", "Little: 1.5% of the rows, spread over all stores"),
    "unsold": ("Nothing was sold, so the price stands as zero", "Left out of the prices, since a zero here is an empty shelf label", "A price that nobody paid is unknown, so rare products count less"),
    "typing_error": (f"A price more than {s.TYPING_ERROR:.0f} times above or below the usual one of that product and year", "Left out", "A real clearance sale of 75% off would be lost too"),
    "bundles": ("A price for several pieces, such as 3 for $2", "Divided by the number of pieces", "None. Left as it was, two thirds of a dollar would look like two dollars"),
    "unknown_code": ("A deal code that the manual doesn't explain", "Kept, and counted as a deal", "The strength of promotions, if the code means something else"),
    "impossible_margin": ("A margin of 100% or more, up or down", "The sale stays, its margin is left out", "None were found"),
}
MARKS = {
    "thin": ("A store whose records are nearly empty that week", "The first and last weeks of a store"),
    "copied": ("A week that is an exact copy of one nearby", "Without this mark, prices of the experiment would appear in weeks after it"),
    "gap": ("A category that lost many of its products in all stores at once", "Without this mark, beer would seem to lose half of its customers in 1995"),
}


def connect(name: str = "all") -> duckdb.DuckDBPyConnection:
    """Every worker gets an overflow folder of its own, because DuckDB deletes the folder when it is done."""
    s.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET memory_limit='{s.MEMORY}'; SET threads=4; SET enable_progress_bar=false; SET temp_directory='{(s.ARTIFACTS / f'spill_{name}').as_posix()}'")
    return con


def sql(con: duckdb.DuckDBPyConnection, name: str, **values) -> None:
    con.execute((s.SQL / name).read_text(encoding="utf-8").format(**{k: v.as_posix() if isinstance(v, Path) else v for k, v in values.items()}))


def read(category: str) -> Path:
    """The zip of one category becomes a small file. The unpacked text (up to 1 GB) is removed at once."""
    out = s.ARTIFACTS / "read" / f"{category}.parquet"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(s.RAW / "dominicks" / f"w{category}.zip") as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        csv = Path(z.extract(name, out.parent / f"unpacked_{category}"))
    half = out.with_suffix(".half")
    try:
        with connect(category) as con:
            sql(con, "01_read.sql", csv=csv, parquet=half)
        half.replace(out)
    finally:
        csv.unlink()
        csv.parent.rmdir()
    return out


def weeks(category: str) -> dict:
    """Clean one category and add it up by store and week. Returns how many rows each rule touched."""
    out = s.ARTIFACTS / "weeks" / f"{category}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    with connect(category) as con:
        sql(con, "02_clean.sql", parquet=read(category), typing_error=s.TYPING_ERROR)
        sql(con, "03_weeks.sql", category=category, weeks=out, weeks_to_count=s.WEEKS_TO_COUNT, stores_to_compare=s.STORES_TO_COMPARE)
        return {"category": category, **con.execute("FROM log").df().iloc[0].to_dict()}


def mark_thin_weeks(table: pd.DataFrame) -> pd.Series:
    """Store-weeks whose records are nearly empty: far below the usual week of that store, while the other stores had an ordinary one."""
    total = table.pivot_table(index="store", columns="week", values="sales", aggfunc="sum")
    share = total.div(total.median(axis=1), axis=0)
    share = share.div(share.median(axis=0), axis=1)
    thin = (share < s.THIN_WEEK).stack()
    return pd.MultiIndex.from_frame(table[["store", "week"]]).map(thin).astype(bool)


def mark_copies(table: pd.DataFrame, reach: int = 4) -> pd.Series:
    """Weeks that are the same as another one nearby, to the cent and to the product. Nobody can say which of the twins is real, so all are marked."""
    t = table.sort_values(["category", "store", "week"])
    by = t.groupby(["category", "store"])
    twin = pd.Series(False, index=t.index)
    for step in [k for k in range(-reach, reach + 1) if k]:
        near = (by.week.shift(step) - t.week).abs() <= reach
        twin |= near & np.isclose(by.sales.shift(step), t.sales, rtol=1e-9) & (by["items"].shift(step) == t["items"]) & (t["items"] > 5)
    return twin.reindex(table.index)


def mark_gaps(table: pd.DataFrame) -> pd.Series:
    """Weeks in which a category lost many of its products in all stores at once: the records are missing, not the goods."""
    w = table[~table.thin].groupby(["category", "week"])["items"].median().rename("items").reset_index()
    by = w.groupby("category")["items"]
    around = by.transform(lambda v: v.rolling(105, center=True, min_periods=20).quantile(0.75))
    # and against the two years before, because products that vanish for good would soon look like the usual number (beer, from week 318)
    before = by.transform(lambda v: v.shift().rolling(104, min_periods=20).quantile(0.75))
    around = np.fmax(around, before)
    few = (w["items"] < s.FEW_PRODUCTS * around).set_axis(pd.MultiIndex.from_frame(w[["category", "week"]]))
    return pd.Series(pd.MultiIndex.from_frame(table[["category", "week"]]).map(few).fillna(True).astype(bool), index=table.index)


def finish(categories: list[str] | None = None) -> pd.DataFrame:
    """All categories in one table, with a mark on every row that no model may use, and the cleaning log."""
    categories = categories or list(s.CATEGORIES)
    log = pd.read_csv(s.REPORTS / "cleaning_by_category.csv")
    table = pd.concat([pd.read_parquet(s.ARTIFACTS / "weeks" / f"{c}.parquet") for c in categories], ignore_index=True)
    table["thin"] = mark_thin_weeks(table)
    table["copied"], table["gap"] = mark_copies(table), mark_gaps(table)
    table["use"] = ~(table.thin | table.copied | table.gap)
    table.to_parquet(s.ARTIFACTS / "weeks.parquet")
    rows = int(log.rows_read.sum())
    line = lambda k, wrong, done, bends, where, n, share: {"rule": k, "what was wrong": wrong, "what was done": done, "what it could bend": bends, "counted in": where, "touched": int(n), "share": share}
    lines = [line(k, *RULES[k], "rows of the original", log[k].sum(), log[k].sum() / rows) for k in RULES]
    lines += [line(k, wrong, "Marked, and used by no model", bends, "weeks of a store and category", table[k].sum(), table[k].mean()) for k, (wrong, bends) in MARKS.items()]
    pd.DataFrame(lines).to_csv(s.REPORTS / "cleaning_log.csv", index=False)
    return table


def build(categories: list[str] | None = None) -> pd.DataFrame:
    categories = categories or list(s.CATEGORIES)
    s.REPORTS.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(s.WORKERS, len(categories))) as pool:
        pd.DataFrame(list(pool.map(weeks, categories))).to_csv(s.REPORTS / "cleaning_by_category.csv", index=False)
    return finish(categories)
