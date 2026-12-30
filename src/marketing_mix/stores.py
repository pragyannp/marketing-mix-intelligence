"""The stores as a whole: how many customers came, what the tills took, and who lives around them."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd

from . import experiment
from . import settings as s

DEPARTMENTS = ["grocery", "dairy", "frozen", "meat", "fish", "produce", "deli", "bakery", "pharmacy", "gm", "haba", "beer", "wine", "spirits", "floral"]
TRAITS = {
    "income": "income around the store (log)", "educ": "share with a degree", "age60": "share over 60", "ethnic": "share of Black and Hispanic residents", "hsizeavg": "people in a household",
    "density": "distance and density (manual)", "nocar": "share without a car", "sstrdist": "distance to the nearest warehouse store", "cpdist5": "distance to the five nearest supermarkets",
}  # fmt: skip


def unpack(name: str) -> io.BytesIO:
    with zipfile.ZipFile(s.STORES / f"{name}_stata.zip") as z:
        return io.BytesIO(z.read(f"{name}.dta"))


def weekly() -> pd.DataFrame:
    """Customers and dollars for each store and week. Only whole weeks with seven days of records count."""
    out = s.ARTIFACTS / "stores.parquet"
    if out.exists():
        return pd.read_parquet(out)
    parts = []
    for d in pd.read_stata(unpack("ccount"), columns=["store", "date", "week", "custcoun", *DEPARTMENTS], chunksize=50_000, convert_categoricals=False):
        d = d[d.week.between(1, 400) & (d.store > 0) & (d.custcoun > 0)]
        parts.append(d.assign(till=d[DEPARTMENTS].clip(lower=0).sum(axis=1))[["store", "date", "week", "custcoun", "till"]])
    d = pd.concat(parts)
    w = d.groupby(["store", "week"]).agg(days=("date", "nunique"), customers=("custcoun", "sum"), till=("till", "sum")).reset_index()
    w = w[w.days == 7].drop(columns="days").astype({"store": int, "week": int})
    w.to_parquet(out)
    return w


def effects(table: pd.DataFrame, arms: pd.DataFrame, core: list[str]) -> pd.DataFrame:
    """Did fewer people come where everyday prices were higher? The same calculation as for the volume."""
    price = experiment.together(table, arms, core)[0]
    thin = table[table.thin][["store", "week"]].drop_duplicates().assign(thin=True)
    w = weekly().merge(thin, how="left", on=["store", "week"])
    w = w[w.thin.isna()].assign(each=lambda d: d.till / d.customers)
    rows = []
    for column, name in (("customers", "customers"), ("till", "dollars in all tills"), ("each", "dollars for each customer")):
        y = np.log(w.pivot(index="store", columns="week", values=column)).reindex(index=arms.index, columns=range(experiment.WINDOW[0], experiment.WINDOW[1] + 1))
        e, se = experiment.reduced(price, y.to_numpy(), arms.group.to_numpy())
        rows.append({"outcome": name, "effect": e, "se": se})
    return pd.DataFrame(rows)


def around() -> pd.DataFrame:
    """What the census of 1990 says about the people around each store."""
    d = pd.read_stata(unpack("demo"), convert_categoricals=False)
    d = d.assign(store=pd.to_numeric(d.store, errors="coerce")).dropna(subset=["store"]).astype({"store": int}).set_index("store")
    return d[[c for c in TRAITS if c in d]].rename(columns=TRAITS).apply(pd.to_numeric, errors="coerce")
