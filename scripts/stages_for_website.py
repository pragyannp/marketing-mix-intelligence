"""python scripts/stages_for_website.py <engine/minis.js> : puts the project's numbers into the line `const MIX = ...` of the website's small drawings."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOME = Path(__file__).resolve().parent.parent


def main() -> None:
    read = lambda name, key=None: pd.read_csv(HOME / "reports" / f"{name}.csv", index_col=key)
    real, dealt = read("experiment", "outcome").elasticity["volume"], read("shuffles").shuffled
    count, edge = np.histogram(dealt, bins=np.arange(-0.4, 0.41, 0.04))
    miss = read("race_margin", "model").miss_points
    names = [("one series for the chain", "whole", "chain"), ("store by store", "store", "by store"), ("everyday prices, every week for itself", "the best", "ordinary"),
             ("the model, without this category's test", "my", "model"), ("nobody reacts", "nobody", "reacts")]
    plan = read("budget_plan", "category")
    pick = ["fre", "frd", "cso", "che", "cer", "rfj", "oat"]
    mix = {
        "slopes": [round(float(read("race_elasticity", "model").mean_elasticity["one series for the chain"]), 2), round(float(real), 2)],
        "dealt": {"count": count.tolist(), "from": round(float(edge[0]), 2), "step": 0.04, "real": round(float(real), 3), "times": len(dealt)},
        "miss": [[a, b, round(float(miss[k]), 1)] for k, a, b in names],
        "moved": [[plan["name"][c], round(float(plan.today[c]), 2), round(float(plan.plan[c]), 2)] for c in pick],
    }  # fmt: skip
    path = Path(sys.argv[1])
    new, n = re.subn(r"^const MIX = .*;$", lambda _: f"const MIX = {json.dumps(mix)};", path.read_text(encoding="utf-8"), flags=re.M)
    assert n == 1, "the line `const MIX = ...` isn't there"
    path.write_text(new, encoding="utf-8", newline="")
    print("numbers written:", len(json.dumps(mix)))


if __name__ == "__main__":
    main()
