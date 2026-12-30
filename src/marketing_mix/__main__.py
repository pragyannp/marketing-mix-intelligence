"""python -m marketing_mix <step>, or all of them one after the other with: python -m marketing_mix all"""

from __future__ import annotations

import sys
import time

from . import data, households, jobs, plots

STEPS = {
    "data": data.build,  # reads and cleans the 28 categories
    "households": households.read,  # the same for the households
    "experiment": jobs.run_experiment,
    "mix": jobs.run_mix,
    "ordinary": jobs.run_ordinary,
    "decide": jobs.run_decide,
    "forms": jobs.run_forms,
    "pinkham": jobs.run_pinkham,
    "campaign": jobs.run_campaign,
    "attribution": jobs.run_attribution,
    "customers": jobs.run_customers,
    "watch": jobs.run_watch,
    "figures": plots.draw_all,
    "evals": jobs.run_evals,
}
ALONE = {
    "marks": data.finish,  # only the marks of the cleaning again
    "strict": jobs.run_strict,  # the centre without the weeks of the experiment in its history
}


def main() -> None:
    wanted = sys.argv[1:]
    if wanted[:1] == ["serve"]:
        import uvicorn

        uvicorn.run("marketing_mix.api:app", host=wanted[wanted.index("--host") + 1] if "--host" in wanted else "127.0.0.1", port=8000)
        return
    if wanted == ["all"]:
        wanted = list(STEPS)
    unknown = [w for w in wanted if w not in STEPS | ALONE]
    if unknown or not wanted:
        raise SystemExit(f"Say which steps: all, serve, {', '.join(STEPS | ALONE)}")
    for name in wanted:
        begin = time.time()
        (STEPS | ALONE)[name]()
        print(f"{name}: done in {time.time() - begin:.0f} seconds", flush=True)


if __name__ == "__main__":
    main()
