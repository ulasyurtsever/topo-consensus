"""Synthetic mechanism experiment and the check used to choose the jitter level.

    python scripts/synthetic.py [--workers 8]
    python scripts/synthetic.py --jitter-check

The experiment writes decisions.csv, variables.csv and summary.csv. The
summary holds the mean over images and its 95% percentile bootstrap interval
for every cell and rule.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from topo_consensus import synthetic as syn
from topo_consensus.config import config_dict, load_config
from topo_consensus.runs import Run, timestamp
from topo_consensus.statistics import bootstrap_mean

SUMMARY_VARIABLES = ("disagreement_bm", "sample_bm", "available_gain", "realized_gain", "selection_loss",
                     "mbr_changed", "shared_fraction", "euler_difference")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--jitter-check", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config).synthetic
    if a.jitter_check:
        with Run(f"synthetic_jitter_check_{timestamp()}", config_dict(cfg)) as run:
            pd.DataFrame(syn.jitter_check(cfg)).to_csv(run.dir / "jitter_check.csv", index=False)
        return
    cells = [(rho, j) for j in cfg.jitters for rho in cfg.sharing_rates]
    with Run(f"synthetic_{timestamp()}", config_dict(cfg)) as run:
        with ProcessPoolExecutor(a.workers) as ex:
            jobs = [ex.submit(syn.run_image, i, rho, j, cfg) for rho, j in cells for i in range(cfg.images_per_cell)]
            results = [job.result() for job in jobs]

        def key(r):
            return {"image": r["image"], "rho": r["rho"], "jitter": r["jitter"]}

        d = pd.DataFrame([{**key(r), **row} for r in results for row in r["rows"]])
        v = pd.DataFrame([{**key(r), **r["variables"]} for r in results])
        base = d[d["rule"] == "baseline"].set_index(["image", "rho", "jitter"])
        idx = d.set_index(["image", "rho", "jitter"]).index
        d["gain_bm"] = base.loc[idx, "bm"].to_numpy() - d["bm"].to_numpy()
        for m in ("dice", "cldice"):
            d[f"diff_{m}"] = d[m].to_numpy() - base.loc[idx, m].to_numpy()
        d.to_csv(run.dir / "decisions.csv", index=False)
        v.to_csv(run.dir / "variables.csv", index=False)
        summary = []
        for (rho, j, rule), g in d.groupby(["rho", "jitter", "rule"]):
            row = {"rho": rho, "jitter": j, "rule": rule, "n_images": len(g)}
            for m in syn.METRICS + ("gain_bm", "diff_dice", "diff_cldice"):
                b = bootstrap_mean(g[m], g["image"])
                row[m], row[f"{m}_lo"], row[f"{m}_hi"] = b["mean"], b["lo"], b["hi"]
            summary.append(row)
        for (rho, j), g in v.groupby(["rho", "jitter"]):
            row = {"rho": rho, "jitter": j, "rule": "_image", "n_images": len(g)}
            for m in SUMMARY_VARIABLES:
                b = bootstrap_mean(g[m], g["image"])
                row[m], row[f"{m}_lo"], row[f"{m}_hi"] = b["mean"], b["lo"], b["hi"]
            summary.append(row)
        pd.DataFrame(summary).to_csv(run.dir / "summary.csv", index=False)


if __name__ == "__main__":
    main()
