"""Apply all decision rules to computed pools and evaluate the choices.

    python scripts/decide.py --runs compute_crack500_diffusion_test_seed1,... --settings settings.json --name test

The label-free rules use the consensus arrays and the settings fitted on
development data only. The oracles and all metrics come from the evaluation
arrays. Writes decisions.csv.gz (one row per image, model and rule) and
variables.csv (label-free image variables with the available improvement G and
the realized gain D of MBR_BM).
"""

import argparse

import numpy as np
import pandas as pd

from topo_consensus.config import config_dict, load_config
from topo_consensus.evaluation import available_and_realized, mean_metrics, metrics_of, oracles
from topo_consensus.runs import Run, require_completed, results_root
from topo_consensus.selection import choose, label_free_variables, reference_subset_choices
from topo_consensus.settings import fixed_candidate_index, read_settings


def generator_label(s: dict) -> str:
    if s["generator"] == "ensemble":
        return "ensemble"
    return f"diffusion_k{s['samples']}" if s["samples"] else "diffusion"


def slice_image(arrays, i: int) -> dict:
    return {k: (v if k in ("names", "baseline") else v[i]) for k, v in arrays.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config).selection
    settings = read_settings(a.settings)
    names = a.runs.split(",")
    runs = {name: require_completed(name)["settings"] for name in names}
    keys = [(runs[name]["dataset"], generator_label(runs[name]), runs[name]["seed"]) for name in names]
    if len(set(keys)) != len(keys):
        raise ValueError("several computations belong to the same dataset, generator and seed")
    run_settings = {"runs": a.runs.split(","), "settings": settings, "selection": config_dict(cfg)}
    with Run(f"decisions_{a.name}", run_settings) as run:
        decisions, variables = [], []
        for name, s in runs.items():
            generator = generator_label(s)
            c = dict(np.load(results_root() / name / "consensus.npz"))
            e = dict(np.load(results_root() / name / "evaluation.npz"))
            images = pd.read_csv(results_root() / name / "images.csv", dtype={"image_id": str, "source": str})
            names = [str(x) for x in c["names"]]
            key = f"{s['dataset']}/{generator}"
            if key not in settings["fixed_candidates"]:
                raise KeyError(f"the settings file has no fixed candidate for {key}")
            fixed = fixed_candidate_index(names, s["aggregate_operation"], settings["fixed_candidates"][key])
            K = c["crossing"].shape[1]
            weights = settings["models"][s["model"]]["energy_weights"][str(K)]
            for i, row in images.iterrows():
                ci, ei = slice_image(c, i), {k: v[i] for k, v in e.items()}
                keys = {"dataset": s["dataset"], "generator": generator, "split": s["split"], "seed": s["seed"],
                        "image_id": row["image_id"], "source": row["source"],
                        "shared_source": int(row["shared_source"])}
                baseline = int(c["baseline"])
                choices = {**choose(ci, fixed, weights), **oracles(ei, baseline, cfg.overlap_tolerance)}
                for rule, (kind, j) in choices.items():
                    decisions.append({**keys, "rule": rule, "kind": kind, "selected": j, **metrics_of(ei, kind, j)})
                decisions.append({**keys, "rule": "random_sample", "kind": "sample", "selected": -1,
                                  **mean_metrics(ei, [("sample", j) for j in range(K)])})
                if K == 32:
                    for n in cfg.reference_counts:
                        picks = reference_subset_choices(ci, n)
                        decisions.append({**keys, "rule": f"mbr_bm_refs{n}", "kind": "candidate", "selected": -1,
                                          **mean_metrics(ei, [("candidate", j) for j in picks])})
                chosen = choices["mbr_bm"][1]
                variables.append({**keys, **label_free_variables(ci, chosen, cfg.stability_subsets),
                                  **available_and_realized(ei, baseline, chosen)})
        d = pd.DataFrame(decisions)
        base = d[d["rule"] == "baseline"].set_index(["dataset", "generator", "seed", "image_id"])
        idx = d.set_index(["dataset", "generator", "seed", "image_id"]).index
        for m in ("bm", "bm0", "bm1"):
            d[f"gain_{m}"] = base.loc[idx, m].to_numpy() - d[m].to_numpy()
        for m in ("dice", "cldice"):
            d[f"diff_{m}"] = d[m].to_numpy() - base.loc[idx, m].to_numpy()
        d.to_csv(run.dir / "decisions.csv.gz", index=False)
        pd.DataFrame(variables).to_csv(run.dir / "variables.csv", index=False)


if __name__ == "__main__":
    main()
