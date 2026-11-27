"""Fit the fixed candidates and the energy weights on development computations.

    python scripts/fit_settings.py --runs compute_crack500_diffusion_dev_seed1,... --settings settings.json

The fixed candidate is chosen per dataset and generator from all its models
together; the energy weights are fitted per model and number of samples. Both
are written to the settings file, which the test evaluation reads unchanged.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from topo_consensus.config import load_config
from topo_consensus.runs import require_completed, results_root
from topo_consensus.settings import choose_fixed_candidate, fit_energy_weights, read_settings, write_settings


def generator_label(settings: dict) -> str:
    if settings["generator"] == "ensemble":
        return "ensemble"
    return f"diffusion_k{settings['samples']}" if settings["samples"] else "diffusion"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--settings", required=True, type=Path)
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config).selection
    settings = read_settings(a.settings)
    names = a.runs.split(",")
    runs = {name: require_completed(name)["settings"] for name in names}
    keys = [(runs[name]["model"], runs[name]["samples"]) for name in names]
    if len(set(keys)) != len(keys):
        raise ValueError("several computations belong to the same model and number of samples")
    groups = defaultdict(list)
    for name, s in runs.items():
        if s["split"] != "dev":
            raise ValueError(f"{name} is not a development computation")
        c = np.load(results_root() / name / "consensus.npz")
        e = np.load(results_root() / name / "evaluation.npz")
        K = c["crossing"].shape[1]
        weights = fit_energy_weights(c["crossing"], e["label_betti"], cfg.energy_penalty)
        settings["models"][s["model"]]["energy_weights"][str(K)] = [float(w) for w in weights]
        groups[(s["dataset"], generator_label(s))].append(
            {"names": [str(x) for x in c["names"]], "baseline": int(c["baseline"]),
             "aggregate_operation": s["aggregate_operation"], "cand_bm": e["cand_bm"].astype(float),
             "cand_dice": e["cand_dice"], "cand_cldice": e["cand_cldice"]})
    for (dataset, generator), models in sorted(groups.items()):
        identity = choose_fixed_candidate(models, cfg.overlap_tolerance)
        settings["fixed_candidates"][f"{dataset}/{generator}"] = None if identity is None else list(identity)
        print(f"{dataset}/{generator}: fixed candidate {identity}")
    write_settings(a.settings, settings)


if __name__ == "__main__":
    main()
