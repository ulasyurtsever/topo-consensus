"""Choose the cleaning operations c_s and c_m of every model on its development pool.

    python scripts/select_cleaning.py --pools pool_crack500_diffusion_dev_seed1,... --settings settings.json

For each operation, the Betti matching error is averaged over the development
images for the cleaned thresholded mean (c_m) and over all images and samples
for the cleaned thresholded samples (c_s); the operation with the lowest mean
error is chosen. The choices are written to the settings file.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from topo_consensus.config import load_config
from topo_consensus.data import load_sample, read_split
from topo_consensus.runs import require_completed, results_root
from topo_consensus.sampling import load_pool, pool_info
from topo_consensus.settings import choose_cleaning, cleaning_errors, read_settings, write_settings


def image_errors(pool: str, row: dict, operations):
    probs = load_pool(results_root() / pool / "probs", row["image_id"])
    return cleaning_errors(probs, load_sample(row).label, operations)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pools", required=True)
    p.add_argument("--settings", required=True, type=Path)
    p.add_argument("--config", default=None)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    operations = list(load_config(a.config).selection.operations)
    settings = read_settings(a.settings) if a.settings.exists() else {"models": {}, "fixed_candidates": {}}
    names = a.pools.split(",")
    pools = {pool: pool_info(require_completed(pool)) for pool in names}
    models = [pools[pool]["model"] for pool in names]
    if len(set(models)) != len(models):
        raise ValueError("several pools belong to the same model")
    for pool, info in pools.items():
        if info["split"] != "dev":
            raise ValueError(f"{pool} is not a development pool")
        rows = read_split(info["dataset"], "dev")
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(image_errors, [pool] * len(rows), rows, [operations] * len(rows)))
        mean_errors = np.stack([r[0] for r in results])
        sample_errors = np.stack([r[1] for r in results])
        sample_op, aggregate_op = choose_cleaning(mean_errors, sample_errors, operations)
        settings["models"][info["model"]] = {"dataset": info["dataset"], "generator": info["generator"],
                                             "seed": info["seed"], "sample_operation": sample_op,
                                             "aggregate_operation": aggregate_op, "energy_weights": {}}
        print(f"{info['model']}: c_s = {sample_op}, c_m = {aggregate_op}")
    write_settings(a.settings, settings)


if __name__ == "__main__":
    main()
