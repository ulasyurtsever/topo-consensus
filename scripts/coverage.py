"""Coverage of the annotated components and holes by the references of a pool.

    python scripts/coverage.py --pool pool_crack500_diffusion_test_seed1 --settings settings.json [--samples 5]

For every annotated feature, the coverage is the fraction of references whose
Betti matching to the annotation matches that feature. The per-image summaries
use the annotation and are not available at inference time.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from topo_consensus.data import load_sample, read_split
from topo_consensus.evaluation import coverage_summary
from topo_consensus.metrics import feature_coverage
from topo_consensus.postprocess import references
from topo_consensus.runs import Run, require_completed, results_root
from topo_consensus.sampling import load_pool, pool_info
from topo_consensus.settings import read_settings


def image_job(pool: str, row: dict, sample_op: str, samples: int | None) -> dict:
    probs = load_pool(results_root() / pool / "probs", row["image_id"], samples)
    cov = feature_coverage(references(probs, sample_op), load_sample(row).label)
    dims = np.array([f[0] for f in cov["features"]], dtype=int)
    return {"image_id": row["image_id"], "source": row["source"], "shared_source": int(row["shared_source"]),
            "references": len(probs), **coverage_summary(cov["matched"], dims)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    info = pool_info(require_completed(a.pool))
    sample_op = read_settings(a.settings)["models"][info["model"]]["sample_operation"]
    rows = read_split(info["dataset"], info["split"])
    if info["generator"] == "ensemble":
        generator = "ensemble"
    else:
        generator = f"diffusion_k{a.samples}" if a.samples else "diffusion"
    suffix = f"_k{a.samples}" if a.samples else ""
    with Run(f"coverage_{a.pool.removeprefix('pool_')}{suffix}", {**info, "pool": a.pool, "samples": a.samples}) as run:
        with ProcessPoolExecutor(a.workers) as ex:
            out = list(ex.map(image_job, [a.pool] * len(rows), rows, [sample_op] * len(rows), [a.samples] * len(rows)))
        keys = {"dataset": info["dataset"], "generator": generator, "split": info["split"], "seed": info["seed"]}
        pd.DataFrame([{**keys, **r} for r in out]).to_csv(run.dir / "coverage.csv", index=False)


if __name__ == "__main__":
    main()
