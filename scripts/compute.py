"""Per-image computations of a pool.

    python scripts/compute.py --pool pool_crack500_diffusion_test_seed1 --settings settings.json [--samples 5]

Writes two files. `consensus.npz` holds the label-free arrays used by the
decision rules. `evaluation.npz` holds the metrics of the candidates, the
cleaned samples and the fusion masks against the annotation. With --samples k,
only the first k samples of every image are used.
"""

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from topo_consensus.consensus import image_consensus
from topo_consensus.data import load_sample, read_split
from topo_consensus.evaluation import image_evaluation
from topo_consensus.runs import Run, require_completed, results_root
from topo_consensus.sampling import load_pool, pool_info
from topo_consensus.settings import read_settings


def image_job(pool: str, row: dict, sample_op: str, aggregate_op: str, samples: int | None):
    t0 = time.perf_counter()
    probs = load_pool(results_root() / pool / "probs", row["image_id"], samples)
    arrays, masks = image_consensus(probs, sample_op, aggregate_op)
    evaluation = image_evaluation(masks, load_sample(row).label)
    return row, arrays, evaluation, time.perf_counter() - t0


def stack(items: list[dict], shared=("names", "baseline")) -> dict:
    out = {k: items[0][k] for k in shared if k in items[0]}
    for k in items[0]:
        if k not in shared:
            out[k] = np.stack([np.asarray(x[k]) for x in items])
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    info = pool_info(require_completed(a.pool))
    model = read_settings(a.settings)["models"][info["model"]]
    rows = read_split(info["dataset"], info["split"])
    suffix = f"_k{a.samples}" if a.samples else ""
    settings = {**info, "pool": a.pool, "samples": a.samples, "sample_operation": model["sample_operation"],
                "aggregate_operation": model["aggregate_operation"]}
    with Run(f"compute_{a.pool.removeprefix('pool_')}{suffix}", settings) as run:
        with ProcessPoolExecutor(a.workers) as ex:
            jobs = [ex.submit(image_job, a.pool, r, model["sample_operation"], model["aggregate_operation"], a.samples)
                    for r in rows]
            results = [j.result() for j in jobs]
        if any(list(r[1]["names"]) != list(results[0][1]["names"]) for r in results):
            raise RuntimeError("candidate sets differ between images")
        ids = np.array([r[0]["image_id"] for r in results])
        np.savez_compressed(run.dir / "consensus.npz", image_id=ids, **stack([r[1] for r in results]))
        np.savez_compressed(run.dir / "evaluation.npz", image_id=ids, **stack([r[2] for r in results], shared=()))
        with open(run.dir / "images.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "source", "shared_source", "seconds"])
            for row, _, _, seconds in results:
                writer.writerow([row["image_id"], row["source"], row["shared_source"], f"{seconds:.2f}"])


if __name__ == "__main__":
    main()
