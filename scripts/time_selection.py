"""Time the MBR_BM selection on the development images of a pool, in one process.

    OMP_NUM_THREADS=1 python scripts/time_selection.py --pool pool_crack500_diffusion_dev_seed1 \
        --settings settings.json [--samples 5]

Per image: preparation of the references and candidates, the C K Betti
matching evaluations and the selection itself. Reading the pool is excluded.
The Betti matching library computes the pairs of each batch in parallel
threads, which OMP_NUM_THREADS does not limit, so the process can use several
cores.
With --samples, the mean, the candidates and the references are computed from
the first samples of the pool.
"""

import argparse
import csv
import os
import time
from pathlib import Path

from topo_consensus.data import read_split
from topo_consensus.metrics import betti_matching_errors
from topo_consensus.postprocess import baseline_name, candidate_set, references
from topo_consensus.runs import Run, require_completed, results_root
from topo_consensus.sampling import load_pool, pool_info
from topo_consensus.selection import select_min_risk
from topo_consensus.settings import read_settings


def processor() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--samples", type=int, default=None, help="use only the first samples of the pool")
    a = p.parse_args()
    info = pool_info(require_completed(a.pool))
    if info["split"] != "dev":
        raise ValueError("selection is timed on development pools only")
    model = read_settings(a.settings)["models"][info["model"]]
    threads = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    run_settings = {**info, "pool": a.pool, "samples": a.samples, "processor": processor(), "threads": threads}
    suffix = f"_k{a.samples}" if a.samples else ""
    with Run(f"timing_{a.pool.removeprefix('pool_')}{suffix}", run_settings) as run:
        with open(run.dir / "timing.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "height", "width", "candidates", "references", "prepare_seconds",
                             "bm_seconds", "select_seconds"])
            for row in read_split(info["dataset"], "dev"):
                probs = load_pool(results_root() / a.pool / "probs", row["image_id"], a.samples)
                t0 = time.perf_counter()
                refs = references(probs, model["sample_operation"])
                named = candidate_set(probs.mean(0), model["aggregate_operation"])
                cands = [m for _, m in named]
                C, K = len(cands), len(refs)
                t1 = time.perf_counter()
                risk = betti_matching_errors([x for x in cands for _ in range(K)], refs * C).sum(1).reshape(C, K)
                t2 = time.perf_counter()
                baseline = [n for n, _ in named].index(baseline_name(model["aggregate_operation"]))
                select_min_risk(risk.mean(1), baseline)
                t3 = time.perf_counter()
                writer.writerow([row["image_id"], *probs.shape[1:], C, K, f"{t1 - t0:.4f}", f"{t2 - t1:.4f}",
                                 f"{t3 - t2:.6f}"])


if __name__ == "__main__":
    main()
