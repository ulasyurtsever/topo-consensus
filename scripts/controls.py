"""Reference-set controls for one model, with references also taken from a second model.

    python scripts/controls.py --pool pool_crack500_diffusion_test_seed1 \
        --other-pool pool_crack500_diffusion_test_seed2 --settings settings.json
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from topo_consensus.config import load_config
from topo_consensus.controls import image_controls
from topo_consensus.data import load_sample, read_split
from topo_consensus.runs import Run, require_completed, results_root
from topo_consensus.sampling import load_pool, pool_info
from topo_consensus.settings import read_settings


def image_job(pool, other, row, ops, half, tolerance):
    probs = load_pool(results_root() / pool / "probs", row["image_id"])
    other_probs = load_pool(results_root() / other / "probs", row["image_id"])
    rows = image_controls(probs, other_probs, load_sample(row).label, ops[0], ops[1], ops[2], half, tolerance)
    return [{"image_id": row["image_id"], "source": row["source"], "shared_source": int(row["shared_source"]), **r}
            for r in rows]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pool", required=True)
    p.add_argument("--other-pool", required=True)
    p.add_argument("--settings", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    cfg = load_config(a.config).selection
    info, other = pool_info(require_completed(a.pool)), pool_info(require_completed(a.other_pool))
    if (info["dataset"], info["split"]) != (other["dataset"], other["split"]) or info["model"] == other["model"]:
        raise ValueError("the second pool must come from another model on the same images")
    models = read_settings(a.settings)["models"]
    ops = (models[info["model"]]["sample_operation"], models[info["model"]]["aggregate_operation"],
           models[other["model"]]["sample_operation"])
    rows = read_split(info["dataset"], info["split"])
    run_settings = {**info, "pool": a.pool, "other_pool": a.other_pool, "half": cfg.control_references}
    with Run(f"controls_{a.pool.removeprefix('pool_')}", run_settings) as run:
        with ProcessPoolExecutor(a.workers) as ex:
            jobs = [ex.submit(image_job, a.pool, a.other_pool, r, ops, cfg.control_references, cfg.overlap_tolerance)
                    for r in rows]
            out = [x for j in jobs for x in j.result()]
        d = pd.DataFrame([{"dataset": info["dataset"], "split": info["split"], "seed": info["seed"], **r} for r in out])
        base = d[d["rule"] == "baseline"].set_index("image_id")
        d["gain_bm"] = base.loc[d["image_id"], "bm"].to_numpy() - d["bm"].to_numpy()
        for m in ("dice", "cldice"):
            d[f"diff_{m}"] = d[m].to_numpy() - base.loc[d["image_id"], m].to_numpy()
        d.to_csv(run.dir / "controls.csv", index=False)


if __name__ == "__main__":
    main()
