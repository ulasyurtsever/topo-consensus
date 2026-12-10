"""Draw diffusion samples, or collect ensemble predictions, for every image of a split.

    python scripts/sample.py --checkpoints weights/crack500_diffusion_seed1.pt --split test
    python scripts/sample.py --checkpoints weights/crack500_member_seed1.pt,...,weights/crack500_member_seed5.pt \
        --split test
    python scripts/sample.py --checkpoints weights/crack500_diffusion_seed1.pt --split dev --num-samples 5

A single diffusion checkpoint gives a diffusion pool; several deterministic
checkpoints give an ensemble pool with the members in the given order.
Checkpoints are either released weight files or the `final.pt` of a training
run. The sampling seed equals the training seed of the model unless
--sampling-seed is given; the model, and with it its entry in the settings
file, is identified by the training seed. Pools are written to
$TOPO_RESULTS/pool_<dataset>_diffusion_<split>_seed<training seed>[_sampling<sampling seed>][_k<samples>]
and $TOPO_RESULTS/pool_<dataset>_ensemble_<split>. --num-samples overrides the
number of samples of the configuration, for instance to time sampling with
fewer samples.
"""

import argparse
import csv

import torch

from topo_consensus.config import config_dict, load_config
from topo_consensus.runs import Run
from topo_consensus.sampling import diffusion_pool, ensemble_pool
from topo_consensus.training import load_ema


def write_timings(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoints", required=True, help="comma-separated checkpoint files")
    p.add_argument("--split", required=True, choices=["dev", "test"])
    p.add_argument("--sampling-seed", type=int, default=None)
    p.add_argument("--config", default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--num-samples", type=int, default=None, help="samples per image instead of the configured number")
    a = p.parse_args()
    device = torch.device(a.device)
    paths = a.checkpoints.split(",")
    loaded = [load_ema(path, device) for path in paths]
    models, infos = [m for m, _ in loaded], [i for _, i in loaded]
    datasets = {i["dataset"] for i in infos}
    if len(datasets) != 1:
        raise ValueError("checkpoints come from different datasets")
    dataset = datasets.pop()
    if len(models) == 1 and not infos[0]["deterministic"]:
        cfg = load_config(a.config).sampling
        seed = infos[0]["seed"]
        sampling_seed = seed if a.sampling_seed is None else a.sampling_seed
        suffix = "" if sampling_seed == seed else f"_sampling{sampling_seed}"
        num_samples = a.num_samples or cfg.num_samples
        suffix += f"_k{num_samples}" if a.num_samples else ""
        settings = {"dataset": dataset, "split": a.split, "generator": "diffusion", "seed": seed,
                    "sampling_seed": sampling_seed, "checkpoints": paths, "sampling": config_dict(cfg),
                    "num_samples": num_samples}
        with Run(f"pool_{dataset}_diffusion_{a.split}_seed{seed}{suffix}", settings) as run:
            (run.dir / "probs").mkdir()
            rows = diffusion_pool(models[0], dataset, a.split, sampling_seed, num_samples, cfg.num_steps,
                                  cfg.chunk, run.dir / "probs", device)
            write_timings(run.dir / "timing.csv", rows)
    else:
        if not all(i["deterministic"] for i in infos):
            raise ValueError("an ensemble pool needs deterministic members only")
        settings = {"dataset": dataset, "split": a.split, "generator": "ensemble", "seed": 0, "checkpoints": paths}
        with Run(f"pool_{dataset}_ensemble_{a.split}", settings) as run:
            (run.dir / "probs").mkdir()
            write_timings(run.dir / "timing.csv", ensemble_pool(models, dataset, a.split, run.dir / "probs", device))


if __name__ == "__main__":
    main()
