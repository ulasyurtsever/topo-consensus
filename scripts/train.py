"""Train a conditional diffusion model or a deterministic ensemble member.

    python scripts/train.py --dataset crack500 --seed 1
    python scripts/train.py --dataset crack500 --seed 1 --deterministic

The run is written to $TOPO_RESULTS/train_<dataset>_<diffusion|member>_seed<seed>.
"""

import argparse

from topo_consensus.config import config_dict, load_config
from topo_consensus.data import DATASETS
from topo_consensus.runs import Run
from topo_consensus.training import train


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--deterministic", action="store_true", help="train an ensemble member")
    p.add_argument("--config", default=None)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    cfg = load_config(a.config).training
    kind = "member" if a.deterministic else "diffusion"
    settings = {"dataset": a.dataset, "seed": a.seed, "deterministic": a.deterministic, "training": config_dict(cfg)}
    with Run(f"train_{a.dataset}_{kind}_seed{a.seed}", settings) as run:
        train(a.dataset, a.seed, cfg, run, deterministic=a.deterministic, device=a.device)


if __name__ == "__main__":
    main()
