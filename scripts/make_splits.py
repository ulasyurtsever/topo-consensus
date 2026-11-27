"""Build the split files from the downloaded datasets.

    python scripts/make_splits.py --data /path/to/datasets [--out data/splits]

The dataset directory must contain CRACK500/, DeepCrack/ and TopoMortar/ as
described in the README. With --check-overlap, the CRACK500 photographs that
occur in more than one split are verified by image comparison.
"""

import argparse
from pathlib import Path

from topo_consensus.data import DATASET_DIRS, DATASETS
from topo_consensus.splits import crack500_overlap, write_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", default=Path("data/splits"), type=Path)
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--check-overlap", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for dataset in a.datasets.split(","):
        counts = write_split(dataset, a.data / DATASET_DIRS[dataset], a.out)
        print(dataset, counts)
    if a.check_overlap:
        rows = crack500_overlap(a.data / DATASET_DIRS["crack500"], a.out / "crack500_overlap.csv")
        print(f"CRACK500 photographs checked: {len(rows)}, same photograph: {sum(r['same_photograph'] for r in rows)}")


if __name__ == "__main__":
    main()
