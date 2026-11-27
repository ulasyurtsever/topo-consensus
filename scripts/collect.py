"""Assemble a results directory with the layout of `results/` from run directories.

    python scripts/collect.py --decisions decisions_test \
        --coverage coverage_crack500_diffusion_test_seed1,... \
        --controls controls_crack500_diffusion_test_seed1,... \
        --settings settings.json [--synthetic synthetic_<time>] [--jitter-check synthetic_jitter_check_<time>] \
        --out results_new

Run directories are read from $TOPO_RESULTS. The coverage and control results
of several runs are concatenated line by line, so every number keeps the form
in which it was written. The directory is then analysed with

    python scripts/analyze.py --results results_new
"""

import argparse
import gzip
import shutil
from pathlib import Path

from topo_consensus.runs import require_completed, results_root


def check_columns(paths: list[Path]) -> None:
    """Require identical header lines in all files."""
    headers = []
    for path in paths:
        with open(path, encoding="utf-8", newline="") as f:
            headers.append(f.readline())
    for path, header in zip(paths, headers):
        if header != headers[0]:
            raise ValueError(f"{path}: the columns differ from those of {paths[0]}")


def concatenate(paths: list[Path], out_path: Path) -> None:
    """Concatenate CSV files with identical header lines; a `.gz` target is compressed."""
    opener = gzip.open if out_path.suffix == ".gz" else open
    with opener(out_path, "wt", encoding="utf-8", newline="") as out:
        for k, path in enumerate(paths):
            with open(path, encoding="utf-8", newline="") as f:
                header, rest = f.readline(), f.read()
            if k == 0:
                out.write(header)
            out.write(rest if not rest or rest.endswith("\n") else rest + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decisions", required=True, help="decisions run")
    p.add_argument("--coverage", required=True, help="comma-separated coverage runs")
    p.add_argument("--controls", required=True, help="comma-separated reference-control runs")
    p.add_argument("--settings", required=True, type=Path, help="settings file used by the computations")
    p.add_argument("--synthetic", default=None, help="run of the synthetic experiment")
    p.add_argument("--jitter-check", default=None, help="run of the jitter check")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError(f"{a.out} is not empty; choose a new directory")
    root = results_root()
    coverage, controls = a.coverage.split(","), a.controls.split(",")
    for name in [a.decisions, *coverage, *controls, *(x for x in (a.synthetic, a.jitter_check) if x)]:
        require_completed(name)
    coverage_files = [root / x / "coverage.csv" for x in coverage]
    control_files = [root / x / "controls.csv" for x in controls]
    check_columns(coverage_files)
    check_columns(control_files)
    test = a.out / "test"
    test.mkdir(parents=True, exist_ok=True)
    for name in ("decisions.csv.gz", "variables.csv"):
        shutil.copyfile(root / a.decisions / name, test / name)
    concatenate(coverage_files, test / "coverage.csv")
    concatenate(control_files, test / "controls.csv.gz")
    shutil.copyfile(a.settings, a.out / "settings.json")
    for run, name in ((a.synthetic, "summary.csv"), (a.jitter_check, "jitter_check.csv")):
        if run:
            (a.out / "synthetic").mkdir(exist_ok=True)
            shutil.copyfile(root / run / name, a.out / "synthetic" / name)
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
