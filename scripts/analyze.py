"""Statistical analysis of the decisions, the reference-set controls and the image variables.

From run directories:
    python scripts/analyze.py --decisions decisions_test --coverage coverage_...,... --controls controls_...,...
From the released result files (no images, annotations or GPU needed):
    python scripts/analyze.py --results results

With --results, the summary of the measured times is written to
`<results>/timing/summary.csv` when sampling and selection measurements are present.

For the test split two scopes are analysed: `primary`, which excludes images
whose source photograph also occurs in the training or development data, and
`sensitivity`, which includes them. The TopoMortar test images are also
summarized by the test groups distributed with the dataset (in-distribution and
six out-of-distribution groups), which its authors recommend reporting
separately.
"""

import argparse
from pathlib import Path

import pandas as pd

from topo_consensus import statistics as st
from topo_consensus.config import config_dict, load_config
from topo_consensus.runs import Run, require_completed, results_root, splits_dir

KEYS = ["dataset", "generator", "seed", "image_id"]
TABLES = ("summary", "primary", "dataset_differences", "selection_loss", "associations", "generator_differences",
          "controls_summary", "controls_differences", "sample_count")


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"image_id": str, "source": str})


def concat(paths) -> pd.DataFrame:
    paths = list(paths)
    return pd.concat([read_csv(p) for p in paths], ignore_index=True) if paths else pd.DataFrame()


def read_timing(directory: Path, kind: str) -> pd.DataFrame:
    """Measured times of one kind, with the dataset taken from the file name `<kind>_<dataset>.csv`."""
    frames = [read_csv(f).assign(dataset=f.stem.split("_", 1)[1]) for f in sorted(directory.glob(f"{kind}_*.csv"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["dataset", "seconds"])


def test_groups() -> pd.DataFrame:
    """Test group of every TopoMortar test image, from the split file."""
    s = read_csv(splits_dir() / "topomortar.csv")
    return s.loc[s["split"] == "test", ["image_id", "group"]]


def analyse(d: pd.DataFrame, v: pd.DataFrame, cov: pd.DataFrame, ctrl: pd.DataFrame, n_boot: int,
            tolerance: float, groups: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    if len(cov):
        if cov.duplicated(KEYS).any():
            raise RuntimeError("duplicate images in the coverage results")
        v = v.merge(cov[KEYS + list(st.COVERAGE_COLUMNS)], on=KEYS, how="left")
    scopes = ["primary", "sensitivity"] if d["split"].iloc[0] == "test" else ["all"]
    out = {name: [] for name in TABLES}
    for scope in scopes:
        keep = (lambda f: f[f["shared_source"] == 0]) if scope == "primary" else (lambda f: f)
        ds, vs = keep(d), keep(v)
        cs = keep(ctrl) if len(ctrl) else ctrl
        cs_summary, cs_diff = st.control_tables(cs, scope, n_boot) if len(cs) else (pd.DataFrame(), pd.DataFrame())
        tables = {"summary": st.summary_table(ds, scope, n_boot, tolerance),
                  "primary": st.primary_table(ds, scope, n_boot),
                  "dataset_differences": st.dataset_differences(ds, scope, n_boot),
                  "selection_loss": st.selection_loss_table(ds, scope, n_boot),
                  "associations": st.associations(vs, scope),
                  "generator_differences": st.generator_differences(ds, scope, n_boot),
                  "controls_summary": cs_summary, "controls_differences": cs_diff,
                  "sample_count": st.sample_count_table(ds, cs, scope, n_boot)}
        for name in TABLES:
            out[name].append(tables[name])
    result = {name: pd.concat(parts, ignore_index=True) for name, parts in out.items()}
    if groups is not None and "primary" in scopes:
        summary, loss = st.topomortar_groups(d[d["shared_source"] == 0], groups, "primary", n_boot, tolerance)
        if len(summary):
            result["topomortar_groups"], result["topomortar_groups_selection_loss"] = summary, loss
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--decisions", default=None, help="decisions run")
    p.add_argument("--coverage", default="", help="comma-separated coverage runs")
    p.add_argument("--controls", default="", help="comma-separated reference-control runs")
    p.add_argument("--results", default=None, type=Path, help="directory of released result files")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config).analysis
    if a.results is not None:
        t = a.results / "test"
        tables = analyse(read_csv(t / "decisions.csv.gz"), read_csv(t / "variables.csv"), read_csv(t / "coverage.csv"),
                         read_csv(t / "controls.csv.gz"), cfg.bootstrap_resamples, cfg.overlap_tolerance,
                         test_groups())
        (t / "statistics").mkdir(exist_ok=True)
        for name, frame in tables.items():
            frame.to_csv(t / "statistics" / f"{name}.csv", index=False)
        timing = a.results / "timing"
        sampling, selection = read_timing(timing, "sampling"), read_timing(timing, "selection")
        if len(sampling) and len(selection):
            st.timing_summary(sampling, selection, read_timing(timing, "ensemble")).to_csv(timing / "summary.csv",
                                                                                         index=False)
        else:
            (timing / "summary.csv").unlink(missing_ok=True)
            print("timing summary skipped: sampling or selection measurements are absent")
        return
    require_completed(a.decisions)
    root = results_root()
    d = read_csv(root / a.decisions / "decisions.csv.gz")
    v = read_csv(root / a.decisions / "variables.csv")
    cov = concat(root / x / "coverage.csv" for x in a.coverage.split(",") if x)
    ctrl = concat(root / x / "controls.csv" for x in a.controls.split(",") if x)
    settings = {"decisions": a.decisions, "coverage": a.coverage, "controls": a.controls, "analysis": config_dict(cfg)}
    with Run(f"statistics_{a.decisions.removeprefix('decisions_')}", settings) as run:
        for name, frame in analyse(d, v, cov, ctrl, cfg.bootstrap_resamples, cfg.overlap_tolerance,
                                   test_groups()).items():
            frame.to_csv(run.dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
