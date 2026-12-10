"""Statistical analysis of the decisions, the reference-set controls and the image variables.

From run directories:
    python scripts/analyze.py --decisions decisions_test --coverage coverage_...,... --controls controls_...,... \
        --cross-model cross_model_crack500_test,...
From the released result files (no images, annotations or GPU needed):
    python scripts/analyze.py --results results

With --results, the summary of the measured times is written to
`<results>/timing/summary.csv` when sampling and selection measurements are present.
The timing files are named `<kind>_<dataset>.csv`, with the kinds sampling,
selection and ensemble and, optionally, sampling5 (five samples), selection5
(the first five samples) and ensembleselection (the ensemble predictions).

For the test split two scopes are analysed: `primary`, which excludes the
images marked with `shared_source = 1` in the split files, and `sensitivity`,
which includes them. The TopoMortar test images are also summarized by the test
groups distributed with the dataset (in-distribution and six out-of-distribution
groups), which its authors recommend reporting separately. The partial
correlations control for the number of annotated features, taken from the
coverage results, and are left empty without them.
"""

import argparse
from pathlib import Path

import pandas as pd

from topo_consensus import statistics as st
from topo_consensus.config import config_dict, load_config
from topo_consensus.runs import Run, require_completed, results_root, splits_dir

KEYS = ["dataset", "generator", "seed", "image_id"]
TABLES = ("summary", "primary", "dataset_differences", "selection_loss", "associations", "generator_differences",
          "controls_summary", "controls_differences", "sample_count", "partial_associations", "overlap_violations",
          "cross_model_summary", "cross_model_differences")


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
            tolerance: float, groups: pd.DataFrame | None = None,
            cross: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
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
        xs = keep(cross) if cross is not None and len(cross) else None
        x_summary, x_diff = (st.cross_model_tables(xs, ds, scope, n_boot, tolerance) if xs is not None
                              else (pd.DataFrame(), pd.DataFrame()))
        tables = {"summary": st.summary_table(ds, scope, n_boot, tolerance),
                  "primary": st.primary_table(ds, scope, n_boot),
                  "dataset_differences": st.dataset_differences(ds, scope, n_boot),
                  "selection_loss": st.selection_loss_table(ds, scope, n_boot),
                  "associations": st.associations(vs, scope),
                  "generator_differences": st.generator_differences(ds, scope, n_boot),
                  "controls_summary": cs_summary, "controls_differences": cs_diff,
                  "sample_count": st.sample_count_table(ds, cs, scope, n_boot),
                  "partial_associations": (st.partial_associations(vs, ds, scope, groups if scope != "all" else None)
                                           if "n_features" in vs else pd.DataFrame()),
                  "overlap_violations": st.overlap_violations(ds, scope, tolerance),
                  "cross_model_summary": x_summary, "cross_model_differences": x_diff}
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
    p.add_argument("--cross-model", default="", help="comma-separated runs of scripts/cross_model.py")
    p.add_argument("--results", default=None, type=Path, help="directory of released result files")
    p.add_argument("--config", default=None)
    a = p.parse_args()
    cfg = load_config(a.config).analysis
    if a.results is not None:
        t = a.results / "test"
        cross = read_csv(t / "cross_model.csv.gz") if (t / "cross_model.csv.gz").exists() else None
        tables = analyse(read_csv(t / "decisions.csv.gz"), read_csv(t / "variables.csv"), read_csv(t / "coverage.csv"),
                         read_csv(t / "controls.csv.gz"), cfg.bootstrap_resamples, cfg.overlap_tolerance,
                         test_groups(), cross)
        (t / "statistics").mkdir(exist_ok=True)
        for name, frame in tables.items():
            frame.to_csv(t / "statistics" / f"{name}.csv", index=False)
        timing = a.results / "timing"
        sampling, selection = read_timing(timing, "sampling"), read_timing(timing, "selection")
        if len(sampling) and len(selection):
            extra = {k: read_timing(timing, k) for k in ("sampling5", "selection5", "ensembleselection")}
            st.timing_summary(sampling, selection, read_timing(timing, "ensemble"),
                              {k: f for k, f in extra.items() if len(f)}).to_csv(timing / "summary.csv", index=False)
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
    cross = concat(root / x / "cross_model.csv.gz" for x in a.cross_model.split(",") if x)
    settings = {"decisions": a.decisions, "coverage": a.coverage, "controls": a.controls,
                "cross_model": a.cross_model, "analysis": config_dict(cfg)}
    with Run(f"statistics_{a.decisions.removeprefix('decisions_')}", settings) as run:
        for name, frame in analyse(d, v, cov, ctrl, cfg.bootstrap_resamples, cfg.overlap_tolerance,
                                   test_groups(), cross).items():
            frame.to_csv(run.dir / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
