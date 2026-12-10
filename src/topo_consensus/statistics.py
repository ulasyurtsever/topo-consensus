"""Source-level bootstrap, paired comparisons, multiplicity correction and joint classification.

The unit of resampling is the source of an image given in the split files,
which is its photograph where known and the image itself otherwise. Metrics
are first averaged over training seeds for each image. Within a resample all
images of a source are kept and weighted equally, so means are ratio
estimators over images.
Intervals are 95% percentile intervals. Two-sided p-values are approximate and
obtained by inverting the percentile interval of a paired mean difference:
p = min(1, 2 min(P*(d* <= 0), P*(d* >= 0))).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

KEY = ["image_id", "source"]
PRIMARY = (("mbr_bm", "baseline"), ("mbr_bm", "fixed_candidate"), ("mbr_bm", "mbr_cldice"), ("mbr_bm", "mbr_count"))
GENERATOR_PAIRS = (("ensemble", "diffusion_k5"), ("ensemble", "diffusion"), ("diffusion_k5", "diffusion"))
GENERATOR_MEASURES = (("baseline", "bm"), ("mbr_bm", "bm"), ("mbr_bm", "gain_bm"), ("candidate_oracle", "gain_bm"),
                      ("constrained_candidate_oracle", "gain_bm"))
CONTROL_PAIRS = (("independent", "same"), ("other_seed", "independent"), ("other_seed", "same"))
VARIABLES = ("disagreement_bm", "disagreement_bm0", "disagreement_bm1", "decision_margin", "selection_stability",
             "cleaning_delta_beta0", "cleaning_delta_beta1", "cleaning_delta_area", "available_gain",
             "coverage", "coverage_components", "coverage_holes", "majority_missed_fraction",
             "majority_missed_fraction_components", "majority_missed_fraction_holes")
OUTCOMES = ("realized_gain", "available_gain", "selection_loss")
COVERAGE_COLUMNS = ("n_features", "coverage", "coverage_components", "coverage_holes", "majority_missed_fraction",
                    "majority_missed_fraction_components", "majority_missed_fraction_holes")
RANK_DECIMALS = 12
SUMMARY_MEASURES = ("bm", "bm0", "bm1", "dice", "cldice", "beta0_error", "beta1_error", "gain_bm", "gain_bm0",
                    "gain_bm1", "diff_dice", "diff_cldice")


def bootstrap_distribution(values, sources, n_boot: int, seed: int = 0) -> tuple[float, np.ndarray]:
    """Ratio estimate of the mean and its bootstrap replicates; sources in sorted order."""
    d = pd.DataFrame({"v": np.asarray(values, float), "s": np.asarray(sources)})
    grouped = d.groupby("s")["v"].agg(["sum", "count"])
    total, count = grouped["sum"].to_numpy(), grouped["count"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(total), size=(n_boot, len(total)))
    return float(total.sum() / count.sum()), total[idx].sum(1) / count[idx].sum(1)


def bootstrap_mean(values, sources, n_boot: int = 10_000, seed: int = 0) -> dict:
    estimate, reps = bootstrap_distribution(values, sources, n_boot, seed)
    return {"mean": estimate, "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5))}


def bootstrap_means(frame: pd.DataFrame, columns, n_boot: int, source: str = "source", seed: int = 0) -> dict:
    """Ratio estimates and intervals of several columns with shared resamples.

    Sources are indexed in their order of first appearance in `frame`.
    """
    codes, unique = pd.factorize(frame[source])
    count = np.bincount(codes, minlength=len(unique)).astype(float)
    idx = np.random.default_rng(seed).integers(0, len(unique), size=(n_boot, len(unique)))
    denominator = count[idx].sum(1)
    out = {}
    for c in columns:
        total = np.bincount(codes, weights=frame[c].to_numpy(float), minlength=len(unique))
        reps = total[idx].sum(1) / denominator
        out[c] = (float(total.sum() / count.sum()), float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5)))
    return out


def paired(a1: pd.Series, a2: pd.Series, n_boot: int) -> dict | None:
    """Mean of a1 - a2 over images present in both series (indexed by image and source)."""
    common = a1.index.intersection(a2.index)
    if not len(common):
        return None
    d = (a1.loc[common] - a2.loc[common]).reset_index(name="difference")
    estimate, reps = bootstrap_distribution(d["difference"].to_numpy(), d["source"].to_numpy(), n_boot)
    return {"difference": estimate, "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5)),
            "n_images": len(d), "n_sources": d["source"].nunique()}


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(pvalues)):
        running = max(running, (m - rank) * pvalues[i])
        adjusted[i] = min(1.0, running)
    return adjusted.tolist()


def joint_class(r: dict, tolerance: float) -> str:
    """Joint classification of a rule on topology and overlap from pointwise intervals."""
    if r["gain_bm_lo"] > 0:
        if r["diff_dice_lo"] > -tolerance and r["diff_cldice_lo"] > -tolerance:
            return "improvement"
        if r["diff_dice_hi"] < -tolerance or r["diff_cldice_hi"] < -tolerance:
            return "trade_off"
        return "inconclusive_overlap"
    if r["gain_bm_hi"] < 0:
        return "deterioration"
    return "inconclusive"


def _per_image(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame.groupby(KEY)[column].mean()


def summary_table(d: pd.DataFrame, scope: str, n_boot: int, tolerance: float) -> pd.DataFrame:
    """Means and intervals for each dataset, generator and rule, per-seed means of the BM error and gain, and the
    joint class."""
    rows = []
    for (dataset, generator, rule), g in d.groupby(["dataset", "generator", "rule"]):
        b = g.groupby(KEY)[list(SUMMARY_MEASURES)].mean().reset_index()
        r = {"scope": scope, "dataset": dataset, "generator": generator, "rule": rule, "n_images": len(b),
             "n_sources": b["source"].nunique()}
        for m, (est, lo, hi) in bootstrap_means(b, SUMMARY_MEASURES, n_boot).items():
            r[m], r[f"{m}_lo"], r[f"{m}_hi"] = est, lo, hi
        for seed, gs in g.groupby("seed"):
            r[f"bm_seed{seed}"] = gs.groupby("image_id")["bm"].mean().mean()
            r[f"gain_bm_seed{seed}"] = gs.groupby("image_id")["gain_bm"].mean().mean()
        r["class"] = joint_class(r, tolerance)
        rows.append(r)
    return pd.DataFrame(rows)


def primary_table(d: pd.DataFrame, scope: str, n_boot: int) -> pd.DataFrame:
    """The paired BM comparisons of MBR_BM (diffusion model), positive when MBR_BM is better."""
    datasets = [v for v in sorted(d["dataset"].unique())
                if ((d["dataset"] == v) & (d["generator"] == "diffusion")).any()]
    n_tests = len(PRIMARY) * len(datasets)
    rows = []
    for dataset in datasets:
        g = d[(d["dataset"] == dataset) & (d["generator"] == "diffusion")]
        for rule, other in PRIMARY:
            diff = (_per_image(g[g["rule"] == other], "bm")
                    - _per_image(g[g["rule"] == rule], "bm")).reset_index(name="d")
            estimate, reps = bootstrap_distribution(diff["d"].to_numpy(), diff["source"].to_numpy(), n_boot)
            rows.append({"scope": scope, "dataset": dataset, "comparison": f"{rule} - {other}", "difference": estimate,
                         "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5)),
                         "lo_bonferroni": float(np.percentile(reps, 100 * 0.025 / n_tests)),
                         "hi_bonferroni": float(np.percentile(reps, 100 * (1 - 0.025 / n_tests))),
                         "p": float(min(1.0, 2 * min((reps <= 0).mean(), (reps >= 0).mean()))), "n_tests": n_tests})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].tolist())
    return out


def dataset_differences(d: pd.DataFrame, scope: str, n_boot: int) -> pd.DataFrame:
    """Differences in the gain of MBR_BM between datasets, from independent resamples."""
    rows = []
    datasets = sorted(d["dataset"].unique())
    for i, v1 in enumerate(datasets):
        for v2 in datasets[i + 1:]:
            draws = []
            for seed, v in enumerate((v1, v2)):
                g = d[(d["dataset"] == v) & (d["generator"] == "diffusion") & (d["rule"] == "mbr_bm")]
                b = g.groupby(KEY)["gain_bm"].mean().reset_index()
                draws.append(bootstrap_distribution(b["gain_bm"].to_numpy(), b["source"].to_numpy(), n_boot, seed))
            reps = draws[0][1] - draws[1][1]
            rows.append({"scope": scope, "dataset1": v1, "dataset2": v2, "difference": draws[0][0] - draws[1][0],
                         "lo": float(np.percentile(reps, 2.5)), "hi": float(np.percentile(reps, 97.5))})
    return pd.DataFrame(rows)


def selection_loss_table(d: pd.DataFrame, scope: str, n_boot: int) -> pd.DataFrame:
    """Paired BM differences of MBR_BM and the oracles (G - D for the candidate oracle)."""
    rows = []
    for (dataset, generator), g in d.groupby(["dataset", "generator"]):
        mbr = _per_image(g[g["rule"] == "mbr_bm"], "bm")
        for oracle in ("candidate_oracle", "constrained_candidate_oracle"):
            e = paired(mbr, _per_image(g[g["rule"] == oracle], "bm"), n_boot)
            if e:
                rows.append({"scope": scope, "dataset": dataset, "generator": generator,
                             "comparison": f"mbr_bm - {oracle}", **e})
    return pd.DataFrame(rows)


GROUP_RULES = ("baseline", "mbr_bm", "fixed_candidate", "candidate_oracle", "constrained_candidate_oracle")


def topomortar_groups(d: pd.DataFrame, groups: pd.DataFrame, scope: str, n_boot: int,
                      tolerance: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summaries of the TopoMortar test images by the test groups distributed with the dataset.

    `groups` maps `image_id` to `group`, either "indistr" or one of the six out-of-distribution groups. The rows
    are labelled "id", "ood" (all out-of-distribution images) and with the name of each out-of-distribution group.
    """
    t = d[(d["dataset"] == "topomortar") & d["rule"].isin(GROUP_RULES)].merge(groups, on="image_id", how="left")
    if t.empty:
        return pd.DataFrame(), pd.DataFrame()
    if t["group"].isna().any():
        raise ValueError("TopoMortar test images without a group")
    parts = [t[t["group"] == "indistr"].assign(dataset="id"), t[t["group"] != "indistr"].assign(dataset="ood")]
    parts += [t[t["group"] == g].assign(dataset=g) for g in sorted(set(t["group"]) - {"indistr"})]
    s = pd.concat(parts, ignore_index=True).drop(columns="group")
    return summary_table(s, scope, n_boot, tolerance), selection_loss_table(s, scope, n_boot)


def generator_differences(d: pd.DataFrame, scope: str, n_boot: int) -> pd.DataFrame:
    rows = []
    for dataset in sorted(d["dataset"].unique()):
        g = d[d["dataset"] == dataset]
        for u1, u2 in GENERATOR_PAIRS:
            if not {u1, u2} <= set(g["generator"]):
                continue
            for rule, measure in GENERATOR_MEASURES:
                e = paired(_per_image(g[(g["generator"] == u1) & (g["rule"] == rule)], measure),
                           _per_image(g[(g["generator"] == u2) & (g["rule"] == rule)], measure), n_boot)
                if e:
                    rows.append({"scope": scope, "dataset": dataset, "generator1": u1, "generator2": u2, "rule": rule,
                                 "measure": measure, **e})
    return pd.DataFrame(rows)


def associations(v: pd.DataFrame, scope: str) -> pd.DataFrame:
    """Image-level Spearman correlations of VARIABLES with D, G and G - D, and their means.

    G - D is taken within each seed, where it is an integer, and then averaged
    over seeds. Image-level values are rounded to RANK_DECIMALS decimals before
    ranking, so that mathematically equal values share a rank. Means use
    unrounded values.
    """
    rows = []
    for (dataset, generator), g in v.groupby(["dataset", "generator"]):
        g = g.assign(selection_loss=g["available_gain"] - g["realized_gain"])
        b = g.groupby(KEY).mean(numeric_only=True).reset_index()
        for variable in VARIABLES:
            if variable not in b or b[variable].nunique() < 2:
                continue
            for outcome in OUTCOMES:
                if outcome == variable:
                    continue
                rho = stats.spearmanr(b[variable].round(RANK_DECIMALS), b[outcome].round(RANK_DECIMALS),
                                      nan_policy="omit").statistic
                rows.append({"scope": scope, "dataset": dataset, "generator": generator, "variable": variable,
                             "statistic": outcome, "value": float(rho),
                             "n_images": int(b[[variable, outcome]].dropna().shape[0])})
        for variable in ("selection_loss", "available_gain", "realized_gain", "mbr_changed") + \
                tuple(c for c in COVERAGE_COLUMNS if c in b):
            rows.append({"scope": scope, "dataset": dataset, "generator": generator, "variable": variable,
                         "statistic": "mean", "value": float(b[variable].mean()),
                         "n_images": int(b[variable].notna().sum())})
    return pd.DataFrame(rows)


def control_tables(c: pd.DataFrame, scope: str, n_boot: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gains with the three reference sets and their paired differences."""
    summary, differences = [], []
    for dataset, g in c.groupby("dataset"):
        for (refs, rule), h in g.groupby(["references", "rule"]):
            b = h.groupby(KEY)[["bm", "gain_bm", "diff_dice", "diff_cldice"]].mean().reset_index()
            r = {"scope": scope, "dataset": dataset, "references": refs, "rule": rule, "n_images": len(b),
                 "n_sources": b["source"].nunique()}
            for m, (est, lo, hi) in bootstrap_means(b, ("bm", "gain_bm", "diff_dice", "diff_cldice"), n_boot).items():
                r[m], r[f"{m}_lo"], r[f"{m}_hi"] = est, lo, hi
            summary.append(r)
        for r1, r2 in CONTROL_PAIRS:
            for rule in ("mbr_bm", "mbr_cldice", "mbr_count"):
                e = paired(_per_image(g[(g["references"] == r1) & (g["rule"] == rule)], "gain_bm"),
                           _per_image(g[(g["references"] == r2) & (g["rule"] == rule)], "gain_bm"), n_boot)
                if e:
                    differences.append({"scope": scope, "dataset": dataset, "rule": rule,
                                        "comparison": f"{r1} - {r2}", **e})
    return pd.DataFrame(summary), pd.DataFrame(differences)


CROSS_RULES = ("mbr_bm", "mbr_cldice", "mbr_count")


def cross_model_tables(x: pd.DataFrame, d: pd.DataFrame, scope: str, n_boot: int,
                       tolerance: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gains with each model's references and their paired differences from the candidate model's own gains.

    x holds the choices with another model's references (scripts/cross_model.py) and d the decisions, whose
    full-sample diffusion rows give the choices with the model's own references. For candidate model i and
    reference model j the difference is D_ij - D_ii per image. The `mean` rows first average the differences of
    all ordered pairs within each image and then resample sources. Every model of a dataset in x must have been
    selected with the references of every other one on all of its images.

    The summary gives, per candidate and reference model, the mean gains in BM, BM_0 and BM_1, the differences in
    Dice and clDice, the fraction of images on which the choice differs from the baseline (`changed`) and the
    fraction on which Dice or clDice falls more than `tolerance` below the baseline (`violated`), as in
    `overlap_violations`.
    """
    summary, differences = [], []
    seeds = {dataset: set(g["seed"]) for dataset, g in x.groupby("dataset")}
    for dataset, g in x.groupby("dataset"):
        if set(g["references"]) != {f"seed{s}" for s in seeds[dataset]}:
            raise ValueError(f"{dataset}: the reference models differ from the candidate models")
    analysed = np.array([s in seeds.get(dataset, ()) for dataset, s in zip(d["dataset"], d["seed"])], dtype=bool)
    own = d[(d["generator"] == "diffusion") & d["rule"].isin(CROSS_RULES) & analysed].assign(
        references=lambda f: "seed" + f["seed"].astype(str))
    base = d[(d["generator"] == "diffusion") & (d["rule"] == "baseline")].set_index(["dataset", "seed", "image_id"])
    columns = ["dataset", "seed", "image_id", "source", "references", "rule", "selected", "gain_bm", "gain_bm0",
               "gain_bm1", "dice", "cldice", "diff_dice", "diff_cldice"]
    both = pd.concat([own[columns], x[columns]], ignore_index=True)
    if both.duplicated(["dataset", "rule", "seed", "references", "image_id"]).any():
        raise ValueError("duplicate choices in the cross-model results")
    at_base = base.loc[pd.MultiIndex.from_frame(both[["dataset", "seed", "image_id"]])]
    both["changed"] = (both["selected"].to_numpy() != at_base["selected"].to_numpy()).astype(float)
    both["violated"] = ((both["dice"].to_numpy() < at_base["dice"].to_numpy() - tolerance)
                        | (both["cldice"].to_numpy() < at_base["cldice"].to_numpy() - tolerance)).astype(float)
    for (dataset, rule), g in both.groupby(["dataset", "rule"]):
        if rule not in CROSS_RULES or dataset not in set(x["dataset"]):
            continue
        for (seed, refs), h in g.groupby(["seed", "references"]):
            r = {"scope": scope, "dataset": dataset, "rule": rule, "seed": seed, "references": refs,
                 "n_images": len(h), "n_sources": h["source"].nunique()}
            for m, (est, lo, hi) in bootstrap_means(h, ("gain_bm", "gain_bm0", "gain_bm1", "diff_dice", "diff_cldice",
                                                        "changed", "violated"), n_boot).items():
                r[m], r[f"{m}_lo"], r[f"{m}_hi"] = est, lo, hi
            summary.append(r)
        wide = g.pivot(index=["seed", "image_id", "source"], columns="references", values="gain_bm")
        if wide.isna().to_numpy().any():
            raise ValueError(f"{dataset}, {rule}: choices are missing for some pairs of models and images")
        deltas = []
        for seed in sorted(g["seed"].unique()):
            w = wide.xs(seed, level="seed")
            for refs in sorted(c for c in w.columns if c != f"seed{seed}"):
                delta = w[refs] - w[f"seed{seed}"]
                deltas.append(delta.rename(f"seed{seed}_{refs}"))
                est, reps = bootstrap_distribution(delta.to_numpy(), delta.index.get_level_values("source"), n_boot)
                differences.append({"scope": scope, "dataset": dataset, "rule": rule, "seed": seed,
                                    "references": refs, "difference": est, "lo": float(np.percentile(reps, 2.5)),
                                    "hi": float(np.percentile(reps, 97.5)), "n_images": len(delta),
                                    "n_sources": delta.index.get_level_values("source").nunique()})
        paired_deltas = pd.concat(deltas, axis=1)
        if paired_deltas.isna().to_numpy().any():
            raise ValueError(f"{dataset}, {rule}: the ordered pairs of models have different image sets")
        per_image = paired_deltas.mean(axis=1)
        est, reps = bootstrap_distribution(per_image.to_numpy(), per_image.index.get_level_values("source"), n_boot)
        differences.append({"scope": scope, "dataset": dataset, "rule": rule, "seed": "mean", "references": "other",
                            "difference": est, "lo": float(np.percentile(reps, 2.5)),
                            "hi": float(np.percentile(reps, 97.5)), "n_images": len(per_image),
                            "n_sources": per_image.index.get_level_values("source").nunique()})
    return pd.DataFrame(summary), pd.DataFrame(differences)


PARTIAL_CONTROLS = {"features": ("n_features",), "features_baseline": ("n_features", "baseline_bm")}


def _ranks(values: pd.Series) -> np.ndarray:
    return stats.rankdata(values.round(RANK_DECIMALS).to_numpy())


def partial_spearman(frame: pd.DataFrame, variable: str, outcome: str, controls) -> float:
    """Pearson correlation of the residuals of the ranks of `variable` and `outcome` after least-squares regression,
    with an intercept, on the ranks of the controls. NaN if a residual has no variance."""
    X = np.column_stack([np.ones(len(frame))] + [_ranks(frame[c]) for c in controls])
    res = []
    for column in (variable, outcome):
        y = _ranks(frame[column])
        res.append(y - X @ np.linalg.lstsq(X, y, rcond=None)[0])
    if min(np.std(res[0]), np.std(res[1])) < 1e-9 * len(frame):
        return float("nan")
    return float(np.corrcoef(res[0], res[1])[0, 1])


def partial_associations(v: pd.DataFrame, d: pd.DataFrame, scope: str,
                         groups: pd.DataFrame | None = None) -> pd.DataFrame:
    """Spearman correlations of the image variables with D, G and G - D, raw and partial.

    The partial correlations control for the number of annotated features (`features`) and in addition for the BM
    error of the baseline (`features_baseline`). Values are averaged over seeds within each image as in
    `associations`, and every correlation of a variable and an outcome uses the images on which both and the
    controls are defined. With `groups`, the TopoMortar images are also analysed separately for the in-distribution
    (`topomortar_id`) and out-of-distribution (`topomortar_ood`) test images.
    """
    base = d[d["rule"] == "baseline"][["dataset", "generator", "seed", "image_id", "bm"]]
    v = v.merge(base.rename(columns={"bm": "baseline_bm"}), on=["dataset", "generator", "seed", "image_id"],
                how="left")
    if v["baseline_bm"].isna().any():
        raise ValueError("images without a baseline decision")
    parts = [(dataset, generator, g) for (dataset, generator), g in v.groupby(["dataset", "generator"])]
    if groups is not None:
        t = v[v["dataset"] == "topomortar"].merge(groups, on="image_id", how="left")
        for name, keep in (("topomortar_id", t["group"] == "indistr"), ("topomortar_ood", t["group"] != "indistr")):
            parts += [(name, generator, g.drop(columns="group")) for generator, g in t[keep].groupby("generator")]
    rows = []
    for dataset, generator, g in parts:
        g = g.assign(selection_loss=g["available_gain"] - g["realized_gain"])
        b = g.groupby(KEY).mean(numeric_only=True).reset_index()
        for variable in VARIABLES:
            if variable not in b:
                continue
            for outcome in OUTCOMES:
                if outcome == variable:
                    continue
                f = b[[variable, outcome, "n_features", "baseline_bm"]].dropna()
                if len(f) < 3 or f[variable].nunique() < 2 or f[outcome].nunique() < 2:
                    continue
                r = {"scope": scope, "dataset": dataset, "generator": generator, "variable": variable,
                     "statistic": outcome, "n_images": len(f),
                     "raw": float(stats.spearmanr(f[variable].round(RANK_DECIMALS),
                                                  f[outcome].round(RANK_DECIMALS)).statistic)}
                for name, controls in PARTIAL_CONTROLS.items():
                    r[name] = partial_spearman(f, variable, outcome, controls)
                rows.append(r)
    return pd.DataFrame(rows)


def overlap_violations(d: pd.DataFrame, scope: str, tolerance: float) -> pd.DataFrame:
    """Fraction of image-seed pairs on which Dice or clDice falls more than `tolerance` below the baseline.

    The condition is the complement of the per-image condition of the constrained oracle. For rules that choose a
    candidate, the fraction is also given among the pairs on which the rule left the baseline. Rows that average
    several choices (selected = -1) are left out.
    """
    keys = ["dataset", "generator", "seed", "image_id"]
    base = d[d["rule"] == "baseline"].set_index(keys)
    d = d[d["selected"] >= 0]
    idx = pd.MultiIndex.from_frame(d[keys])
    violated = ((d["dice"].to_numpy() < base.loc[idx, "dice"].to_numpy() - tolerance)
                | (d["cldice"].to_numpy() < base.loc[idx, "cldice"].to_numpy() - tolerance))
    changed = (d["kind"].to_numpy() == "candidate") & (d["selected"].to_numpy() != base.loc[idx, "selected"].to_numpy())
    f = d[keys + ["rule", "kind"]].assign(violated=violated.astype(float), changed=changed)
    rows = []
    for (dataset, generator, rule), g in f.groupby(["dataset", "generator", "rule"]):
        r = {"scope": scope, "dataset": dataset, "generator": generator, "rule": rule, "n_pairs": len(g),
             "violation_fraction": g["violated"].mean()}
        if (g["kind"] == "candidate").all():
            r["n_changed"] = int(g["changed"].sum())
            r["violation_fraction_changed"] = g.loc[g["changed"], "violated"].mean() if g["changed"].any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def sample_count_table(d: pd.DataFrame, c: pd.DataFrame, scope: str, n_boot: int) -> pd.DataFrame:
    """First-seed models with the mean, candidates and references from k = 5, 16 and 32 samples."""
    rows = []
    for dataset in sorted(d["dataset"].unique()):
        parts = []
        for generator, k in (("diffusion_k5", 5), ("diffusion", 32)):
            g = d[(d["dataset"] == dataset) & (d["generator"] == generator) & (d["seed"] == 1)]
            if not g.empty:
                parts.append((k, g[g["rule"] == "baseline"], g[g["rule"] == "mbr_bm"],
                              g[g["rule"] == "candidate_oracle"]))
        if len(c) and dataset in set(c["dataset"]):
            h = c[c["dataset"] == dataset]
            parts.append((16, h[h["rule"] == "baseline"], h[(h["rule"] == "mbr_bm") & (h["references"] == "same")],
                          h[h["rule"] == "candidate_oracle"]))
        for k, base, mbr, oracle in sorted(parts, key=lambda x: x[0]):
            r = {"scope": scope, "dataset": dataset, "k": k, "n_images": mbr["image_id"].nunique()}
            for name, g, m in (("baseline_bm", base, "bm"), ("mbr_bm", mbr, "bm"), ("mbr_gain", mbr, "gain_bm"),
                               ("oracle_gain", oracle, "gain_bm")):
                b = g.groupby(KEY)[m].mean().reset_index()
                x = bootstrap_mean(b[m], b["source"], n_boot)
                r[name], r[f"{name}_lo"], r[f"{name}_hi"] = x["mean"], x["lo"], x["hi"]
            rows.append(r)
    return pd.DataFrame(rows)


EXTRA_TIMING_COUNTS = {"sampling5": ("samples", 5), "selection5": ("references", 5)}


def timing_summary(sampling: pd.DataFrame, selection: pd.DataFrame, ensemble: pd.DataFrame,
                   extra: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Times per development image for each dataset, from frames with one row per image and a `dataset` column.

    The selection time is the sum of the preparation, the C K Betti matching evaluations and the selection. The
    Betti matching share is the ratio of the summed times, and the time per pair of masks is averaged over images.
    Sampling and selection must cover the same images. `extra` may hold the sampling times with five samples
    (`sampling5`), the selection times with the first five samples (`selection5`) and the selection times on the
    ensemble predictions (`ensembleselection`); each adds the mean time per image of its kind and must cover the
    images of the selection times of its dataset.
    """
    keys = ["dataset", "image_id"]
    if not pd.MultiIndex.from_frame(sampling[keys]).sort_values().equals(
            pd.MultiIndex.from_frame(selection[keys]).sort_values()):
        raise ValueError("sampling and selection times cover different images")
    def check(g: pd.DataFrame, kind: str, dataset: str, images: set) -> None:
        if g["image_id"].duplicated().any() or set(g["image_id"]) != images:
            raise ValueError(f"{kind}, {dataset}: the times cover other images than the selection times")
        column, count = EXTRA_TIMING_COUNTS.get(kind, (None, None))
        if column is not None and (g[column] != count).any():
            raise ValueError(f"{kind}, {dataset}: unexpected number of samples")

    rows = []
    for dataset, t in selection.groupby("dataset", sort=False):
        total = t["prepare_seconds"] + t["bm_seconds"] + t["select_seconds"]
        e = ensemble[ensemble["dataset"] == dataset]
        if len(e):
            check(e, "ensemble", dataset, set(t["image_id"]))
        r = {"dataset": dataset, "n_images": len(t),
             "sampling_seconds": sampling.loc[sampling["dataset"] == dataset, "seconds"].mean(),
             "selection_seconds": total.mean(), "selection_seconds_median": total.median(),
             "bm_share": t["bm_seconds"].sum() / total.sum(),
             "bm_pair_milliseconds": (1000 * t["bm_seconds"] / (t["candidates"] * t["references"])).mean(),
             "ensemble_seconds": e["seconds"].mean()}
        for kind, f in (extra or {}).items():
            g = f[f["dataset"] == dataset]
            if g.empty:
                r[f"{kind}_seconds"] = np.nan
                continue
            check(g, kind, dataset, set(t["image_id"]))
            if "seconds" in g:
                r[f"{kind}_seconds"] = g["seconds"].mean()
            else:
                r[f"{kind}_seconds"] = (g["prepare_seconds"] + g["bm_seconds"] + g["select_seconds"]).mean()
        rows.append(r)
    return pd.DataFrame(rows)
