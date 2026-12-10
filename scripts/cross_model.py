"""Selection with the references of another trained model of the same dataset.

    python scripts/cross_model.py --runs compute_topomortar_diffusion_test_seed1,\
compute_topomortar_diffusion_test_seed2,compute_topomortar_diffusion_test_seed3

The runs are full-sample computations of diffusion models of one dataset on the
same images, from pools with the same number of samples. Each model keeps the
candidates and the baseline of its run, built from the mean of all its samples,
and the consensus rules select among them with the samples of every other model
as references, cleaned with the sample operation stored in that model's run. No
annotation is read: the metrics of a selected candidate come from the evaluation
arrays of the candidate model's run. Writes cross_model.csv.gz with one row per image, ordered
pair of models and rule, including the mean Betti numbers of the references. The
choices with a model's own references are those of decide.py.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from topo_consensus.controls import cross_model_choices
from topo_consensus.evaluation import metrics_of
from topo_consensus.runs import Run, require_completed, results_root
from topo_consensus.sampling import load_pool

MEASURES = ("bm", "bm0", "bm1", "dice", "cldice")


def image_job(pool: str, other_pool: str, image_id: str, aggregate_operation: str, other_sample_operation: str,
              num_samples: int):
    probs = load_pool(results_root() / pool / "probs", image_id)
    other = load_pool(results_root() / other_pool / "probs", image_id)
    if len(probs) != num_samples or len(other) != num_samples:
        raise RuntimeError(f"{image_id}: a pool does not hold {num_samples} samples")
    r = cross_model_choices(probs, other, aggregate_operation, other_sample_operation)
    return r["names"], r["baseline"], r["choices"], r["ref_betti"].mean(0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="comma-separated computation runs, one per model")
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    names = a.runs.split(",")
    if len(names) < 2 or len(set(names)) != len(names):
        raise ValueError("give at least two different runs")
    runs = {n: require_completed(n)["settings"] for n in names}
    if (len({(s["dataset"], s["split"]) for s in runs.values()}) != 1
            or len({s["model"] for s in runs.values()}) != len(names)
            or any(s["generator"] != "diffusion" or s["samples"] for s in runs.values())):
        raise ValueError("the runs must be full-sample computations of different diffusion models on one split")
    pools = {n: require_completed(runs[n]["pool"])["settings"] for n in names}
    samples = {n: int(pools[n].get("num_samples", pools[n]["sampling"]["num_samples"])) for n in names}
    if len(set(samples.values())) != 1:
        raise ValueError(f"the pools differ in their number of samples: {samples}")
    num_samples = samples[names[0]]
    root = results_root()
    columns = ["image_id", "source", "shared_source"]
    images = {n: pd.read_csv(root / n / "images.csv", dtype={"image_id": str, "source": str})[columns] for n in names}
    ids = list(images[names[0]]["image_id"])
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image identifiers")
    if any(not images[n].equals(images[names[0]]) for n in names):
        raise ValueError("the runs cover different images, sources or a different order")
    s0 = runs[names[0]]
    run_settings = {"runs": names, "dataset": s0["dataset"], "split": s0["split"], "samples": num_samples,
                    "aggregate_operations": {n: runs[n]["aggregate_operation"] for n in names},
                    "sample_operations": {n: runs[n]["sample_operation"] for n in names}}
    with Run(f"cross_model_{s0['dataset']}_{s0['split']}", run_settings) as run:
        rows = []
        with ProcessPoolExecutor(a.workers) as ex:
            for n in names:
                s = runs[n]
                c = np.load(root / n / "consensus.npz")
                e = dict(np.load(root / n / "evaluation.npz"))
                if any([str(x) for x in arrays["image_id"]] != ids for arrays in (c, e)):
                    raise RuntimeError(f"{n}: the stored arrays follow another image order")
                cand_names, baseline = [str(x) for x in c["names"]], int(c["baseline"])
                for m in names:
                    if m == n:
                        continue
                    t = runs[m]
                    jobs = [ex.submit(image_job, s["pool"], t["pool"], i, s["aggregate_operation"],
                                      t["sample_operation"], num_samples) for i in ids]
                    for i, (job, row) in enumerate(zip(jobs, images[n].itertuples(index=False))):
                        got_names, got_baseline, choices, ref_betti = job.result()
                        if got_names != cand_names or got_baseline != baseline:
                            raise RuntimeError(f"{row.image_id}: candidates differ from those of {n}")
                        ei = {k: v[i] for k, v in e.items()}
                        base = metrics_of(ei, "candidate", baseline)
                        for rule, j in choices.items():
                            x = metrics_of(ei, "candidate", j)
                            rows.append({"dataset": s["dataset"], "generator": "diffusion", "split": s["split"],
                                         "seed": s["seed"], "image_id": row.image_id, "source": row.source,
                                         "shared_source": int(row.shared_source), "references": f"seed{t['seed']}",
                                         "rule": rule, "selected": j, "candidate": cand_names[j],
                                         **{k: x[k] for k in MEASURES},
                                         **{f"gain_{k}": base[k] - x[k] for k in ("bm", "bm0", "bm1")},
                                         **{f"diff_{k}": x[k] - base[k] for k in ("dice", "cldice")},
                                         "ref_beta0": float(ref_betti[0]), "ref_beta1": float(ref_betti[1])})
        pd.DataFrame(rows).to_csv(run.dir / "cross_model.csv.gz", index=False)


if __name__ == "__main__":
    main()
