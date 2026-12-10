# topo-consensus

Code, data splits and results for the study *Available and recovered topological improvement in sample-based crack and mortar segmentation*.

A stochastic segmentation model returns several predictions per image. The study derives a fixed set of candidate masks from the mean of these predictions and measures, relative to a tuned baseline, three quantities with the Betti matching error: the improvement that an oracle could obtain by choosing the best candidate (available improvement), the gain that a decision rule realizes without the annotation, and the selection loss between the two. The rule studied in most detail is consensus selection with the Betti matching loss, an empirical minimum Bayes risk rule. The generators are a conditional diffusion model and a deterministic five-member ensemble, and the datasets are CRACK500, DeepCrack and TopoMortar.

## Repository layout

```text
src/topo_consensus/   Python package
scripts/              command-line entry points, one per step
configs/default.yaml  settings of the study (also the package defaults)
data/splits/          split files and the CRACK500 overlap check
results/              released results (see "Result files")
tests/                unit tests
```

| Module | Content |
| --- | --- |
| `topology` | Betti numbers (8-connected foreground, 4-connected background), persistence diagrams, crossing counts |
| `metrics` | Dice, clDice, Betti matching error, coverage of annotated features |
| `postprocess` | thresholding, cleaning operations, candidate set |
| `fusion` | binary STAPLE |
| `consensus` | label-free arrays of an image: references, candidates, losses between them |
| `selection` | label-free decision rules |
| `evaluation` | metrics against the annotation, oracles, image variables that use the annotation |
| `settings` | cleaning operations, fixed candidate and energy weights fitted on development data |
| `controls` | reference-set controls, selection with the samples of another model as references |
| `statistics` | source-level bootstrap, paired comparisons, Holm correction, joint classification, rank and partial rank correlations, summary of the measured times |
| `model`, `diffusion`, `training`, `sampling` | U-Net, diffusion process, training loop, prediction pools |
| `synthetic` | synthetic mechanism experiment |

The decision rules receive only label-free arrays and the settings fitted on development data. Metrics against the annotation and the oracles are computed separately and stored in a separate file.

## Installation

The results were produced with Python 3.12, PyTorch 2.14.1 (CUDA 13.0), NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, scikit-image 0.26.0, GUDHI 3.13.0 and Betti-Matching-3D at commit `db623be7456ae451beb422af3bbcea94e9863a8f`, on Ubuntu with an NVIDIA RTX A5000 GPU and an AMD Ryzen 7 5700X CPU.

```bash
conda env create -f environment.yml
conda activate topo-consensus
pip install -e .
```

Betti-Matching-3D (MIT license) is built from source and its Python module is copied into the environment:

```bash
git clone https://github.com/nstucki/Betti-Matching-3D.git
(
  cd Betti-Matching-3D
  git checkout db623be7456ae451beb422af3bbcea94e9863a8f
  mkdir build && cd build
  cmake -DCMAKE_BUILD_TYPE=Release ..
  make
  cp betti_matching*.so "$(python -c 'import site; print(site.getsitepackages()[0])')"
)
```

Run the unit tests with `pytest`. Tests that need Betti-Matching-3D are skipped when the module is not installed.

## Data

The datasets are not redistributed. Download them from their authors and arrange them as follows. The environment variable `TOPO_DATA` points to the parent directory.

```text
$TOPO_DATA/
  CRACK500/     train.txt, val.txt, test.txt, traincrop/, valcrop/, testcrop/, testdata/
  DeepCrack/    train_img/, train_lab/, test_img/, test_lab/
  TopoMortar/   dataset/
```

```bash
export TOPO_DATA=/path/to/datasets
```

| Dataset | Source | Terms |
| --- | --- | --- |
| CRACK500 | [fyangneil/pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) (archive linked by the authors) | see the authors' page |
| DeepCrack | [yhlleo/DeepCrack](https://github.com/yhlleo/DeepCrack), `dataset/DeepCrack.zip` | non-commercial research and education |
| TopoMortar | [jmlipman/TopoMortar](https://github.com/jmlipman/TopoMortar) | MIT |

`data/splits/<dataset>.csv` lists every image with its split (`train`, `dev`, `test`), its source, the paths of image and annotation relative to the dataset directory, and `shared_source`, which is 1 when the source also occurs in another split. In CRACK500 a source is the photograph of a crop, and in DeepCrack the set of images whose file names agree up to the last hyphen. The TopoMortar files do not identify the photograph of a crop, so each TopoMortar image is its own source, `shared_source` is 0 throughout, and crops of one photograph may occur in more than one split. The primary analysis excludes test images with `shared_source = 1`, and the sensitivity analysis includes them. CRACK500 keeps the official splits with `val` as development split. DeepCrack keeps the official training and test images and draws its development split from the training images at the level of source photographs. TopoMortar keeps its fixed split with the accurate annotations. The files are rebuilt with

```bash
python scripts/make_splits.py --data "$TOPO_DATA" --check-overlap
```

where `--check-overlap` verifies by image comparison that CRACK500 photographs with the same time stamp in two splits are the same photograph (`data/splits/crack500_overlap.csv`).

## Reproducing the results

The commands are run from the repository root. Commands that create run directories write them under `$TOPO_RESULTS`. `collect.py` and `analyze.py --results` write to the paths given in their arguments.

```bash
export TOPO_RESULTS="$PWD/runs"
```

Each run directory contains a `run.json` with the command, the settings, the software environment and the status. The scripts that accept `--config` use the package defaults when it is omitted. These are the settings of the study, listed in `configs/default.yaml`. A modified copy can be passed with `--config`, and unknown keys are rejected. The thresholds and hysteresis pairs of the candidate set, the crossing statistic of the energy rule and the noise schedule belong to the method and are fixed in `postprocess.py`, `topology.py` and `diffusion.py`.

### A. Statistical analysis of the released results

No images, annotations or GPU are needed.

```bash
python scripts/analyze.py --results results   # results/test/statistics and results/timing/summary.csv (about 5 min)
```

The Spearman correlations are computed from per-image means over seeds, with average ranks for tied values. The selection loss G − D is taken within each seed before averaging, and the per-image values are rounded to 12 decimal places before ranking. The partial correlations regress the ranks of the variable and of the outcome by least squares on the ranks of the controls, either the number of annotated components and holes or that number and the Betti matching error of the baseline, and correlate the residuals.

### B. From the released weights

The trained weights (EMA weights of 9 diffusion models and 10 ensemble members, 19 files and 267 MB in total) are attached to the release of this repository together with their SHA-256 checksums in `SHA256SUMS`, which `sha256sum -c SHA256SUMS` checks. With them, the test evaluation is reproduced without training. The function `ckpt` gives the checkpoint of a model, `members` the comma-separated members of an ensemble, and `S` is the settings file fitted on development data:

```bash
W=weights   # directory with the released weight files
ckpt() { echo "$W/$1_$2_seed$3.pt"; }
members() { for s in 1 2 3 4 5; do ckpt "$1" member "$s"; done | paste -sd, -; }
S=results/settings.json
```

Continue with the run lists and the test evaluation below. To fit the settings on the development split instead of using `results/settings.json`, run the steps under "Settings from the development split" before the test evaluation. They set `S` to the new file.

### C. From scratch

```bash
for d in crack500 deepcrack topomortar; do
  for s in 1 2 3; do python scripts/train.py --dataset $d --seed $s; done
done
for d in crack500 deepcrack; do
  for s in 1 2 3 4 5; do python scripts/train.py --dataset $d --seed $s --deterministic; done
done
ckpt() { echo "$TOPO_RESULTS/train_$1_$2_seed$3/checkpoints/final.pt"; }
members() { for s in 1 2 3 4 5; do ckpt "$1" member "$s"; done | paste -sd, -; }
```

Continue with the run lists, the settings from the development split and the test evaluation below. GPU training is not bitwise deterministic, so retrained models differ slightly from the released ones.

### Run lists

The steps name their runs explicitly, one pool per trained model:

```bash
diffusion_pools() {    # diffusion pools of a split
  for d in crack500 deepcrack topomortar; do
    for s in 1 2 3; do echo "pool_${d}_diffusion_$1_seed$s"; done
  done
}
pools() {              # all pools of a split
  diffusion_pools "$1"
  for d in crack500 deepcrack; do echo "pool_${d}_ensemble_$1"; done
}
runs() {               # runs of a step for a split, with all samples and with the first 5
  for p in $(pools "$2"); do echo "$1_${p#pool_}"; done
  for p in $(diffusion_pools "$2"); do echo "$1_${p#pool_}_k5"; done
}
```

### Settings from the development split

The development split is sampled, the cleaning operations are chosen, the development arrays are computed for both numbers of samples, and the fixed candidates and energy weights are fitted:

```bash
for d in crack500 deepcrack topomortar; do
  for s in 1 2 3; do python scripts/sample.py --checkpoints "$(ckpt $d diffusion $s)" --split dev; done
done
for d in crack500 deepcrack; do
  python scripts/sample.py --checkpoints "$(members $d)" --split dev
done
S=settings.json   # written by the next two fitting steps
python scripts/select_cleaning.py --pools $(pools dev | paste -sd, -) --settings $S
for pool in $(pools dev); do
  python scripts/compute.py --pool $pool --settings $S --workers 8
done
for pool in $(diffusion_pools dev); do
  python scripts/compute.py --pool $pool --settings $S --samples 5 --workers 8
done
python scripts/fit_settings.py --runs $(runs compute dev | paste -sd, -) --settings $S
```

### Test evaluation

```bash
for d in crack500 deepcrack topomortar; do
  for s in 1 2 3; do python scripts/sample.py --checkpoints "$(ckpt $d diffusion $s)" --split test; done
done
for d in crack500 deepcrack; do
  python scripts/sample.py --checkpoints "$(members $d)" --split test
done
for pool in $(pools test); do
  python scripts/compute.py --pool $pool --settings $S --workers 8
  python scripts/coverage.py --pool $pool --settings $S --workers 8
done
for pool in $(diffusion_pools test); do
  python scripts/compute.py --pool $pool --settings $S --samples 5 --workers 8
  python scripts/coverage.py --pool $pool --settings $S --samples 5 --workers 8
done
for d in crack500 deepcrack topomortar; do    # reference-set controls
  python scripts/controls.py --pool pool_${d}_diffusion_test_seed1 --other-pool pool_${d}_diffusion_test_seed2 \
      --settings $S --workers 8
done
for d in crack500 deepcrack topomortar; do    # references from the other diffusion models of a dataset
  python scripts/cross_model.py --runs $(for s in 1 2 3; do echo compute_${d}_diffusion_test_seed$s; done | paste -sd, -) \
      --workers 8
done
python scripts/decide.py --runs $(runs compute test | paste -sd, -) --settings $S --name test
```

The outputs are then assembled in a new directory with the layout of `results/` and analysed:

```bash
python scripts/collect.py --decisions decisions_test --coverage $(runs coverage test | paste -sd, -) \
    --controls $(for d in crack500 deepcrack topomortar; do echo controls_${d}_diffusion_test_seed1; done | paste -sd, -) \
    --cross-model $(for d in crack500 deepcrack topomortar; do echo cross_model_${d}_test; done | paste -sd, -) \
    --settings $S --out results_new
python scripts/analyze.py --results results_new
```

`collect.py` also takes the runs of the synthetic experiment and of the jitter check (`--synthetic`, `--jitter-check`). Without `--cross-model`, the statistics of the selection with the references of other models are left empty.

### Synthetic experiment

The synthetic experiment and the generator check used to choose its jitter level run on the CPU:

```bash
python scripts/synthetic.py --workers 8
python scripts/synthetic.py --jitter-check
```

### Measured run times

| Step | Hardware | Time |
| --- | --- | --- |
| Training, one model (50,000 steps) | RTX A5000 | 47 to 96 min |
| Drawing 32 samples with 50 steps, per image | RTX A5000 | 13 to 16 s |
| Drawing 5 samples with 50 steps, per image | RTX A5000 | 2 to 3 s |
| Five ensemble members, per image | RTX A5000 | 0.08 s |
| `compute.py`, CRACK500 test pool (1,124 images) | 2 CPU processes | 6.3 h |
| `controls.py`, CRACK500 test pool | 2 CPU processes | 3.7 h |
| `coverage.py`, CRACK500 test pool | 2 CPU processes | 10 min |
| Selection with the references of the other diffusion models, test pools, six ordered pairs per dataset | 15 CPU processes | CRACK500 14.3 h, DeepCrack 2.6 h, TopoMortar 5.2 h |
| MBR selection with the Betti matching loss and 32 samples, per image | 1 CPU process | 8 to 9 s |
| MBR selection with the Betti matching loss and 5 samples or ensemble members, per image | 1 CPU process | 0.9 to 1.5 s |
| `synthetic.py` | 2 CPU processes | 17 min |
| `decide.py`, `analyze.py` | 1 CPU process | 1 min, 5 min |

The CPU was an 8-core AMD Ryzen 7 5700X. The Betti matching library computes the pairs of each batch passed to it (16 in `betti_matching_errors`) in parallel threads, so one process can use all cores, and `OMP_NUM_THREADS` does not limit these threads.

`timing.csv` files in the run directories record the sampling time per image, and `scripts/time_selection.py` measures the selection time on development images. `results/timing/` holds the measurements of the article on the development split: the `timing.csv` files of the first-seed diffusion pools with 32 samples (`sampling_<dataset>.csv`) and with 5 samples (`sampling5_<dataset>.csv`, drawn with `sample.py --num-samples 5`), of the ensemble pools (`ensemble_<dataset>.csv`), and of `time_selection.py` on the first-seed diffusion pools with all samples (`selection_<dataset>.csv`) and with the first 5 samples (`selection5_<dataset>.csv`, `--samples 5`) and on the ensemble pools (`ensembleselection_<dataset>.csv`). `analyze.py --results` summarizes them in `results/timing/summary.csv`.

## Result files

All gains are the error of the baseline minus the error of a rule, so positive values mean a lower Betti matching error. Differences in Dice and clDice are the value of the rule minus that of the baseline. The baseline is the thresholded mean of the predictions cleaned with the aggregate operation c_m.

| File | Content |
| --- | --- |
| `results/settings.json` | cleaning operations c_s and c_m of every model, fixed candidate of every dataset and generator, energy weights of every model and number of samples |
| `results/test/decisions.csv.gz` | one row per test image, model (seed) and rule: the chosen mask (`kind` is a candidate, sample or fusion mask, and `selected` its index), its Betti matching errors `bm`, `bm0` and `bm1`, its Dice and clDice (`dice`, `cldice`), the absolute Betti-number errors, and the gains and differences with respect to the baseline. For `random_sample` and `mbr_bm_refs<N>`, `selected` is -1 and the values are means over the cleaned samples and over the choices made with disjoint groups of N references, respectively |
| `results/test/variables.csv` | label-free image variables (disagreement between references, decision margin, selection stability, effect of cleaning) with the available improvement and the realized gain of MBR with the Betti matching loss |
| `results/test/coverage.csv` | coverage of annotated components and holes by the references |
| `results/test/controls.csv.gz` | choices and metrics of the reference-set controls |
| `results/test/cross_model.csv.gz` | one row per test image, diffusion model (seed), other diffusion model of the dataset whose cleaned samples were the references (`references`) and consensus rule: the chosen candidate among those of the main analysis (`selected`, `candidate`), its metrics, its gains and differences with respect to the baseline, and the mean Betti numbers of the references (`ref_beta0`, `ref_beta1`) |
| `results/test/statistics/` | summaries with bootstrap intervals, per-seed means and classes, primary comparisons, decomposition, associations and partial correlations, tolerance violations, generator and dataset differences, controls, selection with the references of other models, number of samples, TopoMortar test groups |
| `results/synthetic/` | summary of the synthetic experiment and the jitter check |
| `results/timing/` | sampling, ensemble and selection times per development image, and their summary per dataset (`summary.csv`) |

Rules are named `baseline`, `mean_raw`, `majority`, `majority_clean`, `staple`, `staple_clean`, `fixed_candidate`, `mbr_bm`, `mbr_count`, `mbr_euler`, `mbr_hamming`, `mbr_dice`, `mbr_cldice`, `sample_mbr_bm`, `sample_mbr_dice`, `sample_mbr_cldice`, `energy_clean`, `random_sample`, `mbr_bm_refs<N>` and the oracles `candidate_oracle`, `constrained_candidate_oracle`, `sample_oracle` and `constrained_sample_oracle`. The candidate and sample oracles choose the candidate or cleaned sample with the lowest Betti matching error against the annotation. The constrained oracles choose only among masks whose Dice and clDice on the image are at most 0.005 below those of the baseline, and the constrained sample oracle returns the baseline when no sample meets this condition. Generators are `diffusion` (32 samples), `diffusion_k5` (the first 5 samples) and `ensemble`, and the ensemble has seed 0.

## License

The code is released under the MIT License (`LICENSE`). The license does not cover the datasets, whose terms are given above. The released weights were trained on these datasets. Their use is subject to the same terms, and the weights trained on DeepCrack are provided for non-commercial research and education only.

## Citation

See `CITATION.cff`. The reference of the article will be added after publication.
