# derma-uq

**Comparing deep learning uncertainty with the inter-rater variability of dermatologists in skin cancer classification.**

This repository contains the full experimental and analysis code of a study that
compares the uncertainty estimates of deep learning classifiers for dermoscopic
images with the disagreement and confidence of a panel of dermatologists.

> **Status:** the paper has not been published yet. The reference, results and data
> links will be added here once it is.

**At a glance**

- Four CNN backbones × five uncertainty quantification (UQ) methods × two tasks (binary and 4-class), compared image by image with a panel of five dermatologists.
- A configurable, cached pipeline (sampling → inference → evaluation → summary) driven by a single YAML settings file.
- Own implementations of SWAG-diagonal (with validation-based hyperparameter selection) and preconditioned SGLD for fine-tuned torchvision models.
- A separate `paper/` package that rebuilds every table and figure of the manuscript from the saved predictions, including a pixel-level test that guards the colour coding of the agreement heatmaps.

## Overview

Uncertainty quantification (UQ) methods for skin lesion classifiers are usually
evaluated *self-referentially*: we check whether a model's low confidence
predicts its own mistakes. That tells us nothing about whether the model is
unsure about the same cases that clinicians find difficult.

We use the disagreement of a panel of **five expert dermatologists**
as a clinical reference for uncertainty. Each expert labelled every test image
and reported their confidence, and we aggregate these into a panel label and a
panel confidence. We then compare that reference with four CNN backbones
combined with several UQ methods, looking at:

- **predictive performance**: accuracy, macro F1, agreement with the panel (Cohen's κ);
- **calibration**: expected calibration error (ECE), negative log-likelihood (NLL), Brier score;
- **agreement of confidence**: whether the model's confidence ranks images the same way as the experts';
- **selective prediction**: what happens when the least confident cases are deferred, for both the model and the panel.

## Methods

**Backbones** (torchvision, ImageNet-pretrained, fine-tuned end to end):
DenseNet-201, ResNet-50, EfficientNet-B4 and InceptionV3. The original
classifier of each network is replaced by the same head: a linear layer that
halves the feature dimension, ReLU, dropout (p = 0.25) and a final linear layer.

**Tasks:**
- multiclass: nevus (`N`), melanoma (`M`), basal cell carcinoma (`BCC`), seborrheic keratosis (`SK`);
- binary: benign (`B`) vs. malignant (`M`).

**UQ methods:**

| Method | Config key | How uncertainty is obtained |
|---|---|---|
| Single model | `SingleModel` | softmax of one fine-tuned network (baseline, no UQ) |
| MC Dropout | `MCD` | dropout kept active at test time; 30 stochastic forward passes averaged |
| Test-time augmentation | `TTA` | 10 views of each test image with random horizontal/vertical flips, averaged |
| Deep ensemble | `Ensemble` | 10 networks of the same architecture trained with seeds 1–10, averaged |
| SWAG (diagonal) | `SWAG` | Gaussian over the weights, fitted to snapshots of constant-learning-rate SGD started from the trained model; number of epochs and learning rate chosen on the validation set; BatchNorm recomputed for each of the 30 weight samples, which are averaged |
| SGLD | `SGLD` | preconditioned stochastic gradient Langevin dynamics (implemented, not used in the paper) |

All images are resized to 400 × 400 and processed in batches of 16, with a
global random seed of 42. Optionally, predictions can be temperature-scaled
(one temperature per network, fitted on the validation set).

### Expert panel

Each dermatologist assigned every test image a diagnosis, a confidence on a
five-level scale (0, 25, 50, 75, 100) and an image-quality rating from 1 to 10.
Four ways of combining the five assessments into a panel label and confidence
are implemented in `uqderma/evaluation/aggregation.py`:

| Strategy | Panel label | Panel confidence |
|---|---|---|
| Majority voting (MV) | most frequent label | fraction of experts who chose it |
| Mean probability (MP) | most frequent label | mean confidence of all experts |
| Penalized consensus (PC) | highest summed confidence | winning sum minus all other sums, divided by panel size |
| Confidence-weighted plurality (CWP) | highest summed confidence | mean confidence of the experts who chose the winning label |

The paper uses **CWP** as the reference panel (`paper.panel_method` in the settings).

### Uncertainty confusion matrix

To compare *where* the panel and a model are unsure, each entity's cases are
split into certain and uncertain: the 30% of cases with the lowest confidence
(for that entity) are uncertain. Combined with correctness, every image falls in
one of four states: true certain (TC, correct and certain), false uncertain (FU,
correct but uncertain), true uncertain (TU, wrong and uncertain) and false
certain (FC, wrong but confident). The panel's and the model's states are then
compared image by image.

## Pipeline

```mermaid
flowchart LR
    A[configs/local.yaml] --> B[generate_configs.py<br/>one JSON per task × backbone × method]
    B --> C[run_sampling.py<br/>SWAG / SGLD weight samples]
    B --> D[run_inference.py<br/>test-set predictions]
    C --> D
    D --> E[evaluate.py<br/>comparison with expert panel]
    F[(expert annotations)] --> E
    E --> G[summarize_results.py<br/>tables by method / backbone]
```

`scripts/run_pipeline.py` runs every step in order, in a single Python process.

The repository has two parts:

- **Results** (`uqderma/`, `scripts/`): run the UQ methods and save predictions
  for every task, backbone and method, plus a standard evaluation per experiment.
- **Paper** (`paper/`): turn those predictions and the expert annotations into the
  exact tables and figures of the paper. It never runs a model.

Model training is not part of this repository: the pipeline starts from
already fine-tuned networks (see [Trained models](#trained-models)).

## Repository layout

```
uqderma/                 library code
  data.py                dataset, transforms, dataloaders
  models.py              backbones + classification head, checkpoint loading
  estimators.py          SingleModel / MCD / TTA / Ensemble estimators
  calibration.py         temperature scaling
  sampling/              SWAG and pSGLD posterior sampling
  evaluation/            metrics, panel aggregation, comparison tables and plots
scripts/
  generate_configs.py    builds one JSON config per task x backbone x method
  run_sampling.py        SWAG / SGLD weight sampling
  tune_swag.py           chooses SWAG epochs and learning rate on the validation set
  run_inference.py       test-set predictions for one config
  evaluate.py            comparison with the expert panel
  summarize_results.py   collects all results into summary tables
  run_pipeline.py        runs sampling -> inference -> evaluation -> summary
paper/                   tables and figures of the paper (see paper/README.md)
  prepare_data.py        panel, metrics, uncertainty confusion matrices
  make_tables.py         paper tables (CSV)
  make_figures.py        paper figures (PNG)
  figlib/                helpers for the three scripts above
  lookup_images.py       which image is behind each number in Figure 3
  icons/                 icons used in Figure 3
configs/default.yaml     paths, experiment and paper settings (template)
tests/                   checks for the paper figures
```

## Installation

Requires Python ≥ 3.8 and a CUDA GPU (sampling and inference also run on CPU, but slowly).

```bash
git clone https://github.com/<user>/derma-uq.git
cd derma-uq
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate

# 1. PyTorch with CUDA: get the exact command for your system at https://pytorch.org/get-started/locally/
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 2. This package and its other dependencies (".[paper]" also installs seaborn for the paper figures)
pip install -e ".[paper]"
```

## Data

### Images

Images come from the [ISIC archive](https://www.isic-archive.com) (downloaded
on 7 May 2024): contact dermoscopic images, polarized and non-polarized, of
histopathologically confirmed nevi, melanomas, basal cell carcinomas and
seborrheic keratoses (5,700 images). Curation steps:

1. **Duplicates:** byte-identical images with different ISIC IDs were removed
   (one copy kept if their metadata matched, both removed otherwise).
2. **Ambiguous diagnoses:** images whose `benign_malignant` field is indeterminate
   were removed, leaving 5,571 images. This field also defines the binary labels.
3. **Test set (200 images):** 50 per class, sampled at random from patients
   with a single image in the archive, so no test patient appears in training.
   These are the images assessed by the experts.
4. **Validation set (484 images):** 121 per class (25% of the SK images), split
   at patient level.
5. **Training set:** the remaining images, balanced to 2,912 per class with
   offline spatial augmentations (rotations, flips, scaling).

The list of ISIC IDs in each split will be released with the publication.

The pipeline expects each dataset folder to look like this, with one folder per
class named as in the `labels` setting:

```
<data_path>/
  train/<class>/<image>.png
  val/<class>/<image>.png      # only needed for temperature scaling
  test/<class>/<image>.png
```

### Trained models

The fine-tuned weights will be released with the publication.

Expected layout under `paths.models_dir`:

```
<models_dir>/
  <binary_models_subdir>/
    resnet50_<anything>/best_model.pth         # one folder (or .pth file) per backbone
    resnet50_ensemble_<anything>/              # ensemble members, one folder or .pth each
      member_01/best_model.pth
      member_02/best_model.pth
      ...
  <multiclass_models_subdir>/
    ...
```

The backbone is matched by name (`resnet50`, `densenet201`, `efficientnetb4`,
`inceptionv3`); folders containing `ensemble` are only used for the `Ensemble` method.

### Expert annotations

The expert assessments are not included in this repository (see the note on
data availability in the paper once published).

`clinical_expert_data.csv` has one row per test image:

| Column | Content |
|---|---|
| `filename` | ISIC image name (extension optional) |
| `Ground_truth_Binary`, `Ground_truth_Multiclass` | histopathological diagnosis for each task |
| `E<k>_label`, `E<k>_conf` | expert *k*'s diagnosis and confidence (0–1) for the binary task |
| `E<k>_label_multi`, `E<k>_conf_multi` | the same for the multiclass task |
| `E<k>_iq` (optional) | expert *k*'s image-quality rating (1–10) |

Only images in this file are evaluated.

## Usage

**1. Settings.** Copy the default settings to a file git will ignore and edit the paths:

```bash
cp configs/default.yaml configs/local.yaml
```

The `experiment` section chooses the tasks, backbones and methods to run, and
the number of samples for each method.

**2. Generate the per-experiment configs:**

```bash
python scripts/generate_configs.py --settings configs/local.yaml
```

**SWAG settings (optional, once).** Choose the number of SWAG epochs and the learning
rate on the validation set, then copy the suggested values into `experiment.samples`:

```bash
python scripts/tune_swag.py --settings configs/local.yaml --task multiclass --arch resnet50
```

**3. Run the pipeline:**

```bash
python scripts/run_pipeline.py --settings configs/local.yaml --test_context my_run
```

Add `--output_mode both` to also produce temperature-scaled predictions.

Before a long run, set `experiment.debug: true` for a quick end-to-end check
(2 samples per method, 1 SWAG epoch).

Each step can also be run on its own:

```bash
python scripts/run_sampling.py  --config <configs_dir>/generated_configs_<ts>/sampling/binary_resnet50_SWAG_sampling.json
python scripts/run_inference.py --config <configs_dir>/generated_configs_<ts>/inference/binary_resnet50_SWAG_inference.json
python scripts/evaluate.py      --config <same inference json> --expert clinical_expert_data.csv --outdir results/eval
python scripts/summarize_results.py --input results/eval --output results/summary
```

SWAG/SGLD samples are cached: if samples with the same settings already exist,
sampling is skipped.

**4. Paper tables and figures.** Once predictions exist for all backbones and methods:

```bash
python paper/prepare_data.py --settings configs/local.yaml
python paper/make_tables.py  --settings configs/local.yaml
python paper/make_figures.py --settings configs/local.yaml
```

See [paper/README.md](paper/README.md) for which file corresponds to which table
or figure, and for the analysis settings (panel aggregation rule, how uncertain
cases are defined for the uncertainty confusion matrix, backbone shown).

Figure 3 is made in two passes: the first run draws a baseline strip and an index
map, used to choose four lesions per class; once their numbers are set in
`paper.fig3_highlight`, the same command also draws the final figure with the
lesion images and icons.

## Outputs

Everything is written under `paths.results_dir`:

| Folder | Content |
|---|---|
| `sampled_weights/` | SWAG / SGLD weight samples |
| `predictions/` | one CSV per experiment: `filename, prediction, confidence, ground_truth` (ensembles also save each member) |
| `final_expert_results/{raw,calibrated}/<task>_<backbone>_<method>/` | evaluation tables and plots (see below) |
| `Summarized_Tables/` | the evaluation tables collected by method and by backbone |
| `pipeline_logs/run_<timestamp>_<context>/` | run log and a copy of the settings file used |
| `paper_data/` | intermediate data, tables and figures of the paper (`paper/` scripts) |

Results with the same task, backbone and method are overwritten by later runs,
so use a separate `results_dir` for each experimental setup.

### Per-experiment evaluation tables

These come from `scripts/evaluate.py`, a standard evaluation of each experiment.
The panel is built with the same rule as in the paper (`paper.panel_method`, CWP by default).
The paper's own tables and figures are produced by the `paper/` scripts instead.

| File | What it shows |
|---|---|
| `1_global_calibration.csv` | mean/max confidence, ECE (averaged over 5, 10, 15 and 20 bins), NLL and Brier score for the model and the expert panel, and Spearman ρ between the model's confidence and the panel's confidence |
| `2_coverage_risk_summary.csv` | error rate when only the most confident 90%, 80%, …, 40% of cases are kept, for the model and the panel; agreement with the panel on kept and deferred cases; Cohen's κ; share of the model's errors that are deferred |
| `3_class_performance_table.csv` | per-class accuracy, image quality vs. confidence correlation, and confidence vs. correctness correlation |
| `4_expert_panel_matrix.csv` | accuracy, macro F1 and mean confidence of each expert, the panel and the model, with pairwise Cohen's κ |
| `5_risk_coverage_curve.png` | risk–coverage curve |
| `6_iqa_*.png` | confidence vs. image quality, split into correct and wrong predictions |
| `7_reliability_diagram_calibrated.png` | reliability diagram with confidence histogram |

NLL and Brier score are computed from the top-1 confidence: the remaining
probability is assumed to be spread evenly over the other classes.

## Tests

`tests/test_heatmap_colours.py` renders the paper's agreement heatmaps with known
values and checks, pixel by pixel, that Cohen's κ is drawn in the lower triangle
with the blue scale and Spearman ρ in the upper triangle with the warm scale:

```bash
python tests/test_heatmap_colours.py
```

## Reproducibility

- All randomness is seeded (`experiment.random_seed`, 42 by default) and cuDNN runs in deterministic mode.
- Ensemble members are loaded in alphabetical order.
- The networks were fine-tuned with PyTorch 2.2.2 (CUDA 12.1) on Ubuntu 22.04.
- The UQ experiments were run with Python 3.12.10, PyTorch 2.7.1 and torchvision 0.22.1 (CUDA 11.8) on Windows 10.

## Citation

The reference will be added here once the paper is published. Until then, please
contact the author if you would like to use or cite this code.

## Acknowledgements

We thank the five dermatologists who took part in the expert panel.
This work was supported by a predoctoral contract of the Programa de Formación del
Personal Investigador 2022 of the Universidad de Las Palmas de Gran Canaria (ULPGC).

## License

MIT. See [LICENSE](LICENSE).
