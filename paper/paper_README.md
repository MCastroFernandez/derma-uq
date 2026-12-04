# Paper figures and tables

The scripts in this folder produce every table and figure in the paper from the
outputs of the results pipeline. They never run a model: they only read

- the prediction CSVs in `paths.predictions_dir` (written by `scripts/run_inference.py`), and
- the expert annotations (`paths.expert_data_file`).

Everything is written to `paths.paper_dir` (default `<results_dir>/paper_data`).

## Running

Install the extra plotting dependency once (`pip install -e ".[paper]"`, which adds
seaborn), then run the three steps in order from the repository root:

```bash
python paper/prepare_data.py --settings configs/local.yaml   # metrics, panel, UCM grids
python paper/make_tables.py  --settings configs/local.yaml   # -> paper_data/tables/
python paper/make_figures.py --settings configs/local.yaml   # -> paper_data/figures/
```

`make_figures.py` accepts `--figures 1 2` to draw only some figures and
`--model RN-50` to show another backbone in Figures 2–4.

The `paper:` section of the settings file controls the analysis choices:

| Setting | Meaning | Default |
|---|---|---|
| `panel_method` | expert aggregation rule for the reference panel | `conf_weighted` (CWP) |
| `difficulty_method` | how cases are split into certain/uncertain for the UCM: `coverage` or `uacc` | `coverage` |
| `coverage` | share of each entity's cases kept as certain when `difficulty_method: coverage` | `0.70` |
| `target_model` | backbone shown in Figures 2–4 | `RN-50` |
| `fig3_size`, `fig3_font_scale` | size (inches) and text scaling of the Figure 3 baseline | `[18, 8.5]`, `1.0` |
| `fig3_highlight` | four Figure 3 numbers per class: both correct, AI only, panel only, none correct | not set |
| `fig3_images_dir`, `fig3_icons_dir` | test images (one folder per class) and icons for the final Figure 3 | — |
| `fig3_final_width`, `fig3_icon_scale`, `fig3_thumb_px` | width (inches), icon size and thumbnail size of the final Figure 3 | `12`, `1.0`, `300` |

## What produces what

| Paper | Output file | Made by |
|---|---|---|
| Table 1 (AI performance) | `tables/ai_performance_{binary,multiclass,combined}.csv` | `make_tables.py` |
| Table 2 (AI calibration) | `tables/ai_calibration_{binary,multiclass,combined}.csv` | `make_tables.py` |
| Panel aggregation comparison (Section 2.1) | `tables/panel_aggregation.csv` | `make_tables.py` |
| Agreement with the panel: experts (full and leave-one-out panel) vs. models | `tables/panel_alignment.csv` | `make_tables.py` |
| UCM agreement per class | `tables/ucm_kappa_multiclass.csv` | `make_tables.py` |
| UCM terms per class, every entity | `tables/ucm_per_class_multiclass.csv` | `make_tables.py` |
| SK vs. MEL for every backbone (appendix) | `tables/ucm_sk_mel_by_backbone.csv` | `make_tables.py` |
| Panel without E1 (ablation) | `tables/panel_without_E1.csv` | `make_tables.py` |
| Figure 1 | `figures/Figure1.png` | `make_figures.py` |
| Figure 2 | `figures/Figure2_<model>.png` | `make_figures.py` |
| Figure 3 | `figures/Figure3_<model>.png` (final), from `Figure3_baseline_<model>.png` and the selection in `fig3_highlight` | `make_figures.py` |
| Figure 4 | `figures/Figure4_<model>.png` | `make_figures.py` |
| Numbers quoted in the text (mean expert accuracy, panel accuracy, Fleiss' κ, …) | `metrics_summary.json` | `prepare_data.py` |

In the agreement heatmaps (Figures 1a, 2a, 2b), Cohen's κ between labels is in the
**lower** triangle (blue scale) and Spearman ρ between confidences in the **upper**
triangle (warm scale); `tests/test_heatmap_colours.py` checks this. In Table 2, ρ is
the Spearman correlation between each model's confidence and the panel's confidence.

**Which image is number N in Figure 3?** `make_figures.py` also writes
`figures/Figure3_index_map_<model>.csv`, with each number's image name, class, panel
label and confidence, and each entity's UCM state. To look up a few at once:

```bash
python paper/lookup_images.py --settings configs/local.yaml 3 13 14
python paper/lookup_images.py --settings configs/local.yaml ISIC_6634325
```

The numbers are each image's rank (1 = most confident) in the panel-confidence order
of all 200 images; within each class the images keep that order.

**Final Figure 3.** Choose four lesions per class from the baseline and the index map
and list their numbers in the settings, in the column order *both correct, AI only,
panel only, none correct*:

```yaml
paper:
  fig3_highlight:
    NEV: [13, 62, 75, 118]
    SK:  [24, 41, 29, 100]
    BCC: [7, 11, 73, 154]
    MEL: [1, 147, 104, 25]
  fig3_images_dir: <data_multiclass>/test
  fig3_icons_dir: paper/icons
```

The same command then also writes `figures/Figure3_<model>.png` and
`Figure3_selection_<model>.csv` (the chosen lesions and their UCM states). The column
decides each lesion's icons. The script stops if a number is not an image of its row's
class, and warns if the panel state contradicts the column. Without `fig3_highlight`
only the baseline is drawn.

## Intermediate files (`prepare_data.py`)

| File | Content |
|---|---|
| `experts_with_panel.csv` | expert CSV plus `panel_label`, `panel_conf` (binary) and `panel_label_multi`, `panel_conf_multi` |
| `metrics_summary.json` | metrics for each expert, the panel and every model, plus the settings used |
| `grid_{global,local}_{multi,bin}.csv` | 1 = uncertain, per entity (rows) and image (columns); *local* splits within each class |
| `correctness_{multi,bin}.csv` | 1 = correct prediction |
| `ucm_{global,local}_{multi,bin}.csv` | UCM state: 0 TC, 1 FU, 2 FC, 3 TU |
| `agreement_{kappa,spearman}_{multi,bin}.csv` | pairwise Cohen's κ (labels) and Spearman ρ (confidences) between the panel and all models |

In the grids, images are ordered by decreasing panel confidence.

## Code

```
paper/
  prepare_data.py      step 1
  make_tables.py       step 2
  make_figures.py      step 3
  figlib/
    common.py          names, ordering, colours, shared helpers
    prepare.py         panel, metrics, certain/uncertain split, grids, agreement
    tables.py          table builders
    plots_experts.py   Figure 1 panels
    plots_models.py    Figure 2 panels
    plots_ucm.py       Figures 3 and 4 panels
  notebooks/
    resize_images.ipynb   helpers for assembling Figure 3 by hand
```

Metrics (ECE, NLL, Brier) and the expert aggregation rules are imported from the
`uqderma` package, so the paper and the pipeline always use the same definitions.
