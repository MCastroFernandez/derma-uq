"""Figure 2 panels: the CNN backbones and UQ methods."""

import logging
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from figlib.common import (COLOR_PALETTES, METHOD_MAP, REVERSE_ARCH_MAP, UQ_METHODS, get_bins_for_task,
                           strip_ext)
from figlib.plots_experts import draw_dual_heatmap, style_reliability_axis

logger = logging.getLogger(__name__)


def _read_prediction(pred_dir, task, arch_acronym, method):
    arch = REVERSE_ARCH_MAP.get(arch_acronym, arch_acronym)
    path = os.path.join(pred_dir, f"{task}_{arch}_{method}_raw.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing prediction file {path}")
    df = pd.read_csv(path)
    df["filename"] = strip_ext(df["filename"])
    return df.sort_values("filename")


def plot_baseline_agreement_heatmap(df_k, df_s, ax):
    """(a) Pairwise agreement between the panel and the single-model baselines."""
    logger.info(" -> Baseline model agreement heatmap")
    cols = ["Panel"] + [c for c in df_k.columns if "(SingleModel)" in c]
    draw_dual_heatmap(df_k.loc[cols, cols], df_s.loc[cols, cols], ax, colorbars=False)
    ticks = [c.replace(" (SingleModel)", "") for c in cols]
    ax.set_title("Model Pairwise Agreement (Baselines)", fontweight="bold", pad=5, fontsize=10)
    ax.set_xticklabels(ticks, fontsize=8, rotation=0, ha="center")
    ax.set_yticklabels(ticks, fontsize=8)


def plot_uq_agreement_heatmap(pred_dir, ax, target_model, task="multiclass"):
    """(b) Pairwise agreement between the UQ methods applied to one backbone."""
    logger.info(f" -> UQ method agreement heatmap for {target_model}")
    preds, confs = {}, {}
    for method in UQ_METHODS:
        df = _read_prediction(pred_dir, task, target_model, method)
        name = METHOD_MAP.get(method, method)
        preds[name], confs[name] = df["prediction"].values, df["confidence"].values

    names = list(preds)
    df_k = pd.DataFrame(index=names, columns=names, dtype=float)
    df_s = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            df_k.loc[a, b] = cohen_kappa_score(preds[a], preds[b])
            df_s.loc[a, b] = spearmanr(confs[a], confs[b])[0]

    draw_dual_heatmap(df_k, df_s, ax, colorbars=True)
    ax.set_title(f"{target_model} UQ Method Agreement", fontweight="bold", pad=5, fontsize=10)
    ax.set_xticklabels(names, fontsize=8, rotation=0, ha="center")
    ax.set_yticklabels(names, fontsize=8)


def plot_model_reliability_bars(pred_dir, experts, ax, target_model, is_binary=False, hide_ylabel=False):
    """(c, d) Accuracy per confidence bin for each UQ method on one backbone."""
    task_name = "Binary" if is_binary else "Multiclass"
    logger.info(f" -> {target_model} reliability bars ({task_name})")
    bins, bin_labels, perfect = get_bins_for_task(is_binary)
    gt_col = "Ground_truth_Binary" if is_binary else "Ground_truth_Multiclass"
    task = "binary" if is_binary else "multiclass"

    cat = COLOR_PALETTES["Categorical (UQ Methods & Experts)"]
    colors = [cat["Baseline (Single/Panel)"], cat["MCD / E1"], cat["TTA / E2"], cat["Ensemble / E3"], cat["SWAG / E4"]]
    x = np.arange(len(bin_labels))
    width = 0.12

    ax.bar(x - 2.5 * width, perfect, width, label="Perfect Calibration", color="#D9D9D9",
           edgecolor="black", hatch="//", linewidth=0.5)
    for j, (method, color) in enumerate(zip(UQ_METHODS, colors)):
        df = _read_prediction(pred_dir, task, target_model, method).merge(experts[["filename", gt_col]], on="filename")
        b = pd.cut(df["confidence"], bins=bins, labels=bin_labels, include_lowest=True)
        acc = (df["prediction"] == df[gt_col]).astype(int).groupby(b, observed=False).mean().fillna(0)
        ax.bar(x + (j - 1.5) * width, acc.values, width, label=METHOD_MAP.get(method, method),
               color=color, edgecolor="black", alpha=0.9, linewidth=0.5)

    style_reliability_axis(ax, bin_labels, f"{target_model} Reliability ({task_name})", hide_ylabel)
