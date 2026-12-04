"""Figure 1 panels: the expert panel (agreement, aggregation rules, reliability)."""

import logging

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

from uqderma.evaluation.aggregation import aggregate_expert_panel

from figlib.common import COLOR_PALETTES, EXPERTS, get_bins_for_task

logger = logging.getLogger(__name__)


def plot_expert_kde(df_experts, axes_list):
    """(b) Confidence distributions of correct vs. incorrect panel decisions, one panel per
    aggregation rule (multiclass)."""
    logger.info(" -> Panel aggregation KDEs")
    methods = ["penalized", "mean_prob", "conf_weighted", "majority"]
    titles = ["PC", "MP", "CWP", "MV"]
    label_cols = [f"{e}_label_multi" for e in EXPERTS]
    c_correct = COLOR_PALETTES["Semantic (Good/Bad & UCM)"]["True Certain (TC)"]
    c_incorrect = COLOR_PALETTES["Semantic (Good/Bad & UCM)"]["False Certain (FC)"]

    for i, method in enumerate(methods):
        ax = axes_list[i]
        preds, confs = zip(*df_experts.apply(lambda r: aggregate_expert_panel(r, label_cols, method=method), axis=1))
        confs = np.array(confs, dtype=float)
        is_correct = (pd.Series(preds, index=df_experts.index) == df_experts["Ground_truth_Multiclass"]).values

        kde_kw = dict(ax=ax, fill=True, alpha=0.6, clip=(0, 1), levels=100, bw_adjust=0.5)
        sns.kdeplot(x=confs[is_correct], label="Correct", color=c_correct, **kde_kw)
        sns.kdeplot(x=confs[~is_correct], label="Incorrect", color=c_incorrect, **kde_kw)

        ax.set_title(titles[i], fontweight="bold", fontsize=9, pad=2)
        ax.set_xlim(0, 1.0)
        if i in (2, 3):
            ax.set_xlabel("Confidence", fontsize=9, labelpad=2)
        else:
            ax.set_xlabel("")
            ax.set_xticklabels([])
        if i in (0, 2):
            ax.set_ylabel("Density", fontsize=9, labelpad=2)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
        if i == 0:
            ax.legend(loc="upper right", fontsize=7, borderpad=0.3, labelspacing=0.2)


def plot_expert_agreement_heatmap(df_experts, ax, mode="multi"):
    """(a) Pairwise Cohen's kappa of labels (lower triangle) and Spearman rho of
    confidences (upper triangle) between experts and the panel."""
    logger.info(" -> Expert agreement heatmap")
    suffix = "" if mode == "binary" else "_multi"
    entities = ["Panel"] + EXPERTS
    label_cols = {e: f"{e}_label{suffix}" for e in EXPERTS}
    label_cols["Panel"] = f"panel_label{suffix}"
    conf_cols = {e: f"{e}_conf{suffix}" for e in EXPERTS}
    conf_cols["Panel"] = f"panel_conf{suffix}"

    df_k = pd.DataFrame(index=entities, columns=entities, dtype=float)
    df_s = pd.DataFrame(index=entities, columns=entities, dtype=float)
    for e1 in entities:
        for e2 in entities:
            mask = df_experts[[label_cols[e1], label_cols[e2]]].notna().all(axis=1)
            df_k.loc[e1, e2] = cohen_kappa_score(df_experts.loc[mask, label_cols[e1]], df_experts.loc[mask, label_cols[e2]])
            mask_c = df_experts[[conf_cols[e1], conf_cols[e2]]].notna().all(axis=1)
            df_s.loc[e1, e2] = spearmanr(df_experts.loc[mask_c, conf_cols[e1]], df_experts.loc[mask_c, conf_cols[e2]])[0]

    draw_dual_heatmap(df_k, df_s, ax, colorbars=True)
    ax.set_title("Expert Pairwise Agreement", fontweight="bold", pad=5, fontsize=10)


# Which cells each statistic leaves empty: kappa fills the lower triangle, rho the upper one.
def KAPPA_HIDDEN(df):  # noqa: N802
    return np.triu(np.ones_like(df, dtype=bool), k=0)


def RHO_HIDDEN(df):  # noqa: N802
    return np.tril(np.ones_like(df, dtype=bool), k=0)


def draw_dual_heatmap(df_k, df_s, ax, colorbars=True):
    """Cohen's kappa of the labels in the lower triangle (blue scale) and Spearman rho of
    the confidences in the upper triangle (warm scale). Shared by Figures 1 and 2."""
    cmap_k = LinearSegmentedColormap.from_list("Kappa_Blue", COLOR_PALETTES["Heatmaps (Continuous)"]["Kappa_Blue"])
    cmap_s = LinearSegmentedColormap.from_list("Spearman_Warm", COLOR_PALETTES["Heatmaps (Continuous)"]["Spearman_Warm"])
    common = dict(annot=True, fmt=".2f", ax=ax, linewidths=0.5, linecolor="lightgrey", annot_kws={"size": 8}, vmax=1.0)

    if colorbars:
        divider = make_axes_locatable(ax)
        cax_k = divider.append_axes("right", size="4%", pad=0.28, title=r"$\kappa$")
        cax_s = divider.append_axes("right", size="4%", pad=0.06, title=r"$\rho$")
        kw_k, kw_s = dict(cbar_ax=cax_k), dict(cbar_ax=cax_s)
    else:
        kw_k = kw_s = dict(cbar=False)

    # Kappa (blue) is drawn only below the diagonal, rho (warm) only above it.
    sns.heatmap(df_k.astype(float), mask=KAPPA_HIDDEN(df_k), cmap=cmap_k, vmin=0.43, **common, **kw_k)
    sns.heatmap(df_s.astype(float), mask=RHO_HIDDEN(df_s), cmap=cmap_s, vmin=0.16, **common, **kw_s)

    if colorbars:
        cax_k.tick_params(labelsize=7)
        cax_s.tick_params(labelsize=7)
        cax_k.yaxis.set_ticks_position("left")
        cax_s.yaxis.set_ticks_position("right")
    ax.set_xlabel("")
    ax.set_ylabel("")


def plot_expert_reliability_bars(df_experts, ax, is_binary=False, hide_ylabel=False):
    """(c, d) Accuracy per confidence bin for the panel and each expert."""
    task = "Binary" if is_binary else "Multiclass"
    logger.info(f" -> Expert reliability bars ({task})")
    bins, bin_labels, perfect = get_bins_for_task(is_binary)
    gt_col = "Ground_truth_Binary" if is_binary else "Ground_truth_Multiclass"
    suffix = "" if is_binary else "_multi"

    cat = COLOR_PALETTES["Categorical (UQ Methods & Experts)"]
    colors = [cat["Baseline (Single/Panel)"], cat["MCD / E1"], cat["TTA / E2"],
              cat["Ensemble / E3"], cat["SWAG / E4"], cat["Extra / E5"]]
    x = np.arange(len(bin_labels))
    width = 0.10

    ax.bar(x - 3 * width, perfect, width, label="Perfect Calibration", color="#D9D9D9",
           edgecolor="black", hatch="//", linewidth=0.5)
    for j, (e, color) in enumerate(zip(["Panel"] + EXPERTS, colors)):
        prefix = "panel" if e == "Panel" else e
        conf, label = df_experts[f"{prefix}_conf{suffix}"], df_experts[f"{prefix}_label{suffix}"]
        b = pd.cut(conf, bins=bins, labels=bin_labels, include_lowest=True)
        acc = (label == df_experts[gt_col]).astype(int).groupby(b, observed=False).mean().fillna(0)
        ax.bar(x + (j - 2) * width, acc.values, width, label=e, color=color, edgecolor="black", alpha=0.9, linewidth=0.5)

    style_reliability_axis(ax, bin_labels, f"Expert Reliability ({task})", hide_ylabel)


def style_reliability_axis(ax, bin_labels, title, hide_ylabel):
    ax.set_title(title, fontweight="bold", fontsize=10, pad=3)
    ax.set_xticks(np.arange(len(bin_labels)))
    ax.set_xticklabels(bin_labels, rotation=0, ha="center", rotation_mode="anchor", fontsize=7)
    ax.set_xlabel("Confidence Bin", fontsize=8, labelpad=3)
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    if hide_ylabel:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    else:
        ax.set_ylabel("Accuracy", fontsize=8, labelpad=2)
