"""Figures 3 and 4: the uncertainty confusion matrix (UCM), panel vs. models."""

import logging

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

from figlib.common import CLASSES, get_image_class_mapping, ucm_states

logger = logging.getLogger(__name__)

UCM_LABELS = ["TC", "FU", "TU", "FC"]
UCM_COLORS = ["#1D3557", "#A8DADC", "#FFCDB2", "#9A031E"]  # TC, FU, TU, FC


def ucm_counts(diff_vals, corr_vals):
    """TC/FU/FC/TU counts and percentages from difficulty (1 = uncertain) and correctness flags."""
    total = len(diff_vals)
    tc = int(np.sum((corr_vals == 1) & (diff_vals == 0)))
    fu = int(np.sum((corr_vals == 1) & (diff_vals == 1)))
    fc = int(np.sum((corr_vals == 0) & (diff_vals == 0)))
    tu = int(np.sum((corr_vals == 0) & (diff_vals == 1)))
    pct = (lambda v: v / total) if total else (lambda v: 0.0)
    return {"TC": tc, "FU": fu, "FC": fc, "TU": tu, "Total": total,
            "TC_pct": pct(tc), "FU_pct": pct(fu), "FC_pct": pct(fc), "TU_pct": pct(tu)}


def filter_entities(df, archs=None, methods=None):
    """Keep the panel plus models matching the given backbones/methods (display names)."""
    keep = [i for i in df.index if i == "Panel" or (
        (archs is None or any(a in i for a in archs)) and (methods is None or any(m in i for m in methods)))]
    return df.loc[keep]


# --- Figure 3 (baseline, completed by hand) ------------------------------------

def ucm_index_map(df_diff, df_corr, experts, archs=None, methods=None):
    """Table linking each number on the Figure 3 x-axis to its image.

    The number is the image's rank (1 = most confident) in the panel-confidence order
    of all images; within each class the images keep that order."""
    df_diff = filter_entities(df_diff, archs, methods)
    df_corr = filter_entities(df_corr, archs, methods)
    states = ucm_states(df_diff, df_corr)
    names = {0: "TC", 1: "FU", 2: "FC", 3: "TU"}
    exp = experts.set_index("filename")
    rows = []
    for i, img in enumerate(states.columns):
        row = {"Index": i + 1, "Filename": img,
               "Class": exp.at[img, "Ground_truth_Multiclass"] if img in exp.index else "",
               "Panel_label": exp.at[img, "panel_label_multi"] if img in exp.index else "",
               "Panel_conf": round(float(exp.at[img, "panel_conf_multi"]), 3) if img in exp.index else ""}
        for ent in states.index:
            v = states.at[ent, img]
            row[ent] = names.get(int(v), "") if v == v else ""
        rows.append(row)
    return pd.DataFrame(rows)


def plot_ucm_strip(df_diff, df_corr, experts, out_path, archs=None, methods=None, font_scale=1.0,
                   figsize=(18, 8.5), dpi=300):
    """Unrolled UCM: one coloured cell per image and entity, images ordered by panel
    confidence (as in the grid CSVs) and split by class. ``figsize`` is in inches
    (original: 36 x 17); ``font_scale`` enlarges all text (1.0 = the original sizes)."""
    logger.info(f" -> Unrolled UCM strip: {out_path}")
    df_diff = filter_entities(df_diff, archs, methods)
    df_corr = filter_entities(df_corr, archs, methods)
    states = ucm_states(df_diff, df_corr)

    image_cols = states.columns.tolist()
    global_idx = {c: str(i + 1) for i, c in enumerate(image_cols)}
    img_class = get_image_class_mapping(experts)

    # Panel first, one empty separator row, then the models
    panel = states.loc[["Panel"]]
    gap = pd.DataFrame(np.nan, index=[" "], columns=image_cols)
    table = pd.concat([panel, gap, states.drop(index="Panel")])

    cmap = ListedColormap(["#1D3557", "#A8DADC", "#9A031E", "#FFCDB2"])  # codes 0 TC, 1 FU, 2 FC, 3 TU
    cmap.set_bad("white")
    legend = [mpatches.Patch(color="#1D3557", label="True Certain"),
              mpatches.Patch(color="#A8DADC", label="False Uncertain"),
              mpatches.Patch(color="#9A031E", label="False Certain"),
              mpatches.Patch(color="#FFCDB2", label="True Uncertain")]

    fig, axes = plt.subplots(len(CLASSES), 1, figsize=tuple(figsize))
    fs = font_scale
    fig.suptitle("Uncertainty Confusion Matrix", fontsize=18 * fs, fontweight="bold", y=0.98)
    for ax, cls in zip(axes, CLASSES):
        cols = [c for c in image_cols if img_class.get(c) == cls]
        sns.heatmap(table[cols].astype(float), ax=ax, cmap=cmap, cbar=False, vmin=0, vmax=3,
                    square=True, linewidths=0.5, linecolor="white")
        ax.set_facecolor("white")
        ax.axhline(y=1, color="white", linewidth=3, zorder=5)
        ax.set_title(cls, fontweight="bold", pad=10, fontsize=16 * fs)
        ax.set_xticks(np.arange(0.5, len(cols), 1))
        ax.set_xticklabels([global_idx[c] for c in cols], rotation=90, fontsize=10 * fs)
        ax.tick_params(axis="y", labelsize=10 * fs)

    axes[-1].legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=4,
                    frameon=False, fontsize=12 * fs)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close()

# --- Figure 4 -------------------------------------------------------------------

def plot_ucm_class_barchart(df_diff, df_corr, axes, target_model, experts,
                            class_keys=("N", "SK", "BCC", "M"), display_labels=("NEV", "SK", "BCC", "MEL"),
                            is_binary=False):
    """(a) Share of TC/FU/TU/FC per class, for the panel and the single model."""
    logger.info(f" -> UCM class bar charts: Panel vs {target_model}")
    model = f"{target_model} (SingleModel)"
    for ent in ("Panel", model):
        if ent not in df_diff.index:
            raise ValueError(f"Entity '{ent}' not found in the grids.")
    img_class = get_image_class_mapping(experts, is_binary)

    for i, (entity, ax) in enumerate(zip(("Panel", model), axes)):
        shares = {k: [] for k in UCM_LABELS}
        for cls in class_keys:
            cols = [c for c in df_diff.columns if img_class.get(c) == cls]
            q = ucm_counts(df_diff.loc[entity, cols].astype(float).values, df_corr.loc[entity, cols].astype(float).values)
            for k in UCM_LABELS:
                shares[k].append(q[f"{k}_pct"] * 100)

        x = np.arange(len(class_keys))
        bottom = np.zeros(len(class_keys))
        for k, color in zip(UCM_LABELS, UCM_COLORS):
            ax.bar(x, shares[k], bottom=bottom, color=color, edgecolor="white", label=k if i == 0 else "")
            for j, v in enumerate(shares[k]):
                if v > 4:
                    ax.text(j, bottom[j] + v / 2, f"{v:.0f}%", ha="center", va="center",
                            color="white" if k in ("TC", "FC") else "black", fontsize=9)
            bottom += np.array(shares[k])

        ax.set_xticks(x)
        ax.set_xticklabels(display_labels, fontsize=9)
        ax.set_ylim(0, 100)
        if i == 0:
            ax.set_ylabel("Percentage of Cases (%)", fontweight="bold", fontsize=9)
            ax.set_xlabel("Panel", fontweight="bold", fontsize=10, labelpad=8)
        else:
            ax.set_ylabel("")
            ax.set_yticklabels([])
            ax.set_xlabel(target_model, fontweight="bold", fontsize=10, labelpad=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)


def plot_ucm_contingency_heatmap(df_diff, df_corr, ax, target_model):
    """(b) Percentage of images in each (panel UCM state, model UCM state) pair."""
    logger.info(f" -> UCM contingency map: Panel vs {target_model}")
    model = f"{target_model} (SingleModel)"
    cols = df_diff.columns.tolist()

    def state(diff, corr):  # index into UCM_LABELS
        certain, correct = diff == 0, corr == 1
        return 0 if certain and correct else 1 if correct else 2 if not certain else 3

    matrix = np.zeros((4, 4))
    for c in cols:
        p = state(float(df_diff.loc["Panel", c]), float(df_corr.loc["Panel", c]))
        m = state(float(df_diff.loc[model, c]), float(df_corr.loc[model, c]))
        matrix[p, m] += 1
    matrix = matrix / len(cols) * 100

    y_labels = [f"{s} ({v:.1f}%)" for s, v in zip(UCM_LABELS, matrix.sum(axis=1))]
    x_labels = [f"{s}\n({v:.1f}%)" for s, v in zip(UCM_LABELS, matrix.sum(axis=0))]
    annot = np.array([[f"{v:.1f}%" if v > 0 else "" for v in row] for row in matrix])
    cmap = sns.blend_palette(["white", "#E0E0E0", "#9E9E9E", "#424242", "#111111"], as_cmap=True)

    cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.125)
    sns.heatmap(matrix, annot=annot, fmt="", cmap=cmap, ax=ax, cbar_ax=cax, vmin=0, vmax=matrix.max(),
                annot_kws={"weight": "bold", "size": 10}, xticklabels=x_labels, yticklabels=y_labels,
                linewidths=1, linecolor="white")
    ax.set_title("Contingency map of UCM terms", fontweight="bold", fontsize=12, pad=8)
    ax.set_xlabel(f"{target_model} Status", fontweight="bold", fontsize=10, labelpad=10)
    ax.set_ylabel("Panel Status", fontweight="bold", fontsize=10, labelpad=10)
