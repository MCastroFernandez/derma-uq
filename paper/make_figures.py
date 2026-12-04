"""Step 3 of 3 for the paper: draw the figures (PNG, 600 dpi) to <paper_dir>/figures/.

    Figure1.png                    expert panel: agreement, aggregation rules, reliability
    Figure2_<model>.png            backbones and UQ methods: agreement and reliability
    Figure3_baseline_<model>.png   unrolled UCM strip, to choose the lesions to show
    Figure3_index_map_<model>.csv  image behind each number on the Figure 3 x-axis
    Figure3_<model>.png            final Figure 3: strip + selected lesions, thumbnails and icons
                                   (only when paper.fig3_highlight is set)
    Figure3_selection_<model>.csv  the selected lesions with their UCM states
    Figure4_<model>.png            UCM per class and panel vs. model contingency map

<model> is paper.target_model in the settings (EN-B4, RN-50, DN-201 or IV3).
Run paper/prepare_data.py first.

    python paper/make_figures.py --settings configs/local.yaml
    python paper/make_figures.py --settings configs/local.yaml --figures 2 --model RN-50
"""

import argparse
import logging
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from figlib.common import STYLE_CONFIG, load_grids  # noqa: E402
from figlib.plots_experts import (plot_expert_agreement_heatmap, plot_expert_kde,  # noqa: E402
                                  plot_expert_reliability_bars)
from figlib.plots_models import (plot_baseline_agreement_heatmap, plot_model_reliability_bars,  # noqa: E402
                                 plot_uq_agreement_heatmap)
from figlib.plots_fig3 import plot_ucm_figure3  # noqa: E402
from figlib.plots_ucm import (plot_ucm_class_barchart, plot_ucm_contingency_heatmap, plot_ucm_strip,  # noqa: E402
                              ucm_index_map)
from uqderma.config import load_settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


def _shared_legend(fig, ax_with_handles, axes_to_clear, y, ncol):
    for ax in axes_to_clear:
        if ax.get_legend():
            ax.get_legend().remove()
    handles, labels = ax_with_handles.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol, frameon=False, fontsize=8)


def _save(fig_path):
    plt.savefig(fig_path, dpi=600, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved {fig_path}")


def figure_1(experts, out_dir):
    logger.info("Figure 1")
    fig = plt.figure(figsize=(7.08, 5.5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.3, 1], figure=fig)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1.4, 1], wspace=0.20)
    gs_kde = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=gs_top[1], hspace=0.26, wspace=0.17)
    ax_kde = [fig.add_subplot(gs_kde[r, c]) for r in (0, 1) for c in (0, 1)]
    ax_heat = fig.add_subplot(gs_top[0])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1, 1.95], wspace=0.08)
    ax_bin, ax_multi = fig.add_subplot(gs_bot[0]), fig.add_subplot(gs_bot[1])

    plot_expert_agreement_heatmap(experts, ax_heat, mode="multi")
    plot_expert_kde(experts, ax_kde)
    plot_expert_reliability_bars(experts, ax_bin, is_binary=True)
    plot_expert_reliability_bars(experts, ax_multi, is_binary=False, hide_ylabel=True)
    _shared_legend(fig, ax_multi, [ax_bin, ax_multi], y=0.01, ncol=7)

    for x, y, s in ((0.10, 0.995, "(a)"), (0.58, 0.99, "(b)"), (0.055, 0.455, "(c)"), (0.52, 0.455, "(d)")):
        fig.text(x, y, s, ha="left", fontsize=10, fontweight="bold")
    plt.subplots_adjust(top=0.98, bottom=0.12, left=0.05, right=0.98, hspace=0.32)
    _save(os.path.join(out_dir, "Figure1.png"))


def figure_2(experts, data_dir, pred_dir, out_dir, model):
    logger.info(f"Figure 2 ({model})")
    df_k = pd.read_csv(os.path.join(data_dir, "agreement_kappa_multi.csv"), index_col=0)
    df_s = pd.read_csv(os.path.join(data_dir, "agreement_spearman_multi.csv"), index_col=0)

    fig = plt.figure(figsize=(7.08, 5.5))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1.25, 1], figure=fig)
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[1, 1.225], wspace=0.275)
    ax_base, ax_uq = fig.add_subplot(gs_top[0]), fig.add_subplot(gs_top[1])
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1, 1.95], wspace=0.05)
    ax_bin, ax_multi = fig.add_subplot(gs_bot[0]), fig.add_subplot(gs_bot[1])

    plot_baseline_agreement_heatmap(df_k, df_s, ax_base)
    plot_uq_agreement_heatmap(pred_dir, ax_uq, model, task="multiclass")
    plot_model_reliability_bars(pred_dir, experts, ax_bin, model, is_binary=True)
    plot_model_reliability_bars(pred_dir, experts, ax_multi, model, is_binary=False, hide_ylabel=True)
    _shared_legend(fig, ax_multi, [ax_bin, ax_multi], y=0.00, ncol=6)

    for x, y, s in ((-0.005, 0.995, "(a)"), (0.54, 0.995, "(b)"), (0.02, 0.465, "(c)"), (0.505, 0.465, "(d)")):
        fig.text(x, y, s, ha="left", fontsize=10, fontweight="bold")
    plt.subplots_adjust(top=0.98, bottom=0.12, left=0.01, right=0.99, hspace=0.275, wspace=0.01)
    _save(os.path.join(out_dir, f"Figure2_{model}.png"))


def figure_3_baseline(experts, data_dir, out_dir, model, font_scale=1.0, figsize=(18, 8.5)):
    logger.info(f"Figure 3 baseline ({model})")
    df_diff, df_corr = load_grids(data_dir, "grid_global_multi.csv", "correctness_multi.csv")
    kw = dict(archs=[model], methods=["SingleModel", "Ensemble", "SWAG"])
    plot_ucm_strip(df_diff, df_corr, experts, os.path.join(out_dir, f"Figure3_baseline_{model}.png"),
                   font_scale=font_scale, figsize=figsize, **kw)
    # Which image is behind each number on the x-axis
    index_csv = os.path.join(out_dir, f"Figure3_index_map_{model}.csv")
    ucm_index_map(df_diff, df_corr, experts, **kw).to_csv(index_csv, index=False)
    logger.info(f"Saved {index_csv}")


def figure_3_final(experts, data_dir, out_dir, model, paper):
    """Final Figure 3. Needs paper.fig3_highlight (the matrix of numbers) and fig3_images_dir."""
    if not paper.get("fig3_highlight"):
        logger.warning("Final Figure 3 skipped: paper.fig3_highlight (the matrix of numbers) is not set. "
                       "Choose them from the baseline figure and its index map.")
        return
    images_dir = paper.get("fig3_images_dir")
    if not images_dir or not os.path.isdir(images_dir):
        raise FileNotFoundError(f"paper.fig3_images_dir not found: {images_dir}")
    logger.info(f"Figure 3 final ({model})")
    df_diff, df_corr = load_grids(data_dir, "grid_global_multi.csv", "correctness_multi.csv")
    sel = plot_ucm_figure3(df_diff, df_corr, experts, os.path.join(out_dir, f"Figure3_{model}.png"),
                           highlight=paper["fig3_highlight"], images_dir=images_dir,
                           icons_dir=paper.get("fig3_icons_dir"), icon_files=paper.get("fig3_icons"),
                           archs=[model], methods=["SingleModel", "Ensemble", "SWAG"],
                           width=paper.get("fig3_final_width", 12),
                           thumb_px=paper.get("fig3_thumb_px", 300),
                           icon_scale=paper.get("fig3_icon_scale", 1.0))
    sel_csv = os.path.join(out_dir, f"Figure3_selection_{model}.csv")
    sel.to_csv(sel_csv, index=False)
    logger.info(f"Saved {sel_csv}")


def figure_4(experts, data_dir, out_dir, model):
    logger.info(f"Figure 4 ({model})")
    df_diff, df_corr = load_grids(data_dir, "grid_global_multi.csv", "correctness_multi.csv")

    fig = plt.figure(figsize=(9.0, 4.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.1, 1], figure=fig, wspace=0.30)
    gs_left = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.1)
    ax_panel, ax_model = fig.add_subplot(gs_left[0]), fig.add_subplot(gs_left[1])
    ax_heat = fig.add_subplot(gs[1])

    plot_ucm_class_barchart(df_diff, df_corr, [ax_panel, ax_model], model, experts)
    plot_ucm_contingency_heatmap(df_diff, df_corr, ax_heat, model)

    fig.text(0.26, 0.88, "(a) Certainty vs Correctness (per class)", ha="center", fontsize=12, fontweight="bold")
    fig.text(0.58, 0.88, "(b)", ha="left", fontsize=12, fontweight="bold")
    handles, labels = ax_panel.get_legend_handles_labels()
    ax_model.legend(handles, labels, loc="center left", bbox_to_anchor=(0.94, 0.5), ncol=1, frameon=False,
                    fontsize=9, handlelength=0.6, handleheight=2.5, handletextpad=0.7, labelspacing=1.5)
    plt.subplots_adjust(top=0.85, bottom=0.12, left=0.05, right=0.95, wspace=0.1)
    _save(os.path.join(out_dir, f"Figure4_{model}.png"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default="configs/default.yaml")
    parser.add_argument("--figures", nargs="+", default=["1", "2", "3", "4"], choices=["1", "2", "3", "4"])
    parser.add_argument("--model", default=None, help="Backbone for Figs. 2-4 (default: paper.target_model)")
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    paths = settings["paths"]
    data_dir = paths["paper_dir"]
    out_dir = os.path.join(data_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)
    model = args.model or settings["paper"]["target_model"]

    plt.rcParams.update(STYLE_CONFIG)
    experts = pd.read_csv(os.path.join(data_dir, "experts_with_panel.csv"))

    if "1" in args.figures:
        figure_1(experts, out_dir)
    if "2" in args.figures:
        figure_2(experts, data_dir, paths["predictions_dir"], out_dir, model)
    if "3" in args.figures:
        figure_3_baseline(experts, data_dir, out_dir, model, settings["paper"].get("fig3_font_scale", 1.0),
                          settings["paper"].get("fig3_size", [18, 8.5]))
        figure_3_final(experts, data_dir, out_dir, model, settings["paper"])
    if "4" in args.figures:
        figure_4(experts, data_dir, out_dir, model)


if __name__ == "__main__":
    main()
