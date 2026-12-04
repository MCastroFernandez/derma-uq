"""Step 1 of 3 for the paper: compute everything the figures and tables need.

Reads the prediction CSVs written by the results pipeline (scripts/run_inference.py)
and the expert annotations, and writes to <paper_dir>:

    experts_with_panel.csv        expert CSV + panel label/confidence columns
    metrics_summary.json          per-expert, panel and per-model metrics
    grid_global_{multi,bin}.csv   difficulty flags (1 = uncertain), one row per entity
    grid_local_{multi,bin}.csv    the same, split within each class
    correctness_{multi,bin}.csv   1 = correct prediction
    ucm_{global,local}_{multi,bin}.csv   UCM codes (0 TC, 1 FU, 2 FC, 3 TU)
    agreement_{kappa,spearman}_{multi,bin}.csv   pairwise agreement: panel + all models

Image columns in the grids are ordered by decreasing panel confidence.

    python paper/prepare_data.py --settings configs/local.yaml
"""

import argparse
import glob
import json
import logging
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from figlib.common import EXPERTS, strip_ext  # noqa: E402
from figlib.prepare import (TASKS, add_panel_columns, agreement_matrices, build_grid,  # noqa: E402
                            calculate_metrics, fleiss_kappa, get_difficulty_flags, leave_one_out_alignment,
                            model_entity_name, ucm_grid)
from uqderma.config import load_settings  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

SHORT = {"binary": "bin", "multiclass": "multi"}


def load_predictions(pred_dir):
    """{(task, arch, method): DataFrame} for every <task>_<arch>_<method>_raw.csv."""
    preds = {}
    for path in sorted(glob.glob(os.path.join(pred_dir, "*_raw.csv"))):
        task, arch, method = os.path.basename(path)[:-len("_raw.csv")].split("_", 2)
        df = pd.read_csv(path)
        df["filename"] = strip_ext(df["filename"])
        df["is_correct"] = (df["prediction"] == df["ground_truth"]).astype(int)
        preds[(task, arch, method)] = df
    if not preds:
        raise FileNotFoundError(f"No *_raw.csv prediction files in {pred_dir}")
    logger.info(f"Loaded {len(preds)} prediction files from {pred_dir}")
    return preds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", default="configs/default.yaml")
    args = parser.parse_args(argv)

    settings = load_settings(args.settings)
    paths, cfg = settings["paths"], settings["paper"]
    out_dir = paths["paper_dir"]
    os.makedirs(out_dir, exist_ok=True)
    diff_kw = dict(method=cfg["difficulty_method"], coverage=cfg["coverage"])
    logger.info(f"Panel: {cfg['panel_method']} | difficulty: {cfg['difficulty_method']}"
                + (f" ({cfg['coverage']:.0%} coverage)" if cfg["difficulty_method"] == "coverage" else ""))

    # --- Experts and panel ---------------------------------------------------
    experts = pd.read_csv(paths["expert_data_file"])
    experts["filename"] = strip_ext(experts["filename"])
    experts = add_panel_columns(experts, cfg["panel_method"])
    experts.to_csv(os.path.join(out_dir, "experts_with_panel.csv"), index=False)

    metrics = {"Experts": {"binary": {}, "multiclass": {}}, "Models": {"binary": {}, "multiclass": {}}, "settings": cfg}
    preds = load_predictions(paths["predictions_dir"])

    for task, t in TASKS.items():
        sfx, gt, n_cls, short = t["suffix"], t["gt"], t["n_classes"], SHORT[task]
        is_bin = task == "binary"
        exp_m = metrics["Experts"][task]

        # Individual experts
        for e in EXPERTS:
            if f"{e}_label{sfx}" in experts.columns:
                exp_m[e] = calculate_metrics(experts[gt], experts[f"{e}_label{sfx}"], n_classes=n_cls, is_binary=is_bin)
                exp_m[e]["Mean_Conf"] = experts[f"{e}_conf{sfx}"].mean()
        individual = [m["Accuracy"] for k, m in exp_m.items() if k in EXPERTS]
        exp_m["Mean_Expert_Accuracy"] = float(np.mean(individual))
        exp_m["Fleiss_Kappa"] = fleiss_kappa(experts[[f"{e}_label{sfx}" for e in EXPERTS if f"{e}_label{sfx}" in experts]])
        exp_m["Leave_one_out"] = leave_one_out_alignment(experts, sfx, cfg["panel_method"])

        # Panel
        p_lab, p_conf = f"panel_label{sfx}", f"panel_conf{sfx}"
        experts[f"panel_correct{sfx}"] = (experts[p_lab] == experts[gt]).astype(int)
        hard_g = get_difficulty_flags(experts, p_conf, f"panel_correct{sfx}", **diff_kw)
        hard_l = get_difficulty_flags(experts, p_conf, f"panel_correct{sfx}", group_col=gt, **diff_kw)
        exp_m["Panel"] = calculate_metrics(experts[gt], experts[p_lab], conf=experts[p_conf], n_classes=n_cls, is_binary=is_bin)
        exp_m["Panel"]["Mean_Conf"] = experts[p_conf].mean()
        exp_m["Panel"]["Acc_Certain"] = calculate_metrics(experts[gt], experts[p_lab], mask=(hard_g == 0),
                                                          n_classes=n_cls, is_binary=is_bin)["Accuracy"]

        order = experts.sort_values(by=[p_conf, f"panel_correct{sfx}", "filename"],
                                    ascending=[False, False, True])["filename"].tolist()
        panel_maps = {
            "global": dict(zip(experts["filename"], hard_g)),
            "local": dict(zip(experts["filename"], hard_l)),
            "correct": dict(zip(experts["filename"], experts[f"panel_correct{sfx}"])),
        }

        # Models
        rows = {"global": [], "local": [], "correct": []}
        agree = {"Panel": experts[["filename", p_lab, p_conf]].set_axis(["filename", "label", "conf"], axis=1)}
        for (p_task, arch, method), df in preds.items():
            if p_task != task:
                continue
            name = f"{arch}_{method}"
            m = calculate_metrics(df["ground_truth"], df["prediction"], conf=df["confidence"], n_classes=n_cls, is_binary=is_bin)
            m["Mean_Conf"] = df["confidence"].mean()
            df = df.copy()
            df["hard_g"] = get_difficulty_flags(df, "confidence", "is_correct", **diff_kw)
            df["hard_l"] = get_difficulty_flags(df, "confidence", "is_correct", group_col="ground_truth", **diff_kw)
            m["Acc_Certain"] = calculate_metrics(df["ground_truth"], df["prediction"], mask=(df["hard_g"] == 0),
                                                 n_classes=n_cls, is_binary=is_bin)["Accuracy"]
            merged = df.merge(experts[["filename", p_lab, p_conf]], on="filename")
            m["Kappa_vs_Panel"] = cohen_kappa_score(merged["prediction"], merged[p_lab])
            m["Rho_vs_Panel"] = merged["confidence"].corr(merged[p_conf], method="spearman")
            metrics["Models"][task][name] = m

            base = {"Entity": name, "Arch": arch, "Method": method}
            for key, col in (("global", "hard_g"), ("local", "hard_l"), ("correct", "is_correct")):
                values = dict(zip(df["filename"], df[col]))
                rows[key].append({**base, **{img: values.get(img, np.nan) for img in order}})
            agree[model_entity_name(arch, method)] = df[["filename", "prediction", "confidence"]].set_axis(
                ["filename", "label", "conf"], axis=1)

        if not rows["correct"]:
            logger.warning(f"No {task} predictions found; skipping its grids.")
            continue

        grids = {k: build_grid(rows[k], panel_maps[k], order) for k in rows}
        grids["global"].to_csv(os.path.join(out_dir, f"grid_global_{short}.csv"), index=False)
        grids["local"].to_csv(os.path.join(out_dir, f"grid_local_{short}.csv"), index=False)
        grids["correct"].to_csv(os.path.join(out_dir, f"correctness_{short}.csv"), index=False)
        for scope in ("global", "local"):
            ucm_grid(grids[scope], grids["correct"]).to_csv(os.path.join(out_dir, f"ucm_{scope}_{short}.csv"), index=False)

        df_k, df_s = agreement_matrices(agree)
        df_k.to_csv(os.path.join(out_dir, f"agreement_kappa_{short}.csv"))
        df_s.to_csv(os.path.join(out_dir, f"agreement_spearman_{short}.csv"))
        logger.info(f"{task}: {len(rows['correct'])} models, {len(order)} images")

    with open(os.path.join(out_dir, "metrics_summary.json"), "w") as f:
        json.dump(metrics, f, indent=4, default=float)
    logger.info(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
