"""Compare saved predictions with the expert panel and write tables + plots.

Reads ``<id>_<method>_{raw,calibrated}.csv`` from the config's prediction_dir and
writes to ``<outdir>/{raw,calibrated}/<id>_<method>/``.

    python scripts/evaluate.py --config <inference config> --expert clinical_expert_data.csv --outdir results/
"""

import argparse
import json
import os

import pandas as pd

from uqderma.evaluation import generate_comprehensive_evaluation

_EXT = r"\.[a-zA-Z]{3,4}$"


def prep_dataframe(preds_df, expert_df, model_identifier, is_multiclass):
    """Join predictions with expert data on filename and set ``ground_truth``."""
    preds_df["filename"] = preds_df["filename"].astype(str).str.replace(_EXT, "", regex=True)

    if expert_df is not None:
        # The expert file's ground truth takes precedence over the dataset folder label
        preds_df = preds_df.drop(columns=["ground_truth"], errors="ignore")
        merged = pd.merge(preds_df, expert_df, on="filename", how="inner")
    else:
        merged = preds_df.copy()

    if merged.empty:
        return None

    gt_col = None
    if expert_df is not None:
        if is_multiclass and "Ground_truth_Multiclass" in merged.columns:
            gt_col = "Ground_truth_Multiclass"
        elif not is_multiclass and "Ground_truth_Binary" in merged.columns:
            gt_col = "Ground_truth_Binary"
    if gt_col is None:
        gt_col = next((c for c in merged.columns
                       if "ground_truth" in c.lower() or "panel_label" in c.lower()), None)
    if gt_col:
        merged["ground_truth"] = merged[gt_col].astype(str).str.strip().str.upper()

    merged[f"{model_identifier}_label"] = merged["prediction"].astype(str).str.strip().str.upper()
    merged[f"{model_identifier}_conf"] = merged["confidence"]
    return merged


def load_expert_data(path):
    if path and os.path.exists(path):
        df = pd.read_csv(path)
        df["filename"] = df["filename"].astype(str).str.replace(_EXT, "", regex=True)
        print("EXPERT MODE: expert CSV loaded.")
        return df
    print("AI-ONLY MODE: no expert data provided.")
    return None


def expert_view(master_expert_df, is_multiclass):
    """Expert dataframe for this task, and the list of expert prefixes (E1, E2, ..., panel).

    For the multiclass task, ``*_label_multi`` / ``*_conf_multi`` columns replace
    the binary ``*_label`` / ``*_conf`` ones.
    """
    if master_expert_df is None:
        return None, []
    df = master_expert_df.copy()
    if is_multiclass:
        for c in df.columns:
            if c.endswith("_label_multi") or c.endswith("_conf_multi"):
                df[c.replace("_multi", "")] = df[c]
    prefixes = [c.replace("_label", "") for c in df.columns
                if c.endswith("_label") and (c.startswith("E") or c == "panel")]
    return df, prefixes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--expert", default=None, help="CSV with expert labels/confidences")
    parser.add_argument("--outdir", default="final_expert_results")
    parser.add_argument("--output_mode", choices=["raw", "calibrated", "both"], default="both")
    parser.add_argument("--panel_method", default="conf_weighted",
                        choices=["conf_weighted", "majority", "penalized", "mean_prob"],
                        help="Expert aggregation rule for the panel (paper: conf_weighted)")
    args = parser.parse_args(argv)

    with open(args.config, "r") as f:
        configs = json.load(f)
    master_expert_df = load_expert_data(args.expert)

    for cfg in configs:
        pred_dir = cfg.get("prediction_dir", "predictions")
        is_multiclass = cfg.get("num_classes", 2) > 2
        expert_df, expert_prefixes = expert_view(master_expert_df, is_multiclass)

        modes = ["raw", "calibrated"] if args.output_mode == "both" else [args.output_mode]
        for method in cfg.get("method_list", []):
            model_id = f"{cfg.get('id', 'Unknown_Exp')}_{method}"
            for mode in modes:
                pred_path = os.path.join(pred_dir, f"{model_id}_{mode}.csv")
                if not os.path.exists(pred_path):
                    continue
                df = prep_dataframe(pd.read_csv(pred_path), expert_df, model_id, is_multiclass)
                if df is None:
                    print(f"WARNING: no overlap between {pred_path} and the expert data.")
                    continue
                out = os.path.join(args.outdir, mode, model_id)
                os.makedirs(out, exist_ok=True)
                generate_comprehensive_evaluation(df, [model_id], expert_prefixes, out,
                                                  num_classes=cfg.get("num_classes", 2),
                                                  panel_method=args.panel_method)


if __name__ == "__main__":
    main()
