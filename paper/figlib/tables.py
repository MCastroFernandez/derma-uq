"""Builders for the paper's tables. All inputs come from paper/prepare_data.py outputs."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from uqderma.evaluation.aggregation import aggregate_expert_panel
from uqderma.evaluation.metrics import calculate_multi_bin_ece

from figlib.common import (ARCH_MAP, ARCH_PRIORITY, BIN_CLASSES, CLASSES, EXPERTS, METHOD_MAP,
                           METHOD_PRIORITY, get_image_class_mapping, ucm_states)

AGGREGATION_METHODS = {
    "conf_weighted": "Confidence-weighted plurality (CWP)",
    "majority": "Majority voting (MV)",
    "penalized": "Penalized consensus (PC)",
    "mean_prob": "Mean probability (MP)",
}


def pct(val):
    return f"{val * 100:.2f}%"


def num(val):
    return f"{val:.3f}" if not pd.isna(val) else ""


def panel_aggregation_table(experts: pd.DataFrame) -> pd.DataFrame:
    """Accuracy, F1, calibration and under/overconfidence of each panel aggregation rule.

    Calibration is measured on correctness: confidence is the panel's confidence in its
    own label, compared with whether that label is right.
    """
    rows = []
    for task, sfx, gt, pos in (("Binary", "", "Ground_truth_Binary", "M"),
                               ("Multiclass", "_multi", "Ground_truth_Multiclass", None)):
        label_cols = [f"{e}_label{sfx}" for e in EXPERTS]
        y_true = experts[gt]
        for method, name in AGGREGATION_METHODS.items():
            preds, confs = zip(*experts.apply(lambda r: aggregate_expert_panel(r, label_cols, method=method), axis=1))
            preds, confs = pd.Series(preds, index=experts.index), np.array(confs, dtype=float)
            correct = (y_true == preds).values

            f1 = (f1_score(y_true, preds, pos_label=pos, average="binary") if pos
                  else f1_score(y_true, preds, average="macro"))
            brier = float(np.mean((confs - correct) ** 2))
            under = (confs[correct] < 0.5).mean() if correct.any() else 0.0
            over = (confs[~correct] > 0.5).mean() if (~correct).any() else 0.0
            rows.append({
                "Task": task, "Method": name, "Accuracy": pct(accuracy_score(y_true, preds)),
                "F1-Score": pct(f1), "Brier": num(brier), "ECE": num(calculate_multi_bin_ece(correct.astype(int), confs)),
                "Underconf. ratio": pct(under), "Overconf. ratio": pct(over),
            })
    return pd.DataFrame(rows)


def model_tables(metrics: dict):
    """Performance and calibration tables (binary, multiclass, and side by side)."""
    perf = {"bin": [], "multi": [], "comb": []}
    calib = {"bin": [], "multi": [], "comb": []}

    for name, multi in metrics["Models"]["multiclass"].items():
        arch, method = name.split("_", 1)
        binm = metrics["Models"]["binary"].get(name, {})
        base = {"Architecture": arch, "Method": method}

        p_bin = {"Bin_Acc": pct(binm.get("Accuracy", np.nan)), "Bin_F1": pct(binm.get("F1-Score", np.nan)),
                 "Bin_Panel_Kappa": num(binm.get("Kappa_vs_Panel", np.nan))}
        p_multi = {"Multi_Acc": pct(multi["Accuracy"]), "Multi_F1": pct(multi["F1-Score"]),
                   "Multi_Panel_Kappa": num(multi.get("Kappa_vs_Panel", np.nan))}
        perf["bin"].append({**base, **p_bin})
        perf["multi"].append({**base, **p_multi})
        perf["comb"].append({**base, **p_bin, **p_multi})

        def calib_cols(prefix, m):
            return {f"{prefix}_Mean_Conf": num(m.get("Mean_Conf", np.nan)), f"{prefix}_ECE": num(m.get("ECE", np.nan)),
                    f"{prefix}_NLL": num(m.get("NLL", np.nan)), f"{prefix}_Brier": num(m.get("Brier", np.nan)),
                    f"{prefix}_Rho_vs_Panel": num(m.get("Rho_vs_Panel", np.nan))}
        c_bin, c_multi = calib_cols("Bin", binm), calib_cols("Multi", multi)
        calib["bin"].append({**base, **c_bin})
        calib["multi"].append({**base, **c_multi})
        calib["comb"].append({**base, **c_bin, **c_multi})

    def finalize(rows):
        df = pd.DataFrame(rows)
        df["_a"] = df["Architecture"].map(ARCH_PRIORITY).fillna(99)
        df["_m"] = df["Method"].map(METHOD_PRIORITY).fillna(99)
        df = df.sort_values(["_a", "_m"]).drop(columns=["_a", "_m"])
        df["Architecture"] = df["Architecture"].map(ARCH_MAP).fillna(df["Architecture"])
        df["Method"] = df["Method"].map(METHOD_MAP).fillna(df["Method"])
        return df.reset_index(drop=True)

    return {k: finalize(v) for k, v in perf.items()}, {k: finalize(v) for k, v in calib.items()}


def ucm_kappa_table(df_diff, df_corr, experts, is_binary=False) -> pd.DataFrame:
    """Cohen's kappa between the panel's and each model's UCM state, per class."""
    states = ucm_states(df_diff, df_corr)
    img_class = get_image_class_mapping(experts, is_binary)
    classes = BIN_CLASSES if is_binary else CLASSES
    rows = []
    for model in [m for m in states.index if m != "Panel"]:
        row = {"Entity": model}
        for cls in classes:
            cols = [c for c in states.columns if img_class.get(c) == cls]
            if cols:
                row[f"{cls}_Kappa"] = cohen_kappa_score(states.loc["Panel", cols].astype(int),
                                                        states.loc[model, cols].astype(int))
        rows.append(row)
    return pd.DataFrame(rows)


def panel_without_expert(experts, drop="E1", method="conf_weighted") -> pd.DataFrame:
    """Multiclass panel prediction recomputed without one expert (ablation)."""
    label_cols = [f"{e}_label_multi" for e in EXPERTS if e != drop]
    preds, _ = zip(*experts.apply(lambda r: aggregate_expert_panel(r, label_cols, method=method), axis=1))
    out = experts[["filename", "Ground_truth_Multiclass"]].copy()
    out[f"Panel_No_{drop}_Prediction"] = preds
    return out


def panel_alignment_table(metrics: dict) -> pd.DataFrame:
    """How well each expert and each model agrees with the panel, on diagnoses (kappa)
    and on confidence (Spearman rho).

    Experts are shown against the full panel and against a panel of the other four
    (leave-one-out, the fair comparison); models are shown against the full panel.
    """
    rows = []
    for task, key in (("Binary", "binary"), ("Multiclass", "multiclass")):
        loo = metrics["Experts"][key].get("Leave_one_out", {})
        for e, m in loo.items():
            rows.append({"Task": task, "Entity": e, "Kappa_full_panel": num(m["Kappa_full"]),
                         "Kappa_LOO_panel": num(m["Kappa_LOO"]), "Rho_full_panel": num(m["Rho_full"]),
                         "Rho_LOO_panel": num(m["Rho_LOO"])})
        if loo:
            rows.append({"Task": task, "Entity": "Experts (mean)",
                         "Kappa_full_panel": num(np.mean([m["Kappa_full"] for m in loo.values()])),
                         "Kappa_LOO_panel": num(np.mean([m["Kappa_LOO"] for m in loo.values()])),
                         "Rho_full_panel": num(np.mean([m["Rho_full"] for m in loo.values()])),
                         "Rho_LOO_panel": num(np.mean([m["Rho_LOO"] for m in loo.values()]))})
        models = metrics["Models"][key]
        for name in sorted(models, key=lambda n: (ARCH_PRIORITY.get(n.split("_", 1)[0], 99),
                                                  METHOD_PRIORITY.get(n.split("_", 1)[1], 99))):
            arch, method = name.split("_", 1)
            m = models[name]
            rows.append({"Task": task, "Entity": f"{ARCH_MAP.get(arch, arch)} ({method})",
                         "Kappa_full_panel": num(m.get("Kappa_vs_Panel", np.nan)), "Kappa_LOO_panel": "",
                         "Rho_full_panel": num(m.get("Rho_vs_Panel", np.nan)), "Rho_LOO_panel": ""})
    return pd.DataFrame(rows)


UCM_NAMES = {0: "TC", 1: "FU", 2: "FC", 3: "TU"}
CLASS_DISPLAY = {"N": "NEV", "SK": "SK", "BCC": "BCC", "M": "MEL"}


def ucm_per_class_table(df_diff, df_corr, experts) -> pd.DataFrame:
    """Share (%) of TC/FU/TU/FC per class for the panel and every model (long format)."""
    states = ucm_states(df_diff, df_corr)
    img_class = get_image_class_mapping(experts)
    rows = []
    for entity in states.index:
        for cls in CLASSES:
            cols = [c for c in states.columns if img_class.get(c) == cls]
            vals = states.loc[entity, cols].dropna().astype(int)
            n = len(vals)
            row = {"Entity": entity, "Class": CLASS_DISPLAY.get(cls, cls), "N": n}
            for code, name in (("TC", 0), ("FU", 1), ("TU", 3), ("FC", 2)):
                row[f"{code} (%)"] = round(100 * (vals == name).mean(), 1) if n else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def ucm_sk_mel_summary(per_class: pd.DataFrame) -> pd.DataFrame:
    """Compact appendix table: TC and FC (%) for SK and MEL, panel and the single model
    of each backbone, to show the SK/MEL contrast holds for every backbone."""
    keep = per_class[(per_class["Entity"] == "Panel") | per_class["Entity"].str.contains(r"\(SingleModel\)")]
    keep = keep[keep["Class"].isin(["SK", "MEL"])]
    wide = keep.pivot(index="Entity", columns="Class", values=["TC (%)", "FC (%)"])
    wide.columns = [f"{cls} {metric.split()[0]} (%)" for metric, cls in wide.columns]
    wide = wide[["SK TC (%)", "SK FC (%)", "MEL TC (%)", "MEL FC (%)"]]
    order = ["Panel"] + [f"{a} (SingleModel)" for a in ARCH_MAP.values()]
    wide = wide.reindex([o for o in order if o in wide.index])
    wide.index = [i.replace(" (SingleModel)", "") for i in wide.index]
    return wide.reset_index().rename(columns={"index": "Entity"})
