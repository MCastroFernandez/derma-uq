"""Turn predictions + expert annotations into the intermediate data behind the paper's
figures and tables: panel labels, metrics, difficulty/correctness/UCM grids and
agreement matrices."""

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from uqderma.evaluation.aggregation import aggregate_expert_panel
from uqderma.evaluation.metrics import calculate_multi_bin_ece, calculate_nll_brier

from figlib.common import ARCH_PRIORITY, EXPERTS, METHOD_PRIORITY, clean_entity_name

logger = logging.getLogger(__name__)

# Column suffix of the expert CSV for each task
TASKS = {
    "binary": dict(suffix="", gt="Ground_truth_Binary", n_classes=2),
    "multiclass": dict(suffix="_multi", gt="Ground_truth_Multiclass", n_classes=4),
}


# --- Expert panel ---------------------------------------------------------------

def add_panel_columns(expert_df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Add panel_label/panel_conf (binary) and panel_label_multi/panel_conf_multi
    using the chosen aggregation rule. If the CSV already had these columns, report
    how many rows change, so silent differences in the reference panel are visible."""
    df = expert_df.copy()
    for task in TASKS.values():
        sfx = task["suffix"]
        label_cols = [f"{e}_label{sfx}" for e in EXPERTS if f"{e}_label{sfx}" in df.columns]
        votes = df.apply(lambda r: aggregate_expert_panel(r, label_cols, method=method), axis=1)
        labels, confs = zip(*votes)
        new_label, new_conf = pd.Series(labels, index=df.index), pd.Series(confs, index=df.index, dtype=float)

        lab_col, conf_col = f"panel_label{sfx}", f"panel_conf{sfx}"
        if lab_col in df.columns:
            n_lab = int((df[lab_col].astype(str) != new_label.astype(str)).sum())
            n_conf = int((~np.isclose(df[conf_col].astype(float), new_conf, atol=1e-3)).sum())
            if n_lab or n_conf:
                logger.warning(f"Existing {lab_col}/{conf_col} in the expert CSV differ from '{method}' on "
                               f"{n_lab} labels and {n_conf} confidences; using the recomputed values.")
        df[lab_col], df[conf_col] = new_label, new_conf
    return df


def fleiss_kappa(labels: pd.DataFrame) -> float:
    """Fleiss' kappa for a (subjects x raters) table of categorical labels.
    Rows with a missing label are dropped."""
    labels = labels.dropna()
    cats = sorted(pd.unique(labels.values.ravel()))
    counts = np.stack([(labels.values == c).sum(axis=1) for c in cats], axis=1)
    n = labels.shape[1]
    p_i = (np.sum(counts ** 2, axis=1) - n) / (n * (n - 1))
    p_j = counts.sum(axis=0) / counts.sum()
    p_bar, p_e = p_i.mean(), np.sum(p_j ** 2)
    return float((p_bar - p_e) / (1 - p_e)) if p_e != 1 else 1.0


def leave_one_out_alignment(experts: pd.DataFrame, suffix: str, method: str) -> dict:
    """Agreement of each expert with the panel, computed both with the full panel and
    with a panel built from the *other* experts only (leave-one-out).

    The full-panel values are inflated because the expert is part of the panel;
    the leave-one-out values are the fair reference to compare the models against.
    Returns {expert: {Kappa_full, Rho_full, Kappa_LOO, Rho_LOO}}.
    """
    from scipy.stats import spearmanr

    all_cols = [f"{e}_label{suffix}" for e in EXPERTS if f"{e}_label{suffix}" in experts.columns]
    out = {}
    for col in all_cols:
        e = col.split("_")[0]
        others = [c for c in all_cols if c != col]
        votes = experts.apply(lambda r: aggregate_expert_panel(r, others, method=method), axis=1)
        loo_label = pd.Series([v[0] for v in votes], index=experts.index)
        loo_conf = pd.Series([v[1] for v in votes], index=experts.index, dtype=float)
        lab, conf = experts[col], experts[f"{e}_conf{suffix}"].astype(float)
        full_lab, full_conf = experts[f"panel_label{suffix}"], experts[f"panel_conf{suffix}"].astype(float)

        def kappa(a, b):
            m = a.notna() & b.notna()
            return cohen_kappa_score(a[m].astype(str), b[m].astype(str))

        def rho(a, b):
            m = a.notna() & b.notna()
            return spearmanr(a[m], b[m])[0]

        out[e] = {"Kappa_full": kappa(lab, full_lab), "Rho_full": rho(conf, full_conf),
                  "Kappa_LOO": kappa(lab, loo_label), "Rho_LOO": rho(conf, loo_conf)}
    return out


# --- Metrics ----------------------------------------------------------------------

def calculate_metrics(y_true, y_pred, conf=None, mask=None, n_classes=4, is_binary=False) -> dict:
    """Accuracy, F1 (binary: malignant class; multiclass: macro), Cohen's kappa with the
    ground truth, and if ``conf`` is given ECE, NLL, Brier and Spearman(conf, correct)."""
    if mask is not None:
        y_true, y_pred = y_true[mask], y_pred[mask]
        conf = conf[mask] if conf is not None else None
    if len(y_true) == 0:
        return {"Accuracy": 0.0, "F1-Score": 0.0, "Kappa": 0.0}

    f1 = (f1_score(y_true, y_pred, pos_label="M", average="binary") if is_binary
          else f1_score(y_true, y_pred, average="macro"))
    res = {"Accuracy": accuracy_score(y_true, y_pred), "F1-Score": f1, "Kappa": cohen_kappa_score(y_true, y_pred)}
    if conf is not None:
        is_correct = (y_true == y_pred).astype(int).values
        res["ECE"] = calculate_multi_bin_ece(is_correct, conf.values)
        res["NLL"], res["Brier"] = calculate_nll_brier(is_correct, conf.values, num_classes=n_classes)
        rho, _ = spearmanr(conf.values, is_correct)
        res["Spearman_Rho"] = 0.0 if np.isnan(rho) else rho
    return res


# --- Difficulty (certain / uncertain) -------------------------------------------

def get_difficulty_flags(df, conf_col, correct_col, group_col=None, method="coverage", coverage=0.70):
    """1 = uncertain ("hard"), 0 = certain, for each row of ``df``.

    - ``coverage``: the least confident (1 - coverage) share of cases is uncertain
      (ties broken by correctness, then filename, so results are deterministic).
    - ``uacc``: cases below the confidence threshold that maximises uncertainty accuracy.

    With ``group_col``, the split is done separately within each group (e.g. class).
    """
    groups = [df.index] if group_col is None else [df.index[df[group_col] == g] for g in df[group_col].unique()]
    flags = pd.Series(0, index=df.index)
    for idx in groups:
        sub = df.loc[idx]
        if method == "coverage":
            ordered = sub.sort_values(by=[conf_col, correct_col, "filename"], ascending=[False, False, True])
            flags.loc[ordered.index[int(len(ordered) * coverage):]] = 1
        elif method == "uacc":
            t = _uacc_threshold(sub[conf_col], sub[correct_col].astype(int))
            flags.loc[sub.index[sub[conf_col] < t]] = 1
        else:
            raise ValueError(f"Unknown difficulty method: {method}")
    return flags


def _uacc_threshold(conf: pd.Series, correct: pd.Series) -> float:
    """Confidence threshold maximising U_acc = (TC + TU) / N. Cases strictly below the
    threshold are uncertain; ties go to the highest threshold (most conservative)."""
    g = pd.DataFrame({"conf": conf, "correct": correct}).groupby("conf")["correct"].agg(["count", "sum"]).reset_index()
    g["incorrect"] = g["count"] - g["sum"]
    true_uncertain = g["incorrect"].cumsum().shift(1).fillna(0)
    true_certain = g["sum"].sum() - g["sum"].cumsum().shift(1).fillna(0)
    uacc = ((true_certain + true_uncertain) / len(conf)).values
    best = len(g) - 1 - uacc[::-1].argmax()
    return g["conf"].iloc[best]


# --- Grids (rows: entities, columns: images ordered by panel confidence) -------

def build_grid(rows, panel_values, image_order):
    """DataFrame with the panel first, then models ordered by backbone and method."""
    g = pd.DataFrame(rows).drop_duplicates(subset=["Entity"])
    g["_a"] = g["Arch"].map(ARCH_PRIORITY).fillna(99)
    g["_m"] = g["Method"].map(METHOD_PRIORITY).fillna(99)
    g = g.sort_values(["_a", "_m"]).drop(columns=["Arch", "Method", "_a", "_m"])
    panel_row = {"Entity": "PANEL", **{img: panel_values.get(img, np.nan) for img in image_order}}
    g = pd.concat([pd.DataFrame([panel_row]), g], ignore_index=True)
    return g[["Entity"] + image_order]


def ucm_grid(diff_grid: pd.DataFrame, corr_grid: pd.DataFrame) -> pd.DataFrame:
    """Combine difficulty and correctness grids into UCM codes (0 TC, 1 FU, 2 FC, 3 TU)."""
    d, c = diff_grid.set_index("Entity"), corr_grid.set_index("Entity")
    valid = d.notna() & c.notna()  # an image a model has no prediction for stays empty
    certain, correct = d == 0, c == 1
    out = pd.DataFrame(np.nan, index=d.index, columns=d.columns)
    out[valid & certain & correct] = 0
    out[valid & ~certain & correct] = 1
    out[valid & certain & ~correct] = 2
    out[valid & ~certain & ~correct] = 3
    return out.reset_index()


# --- Pairwise agreement ------------------------------------------------------------

def agreement_matrices(entities: dict):
    """Pairwise Cohen's kappa (labels) and Spearman rho (confidences).

    ``entities`` maps a display name to a DataFrame with filename, label and conf columns.
    Pairs are compared on the images they share.
    """
    names = list(entities)
    df_k = pd.DataFrame(index=names, columns=names, dtype=float)
    df_s = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            m = entities[a].merge(entities[b], on="filename", suffixes=("_a", "_b")).dropna()
            df_k.loc[a, b] = cohen_kappa_score(m["label_a"].astype(str), m["label_b"].astype(str))
            df_s.loc[a, b] = spearmanr(m["conf_a"], m["conf_b"])[0]
    return df_k, df_s


def model_entity_name(arch: str, method: str) -> str:
    return clean_entity_name(f"{arch}_{method}")
