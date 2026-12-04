"""Calibration metrics and the expert-panel label/confidence."""

from typing import List

import numpy as np
import pandas as pd


def calculate_multi_bin_ece(y_true: np.ndarray, y_prob: np.ndarray,
                            bins_list: List[int] = (5, 10, 15, 20)) -> float:
    """Expected calibration error averaged over several bin counts.

    ``y_true`` is 1 if the prediction was correct, ``y_prob`` the confidence.
    """
    ece_vals = []
    for n_bins in bins_list:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        # Clip so a confidence of exactly 1.0 falls in the last bin
        binids = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
        ece = 0.0
        for i in range(n_bins):
            mask = binids == i
            if np.any(mask):
                ece += (np.sum(mask) / len(y_prob)) * np.abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
        ece_vals.append(ece)
    return float(np.mean(ece_vals))


def calculate_nll_brier(is_correct: np.ndarray, conf: np.ndarray, num_classes: int):
    """NLL and Brier score from top-1 confidence only.

    The probability of the true class is ``conf`` if the prediction is correct,
    otherwise the remaining mass ``1 - conf`` spread uniformly over the other classes.
    """
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2")
    prob_true = np.where(is_correct, conf, (1.0 - conf) / (num_classes - 1))
    prob_true = np.clip(prob_true, 1e-9, 1.0)
    return float(-np.mean(np.log(prob_true))), float(np.mean((1.0 - prob_true) ** 2))


def panel_labels_and_conf(df: pd.DataFrame, expert_cols: List[str], method: str = "conf_weighted"):
    """Expert-panel label and confidence for every row, as two Series aligned with ``df``.

    ``method`` is one of the rules in :mod:`uqderma.evaluation.aggregation`; the paper
    uses confidence-weighted plurality (``conf_weighted``).
    """
    from uqderma.evaluation.aggregation import aggregate_expert_panel

    if df.empty:
        return pd.Series(dtype=str), pd.Series(dtype=float)
    votes = df.apply(lambda r: aggregate_expert_panel(r, expert_cols, method=method), axis=1, result_type="expand")
    return votes[0].astype(str), votes[1].astype(float)
