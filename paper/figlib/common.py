"""Names, ordering, styling and small helpers shared by all paper figures and tables."""

import os
import re

import pandas as pd

# --- Names and ordering -----------------------------------------------------

ARCH_MAP = {"efficientnetb4": "EN-B4", "resnet50": "RN-50", "densenet201": "DN-201", "inceptionv3": "IV3"}
REVERSE_ARCH_MAP = {v: k for k, v in ARCH_MAP.items()}
METHOD_MAP = {"SingleModel": "SingleModel", "MCD": "MCD", "TTA": "TTA", "Ensemble": "Ensemble", "SWAG": "SWAG"}

ARCH_PRIORITY = {"efficientnetb4": 1, "resnet50": 2, "densenet201": 3, "inceptionv3": 4}
METHOD_PRIORITY = {"SingleModel": 1, "MCD": 2, "TTA": 3, "Ensemble": 4, "SWAG": 5}
UQ_METHODS = ["SingleModel", "MCD", "TTA", "Ensemble", "SWAG"]

CLASSES = ["N", "SK", "BCC", "M"]
BIN_CLASSES = ["Benign", "Malignant"]
EXPERTS = [f"E{i}" for i in range(1, 6)]

# --- Style --------------------------------------------------------------------

STYLE_CONFIG = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
}

COLOR_PALETTES = {
    "Semantic (Good/Bad & UCM)": {
        "True Certain (TC)": "#13294B",
        "False Uncertain (FU)": "#78C2C4",
        "True Uncertain (TU)": "#F5D2B8",
        "False Certain (FC)": "#800219",
    },
    "Categorical (UQ Methods & Experts)": {
        "Baseline (Single/Panel)": "#6C757D",
        "MCD / E1": "#56B4E9",
        "TTA / E2": "#D55E00",
        "Ensemble / E3": "#009E73",
        "SWAG / E4": "#CC79A7",
        "Extra / E5": "#0072B2",
    },
    "Heatmaps (Continuous)": {
        "Kappa_Blue": ["#FFFFFF", "#78C2C4", "#13294B"],
        "Spearman_Warm": ["#FFFFFF", "#E69F00", "#800026"],
    },
}

# --- Helpers -------------------------------------------------------------------

_EXT = re.compile(r"\.[a-zA-Z]{3,4}$")


def strip_ext(series: pd.Series) -> pd.Series:
    """Drop image extensions so prediction and expert filenames match."""
    return series.astype(str).str.replace(_EXT, "", regex=True)


def clean_entity_name(raw_name: str) -> str:
    """'densenet201_SingleModel' -> 'DN-201 (SingleModel)'; 'PANEL' -> 'Panel'."""
    if raw_name.upper() == "PANEL" or raw_name == "Human Panel":
        return "Panel"
    try:
        arch, method = raw_name.split("_", 1)
        return f"{ARCH_MAP.get(arch, arch)} ({METHOD_MAP.get(method, method)})"
    except ValueError:
        return raw_name


def get_image_class_mapping(expert_df, is_binary=False):
    """filename -> class label (multiclass code, or 'Benign'/'Malignant')."""
    if is_binary:
        bin_map = {"B": "Benign", "M": "Malignant", "Benign": "Benign", "Malignant": "Malignant"}
        return {str(f): bin_map.get(str(g).strip(), "")
                for f, g in zip(expert_df["filename"], expert_df["Ground_truth_Binary"])}
    return {str(f): str(g).strip() for f, g in zip(expert_df["filename"], expert_df["Ground_truth_Multiclass"])}


def get_bins_for_task(is_binary):
    """Confidence bins for reliability plots: (edges, labels, bin centres)."""
    if is_binary:
        edges = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    else:
        edges = [round(0.1 * i, 1) for i in range(11)]
    labels = [f"{a:.1f}-{b:.1f}" for a, b in zip(edges[:-1], edges[1:])]
    centres = [round((a + b) / 2, 2) for a, b in zip(edges[:-1], edges[1:])]
    return edges, labels, centres


def load_grids(data_dir, diff_csv, corr_csv):
    """Load a difficulty grid and a correctness grid (rows: entities, columns: images)."""
    d_path, c_path = os.path.join(data_dir, diff_csv), os.path.join(data_dir, corr_csv)
    if not os.path.exists(d_path) or not os.path.exists(c_path):
        raise FileNotFoundError(f"Missing {d_path} or {c_path}. Run paper/prepare_data.py first.")
    df_diff = pd.read_csv(d_path).set_index("Entity")
    df_corr = pd.read_csv(c_path).set_index("Entity")
    df_diff.index = df_diff.index.map(clean_entity_name)
    df_corr.index = df_corr.index.map(clean_entity_name)
    return df_diff, df_corr


def ucm_states(df_diff, df_corr):
    """Combine difficulty (0 certain / 1 uncertain) and correctness (1 correct) into
    UCM codes: 0 TC, 1 FU, 2 FC, 3 TU."""
    out = pd.DataFrame(index=df_diff.index, columns=df_diff.columns, dtype=float)
    for col in df_diff.columns:
        certain = df_diff[col].astype(float) == 0
        correct = df_corr[col].astype(float) == 1
        out.loc[certain & correct, col] = 0
        out.loc[~certain & correct, col] = 1
        out.loc[certain & ~correct, col] = 2
        out.loc[~certain & ~correct, col] = 3
    return out
